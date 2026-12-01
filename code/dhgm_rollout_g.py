r"""
Closed-loop particle-filter rollouts for the linear controlled benchmarks
G2 (five coefficient controls) and G3 (three additive shifts).

Each leg is deployed through dhgm_rl_env.BeliefRLEnv (N = 1024
particles, Euler step 1/500, control held for 5 steps, systematic
resampling at ESS < N/2).  At each Gaussian initial belief every leg runs
on ONE stream of 50,000 episodes (dhgm_rollout_lib.STREAM, score_seeds),
so differences are paired per episode:

  u0      u = 0, which is exactly G1, checked against the analytic W_A
          (the Euler/left-endpoint bias of the simulator);
  fi      the full-information feedback of dhgm_fo_reference on the
          TRUE state (J_FI and the paired J - J_FI);
  ref     dhgm_fd_baseline.RefControl, the reduced problem's exact
          argmin u_ref, queried at the particle cloud's weighted mean and
          variance (exact up to particle error on the Gaussian cone, by
          the paper's conditionally Gaussian reduction).  Its J - V_ref is
          the discretization penalty (Euler, left-endpoint cost, control
          hold, filter);
  DHGM    greedy ("exact") and actor policies of every feature map.

The merged JSON reports per leg the raw mean J +- sd/sqrt(n), the gap
(J - V_ref)/|V_ref| with se(J)/|V_ref| (V_ref the FD reference value at
the initial belief), the paired differences vs u0, fi and ref, J - V_net,
the filter calibration and the per-control usage, plus exact-minus-actor
paired differences.  The merge runs the reference-leg gates (bound,
dominance, out-of-crop).  --u0-convergence instead runs the u = 0 leg
over an n_steps ladder against W_A with Richardson extrapolation.

Usage:
  python3 dhgm_rollout_g.py --benchmark G2 --device cuda:0     # all legs
  python3 dhgm_rollout_g.py --benchmark G3 --anchors 1 --legs ref,exact
  python3 dhgm_rollout_g.py --benchmark G2 --merge
  python3 dhgm_rollout_g.py --benchmark G3 --quick --lifts hermite
  python3 dhgm_rollout_g.py --benchmark G2 --u0-convergence    # dt ladder
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

from dhgm_common import Model
from dhgm_rollout_lib import (GAUSS_ANCHORS as ANCHORS, LIFT_ORDER, Y0,
                              BenchSpec, rollout_main, score_seeds)

torch.set_default_dtype(torch.float64)


def _analytic(mdl):
    from dhgm_fd_baseline import AnalyticSolution
    return AnalyticSolution(Model(benchmark="G1", sigma12=mdl.sigma12,
                                  gamma=mdl.gamma))


def make_ref_controller(ref_ctrl, dev):
    """RefControl as a rollout controller, queried at the cloud's
    weighted mean and variance (computed on the device; only the (n,)
    moments cross to the host)."""
    def controller(r, x, Y, t_k):
        m = (r * x).sum(dim=1)
        v = (r * (x - m[:, None]) ** 2).sum(dim=1)
        mn, vn = m.cpu().numpy(), v.cpu().numpy()
        u = ref_ctrl(mn, vn, Y.detach().cpu().numpy(),
                     np.full(mn.shape[0], t_k))          # (n_ctrl, n)
        return torch.as_tensor(np.ascontiguousarray(u.T), device=dev)

    return controller


def make_spec(benchmark):
    from dhgm_fd_baseline import (RefControl, analytic_W, load_reference,
                                  oob_report, reference_value)
    tag = benchmark.lower()

    def add_args(ap):
        ap.add_argument("--benchmark", required=True, choices=["G2", "G3"])
        ap.add_argument("--reference",
                        default=f"results_{tag}/fd_reference_{benchmark}.npz",
                        help="FD reference (V_ref and the ref leg)")
        ap.add_argument("--u0-convergence", action="store_true",
                        help="run ONLY the u = 0 n_steps ladder against "
                             "W_A and exit")
        ap.add_argument("--u0-ladder", default="500,1000,2000,4000")
        ap.add_argument("--ladder-n-roll", type=int, default=65536,
                        help="episodes of the --u0-convergence ladder")

    def refs(args, mdl):
        ana = _analytic(mdl)
        out = []
        w = (load_reference(args.reference)
             if os.path.exists(args.reference) else None)
        for (m0, v0) in ANCHORS:
            W_A = float(np.ravel(analytic_W(ana, m0, v0, Y0, 0.0))[0])
            v_ref = None
            if w is not None:
                v_ref = float(np.ravel(reference_value(
                    w, ana, 1.0, np.array([m0]), np.array([v0]),
                    np.array([Y0]), np.array([0.0])))[0])
            out.append({"W_A": W_A, "V_ref": v_ref,
                        "fd_reference": args.reference})
        return out

    def ref_controller(args, mdl, dev):
        rc = RefControl(args.reference, mdl, _analytic(mdl))

        def reset():
            for it in rc.interp.values():
                it.reset_oob()

        def report():
            return oob_report(*rc.interp.values())

        return make_ref_controller(rc, dev), reset, report

    return BenchSpec(benchmark, LIFT_ORDER, "G", refs,
                     ref_controller=ref_controller, add_args=add_args,
                     post_merge=check_ref_gates)


def check_ref_gates(report, se_slack=4.0):
    """Diagnostic gates on each belief's ref leg.  A breach prints a
    warning and returns False; the JSON is still written.

      bound       J_ref - V_ref >= -se_slack se: the deployed reference is
                  an observation feedback, so J_ref >= V_ref up to Monte
                  Carlo and discretization error;
      dominance   no DHGM leg beats the reference leg by more than
                  se_slack paired se;
      out-of-crop RefControl never flat-extrapolated off its stored
                  crop."""
    ok = True
    for arep in report["anchors"]:
        rl = arep.get("ref_leg")
        v_ref = arep["refs"].get("V_ref")
        if rl is None or v_ref is None:
            continue
        d = rl["J"] - v_ref
        if d < -se_slack * rl["se"]:
            ok = False
            print(f"  ** GATE (bound) a{arep['index']}: J_ref - V_ref = "
                  f"{d:+.5f} is {d / rl['se']:+.1f} se below the "
                  f"continuous-time value **", flush=True)
        worst = None
        for mode in arep["configs"].values():
            for name, row in mode.items():
                dj = row.get("dJ_vs_ref")
                if dj is None:
                    continue
                z = dj["mean"] / max(dj["se"], 1e-300)
                if worst is None or z < worst[0]:
                    worst = (z, name)
        if worst is not None and worst[0] < -se_slack:
            ok = False
            print(f"  ** GATE (dominance) a{arep['index']}: {worst[1]} "
                  f"beats the deployed reference by {-worst[0]:.1f} paired "
                  f"se **", flush=True)
        n_out = sum(a["n_outside"] for a in rl.get("oob", {}).values())
        if n_out:
            ok = False
            print(f"  ** GATE (out-of-crop) a{arep['index']}: {n_out} "
                  f"flat-extrapolated RefControl queries **", flush=True)
        print(f"  [ref gates a{arep['index']}] bound {d:+.5f} "
              f"({d / rl['se']:+.1f} se), dominance "
              + ("n/a" if worst is None else
                 f"worst {worst[1]} {worst[0]:+.1f} se")
              + f", oob {n_out}", flush=True)
    report["ref_gates_pass"] = ok
    return ok


def u0_convergence(args, mdl, dev):
    """u = 0 legs over the n_steps ladder against the analytic W_A: the
    first-order weak Euler bias and its Richardson extrapolation."""
    from dhgm_fd_baseline import analytic_W
    from dhgm_rl_env import BeliefRLEnv, run_episodes
    ana = _analytic(mdl)
    ladder = [int(s) for s in args.u0_ladder.split(",") if s]
    out = {"benchmark": args.benchmark, "ladder_n_roll": args.ladder_n_roll,
           "ladder": ladder, "anchors": []}
    for a_i, (m0, v0) in enumerate(ANCHORS):
        W_A = float(np.ravel(analytic_W(ana, m0, v0, Y0, 0.0))[0])
        arow = {"anchor": {"m0": m0, "v0": v0, "y0": Y0}, "W_A": W_A,
                "rows": []}
        for ns in ladder:
            env = BeliefRLEnv(mdl, args.ladder_n_roll, anchor=(m0, v0),
                              obs_mode="raw", n_steps=ns,
                              u_every=5 if ns % 5 == 0 else 1,
                              device=dev, seeds=score_seeds(a_i))
            cost0, _ = run_episodes(env, controller=None)
            J0 = float(cost0.mean())
            se0 = float(cost0.std() / np.sqrt(len(cost0)))
            arow["rows"].append({"n_steps": ns, "J": J0, "se": se0,
                                 "bias": J0 - W_A,
                                 "bias_pct_of_WA":
                                     100 * (J0 - W_A) / abs(W_A)})
            print(f"  a{a_i} n_steps {ns:5d}: J {J0:.6f} (se {se0:.1e}) "
                  f"bias {J0 - W_A:+.5f}", flush=True)
        if len(arow["rows"]) >= 2:
            r1, r2 = arow["rows"][-2], arow["rows"][-1]
            h1, h2 = mdl.T / r1["n_steps"], mdl.T / r2["n_steps"]
            J_rich = r2["J"] + (r2["J"] - r1["J"]) * h2 / (h1 - h2)
            arow["richardson"] = {"J": J_rich, "bias": J_rich - W_A}
        out["anchors"].append(arow)
    tag = args.benchmark.lower()
    path = f"results_{tag}/u0_convergence_{tag}.json"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"written {path}", flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--benchmark" not in argv or argv.index("--benchmark") + 1 >= len(argv):
        raise SystemExit("dhgm_rollout_g.py: --benchmark G2|G3 is required")
    bench = argv[argv.index("--benchmark") + 1]
    if bench not in ("G2", "G3"):
        raise SystemExit(f"--benchmark must be G2 or G3, not {bench}")
    spec = make_spec(bench)
    if "--u0-convergence" in argv:
        from dhgm_rollout_lib import rollout_argparser
        args = rollout_argparser(spec, __doc__).parse_args(argv)
        u0_convergence(args, Model(benchmark=bench),
                       torch.device(args.device))
        return
    rollout_main(spec, __doc__, argv)


if __name__ == "__main__":
    main()
