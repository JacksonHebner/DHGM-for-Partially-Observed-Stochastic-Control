"""
LTY baseline, gates of the training simulator and of the fast training
path (no training involved).  Writes results_lty/gates.json.

S0  code identity: one Euler substep of dhgm_lty (h_and_drift +
    particle_move + log-Euler weights) on the deployment filter's own
    random numbers reproduces BeliefRLEnv.step's particle cloud and
    log-weights, for random controls in the box, on every benchmark and
    initial belief (5 consecutive substeps; rows that resample in a
    substep are not compared in it).
S1  u = 0: the particle-problem objective (fresh particle MC under Q)
    equals the deployed u = 0 cost of the rollout part (50,000 episodes
    of the scoring stream) within 4 combined SEs.
S2  a constant control, S3 a Y-feedback u = clip(a + b Y): particle
    objective vs the same control on the true system (BeliefRLEnv raw
    mode, 50,000 episodes of a gate stream), within 4 combined SEs.
    For observation-adapted controls the two expectations are equal
    exactly (discrete Girsanov), so S1-S3 test the reference-measure
    mapping (controlled sigma12, sigma2(u_nu), shifts, costs, discount).
F   fast path: three training epochs of the fused (torch.compile) blocks
    replayed as segmented CUDA graphs against plain eager PyTorch on the
    same random inputs: losses, gradients and parameters (relative
    differences at most 1e-11, 1e-11 and 1e-8).

    python dhgm_lty_tests.py                  # quick: S0, S1-S3 at 4,000 systems, F on G3
    python dhgm_lty_tests.py --full           # the study's: 20,000 systems, F on all five
"""

import argparse
import json
import os

import numpy as np
import torch

import dhgm_lty as ld
from dhgm_common import Model
from dhgm_rl_env import BeliefRLEnv, run_episodes
from dhgm_rollout_lib import load_part, train_anchors

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = os.path.join(HERE, "run_state", "rollout_parts")

# gate controls per benchmark (interior of the box, mixed signs)
CONST = {"G2": [0.6, -0.4, 0.3, -0.5, 0.5], "G3": [0.6, -0.4, 0.5],
         "A2": [-0.6, 0.4, 0.5], "B2": [-0.6, 0.4, 0.5],
         "M2": [0.5, -0.4, 0.3, 0.6]}
SLOPE = {"G2": [-0.5, 0.3, -0.2, 0.4, -0.3], "G3": [-0.5, 0.3, -0.4],
         "A2": [-0.5, 0.3, 0.4], "B2": [-0.5, 0.3, -0.4],
         "M2": [-0.4, 0.3, -0.3, 0.4]}


def gate_s0(bench, a_i, dev, n_env=64, n_part=256, n_sub=5, seed=7):
    md = Model(benchmark=bench)
    env = BeliefRLEnv(md, n_env, anchor=train_anchors(bench)[a_i],
                      obs_mode="filter", n_particles=n_part, device=dev,
                      seeds=(91_000 + a_i, 92_000 + a_i, 93_000 + a_i))
    env.reset()
    lo, hi = md.u_bounds()
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    u = torch.as_tensor(lo) + torch.rand(n_env, md.n_ctrl(), generator=g) \
        * torch.as_tensor(hi - lo)
    u = u.to(dev)
    out = []
    for s in range(n_sub):
        X, Y = env.X.clone(), env.Y.clone()
        x, logw = env._x.clone(), env._logw.clone()
        st_ph, st_pf = env._gen_ph.get_state(), env._gen_pf.get_state()
        ue = env.u_every
        env.u_every = 1
        try:
            env.step(u)
        finally:
            env.u_every = ue
        gph = torch.Generator(device=dev)
        gph.set_state(st_ph)
        gpf = torch.Generator(device=dev)
        gpf.set_state(st_pf)
        sq, dt = env.sq, env.dt
        dB = sq * torch.randn(*((n_env, 2) if bench == "M2" else (n_env,)),
                              generator=gph, device=dev)
        dW = sq * torch.randn(n_env, generator=gph, device=dev)
        c = ld.block_consts(md, u)
        Xp = X[:, None, :] if bench == "M2" else X[:, None]
        h_true = ld.h_and_drift(md, c, Xp, Y)[0][:, 0]
        dYh = h_true * dt + dW
        sY = ld.y_vol(md, c)
        if bench in ("A2", "M2"):
            Yn = Y + sY * h_true * dt + sY * dW
        else:
            Yn = Y + md.sigma2 * h_true * dt + md.sigma2 * dW
        dB_i = sq * torch.randn(*((n_env, n_part, 2) if bench == "M2"
                                  else (n_env, n_part)),
                                generator=gpf, device=dev)
        h_i, drift_i = ld.h_and_drift(md, c, x, Y)
        x1 = ld.particle_move(md, c, x, h_i, drift_i, dB_i, dYh, dt)
        lw1 = logw + h_i * dYh[:, None] - 0.5 * h_i ** 2 * dt
        lw1 = lw1 - lw1.max(dim=1, keepdim=True).values
        w = torch.softmax(lw1, dim=1)
        resampled = (1.0 / (w ** 2).sum(dim=1)) < n_part / 2
        keep = ~resampled
        dx = (x1 - env._x)[keep].abs().max().item() if keep.any() else 0.0
        dl = (lw1 - env._logw)[keep].abs().max().item() if keep.any() else 0.0
        dy = (Yn - env.Y).abs().max().item()
        out.append({"substep": s, "rows_compared": int(keep.sum()),
                    "max_abs_dx": dx, "max_abs_dlogw": dl,
                    "max_abs_dY": dy})
    worst = max(max(o["max_abs_dx"], o["max_abs_dlogw"], o["max_abs_dY"])
                for o in out)
    return {"bench": bench, "a_i": a_i, "substeps": out,
            "max_abs_diff": worst, "pass": worst <= 1e-12}


def particle_mc(prob, policy, n_sys, N, seed, chunk):
    g = ld.cuda_gen(seed, prob.dev)
    vals = []
    with torch.no_grad():
        for s in range(0, n_sys, chunk):
            m = min(chunk, n_sys - s)
            vals.append(prob.objective(policy, m, N, g).cpu())
    v = torch.cat(vals).numpy()
    return v


def env_leg(bench, a_i, policy_fn, seeds, dev, n_env=50_000):
    md = Model(benchmark=bench)
    env = BeliefRLEnv(md, n_env, anchor=train_anchors(bench)[a_i],
                      obs_mode="raw", device=dev, seeds=seeds)
    cost, _ = run_episodes(env, policy=policy_fn(env))
    return cost.cpu().numpy()


def stats(v):
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))


def _epochs(prob, bench, a_i, M, N, mode, epochs=3):
    dev = prob.dev
    pol = ld.make_policy(bench, seed=ld.init_seed(bench, a_i), device=dev)
    opt = torch.optim.Adam(pol.parameters(), lr=1e-3)
    gen = ld.cuda_gen(111, dev)
    losses, g0 = [], None
    G = ld.GraphEpoch(prob, pol, M, N) if mode == "graph" else None
    for ep in range(epochs):
        if G is not None:
            G.draw(gen)
            loss = G.replay()
        else:
            nz = prob.draw(M, N, gen)
            opt.zero_grad(set_to_none=True)
            loss = prob.objective_pre(pol, nz, ckpt=True).mean()
            loss.backward()
        if ep == 0:
            g0 = [p.grad.clone() for p in pol.parameters()]
        opt.step()
        losses.append(float(loss.detach()))
    return list(pol.parameters()), losses, g0


def gate_f(bench, a_i, dev, M=128, N=1024):
    def rel(xs, ys):
        return max(((x - y).abs().max() / y.abs().max().clamp_min(1e-300))
                   .item() for x, y in zip(xs, ys))
    pe, le, ge = _epochs(ld.ParticleProblem(bench, a_i, device=dev), bench,
                         a_i, M, N, "eager")
    pg, lg, gg = _epochs(ld.ParticleProblem(bench, a_i, device=dev,
                                            fused=True), bench, a_i, M, N,
                         "graph")
    out = {"bench": bench, "a_i": a_i, "M": M, "N": N,
           "loss_eager": le, "loss_fast": lg,
           "loss_rel_diff": max(abs(x - y) / abs(y) for x, y in zip(lg, le)),
           "grad0_rel_diff": rel(gg, ge),
           "param_rel_diff_after3": rel(pg, pe)}
    out["pass"] = bool(out["loss_rel_diff"] <= 1e-11
                       and out["grad0_rel_diff"] <= 1e-11
                       and out["param_rel_diff_after3"] <= 1e-8)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--benchmarks", default=",".join(ld.BENCHMARKS))
    ap.add_argument("--gates", default="S0,S1,S2,S3,F")
    ap.add_argument("--full", action="store_true",
                    help="the study's sizes: 20,000 systems, F on all five")
    ap.add_argument("--n-sys", type=int, default=None,
                    help="systems per particle MC (default 4,000; --full "
                         "20,000)")
    ap.add_argument("--f-benchmarks", default=None,
                    help="benchmarks of gate F (default G3; --full all)")
    ap.add_argument("--N", type=int, default=1024)
    ap.add_argument("--chunk", type=int, default=2000)
    ap.add_argument("--out", default=os.path.join(HERE, "results_lty",
                                                  "gates.json"))
    args = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    if args.n_sys is None:
        args.n_sys = 20_000 if args.full else 4_000
    if args.f_benchmarks is None:
        args.f_benchmarks = ",".join(ld.BENCHMARKS) if args.full else "G3"
    dev = torch.device(args.device)
    gates = args.gates.split(",")
    rep = {"args": vars(args), "torch": torch.__version__,
           "device": torch.cuda.get_device_name(dev), "rows": []}
    if os.path.exists(args.out):
        with open(args.out) as fh:
            old = json.load(fh)
        rep["rows"] = [r for r in old.get("rows", [])
                       if not (r["bench"] in args.benchmarks.split(",")
                               and r["gate"] in gates)]
    for bench in args.benchmarks.split(","):
        md = Model(benchmark=bench)
        for a_i in (0, 1):
            if "S0" in gates:
                r = gate_s0(bench, a_i, dev)
                r["gate"] = "S0"
                rep["rows"].append(r)
                print(f"[S0 {bench} a{a_i}] max |diff| "
                      f"{r['max_abs_diff']:.2e} -> "
                      f"{'PASS' if r['pass'] else 'FAIL'}", flush=True)
            prob = ld.ParticleProblem(bench, a_i, device=dev)
            for gname in ("S1", "S2", "S3"):
                if gname not in gates:
                    continue
                j = {"S1": 0, "S2": 1, "S3": 2}[gname]
                if gname == "S1":
                    fc = ld.FixedControl(md, np.zeros(md.n_ctrl()),
                                         device=dev)
                elif gname == "S2":
                    fc = ld.FixedControl(md, CONST[bench], device=dev)
                else:
                    fc = ld.FixedControl(md, CONST[bench], SLOPE[bench],
                                         device=dev)
                t0 = ld.now()
                v = particle_mc(prob, fc, args.n_sys, args.N,
                                ld.gate_particle_seed(bench, a_i, j),
                                args.chunk)
                ld.sync(dev)
                t_p = ld.now() - t0
                Jp, sep = stats(v)
                if gname == "S1":
                    row, cost = load_part(PARTS, bench, f"a{a_i}", "u0")
                    Je, see = stats(cost)
                    src = "rollout part u0 (scoring stream)"
                else:
                    seeds = ld.gate_env_seeds(bench, a_i, j)
                    cost = env_leg(bench, a_i, fc.obs_policy, seeds, dev)
                    Je, see = stats(cost)
                    src = f"BeliefRLEnv raw, seeds {seeds}"
                z = (Jp - Je) / np.sqrt(sep ** 2 + see ** 2)
                r = {"gate": gname, "bench": bench, "a_i": a_i,
                     "J_particle": Jp, "se_particle": sep,
                     "n_sys": args.n_sys, "N": args.N,
                     "J_true": Je, "se_true": see, "true_source": src,
                     "z": float(z), "pass": bool(abs(z) <= 4.0),
                     "wall_particle_s": round(t_p, 1),
                     "control": {"a": (CONST[bench] if gname != "S1"
                                       else [0.0] * md.n_ctrl()),
                                 "b": SLOPE[bench] if gname == "S3"
                                 else None}}
                rep["rows"].append(r)
                print(f"[{gname} {bench} a{a_i}] particle {Jp:.5f} +- "
                      f"{sep:.5f}  true {Je:.5f} +- {see:.5f}  z {z:+.2f} "
                      f"-> {'PASS' if r['pass'] else 'FAIL'}  "
                      f"({t_p:.0f}s)", flush=True)
    if "F" in gates:
        for bench in args.f_benchmarks.split(","):
            if bench not in args.benchmarks.split(","):
                continue
            r = gate_f(bench, 0, dev)
            r["gate"] = "F"
            rep["rows"].append(r)
            print(f"[F {bench}] loss {r['loss_rel_diff']:.1e} grad "
                  f"{r['grad0_rel_diff']:.1e} params "
                  f"{r['param_rel_diff_after3']:.1e} -> "
                  f"{'PASS' if r['pass'] else 'FAIL'}", flush=True)
    rep["all_pass"] = all(r["pass"] for r in rep["rows"])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(rep, fh, indent=1)
    print("all pass:", rep["all_pass"])


if __name__ == "__main__":
    main()
