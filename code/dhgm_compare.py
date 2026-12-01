r"""
Open-loop scoring of the trained liftings on the 1-d benchmarks: G1
(uncontrolled, closed-form reference), A1, B1 (uncontrolled,
kernel-referenced) and A2, B2, G2, G3 (controlled, exact inner
minimisation vs actor-critic).

    python3 dhgm_compare.py --benchmark G2 --device cuda:0

Writes results_<tag>/compare_<tag>.json.  Checkpoints are
results_<tag>/ckpt_{name}[_actor].pt with job records job_{name}[_actor].json
(G1: results_g1/ckpt_g1_{name}.pt and g1_{name}.json); missing checkpoints
are skipped.  Every net gets its residual and the cross-lifting agreement
on the common stream: seed 123, 16,384 beliefs of the benchmark's
EVALUATION measure dhgm_common.evaluation_scfg(benchmark) (unit mass,
K <= 10, component means U[-2, 2] for every benchmark; the nets were
trained on the collocation measure, means U[-4, 4] on B, U[-3, 3] on A
and U[-2, 2] on G, the evaluation range, since 2026-10-20).  A job record's
residual is compared with the recomputed one only when the record was
evaluated on the same measure.  The shared core is also used by dhgm_compare_m.py (M1/M2); closed-loop
rollouts live in dhgm_rollout_*.

G1: the closed-form value (dhgm_common.AnalyticSolution) scores the eight
main maps (p = 40; gaussmom 20) and the Hermite order sweep p in
{8, 16, 24, 32} (ckpt_g1_hermite_p{p}.pt) on the full K <= 10 stream: mean and q95 relative value error, normalised by E|V^ref|.  The
training records' value errors were measured on the training measure;
the paper reads this file instead.

A1, B1: the value is linear in the belief, V = <a(T - t, ., y), pi>, so the
backward-Kolmogorov kernel (dhgm_a1_reference / dhgm_b1_reference) scores
the nets on the full K <= 10 unit-mass mixture stream (t ~ U[0, T]; T = 5
on A1, 3 on B1): mean and q95 relative value error, normalised by
E|V^ref|.  A1 and B1 also score the Hermite order sweep p in
{8, 16, 24, 32} (checkpoints ckpt_hermite_p{p}.pt; p = 40 is the main
"hermite" row).

Stale inputs are refused: the kernel payloads must carry the current cost
regime and the checkpoint's kernel-relevant Model fields
(dhgm_b1_reference.check_kernel_stamp); checkpoints without the current
cost-regime stamp are skipped and listed under "skipped_stale" (pass
--allow-stale to score them), and every scored checkpoint must share the
current Model's horizon T; the G2/G3 FD references (cost-regime
independent) must have the G horizon.

A2, B2 have no exact reference, so they report the improvement
E[V_unc - V] / E|V_unc| over the uncontrolled A1/B1 kernel (u = 0 is
admissible at no cost, so V <= V_unc pointwise; JSON keys use "margin",
and margin_min_pointwise flags nets that overshoot the bound) and the
exact-vs-actor difference.  A2 adds the information premium (value at the
balanced two-well belief minus the mean of the two committed values; zero
for the linear uncontrolled value) and the deployed sensing control's
mean and share at the lower edge u_nu = 0 of its box [0, 1]
(unu_nonneg_share, the regime-4 diagnostic, is 1 by construction now).

G2, G3 are also scored on a K = 1 Gaussian stream (seed 1234) against the
reduced FD reference of dhgm_fd_baseline, V = c [W_A + w]: value error,
control error against RefControl, and the improvement over the analytic
zero-control value W_A.  G3 also loads the u_3 = 0 reference; the gap to
the full reference is the dual-effect (information) contribution.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os

import numpy as np
import torch

from dhgm_common import (COST_REGIME, AnalyticSolution, Model,
                         actor_control, argmin_control,
                         assemble_x, batch_from_params, hjb_residual,
                         load_net, sample_mixtures, terminal_G,
                         terminal_G_batch, terminal_G_params, to_torch)
from dhgm_b1_reference import (check_domain_coverage, kernel_fields,
                               eval_scfg, scfg_record)
from dhgm_rollout_lib import LIFT_ORDER, sim_model

torch.set_default_dtype(torch.float64)

MODES = [("exact", ""), ("actor", "_actor")]
# Information-premium belief widths (A2, and M2 through dhgm_compare_m).
S_BS = (0.25, 0.5)


# --------------------------------------------------------------------------
# Per-benchmark configuration
# --------------------------------------------------------------------------

@dataclasses.dataclass
class BenchSpec:
    """Per-benchmark settings for the common driver."""
    benchmark: str                       # "A1", "G2", ...
    lift_order: tuple = tuple(LIFT_ORDER)
    controlled: bool = False             # exact/actor modes vs one panel
    # terminal pairing <g, pi>: "params" (raw mixture parameters,
    # lifting-independent), "batch" (GB0 + phi(y) M0) or "moments"
    terminal: str = "params"
    ref_default: str = ""                # reference payload
    ref_key: str = "reference"           # its key in the report
    scale_key: str = "E_abs_V_ref"       # E|reference value| report key
    # uncontrolled twin the improvement is measured against (A2/B2)
    margin_vs: str = ""
    gauss_stream: bool = False           # G2/G3: the K = 1 FD-scored stream
    extra_rows: tuple = ()               # scored but reported apart
    psweep: tuple = ()                   # G1/A1/B1's Hermite order sweep
    analytic: bool = False               # G1: closed-form reference
    ckpt_prefix: str = ""                # ckpt_<prefix><name>.pt (G1: g1_)
    job_prefix: str = "job_"             # job record <prefix><name>.json
    premium: bool = False                # A2's information premium
    unu_idx: int = -1                    # sensing channel slot, -1 = none
    u3frozen: bool = False               # G3's frozen-correlation leg
    pin_to_reference: bool = False       # sim_model guard (A2/B2)


# extra checkpoints reported under report["gauss_minp"], outside the main
# panel.  The minimal-gaussmom rows (gauss_p2) were retired with the
# gaussmom p-sweep in the October 2026 rework.
EXTRA_MOMENT_ROWS = ()
# the Hermite order sweep of the uncontrolled-accuracy table (p = 40 is the
# main "hermite" cell)
HERMITE_PSWEEP = (("hermite", "hermite", (8, 16, 24, 32)),)

SPECS = {
    "G1": BenchSpec(
        benchmark="G1", terminal="moments",
        ref_default="closed form (dhgm_common.AnalyticSolution)",
        analytic=True, psweep=HERMITE_PSWEEP,
        ckpt_prefix="g1_", job_prefix="g1_"),
    "A1": BenchSpec(
        benchmark="A1", terminal="params",
        ref_default="results_a1/a1_reference.npz",
        psweep=HERMITE_PSWEEP),
    "B1": BenchSpec(
        benchmark="B1", terminal="batch",
        ref_default="results_b1/b1_reference.npz",
        psweep=HERMITE_PSWEEP),
    "A2": BenchSpec(
        benchmark="A2", controlled=True, terminal="params",
        ref_key="a1_reference",
        ref_default="results_a1/a1_reference.npz",
        scale_key="E_abs_V_A1", margin_vs="A1",
        premium=True, unu_idx=2, pin_to_reference=True),
    "B2": BenchSpec(
        benchmark="B2", controlled=True, terminal="batch",
        ref_key="b1_reference",
        ref_default="results_b1/b1_reference.npz",
        scale_key="E_abs_V_B1", margin_vs="B1",
        pin_to_reference=True),
    "G2": BenchSpec(
        benchmark="G2", controlled=True, terminal="moments",
        ref_default="results_g2/fd_reference_G2.npz",
        gauss_stream=True, extra_rows=EXTRA_MOMENT_ROWS),
    "G3": BenchSpec(
        benchmark="G3", controlled=True, terminal="moments",
        ref_default="results_g3/fd_reference_G3.npz",
        gauss_stream=True, extra_rows=EXTRA_MOMENT_ROWS, u3frozen=True),
}


# --------------------------------------------------------------------------
# Shared core
# --------------------------------------------------------------------------

def check_ckpt_reconstruction(ckpt_dir, name, res_rms, scfg, tol=0.02,
                              job_prefix="job_"):
    """Warn if the recomputed residual differs from the job record's
    residual_rms (last entry) when the record was evaluated on the
    scoring measure `scfg` (seed 123 in both): a mismatch then means the
    checkpoint was rebuilt with different settings.  Records evaluated on
    another measure (eval_mean_range, or mean_range for records that
    predate the separate evaluation measure) and missing/unreadable
    records skip the check."""
    job = os.path.join(ckpt_dir, f"{job_prefix}{name}.json")
    if not os.path.exists(job):
        return
    try:
        with open(job) as fh:
            last = json.load(fh)[-1]
        trained = last.get("residual_rms")
        rec_range = last.get("eval_mean_range", last.get("mean_range"))
        rec_mass = last.get("eval_mass_range", last.get("mass_range"))
    except Exception:
        return
    if rec_range is None or not np.allclose(
            rec_range, [scfg.mean_lo, scfg.mean_hi], rtol=0, atol=1e-12) \
            or (rec_mass is not None and not np.allclose(
                rec_mass, [scfg.mass_lo, scfg.mass_hi], rtol=0,
                atol=1e-12)):
        return
    if trained and abs(res_rms - trained) > tol * max(trained, 1e-12):
        print(f"  ** WARNING {name}: recomputed residual {res_rms:.4f} != "
              f"training job's {trained:.4f} -- checkpoint reconstruction "
              f"or model settings likely inconsistent **")


def check_ckpt_model(path, mdl_ck, mdl, kernel_ref=False, analytic=False):
    """Refuse a checkpoint trained on another horizon (e.g. a regime-4
    T = 1 A/B/M checkpoint); for kernel-referenced scoring, one whose
    kernel-relevant Model fields differ from the current Model (the
    control-only fields may differ: sim_model pins those); for the G1
    closed form, any Model that differs from the current one.  The
    kernel-relevant fields are dhgm_b1_reference.kernel_fields(benchmark):
    b_amp is read (and checked) on the B family only."""
    assert float(mdl_ck.T) == float(mdl.T), \
        (path, f"stale checkpoint: T {mdl_ck.T} != {mdl.T}")
    if analytic:
        assert mdl_ck == mdl, (path, "checkpoint Model != the closed-form "
                               f"reference's: {mdl_ck} vs {mdl}")
    if kernel_ref:
        bad = [k for k in kernel_fields(mdl.benchmark)
               if not np.isclose(float(getattr(mdl_ck, k)),
                                 float(getattr(mdl, k)), rtol=1e-12,
                                 atol=1e-12)]
        assert not bad, (path, "stale checkpoint: model fields "
                         + ", ".join(f"{k} {getattr(mdl_ck, k)} != "
                                     f"{getattr(mdl, k)}" for k in bad))


def stale_ckpt(path, net, args, report):
    """True (and recorded in report["skipped_stale"]) when a checkpoint
    lacks the current cost-regime stamp (load_net exposes it as
    net._cost_regime): pre-rework checkpoints rebuild with the current
    lifting defaults and model fields, so scoring them would silently mix
    regimes.  --allow-stale scores them anyway (smoke tests)."""
    reg = net.__dict__.get("_cost_regime")
    if reg == COST_REGIME or getattr(args, "allow_stale", False):
        return False
    print(f"  ** SKIPPED {path}: checkpoint cost_regime {reg!r} != "
          f"{COST_REGIME} (stale; retrain or pass --allow-stale) **")
    report.setdefault("skipped_stale", []).append(path)
    return True


def unu_stats(u_dep, k, mdl):
    """Deployed sensing-control diagnostics: share >= unu_lo (1 by
    construction in [0, 1]; the regime-4 key), mean, and share at the
    lower edge (tolerances absorb argmin round-off)."""
    u = u_dep[:, k]
    return {"unu_nonneg_share": float((u >= mdl.unu_lo - 1e-9).double()
                                      .mean().item()),
            "unu_mean": float(u.mean().item()),
            "unu_lower_edge_share": float(
                (u <= mdl.unu_lo + 1e-9).double().mean().item())}


def net_value(net, mdl, batch, dev, terminal):
    """V = <g, pi> + (T - t) N, with `terminal` = <g, pi> from
    terminal_pairing().  `batch` holds host arrays or tensors on `dev`."""
    bt = batch if torch.is_tensor(batch["t"]) else to_torch(batch, dev)
    with torch.no_grad():
        N = net(assemble_x(bt)).cpu().numpy()
    return terminal + (mdl.T - bt["t"].cpu().numpy()) * N


def terminal_pairing(spec, mdl, bn, params):
    """<g(., y), pi> on one stream.  "params" is lifting-independent;
    "batch"/"moments" use the lifting's own pairings."""
    r, m, v, y, t = params
    if spec.terminal == "params":
        return terminal_G_params(mdl, r, m, v, y)
    if spec.terminal == "batch":
        # bump terminal via GB0 (terminal_G raises on bump costs)
        return terminal_G_batch(mdl, bn)
    return terminal_G(mdl, bn["M0"], bn["M1"], bn["M2"], bn["y"],
                      bn.get("M3", 0.0), bn.get("M4", 0.0))


def residual_row(spec, mdl_ck, net, bt, mode):
    """Residual diagnostics for one checkpoint and mode.  Returns
    (row, res_rms, u_dep); u_dep is the deployed feedback (clamped actor,
    or the greedy minimiser of the critic's Hamiltonian), None when not
    needed.  All None if an actor checkpoint carries no actor."""
    row = {}
    if mode == "actor":
        actor = net.__dict__.get("_actor")
        if actor is None:
            return None, None, None
        # the checkpointed actor is raw: deploy through actor_control
        with torch.no_grad():
            u_dep = actor_control(actor, assemble_x(bt))
        res_np = hjb_residual(mdl_ck, net, bt,
                              u=u_dep).detach().cpu().numpy()
        res_min = hjb_residual(mdl_ck, net, bt).detach().cpu().numpy()
        row["actor_gap_mean"] = float((res_np - res_min).mean())
        row["residual_rms_exactmin"] = float(np.sqrt((res_min ** 2).mean()))
        # mean |u_actor - u*| vs the critic's exact minimiser (channel
        # average; 1.0 = half the box width)
        u_star = argmin_control(mdl_ck, net, bt).detach()
        row["actor_u_mae"] = float((u_dep - u_star).abs().mean().item())
    else:
        res_np = hjb_residual(mdl_ck, net, bt).detach().cpu().numpy()
        # exact mode deploys the greedy minimiser
        u_dep = (argmin_control(mdl_ck, net, bt).detach()
                 if spec.unu_idx >= 0 else None)
    row["residual_rms_common"] = float(np.sqrt((res_np ** 2).mean()))
    return row, row["residual_rms_common"], u_dep


def agreement_panel(vals, order):
    """Cross-network agreement on one stream, relative to E|Vbar|:
    pairwise mean deviations, per-net rms deviation from the panel mean,
    and the panel spread.  Returns (report or None, names)."""
    names = [n for n in order if n in vals]
    if len(names) < 2:
        return None, names
    V = np.stack([vals[n] for n in names])
    vbar = V.mean(axis=0)
    scale_bar = float(np.abs(vbar).mean())
    pair = {f"{a}|{b}": float(np.abs(vals[a] - vals[b]).mean() / scale_bar)
            for i, a in enumerate(names) for b in names[i + 1:]}
    return {"E_abs_Vbar": scale_bar,
            "pairwise_mean_rel": pair,
            "max_pairwise_mean_rel": max(pair.values()),
            "rms_dev_from_panel_mean": {
                n: float(np.sqrt(((V[i] - vbar) ** 2).mean()) / scale_bar)
                for i, n in enumerate(names)},
            "panel_spread_rel": float(np.sqrt((V.std(axis=0) ** 2).mean())
                                      / scale_bar)}, names


def exact_vs_actor(vals, order):
    """Mean relative difference between the exact-minimization and actor
    value surfaces, per lifting."""
    both = [n for n in order
            if n in vals.get("exact", {}) and n in vals.get("actor", {})]
    if not both:
        return None
    scale = float(np.abs(np.stack([vals["exact"][n]
                                   for n in both])).mean())
    return {n: float(np.abs(vals["exact"][n] - vals["actor"][n]).mean()
                     / scale) for n in both}


def print_agreement(ag, label=""):
    tag = f" [{label}]" if label else ""
    print(f"agreement{tag}: E|Vbar| = {ag['E_abs_Vbar']:.4f}, max pairwise "
          f"mean dev {100 * ag['max_pairwise_mean_rel']:.3f}%, spread "
          f"across liftings {100 * ag['panel_spread_rel']:.3f}%")


# --------------------------------------------------------------------------
# A2's information premium
# --------------------------------------------------------------------------

def premium_beliefs(x_star, s_b):
    """The information-premium beliefs at width s_b: the balanced
    0.5 N(-x*, s_b^2) + 0.5 N(x*, s_b^2) against the two committed
    single-well beliefs."""
    s2 = s_b ** 2
    return [("balanced", np.array([[0.5, 0.5]]),
             np.array([[-x_star, x_star]]), np.array([[s2, s2]])),
            ("plus", np.array([[1.0]]), np.array([[x_star]]),
             np.array([[s2]])),
            ("minus", np.array([[1.0]]), np.array([[-x_star]]),
             np.array([[s2]]))]


def premium_of(value_at, beliefs_of):
    """{width: {V_balanced, V_plus, V_minus, premium}} for a scalar value
    map value_at(r, m, v) on the premium beliefs of beliefs_of(s_b)."""
    out = {}
    for s_b in S_BS:
        vals = {}
        for tag, rb, mb, vb in beliefs_of(s_b):
            vals["V_" + tag] = float(value_at(rb, mb, vb))
        vals["premium"] = vals["V_balanced"] \
            - 0.5 * (vals["V_plus"] + vals["V_minus"])
        out[str(s_b)] = vals
    return out


def net_premium(lift, net, mdl, dev, beliefs_of):
    """V^theta at the premium beliefs (t = 0, y = 0), per width."""
    y0, t0 = np.zeros(1), np.zeros(1)

    def value_at(rb, mb, vb):
        bn = batch_from_params(lift, mdl, rb, mb, vb, y0, t0)
        G = terminal_G_params(mdl, rb, mb, vb, y0)
        return net_value(net, mdl, bn, dev, G)[0]

    return premium_of(value_at, beliefs_of)


# --------------------------------------------------------------------------
# The driver
# --------------------------------------------------------------------------

def build_parser(specs, default_ckpt_dir=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", required=True, choices=sorted(specs))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--ckpt-dir", default=None,
                    help="default results_<benchmark tag>")
    ap.add_argument("--reference", "--a1-reference", "--b1-reference",
                    "--m1-reference", dest="reference", default=None,
                    help="reference payload (default per benchmark)")
    ap.add_argument("--reference-u3frozen", default=None,
                    help="G3 only: the reference with u_3 fixed at zero "
                         "(default results_g3/fd_reference_G3_u3frozen.npz)")
    ap.add_argument("--n-val", type=int, default=16384)
    ap.add_argument("--allow-stale", action="store_true",
                    help="score checkpoints without the current cost-regime "
                         "stamp (otherwise skipped and listed under "
                         "skipped_stale)")
    ap.add_argument("--out", default=None,
                    help="default results_<tag>/compare_<tag>.json")
    return ap


def resolve_args(args, spec):
    tag = spec.benchmark.lower()
    if args.ckpt_dir is None:
        args.ckpt_dir = f"results_{tag}"
    if args.reference is None:
        args.reference = spec.ref_default
    if args.out is None:
        args.out = f"results_{tag}/compare_{tag}.json"
    if spec.u3frozen and args.reference_u3frozen is None:
        args.reference_u3frozen = \
            f"results_{tag}/fd_reference_{spec.benchmark}_u3frozen.npz"
    return tag


def main():
    ap = build_parser(SPECS)
    args = ap.parse_args()
    spec = SPECS[args.benchmark]
    resolve_args(args, spec)
    dev = torch.device(args.device) if args.device else torch.device("cpu")
    mdl = Model(benchmark=spec.benchmark)

    report = {"cost_regime": COST_REGIME, spec.ref_key: args.reference,
              "n_val": args.n_val, "T": mdl.T}

    # ---- the common evaluation stream (= evaluate()'s default, seed 123)
    rng = np.random.default_rng(123)
    scfg = eval_scfg(spec.benchmark)     # fails loudly without the helper
    report["eval_measure"] = scfg_record(scfg)
    full = sample_mixtures(rng, args.n_val, scfg, mdl.T)
    r, m, v, y, t = full

    # ---- references on the streams the networks are scored on
    if spec.analytic:
        # G1: closed form on the raw mixture moments (lifting-independent)
        ana = AnalyticSolution(mdl)
        report[spec.ref_key] = spec.ref_default
        v_ref = ana.value(r.sum(axis=1), (r * m).sum(axis=1),
                          (r * (m ** 2 + v)).sum(axis=1), y, t)
        scale_ref = float(np.abs(v_ref).mean())
        report[spec.scale_key] = scale_ref
        print(f"common stream: E|V^ref| = {scale_ref:.4f} (full K <= "
              f"{r.shape[1]} mixtures vs the closed-form value)")
    elif spec.gauss_stream:
        from dhgm_fd_baseline import RefControl, load_reference, reference_value
        ana = AnalyticSolution(Model(benchmark="G1", sigma12=mdl.sigma12,
                                     gamma=mdl.gamma))
        w_interp = load_reference(args.reference)
        assert float(w_interp.T) == float(mdl.T), \
            (args.reference, "FD reference horizon != Model.T")
        rng_g = np.random.default_rng(1234)
        gauss = sample_mixtures(rng_g, args.n_val,
                                dataclasses.replace(scfg, K_max=1),
                                mdl.T)
        rg, mg, vg, yg, tg = gauss
        cg, mg1, vg1 = rg[:, 0], mg[:, 0], vg[:, 0]
        v_ref = reference_value(w_interp, ana, cg, mg1, vg1, yg, tg)
        v_a = ana.value(cg, cg * mg1, cg * (mg1 ** 2 + vg1), yg, tg)
        scale_ref = float(np.abs(v_ref).mean())
        scale_a = float(np.abs(v_a).mean())
        margin_ref = float((v_a - v_ref).mean() / scale_a)
        report.update({"E_abs_V_ref": scale_ref, "E_abs_V_A": scale_a,
                       "dual_effect_margin_ref": margin_ref,
                       "margin_min_ref": float((v_a - v_ref).min())})
        print(f"Gaussian stream: E|V_{spec.benchmark}^ref| = "
              f"{scale_ref:.4f}, E|V_A| = {scale_a:.4f}, normalized "
              f"control-value improvement {100 * margin_ref:.3f}% "
              f"(min pointwise gap {report['margin_min_ref']:.2e})")
        ref_ctrl = RefControl(args.reference, mdl, ana)
        u_ref = ref_ctrl(mg1, vg1, yg, tg)             # (n_ctrl, n)
        scale_u = float(np.abs(u_ref).sum(axis=0).mean())
        report["E_l1_u_ref"] = scale_u
        print(f"reference control: E||u_ref||_1 = {scale_u:.4f} "
              f"(per channel {np.abs(u_ref).mean(axis=1).round(3)})")
        if spec.u3frozen:
            # value with the additive drift controls only
            if os.path.exists(args.reference_u3frozen):
                wz = load_reference(args.reference_u3frozen)
                assert float(wz.T) == float(mdl.T), \
                    (args.reference_u3frozen, "horizon != Model.T")
                v_ref_z = reference_value(wz, ana, cg, mg1, vg1, yg, tg)
                margin_z = float((v_a - v_ref_z).mean() / scale_a)
                report.update(
                    reference_u3frozen=args.reference_u3frozen,
                    margin_ref_u3frozen=margin_z,
                    dual_effect_share=float(1.0 - margin_z / margin_ref),
                    frozen_dominance_min=float((v_ref_z - v_ref).min()))
                print(f"reference with u3=0: improvement "
                      f"{100 * margin_z:.3f}% (additive drift controls "
                      f"only) -> information contribution "
                      f"{100 * report['dual_effect_share']:.2f}% (frozen "
                      f"dominance min "
                      f"{report['frozen_dominance_min']:+.2e})")
            else:
                print(f"  ** WARNING: no reference with u3=0 at "
                      f"{args.reference_u3frozen}; information "
                      f"contribution skipped **")
    else:
        from dhgm_b1_reference import load_b1, reference_value_b1_fast
        # KInterp is benchmark-agnostic; the stamp check refuses other
        # cost regimes and kernels of other model fields (A1 for A2, B1
        # for B2 share every kernel-relevant field)
        interp = load_b1(args.reference, mdl)
        check_domain_coverage(interp.x[-1], scfg, args.reference,
                              spec.benchmark)
        zr = np.load(args.reference, allow_pickle=False)
        report["reference_scheme"] = str(zr["scheme"])
        report["reference_cost_regime"] = int(zr["cost_regime"])
        del zr
        v_ref = reference_value_b1_fast(interp, r, m, v, y, t)
        scale_ref = float(np.abs(v_ref).mean())
        report[spec.scale_key] = scale_ref
        if spec.margin_vs:
            print(f"common stream: E|V_{spec.margin_vs}^ref| = "
                  f"{scale_ref:.4f} (improvements measure the value of "
                  f"the control channels)")
        else:
            print(f"common stream: E|V^ref| = {scale_ref:.4f} "
                  f"(full K <= {r.shape[1]} mixtures vs kernel reference)")

    # ---- A2's kernel information premium (the uncontrolled baseline)
    if spec.premium:
        prem_ref = premium_of(
            lambda rb, mb, vb: reference_value_b1_fast(
                interp, rb, mb, vb, np.zeros(1), np.zeros(1))[0],
            lambda s_b: premium_beliefs(mdl.x_star, s_b))
        report["information_premium"] = {
            "y0": 0.0, "t0": 0.0, "s_b": list(S_BS),
            f"{spec.margin_vs}_kernel": prem_ref,
            "modes": {mo: {} for mo, _ in MODES}}
        print(f"{spec.margin_vs}-kernel premium: " + "  ".join(
            f"s_b={s}: {prem_ref[str(s)]['premium']:+.4f}" for s in S_BS))

    # ---- the checkpoint panel
    modes = MODES if spec.controlled else [("exact", "")]
    vals = {mode: {} for mode, _ in modes}
    mdl_eval = None                     # checkpoint-recorded model_kwargs
    term = {}                           # hoisted <g, pi> per stream
    rows_by_mode = {}
    for mode, suffix in modes:
        rows = {}
        for name in list(spec.lift_order) + list(spec.extra_rows):
            path = f"{args.ckpt_dir}/ckpt_{spec.ckpt_prefix}{name}{suffix}.pt"
            if not os.path.exists(path):
                print(f"{name}{suffix:7s} -- no checkpoint, skipped")
                continue
            lift, net, mdl_ck = load_net(path, dev)
            assert mdl_ck.benchmark == spec.benchmark, \
                (path, mdl_ck.benchmark)
            if stale_ckpt(path, net, args, report):
                continue
            check_ckpt_model(path, mdl_ck, mdl,
                             kernel_ref=not (spec.gauss_stream
                                             or spec.analytic),
                             analytic=spec.analytic)
            if mdl_eval is None:
                mdl_eval = mdl_ck
            else:
                assert mdl_ck == mdl_eval, \
                    (path, "checkpoint model kwargs disagree")
            if spec.pin_to_reference:
                # only control fields may differ from the reference model
                mdl_ck = sim_model(mdl_ck, mdl, path)
            bn = batch_from_params(lift, mdl_ck, *full)
            bt = to_torch(bn, dev)
            row, res_rms, u_dep = residual_row(spec, mdl_ck, net, bt, mode)
            if row is None:
                print(f"  ** WARNING {name}: {path} carries no actor **")
                continue
            if spec.unu_idx >= 0:
                row.update(unu_stats(u_dep, spec.unu_idx, mdl_ck))
            check_ckpt_reconstruction(args.ckpt_dir, f"{name}{suffix}",
                                      res_rms, scfg,
                                      job_prefix=spec.job_prefix)
            # the "params" pairing is lifting-independent: compute once
            if spec.terminal == "params" and "common" not in term:
                term["common"] = terminal_pairing(spec, mdl_ck, bn, full)
            g_common = (term["common"] if spec.terminal == "params"
                        else terminal_pairing(spec, mdl_ck, bn, full))
            v_net = net_value(net, mdl_ck, bn, dev, g_common)
            vals[mode][name] = v_net

            if spec.gauss_stream:
                bn_g = batch_from_params(lift, mdl_ck, rg, mg, vg, yg, tg)
                bt_g = to_torch(bn_g, dev)
                v_net_g = net_value(net, mdl_ck, bn_g, dev,
                                    terminal_pairing(spec, mdl_ck, bn_g,
                                                     gauss))
                err = np.abs(v_net_g - v_ref)
                # deployed control vs RefControl (argmin_control chunked:
                # it builds autograd graphs)
                if mode == "actor":
                    with torch.no_grad():
                        u_g = actor_control(
                            net.__dict__["_actor"],
                            assemble_x(bt_g)).cpu().numpy().T
                else:
                    outs = []
                    for i in range(0, len(yg), 4096):
                        ch = {k: bt_g[k][i:i + 4096] for k in bt_g}
                        outs.append(argmin_control(mdl_ck, net,
                                                   ch).cpu().numpy())
                    u_g = np.concatenate(outs).T
                e_u = np.abs(u_g - u_ref).sum(axis=0)
                row.update(
                    fd_mean_rel_err=float(err.mean() / scale_ref),
                    fd_q95_rel_err=float(np.quantile(err, 0.95)
                                         / scale_ref),
                    dual_effect_margin=float((v_a - v_net_g).mean()
                                             / scale_a),
                    u_ref_mean_rel_err=float(e_u.mean() / scale_u),
                    u_ref_q95_rel_err=float(np.quantile(e_u, 0.95)
                                            / scale_u))
                gap = (f"  gap {row['actor_gap_mean']:.4f}"
                       if mode == "actor" else "")
                print(f"{name:8s} [{mode}] R[Vth] {res_rms:.4f}   vs-FD "
                      f"mean {100 * row['fd_mean_rel_err']:.3f}%  q95 "
                      f"{100 * row['fd_q95_rel_err']:.3f}%   improvement "
                      f"{100 * row['dual_effect_margin']:.3f}%   u-err "
                      f"{100 * row['u_ref_mean_rel_err']:.3f}%{gap}")
            elif spec.margin_vs:
                gapw = v_ref - v_net
                row.update(
                    **{f"margin_vs_{spec.margin_vs}":
                       float(gapw.mean() / scale_ref)},
                    margin_min_pointwise=float(gapw.min()),
                    margin_q05_pointwise=float(np.quantile(gapw, 0.05)))
                gap = (f"  gap {row['actor_gap_mean']:.4f}"
                       if mode == "actor" else "")
                nn = (f"  mean u_nu {row['unu_mean']:.3f} (at 0: "
                      f"{100 * row['unu_lower_edge_share']:.1f}%)"
                      if spec.unu_idx >= 0 else "")
                print(f"{name:8s} [{mode}] R[Vth] {res_rms:.4f}   "
                      f"improvement vs {spec.margin_vs} "
                      f"{100 * row[f'margin_vs_{spec.margin_vs}']:.3f}%  "
                      f"(min pointwise "
                      f"{row['margin_min_pointwise']:+.3f}){nn}{gap}")
            else:
                err = np.abs(v_net - v_ref)
                row.update(
                    ref_mean_rel_err=float(err.mean() / scale_ref),
                    ref_q95_rel_err=float(np.quantile(err, 0.95)
                                          / scale_ref))
                print(f"{name:8s} R[Vth] {res_rms:.4f}   vs-reference mean "
                      f"{100 * row['ref_mean_rel_err']:.3f}%  q95 "
                      f"{100 * row['ref_q95_rel_err']:.3f}%")

            if spec.premium:
                report["information_premium"]["modes"][mode][name] = \
                    net_premium(lift, net, mdl_ck, dev,
                                lambda s_b: premium_beliefs(mdl.x_star,
                                                            s_b))
            if name in spec.lift_order:
                rows[name] = row
            else:
                report.setdefault("gauss_minp",
                                  {}).setdefault(mode, {})[name] = row
        rows_by_mode[mode] = rows

    if spec.controlled:
        report["modes"] = rows_by_mode
    else:
        report["liftings"] = rows_by_mode["exact"]

    def score_uncontrolled(path, job_name, label):
        """Residual and value errors of one extra uncontrolled checkpoint
        (Hermite order sweep) on the common
        stream; None if missing or stale."""
        nonlocal mdl_eval
        if not os.path.exists(path):
            print(f"{label} -- no checkpoint, skipped")
            return None
        lift, net, mdl_ck = load_net(path, dev)
        assert mdl_ck.benchmark == spec.benchmark, (path, mdl_ck.benchmark)
        if stale_ckpt(path, net, args, report):
            return None
        check_ckpt_model(path, mdl_ck, mdl, kernel_ref=not spec.analytic,
                         analytic=spec.analytic)
        if mdl_eval is None:
            mdl_eval = mdl_ck
        else:
            assert mdl_ck == mdl_eval, \
                (path, "checkpoint model kwargs disagree")
        bn = batch_from_params(lift, mdl_ck, *full)
        res = hjb_residual(mdl_ck, net, to_torch(bn, dev))
        res_rms = float(np.sqrt((res.detach().cpu().numpy() ** 2).mean()))
        check_ckpt_reconstruction(args.ckpt_dir, job_name, res_rms, scfg,
                                  job_prefix=spec.job_prefix)
        if spec.terminal == "params":
            if "common" not in term:
                term["common"] = terminal_pairing(spec, mdl_ck, bn, full)
            g_common = term["common"]
        else:
            g_common = terminal_pairing(spec, mdl_ck, bn, full)
        err = np.abs(net_value(net, mdl_ck, bn, dev, g_common) - v_ref)
        row = {"residual_rms_common": res_rms,
               "ref_mean_rel_err": float(err.mean() / scale_ref),
               "ref_q95_rel_err": float(np.quantile(err, 0.95)
                                        / scale_ref),
               "lifting": lift.name, "p": lift.p,
               "homogeneous": bool(net.homogeneous)}
        print(f"{label}: R[Vth] {res_rms:.4f}   vs-reference "
              f"mean {100 * row['ref_mean_rel_err']:.3f}%  q95 "
              f"{100 * row['ref_q95_rel_err']:.3f}%")
        return row

    # ---- G1/A1/B1's Hermite order sweep
    if spec.psweep:
        report["psweep"] = {"note": "the main-table 'hermite' entry is "
                                    "the p = 40 row"}
        for kind, prefix, p_grid in spec.psweep:
            report["psweep"][kind] = {}
            for P in p_grid:
                row = score_uncontrolled(
                    f"{args.ckpt_dir}/ckpt_{spec.ckpt_prefix}{prefix}_p{P}.pt",
                    f"{prefix}_p{P}", f"{kind} p={P}")
                if row is not None:
                    report["psweep"][kind][str(P)] = row

    # ---- cross-network agreement (and exact vs actor where both exist)
    if spec.controlled:
        report["agreement"] = {}
        for mode, _ in modes:
            ag, _names = agreement_panel(vals[mode], spec.lift_order)
            if ag:
                report["agreement"][mode] = ag
                print_agreement(ag, mode)
        eva = exact_vs_actor(vals, spec.lift_order)
        if eva:
            report["exact_vs_actor_mean_rel"] = eva
    else:
        ag, _names = agreement_panel(vals["exact"], spec.lift_order)
        if ag:
            report["agreement"] = ag
            print_agreement(ag)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"written {args.out}")


if __name__ == "__main__":
    main()
