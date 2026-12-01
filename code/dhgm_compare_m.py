r"""
Open-loop scoring of the 2-d tensor liftings on the carousel benchmarks M1
(uncontrolled, exact 3-D kernel reference) and M2 (controlled, no exact
reference).

    python3 dhgm_compare_m.py --benchmark M1 --device cuda:0

Writes results_<m1|m2>/compare_<tag>.json, reusing dhgm_compare.py's
shared core; only the 2-d sampler, kernel, device-side batch assembly and
the M-specific legs live here.

M1: the value is linear in the belief, so the dhgm_m1_reference kernel
scores the nets on the full K <= 10 mixture stream (seed 123) of the 2-d
sampler drawn from the evaluation measure dhgm_common.evaluation_scfg
(unit mass, component means U[-2, 2] per axis; the nets were trained on
the collocation measure, means U[-3, 3] per axis), plus residual and
cross-lifting agreement; the K = 1 Gaussian slice (seed 1234, same
measure) is a separate diagnostic.
The terminal pairing is the ring-fold bump quadrature (terminal_G_params).
Supervised floors come from dhgm_supervised.py (results_m1/floor_*.json).

M2 reports, per (lifting, inner mode): residual diagnostics; the
improvement E[V_M1 - V]/E|V_M1| over the M1 kernel (u = 0 reproduces M1
exactly, so V_M2 <= V_M1 pointwise; keys use the "margin" prefix and
margin_min_pointwise flags overshoot); the information premium
V_balanced - (V_plus + V_minus)/2 at the ring-branch anchors (widths
S_BS); the deployed sensing control's mean and share at the lower edge
u_nu = 0 of its box [0, 1] (unu_stats); cross-lifting agreement and exact
vs actor.

The M1 kernel payload must carry the current cost regime and M's
kernel-relevant Model fields (dhgm_m1_reference.load_m1); checkpoints
without the current cost-regime stamp are skipped (dhgm_compare.stale_ckpt;
--allow-stale overrides), and every scored checkpoint must carry the
current horizon and kernel fields (check_ckpt_model).
"""

from __future__ import annotations

import dataclasses
import json
import os

import numpy as np
import torch

from dhgm_common import (COST_REGIME, Model,
                         batch_from_params, batch_from_params_torch,
                         load_net, sample_mixtures2, terminal_G_params,
                         to_torch)
from dhgm_compare import (MODES, S_BS, BenchSpec, agreement_panel,
                          build_parser, check_ckpt_model,
                          check_ckpt_reconstruction, exact_vs_actor,
                          net_premium, net_value, premium_of,
                          print_agreement, residual_row, resolve_args,
                          stale_ckpt, unu_stats)
from dhgm_b1_reference import check_domain_coverage, eval_scfg, scfg_record
from dhgm_m1_reference import (load_m1, reference_value_m1_fast,
                               reference_value_m1_torch)
from dhgm_rollout_lib import LIFT_ORDER_2D, sim_model

torch.set_default_dtype(torch.float64)

SPECS = {
    "M1": BenchSpec(
        benchmark="M1", lift_order=tuple(LIFT_ORDER_2D), terminal="params",
        ref_default="results_m1/m1_reference.npz"),
    "M2": BenchSpec(
        benchmark="M2", lift_order=tuple(LIFT_ORDER_2D), controlled=True,
        terminal="params", ref_key="m1_reference",
        ref_default="results_m1/m1_reference.npz",
        scale_key="E_abs_V_M1", margin_vs="M1",
        premium=True, unu_idx=3,        # (u_r, u_t, u_s, u_nu)
        pin_to_reference=True),
}


def premium_beliefs2(s_b):
    """Balanced two-branch belief against the two committed branches at
    the ring points (0, +-1); isotropic width s_b."""
    s2 = s_b ** 2
    return [("balanced", np.array([[0.5, 0.5]]),
             np.array([[[0.0, 1.0], [0.0, -1.0]]]),
             np.array([[[s2, s2], [s2, s2]]])),
            ("plus", np.array([[1.0]]), np.array([[[0.0, 1.0]]]),
             np.array([[[s2, s2]]])),
            ("minus", np.array([[1.0]]), np.array([[[0.0, -1.0]]]),
             np.array([[[s2, s2]]]))]


def device_batch(lift, mdl, params, dev, chunk=4096):
    """The lifting's batch for one belief stream, assembled on `dev` via
    the torch path (the numpy path is far slower for the 2-d charts) in
    row chunks of `chunk` to bound peak memory; CPU uses the numpy path."""
    r, m, v, y, t = params
    host = dev is None or dev.type == "cpu"
    chunks = []
    for i in range(0, len(t), chunk):
        sl = slice(i, min(i + chunk, len(t)))
        args = (lift, mdl, r[sl], m[sl], v[sl], y[sl], t[sl])
        chunks.append(to_torch(batch_from_params(*args), dev) if host
                      else batch_from_params_torch(*args, dev))
    return chunks[0] if len(chunks) == 1 else \
        {k: torch.cat([c[k] for c in chunks]) for k in chunks[0]}


def main():
    ap = build_parser(SPECS)
    args = ap.parse_args()
    spec = SPECS[args.benchmark]
    resolve_args(args, spec)
    dev = torch.device(args.device) if args.device else None
    mdl = Model(benchmark=spec.benchmark)

    interp = load_m1(args.reference, mdl, mmap=True)
    zr = np.load(args.reference, allow_pickle=False, mmap_mode="r")
    report = {"cost_regime": COST_REGIME, spec.ref_key: args.reference,
              "reference_scheme": str(zr["scheme"]),
              "reference_cost_regime": int(zr["cost_regime"]),
              "n_val": args.n_val, "T": mdl.T}
    del zr

    # ---- the common evaluation stream (= evaluate()'s, seed 123)
    if dev is not None and dev.type == "cuda":
        # same interpolant and factorization on the GPU (agrees with the
        # numpy pairing to float reordering, checked in the M1 validation)
        def ref_value(it, *a):
            return reference_value_m1_torch(it, *a, dev)
    else:
        ref_value = reference_value_m1_fast
    rng = np.random.default_rng(123)
    scfg = eval_scfg(spec.benchmark)     # fails loudly without the helper
    report["eval_measure"] = scfg_record(scfg)
    check_domain_coverage(min(interp.x1[-1], interp.x2[-1]), scfg,
                          args.reference, spec.benchmark)
    full = sample_mixtures2(rng, args.n_val, scfg, mdl.T)
    r, m, v, y, t = full
    v_ref = ref_value(interp, r, m, v, y, t)
    scale_ref = float(np.abs(v_ref).mean())
    report[spec.scale_key] = scale_ref

    # ---- M1's separate K = 1 Gaussian diagnostic (seed 1234)
    k1 = None
    if not spec.controlled:
        rng_g = np.random.default_rng(1234)
        k1 = sample_mixtures2(rng_g, args.n_val,
                              dataclasses.replace(scfg, K_max=1),
                              mdl.T)
        v_ref_k1 = ref_value(interp, *k1)
        scale_k1 = float(np.abs(v_ref_k1).mean())
        report["E_abs_V_ref_k1"] = scale_k1

    # ---- the kernel information premium (the uncontrolled baseline)
    if spec.premium:
        prem_ref = premium_of(
            lambda rb, mb, vb: reference_value_m1_fast(
                interp, rb, mb, vb, np.zeros(1), np.zeros(1))[0],
            premium_beliefs2)
        report["information_premium"] = {
            "y0": 0.0, "t0": 0.0, "s_b": list(S_BS),
            f"{spec.margin_vs}_kernel": prem_ref,
            "modes": {mo: {} for mo, _ in MODES}}

    # ---- the checkpoint panel
    modes = MODES if spec.controlled else [("exact", "")]
    vals = {mode: {} for mode, _ in modes}
    mdl_eval = None                     # checkpoint-recorded model_kwargs
    term = {}                           # hoisted <g, pi> per stream
    rows_by_mode = {}
    for mode, suffix in modes:
        rows = {}
        for name in spec.lift_order:
            path = os.path.join(args.ckpt_dir, f"ckpt_{name}{suffix}.pt")
            if not os.path.exists(path):
                print(f"[skip] no checkpoint {path}")
                continue
            lift, net, mdl_ck = load_net(path, dev)
            assert mdl_ck.benchmark == spec.benchmark, \
                (path, mdl_ck.benchmark)
            if stale_ckpt(path, net, args, report):
                continue
            check_ckpt_model(path, mdl_ck, mdl, kernel_ref=True)
            if mdl_eval is None:
                mdl_eval = mdl_ck
            else:
                assert mdl_ck == mdl_eval, \
                    (path, "checkpoint model kwargs disagree")
            if spec.pin_to_reference:
                mdl_ck = sim_model(mdl_ck, mdl, path)
            bt = device_batch(lift, mdl_ck, full, dev)
            row, res_rms, u_dep = residual_row(spec, mdl_ck, net, bt, mode)
            if row is None:
                print(f"[skip] {path} carries no actor")
                continue
            if spec.unu_idx >= 0:
                row.update(unu_stats(u_dep, spec.unu_idx, mdl_ck))
            check_ckpt_reconstruction(args.ckpt_dir, f"{name}{suffix}",
                                      res_rms, scfg)
            if "common" not in term:
                term["common"] = terminal_G_params(mdl_ck, r, m, v, y)
            v_net = net_value(net, mdl_ck, bt, dev, term["common"])
            vals[mode][name] = v_net

            if spec.margin_vs:
                gapw = v_ref - v_net
                row.update(
                    **{f"margin_vs_{spec.margin_vs}":
                       float(gapw.mean() / scale_ref)},
                    margin_min_pointwise=float(gapw.min()),
                    margin_q05_pointwise=float(np.quantile(gapw, 0.05)))
                print(f"[{mode:5s} {name:9s}] res_rms {res_rms:.4e}  "
                      f"improvement vs {spec.margin_vs} "
                      f"{100 * row[f'margin_vs_{spec.margin_vs}']:+.3f}%  "
                      f"mean u_nu {row['unu_mean']:.3f} (at 0: "
                      f"{100 * row['unu_lower_edge_share']:.1f}%)")
            else:
                err = np.abs(v_net - v_ref)
                row.update(
                    ref_mean_rel_err=float(err.mean() / scale_ref),
                    ref_q95_rel_err=float(np.quantile(err, 0.95)
                                          / scale_ref))
                # K = 1 slice columns
                bt_k1 = device_batch(lift, mdl_ck, k1, dev)
                if "k1" not in term:
                    term["k1"] = terminal_G_params(mdl_ck, *k1[:4])
                err_g = np.abs(net_value(net, mdl_ck, bt_k1, dev,
                                         term["k1"]) - v_ref_k1)
                row["k1_mean_rel_err"] = float(err_g.mean() / scale_k1)
                row["k1_q95_rel_err"] = float(np.quantile(err_g, 0.95)
                                              / scale_k1)
                print(f"[{name:9s}] res_rms {res_rms:.4e}  "
                      f"mean {100 * row['ref_mean_rel_err']:.3f}%  "
                      f"q95 {100 * row['ref_q95_rel_err']:.3f}%  "
                      f"k1 {100 * row['k1_mean_rel_err']:.3f}%")

            if spec.premium:
                report["information_premium"]["modes"][mode][name] = \
                    net_premium(lift, net, mdl_ck, dev, premium_beliefs2)
            rows[name] = row
        rows_by_mode[mode] = rows

    if spec.controlled:
        report["modes"] = rows_by_mode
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
        report["liftings"] = rows_by_mode["exact"]
        ag, _names = agreement_panel(vals["exact"], spec.lift_order)
        if ag:
            report["agreement"] = ag
            print_agreement(ag)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
