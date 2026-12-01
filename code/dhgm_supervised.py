r"""Supervised approximation errors ("floors") for the exactly-referenced
benchmarks, via dhgm_common.supervised_floor (same optimiser, architecture
and collocation protocol as residual training).

Reference and streams per benchmark (the fit and input-scaling stream
is the training measure dc.collocation_scfg(benchmark), seed 0: means
U[-4, 4] on B, U[-3, 3] on A and M, U[-2, 2] on G; the held-out
stream is the evaluation
measure dc.evaluation_scfg(benchmark), means U[-2, 2]):
  G1          analytic Lyapunov value; K <= 10 unit-mass streams (held-out
              seed 123)
  B1, A1, M1  kernel reference <a(T-t,.,y), pi> from
              results_{b1,a1,m1}/*_reference.npz (T = 3 on B1/M1, 5 on
              A1; regime 5; the
              loaders refuse payloads of another cost regime or Model, and
              the kernel's x-domain must cover the training measure,
              dhgm_b1_reference.check_domain_coverage); streams as G1
  G2, G3      conditionally Gaussian FD reference; K = 1 streams (held-out
              seed 1234)
Records carry mean_range/mass_range (training measure) and
eval_mean_range/eval_mass_range/eval_K_max (evaluation measure).

Usage:
    python3 dhgm_supervised.py --benchmark G2 --lifting mixture --device cuda:0
    python3 dhgm_supervised.py --benchmark B1 --lifting hermite --p 8 \
        --init-from results_b1/ckpt_hermite_p8.pt --device cuda:0   # p-sweep cell
    python3 dhgm_supervised.py --all --benchmark G1,B1,A1 --device cuda:0

Every cell has TWO fits: a cold one (random initialization) and a warm one
(--init-from the residual checkpoint, default_ckpt()); the regression
error of the paper is the smaller of the two (paper/make_tables.unc_reg).
Either can stall far from the reference (October 2026: cold A1
smoothed-CDF/L-moment/square-root/local-entropy fits at 3.2% and the cold
G2 Hermite fit at 2.2%; warm G2 RBF/CDF fits started from poorly trained
greedy critics at ~1%, where the cold fits reached ~0.02%).  A fit without
--init-from is the cold fit and goes to the cold path (out_path(...,
cold=True)).

--all runs, in order, both fits of every cell of cells_for() whose output
file or floor checkpoint does not exist: the 8 liftings at p = 40
(gaussmom 20; M1: the 3 tensor liftings) plus the Hermite p-sweep p in
{8, 16, 24, 32} on G1, B1, A1.

Liftings are built by dc.lifting_kwargs_for (the quadrature grid of
COLLOC_LIFT_GRID, one table for every benchmark); a warm-start
checkpoint must carry the same grid (load_net checks it).

Outputs are JSON append-lists: warm fits results_g1/g1_floor_{tag}.json
and results_{q,b1,g2,g3,a1,m1}/floor_{tag}.json, cold fits
results_g1/g1_floor_cold_{tag}.json and results_{b}/floor_cold_{tag}.json,
with {tag} the lifting name at its default width and {lifting}_p{p}
otherwise (hermite_p8; gaussmom keeps the retired gauss_p{p}).  The fitted
network is saved next to the JSON (floor_ckpt_path:
results_g1/g1_floor_ckpt_{tag}.pt, results_{b}/floor_ckpt_{tag}.pt, the cold
ones floor_ckpt_cold_{tag}.pt; --save-net overrides), loadable by
dhgm_common.load_net, so the floor can be re-scored without a refit.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re

import dhgm_common as dc

# reference/output paths are anchored here; a user --out resolves
# against the CWD
CODE = os.path.dirname(os.path.abspath(__file__))

LIFT_ORDER = ["hermite", "mixture", "fourier", "cdf", "gaussmom",
              "wquant", "hell", "entropic"]


def _check_kernel_coverage(x_max, scfg, path, bench):
    """The kernel's x-domain must cover the measure the floor is fitted
    on (the training measure contains the evaluation measure)."""
    from dhgm_b1_reference import check_domain_coverage
    check_domain_coverage(x_max, scfg, path, bench)


def make_setup(bench: str):
    """(mdl, target_of_params, train_scfg, eval_scfg, eval_seed, outdir,
    prefix) for one benchmark."""
    # the fit uses the training (collocation) measure, the held-out
    # stream the evaluation measure (distinct seeds)
    sc = dc.collocation_scfg(bench)
    ev = dc.evaluation_scfg(bench)
    if bench == "G1":
        mdl = dc.Model(benchmark="G1")
        ana = dc.AnalyticSolution(mdl)

        def tgt(r, m, v, y, t):
            return ana.value(r.sum(1), (r * m).sum(1),
                             (r * (m ** 2 + v)).sum(1), y, t)

        return mdl, tgt, sc, ev, 123, \
            "results_g1", "g1_floor_"
    if bench == "B1":
        from dhgm_b1_reference import load_b1, reference_value_b1_fast
        mdl = dc.Model(benchmark="B1")
        path = os.path.join(CODE, "results_b1/b1_reference.npz")
        interp = load_b1(path, mdl)
        _check_kernel_coverage(interp.x[-1], sc, path, bench)

        def tgt(r, m, v, y, t):
            return reference_value_b1_fast(interp, r, m, v, y, t)

        return mdl, tgt, sc, ev, 123, \
            "results_b1", "floor_"
    if bench == "A1":
        from dhgm_b1_reference import load_b1, reference_value_b1_fast
        mdl = dc.Model(benchmark="A1")
        path = os.path.join(CODE, "results_a1/a1_reference.npz")
        interp = load_b1(path, mdl)
        _check_kernel_coverage(interp.x[-1], sc, path, bench)

        def tgt(r, m, v, y, t):
            return reference_value_b1_fast(interp, r, m, v, y, t)

        return mdl, tgt, sc, ev, 123, \
            "results_a1", "floor_"
    if bench == "M1":
        from dhgm_m1_reference import load_m1, reference_value_m1_fast
        mdl = dc.Model(benchmark="M1")
        path = os.path.join(CODE, "results_m1/m1_reference.npz")
        interp = load_m1(path, mdl)
        _check_kernel_coverage(min(interp.x1[-1], interp.x2[-1]), sc, path,
                               bench)

        def tgt(r, m, v, y, t):
            return reference_value_m1_fast(interp, r, m, v, y, t)

        return mdl, tgt, sc, ev, 123, \
            "results_m1", "floor_"
    if bench in ("G2", "G3"):
        from dhgm_fd_baseline import load_reference, reference_value
        mdl = dc.Model(benchmark=bench)
        ana = dc.AnalyticSolution(dc.Model(benchmark="G1",
                                           sigma12=mdl.sigma12,
                                           gamma=mdl.gamma))
        path = ("results_g2/fd_reference_G2.npz" if bench == "G2"
                else "results_g3/fd_reference_G3.npz")
        w_interp = load_reference(os.path.join(CODE, path))

        def tgt(r, m, v, y, t):
            # K = 1 slice: the reduction is exact on single Gaussians only
            assert r.shape[1] == 1, "G2/G3 floors run on the K=1 slice"
            return reference_value(w_interp, ana, r[:, 0], m[:, 0],
                                   v[:, 0], y, t)

        return mdl, tgt, dc.collocation_scfg(bench, K_max=1), \
            dc.evaluation_scfg(bench, K_max=1), 1234, \
            ("results_g2" if bench == "G2" else "results_g3"), "floor_"
    raise ValueError(bench)


def out_path(bench: str, lifting: str, p=None, outdir=None,
             prefix=None, cold: bool = False) -> str:
    """Default output file (CODE-anchored) of the warm fit, or of the
    cold fit (cold=True: [g1_]floor_cold_<tag>.json); outdir/prefix
    default to make_setup's."""
    if outdir is None:
        outdir = {"G1": "results_g1", "B1": "results_b1",
                  "G2": "results_g2", "G3": "results_g3",
                  "A1": "results_a1", "M1": "results_m1"}[bench]
    if prefix is None:
        prefix = "g1_floor_" if bench == "G1" else "floor_"
    outdir = os.path.join(CODE, outdir)
    return f"{outdir}/{prefix}{'cold_' if cold else ''}{_tag(lifting, p)}.json"


def floor_ckpt_path(out: str) -> str:
    """Checkpoint of the fitted floor network next to its JSON:
    <dir>/[g1_]floor_<tag>.json -> <dir>/[g1_]floor_ckpt_<tag>.pt (any
    other name: <stem>_ckpt.pt)."""
    d, base = os.path.split(out)
    stem = base[:-len(".json")] if base.endswith(".json") else base
    m = re.fullmatch(r"(g1_)?floor_(.+)", stem)
    name = (f"{m.group(1) or ''}floor_ckpt_{m.group(2)}.pt" if m
            else f"{stem}_ckpt.pt")
    return os.path.join(d, name)


def _model_kwargs(mdl) -> dict:
    """Model(benchmark=mdl.benchmark, **kwargs) == mdl: gamma plus every
    field that differs from the benchmark's defaults (e.g. Q's g3, g4)."""
    base = dc.Model(benchmark=mdl.benchmark)
    kw = {"gamma": mdl.gamma}
    for f in dataclasses.fields(mdl):
        if f.name != "benchmark" and getattr(mdl, f.name) != \
                getattr(base, f.name):
            kw[f.name] = getattr(mdl, f.name)
    return kw


def _atomic_write(path, write):
    """write(tmp_path), then rename onto path (no partial files)."""
    tmp = f"{path}.tmp.{os.getpid()}"
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _tag(lifting: str, p=None) -> str:
    """File tag of a (lifting, p) cell (shared with dhgm_run.cell_paths)."""
    from dhgm_run import _tag as run_tag
    return run_tag(lifting, p)


def default_ckpt(bench: str, lifting: str, p=None) -> str:
    """CODE-anchored residual checkpoint of the matching training cell
    (dhgm_run.cell_paths), the warm start of its floor."""
    from dhgm_run import cell_paths
    return os.path.join(CODE, cell_paths(bench, lifting, p=p)[1])


def floor_job(bench: str, lifting: str, p=None, device: str = "",
              seed: int = 0, out: str = None, verbose: bool = True,
              tcfg: dc.TrainConfig = None, init_from: str = None,
              save_net: str = None):
    """Fit one floor, warm (init_from given) or cold, save the fitted
    network (save_net, default floor_ckpt_path(out)) and append the record
    to `out` (default out_path of the warm or the cold fit)."""
    import torch
    mdl, tgt, scfg, escfg, eseed, outdir, prefix = make_setup(bench)
    # quadrature grid (COLLOC_LIFT_GRID, the same for every benchmark)
    lkw = dc.lifting_kwargs_for(bench, lifting,
                                **({"p": p} if p is not None else {}))
    lift = dc.make_lifting(lifting, **lkw)
    # tcfg carries dhgm_run.py CLI overrides; None = TrainConfig defaults
    tcfg = (dc.TrainConfig(seed=seed, device=device) if tcfg is None
            else dataclasses.replace(tcfg, seed=seed,
                                     device=device or tcfg.device))
    if init_from:
        tcfg.floor_init = init_from     # read by supervised_floor()
    rec, net = dc.supervised_floor(mdl, lift, tcfg, tgt, scfg=scfg,
                                   eval_scfg=escfg, eval_seed=eseed,
                                   verbose=verbose, return_net=True)
    lkw_res = dc.resolved_lift_kwargs(lifting, **lkw)
    rec.update(lifting=lifting, benchmark=bench + "-floor", p=lift.p,
               seed=seed, width=tcfg.width, depth=tcfg.depth, T=mdl.T,
               cost_regime=dc.COST_REGIME,
               lift_kwargs=lkw,
               lift_kwargs_resolved=lkw_res)
    if init_from:
        rec["floor_init"] = init_from   # warm-start provenance

    out = out or out_path(bench, lifting, p, outdir=outdir, prefix=prefix,
                          cold=not init_from)
    ckpt = save_net or floor_ckpt_path(out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(ckpt) or ".", exist_ok=True)
    # the fitted network, loadable by dc.load_net (same payload layout as
    # dhgm_run.py --save-net), written before the record that names it
    payload = {"state_dict": {k: v.detach().cpu()
                              for k, v in net.state_dict().items()},
               "lifting": lifting,
               "benchmark": mdl.benchmark,
               "lift_kwargs": lkw,
               "lift_kwargs_resolved": lkw_res,
               "model_kwargs": _model_kwargs(mdl),
               "T": mdl.T,
               "cost_regime": dc.COST_REGIME,
               # training (fit) measure; the record has the evaluation one
               "mass_range": rec["mass_range"],
               "mean_range": rec["mean_range"],
               "input_standardization": rec["input_standardization"],
               "tcfg": dataclasses.asdict(tcfg),
               "kind": "supervised-floor",
               "floor_init": init_from,
               "floor_record": {k: rec[k] for k in (
                   "floor_mean_rel_err", "floor_q95_rel_err",
                   "floor_E_abs_V_ref", "eval_seed", "eval_K_max",
                   "eval_mean_range", "eval_mass_range")}}
    _atomic_write(ckpt, lambda tmp: torch.save(payload, tmp))
    rec["floor_ckpt"] = ckpt

    res = []
    if os.path.exists(out):
        with open(out) as fh:
            res = json.load(fh)
    res.append(rec)

    def _dump(tmp):
        with open(tmp, "w") as fh:
            json.dump(res, fh, indent=2)
    _atomic_write(out, _dump)
    print(f"[{bench}/{lifting}{'' if p is None else f' p={p}'}] supervised "
          f"approximation error: "
          f"mean {100 * rec['floor_mean_rel_err']:.4f}%  q95 "
          f"{100 * rec['floor_q95_rel_err']:.4f}%  -> {out}, "
          f"network -> {ckpt}", flush=True)
    return rec


HERMITE_P_SWEEP = (8, 16, 24, 32)     # p = 40 is the main Hermite cell


def cells_for(bench: str):
    # M1 runs the three tensor dictionaries only
    if bench == "M1":
        return [(bench, n, None) for n in ("hermite2", "mixture2", "cdf2")]
    cells = [(bench, n, None) for n in LIFT_ORDER]
    # Hermite order sweep (the gaussmom order sweeps are retired)
    if bench in ("G1", "B1", "A1"):
        cells += [(bench, "hermite", p) for p in HERMITE_P_SWEEP]
    return cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="G1",
                    help="G1|B1|G2|G3|A1|M1, or a comma-separated list "
                         "with --all")
    ap.add_argument("--lifting", choices=sorted(dc.LIFTINGS), default=None)
    ap.add_argument("--p", type=int, default=None)
    ap.add_argument("--device", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-from", default=None,
                    help="checkpoint to warm-start the supervised solve "
                         "from (still a valid upper estimate: any "
                         "converged direct fit bounds the dictionary's "
                         "approximation error; regime-3 B1 convention)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-net", default=None,
                    help="checkpoint of the fitted network (default: next "
                         "to the floor JSON, floor_ckpt_path)")
    ap.add_argument("--all", action="store_true",
                    help="run both fits (cold, warm) of every cell of the "
                         "listed benchmarks whose floor JSON or checkpoint "
                         "is missing")
    args = ap.parse_args()

    if args.all:
        for bench in args.benchmark.split(","):
            for b, n, p in cells_for(bench.strip()):
                for cold in (True, False):
                    cell = (f"[{b}/{n}{'' if p is None else f' p={p}'}"
                            f" {'cold' if cold else 'warm'}]")
                    path = out_path(b, n, p, cold=cold)
                    if os.path.exists(path) and \
                            os.path.exists(floor_ckpt_path(path)):
                        print(f"{cell} exists, skipped ({path})", flush=True)
                        continue
                    init = None if cold else default_ckpt(b, n, p)
                    if init and not os.path.exists(init):
                        print(f"{cell} warm-start checkpoint {init} missing, "
                              f"skipped", flush=True)
                        continue
                    floor_job(b, n, p=p, device=args.device, seed=args.seed,
                              init_from=init)
    else:
        assert args.lifting, "--lifting required without --all"
        floor_job(args.benchmark, args.lifting, p=args.p,
                  device=args.device, seed=args.seed, out=args.out,
                  init_from=args.init_from, save_net=args.save_net)


if __name__ == "__main__":
    main()
