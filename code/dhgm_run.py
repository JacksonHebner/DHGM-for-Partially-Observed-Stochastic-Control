"""
Train and evaluate one (lifting, benchmark) Deep Hilbert--Galerkin cell.

The PDE residual is minimised by DSGNAR (doubly-sketched Gauss-Newton,
arXiv:2607.02194) on a fixed collocation set; --inner actor-dsgnar also
fits the actor to each frozen critic's exact minimizer with DSGNAR.
--floor instead measures the supervised approximation error
(dhgm_supervised.py).

Examples:
    python3 dhgm_run.py --lifting hermite --benchmark G1
    python3 dhgm_run.py --lifting mixture --benchmark G2              # five controls, exact inner min
    python3 dhgm_run.py --lifting mixture --benchmark B2 --inner actor-dsgnar
    python3 dhgm_run.py --lifting hell --benchmark B1                 # nonlinear, uncontrolled
    python3 dhgm_run.py --lifting mixture --benchmark G3              # three shift controls
    python3 dhgm_run.py --lifting hermite --p 16 --benchmark B1 \
        --out results_b1/job_hermite_p16.json --save-net results_b1/ckpt_hermite_p16.pt
    python3 dhgm_run.py --lifting hermite --benchmark B1 --floor \
        --init-from results_b1/ckpt_hermite.pt
        # -> results_b1/floor_hermite.json + results_b1/floor_ckpt_hermite.pt

The result record is appended to the JSON list at --out (training:
default results.json; --floor: default dhgm_supervised.out_path, e.g.
results_g1/g1_floor_hermite_p8.json for --p 8; the fitted floor network
is saved next to it, dhgm_supervised.floor_ckpt_path, e.g.
results_g1/g1_floor_ckpt_hermite_p8.pt, or at --save-net).  Training and
the input-scaling presample use the collocation measure
dhgm_common.collocation_scfg(benchmark) (unit mass, means U[-4, 4] on
B, U[-3, 3] on A and M, U[-2, 2] on G: COLLOC_MEAN_HALFWIDTH).  The production solve has 75,000 collocation points (DSGNAR
batches of 7,500).  The held-out evaluation (seed 123) uses the evaluation
measure dhgm_common.evaluation_scfg(benchmark) (unit mass, means U[-2, 2]
for every benchmark); the record stores the
training measure as mean_range/mass_range and the evaluation measure as
eval_mean_range/eval_mass_range.
Every 1-d lifting has p = 40 features by default (fourier: 20
frequencies; gaussmom: p = 20, which does not train at 40); --p sets the Hermite order sweep (p in {8, 16, 24, 32} on G1,
B1, A1).  Liftings carry the quadrature grid of dhgm_common.COLLOC_LIFT_GRID
(one table for every benchmark: [-20, 20], hermite 3000 nodes,
wquant/hell/entropic 4000, hermite2 1000 per axis).  Checkpoints store the
resolved lifting hyperparameters (grid included), T, the cost regime and
the training mass/mean ranges; load_net rebuilds the lifting from them
and checks the grid against the table (also for the floor checkpoints).
"""

import argparse
import dataclasses
import json
import os

from dhgm_common import (COST_REGIME, LIFTINGS, Model, TrainConfig,
                         resolved_lift_kwargs, run_experiment)


def _tag(lifting: str, p=None) -> str:
    """File tag of a (lifting, p) cell: the lifting name at its default
    width, else <lifting>_p<p> (gaussmom keeps the retired gauss_p<p>)."""
    default_p = resolved_lift_kwargs(lifting).get("p")
    if p is None or p == default_p:
        return lifting
    return f"gauss_p{p}" if lifting == "gaussmom" else f"{lifting}_p{p}"


def cell_paths(benchmark: str, lifting: str, p=None, inner: str = "exact"):
    """(job record, checkpoint) paths of a training cell, relative to
    code/ -- the campaign naming that the compare/rollout/table scripts
    read (dhgm_run.py --auto-out uses it):
      G1:          results_g1/g1_<tag>.json,  results_g1/ckpt_g1_<tag>.pt
      others:      results_<b>/job_<tag>[_actor].json,
                   results_<b>/ckpt_<tag>[_actor].pt
    with <tag> = _tag(lifting, p), e.g. hermite_p8."""
    b = benchmark.lower()
    tag = _tag(lifting, p)
    act = "_actor" if inner == "actor-dsgnar" else ""
    if benchmark == "G1":
        return f"results_g1/g1_{tag}.json", f"results_g1/ckpt_g1_{tag}.pt"
    return (f"results_{b}/job_{tag}{act}.json",
            f"results_{b}/ckpt_{tag}{act}.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lifting", choices=sorted(LIFTINGS), required=True)
    ap.add_argument("--benchmark",
                    choices=["G1", "G2", "B1", "B2", "G3", "A1", "A2",
                             "M1", "M2"],
                    default="G1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-colloc", type=int, default=TrainConfig.n_colloc,
                    help="fixed collocation points of the DSGNAR solve "
                         "(production default: 75,000)")
    ap.add_argument("--dsgnar-sketch", type=int,
                    default=TrainConfig.dsgnar_residual_sketch,
                    help="residual AND parameter sketch size "
                         "(production default: 7,000; exact/supervised "
                         "path only -- --inner actor-dsgnar uses the "
                         "--actor-dsgnar-*-sketch sizes)")
    ap.add_argument("--dsgnar-max-steps", type=int,
                    default=TrainConfig.dsgnar_max_steps,
                    help="per-solve step cap (0 = run to Delta_min)")
    ap.add_argument("--dsgnar-min-radius", type=float,
                    default=TrainConfig.dsgnar_min_radius,
                    help="trust-region convergence tolerance Delta_min")
    ap.add_argument("--actor-dsgnar-rounds", type=int,
                    default=TrainConfig.actor_dsgnar_rounds,
                    help="DSGNAR actor updates (production default: 8)")
    ap.add_argument("--actor-dsgnar-small-rounds", type=int,
                    default=TrainConfig.actor_dsgnar_small_rounds,
                    help="initial DSGNAR actor/critic pairs using the small sketch")
    ap.add_argument("--actor-dsgnar-small-sketch", type=int,
                    default=TrainConfig.actor_dsgnar_small_sketch,
                    help="actor and critic sketch in early pairs (default: 3,500)")
    ap.add_argument("--actor-dsgnar-full-sketch", type=int,
                    default=TrainConfig.actor_dsgnar_full_sketch,
                    help="actor and critic sketch in late pairs/closing critic (7,000)")
    ap.add_argument("--actor-target-batch", type=int,
                    default=TrainConfig.actor_target_batch,
                    help="chunk size for exact frozen-critic actor targets")
    ap.add_argument("--actor-diag-points", type=int,
                    default=TrainConfig.actor_diag_points,
                    help="fixed independent diagnostic beliefs per actor update")
    ap.add_argument("--dsgnar-batch", type=int,
                    default=TrainConfig.dsgnar_batch,
                    help="sketch macro-batch (memory knob; must divide "
                         "--n-colloc to avoid a ragged-chunk recompile; "
                         "production default: 7,500)")
    ap.add_argument("--dsgnar-probe-batch", type=int,
                    default=TrainConfig.dsgnar_probe_batch,
                    help="probe-evaluation batch (memory knob; must "
                         "divide --n-colloc; production default: 7,500)")
    ap.add_argument("--dsgnar-srct-row-chunk", type=int,
                    default=TrainConfig.dsgnar_srct_row_chunk,
                    help="rows per column-sketch block (memory knob; caps "
                         "the SRCT's ~10x transform peak, bit-identical). "
                         "0 = unchunked")
    ap.add_argument("--inner", choices=["exact", "actor-dsgnar"],
                    default="exact",
                    help="inner minimisation: exact pointwise minimiser "
                         "(box QP / nested search) or actor-critic "
                         "(controlled benchmarks G2/B2/G3/A2/M2)")
    ap.add_argument("--device", default="",
                    help="torch device for training, e.g. cuda:0 ('' = CPU)")
    ap.add_argument("--p", type=int, default=None,
                    help="number of features (default 40 for every 1-d "
                         "lifting except gaussmom, 20); accepted by every 1-d lifting except "
                         "fourier, whose width is fixed by its frequency "
                         "count (p = 2*n_freq = 40)")
    ap.add_argument("--mu-a", type=float, default=None,
                    help="override the bistable drift scale mu_a, the "
                         "barrier height of the double well "
                         "(benchmarks A1/A2)")
    ap.add_argument("--b-amp", type=float, default=None,
                    help="override b_amp, the amplitude of the B drift "
                         "b_amp tanh(x) (benchmarks B1/B2)")
    ap.add_argument("--kappa-nu", type=float, default=None,
                    help="override kappa_nu, the quadratic price of the "
                         "sensing channel u_nu (benchmark A2)")
    ap.add_argument("--gamma", type=float, default=Model.gamma,
                    help="physical discount rate (the paper's lambda)")

    ap.add_argument("--floor", action="store_true",
                    help="measure supervised approximation error "
                         "instead of residual training")
    ap.add_argument("--init-from", default=None,
                    help="--floor only: warm-start the supervised solve "
                         "from this residual-trained checkpoint (same "
                         "lifting, p and benchmark)")
    ap.add_argument("--out", default=None,
                    help="JSON list to append the record to (default: "
                         "results.json; with --floor the dhgm_supervised "
                         "default path)")
    ap.add_argument("--save-net", default="",
                    help="path to save the trained network checkpoint "
                         "(state_dict + reconstruction metadata); with "
                         "--floor it overrides the default floor "
                         "checkpoint path next to the floor JSON")
    ap.add_argument("--auto-out", action="store_true",
                    help="training: default --out/--save-net to the "
                         "campaign names of cell_paths() (relative to the "
                         "CWD, i.e. run from code/)")
    args = ap.parse_args()
    if args.auto_out and not args.floor:
        job, ck = cell_paths(args.benchmark, args.lifting, p=args.p,
                             inner=args.inner)
        args.out = args.out or job
        args.save_net = args.save_net or ck

    # fourier and the tensor liftings take no p argument
    if args.p is not None and args.lifting == "fourier":
        raise SystemExit("--p is not accepted by the fourier lifting: its "
                         "width is set by the frequency count n_freq "
                         "(p = 2*n_freq). Edit FourierLifting's n_freq "
                         "default, or use another lifting.")
    if args.p is not None and args.lifting in ("hermite2", "mixture2",
                                               "cdf2"):
        raise SystemExit("--p is not accepted by the tensor liftings: "
                         "their width is derived (n_axis^2 for mixture2/"
                         "cdf2, the total-degree count for hermite2). "
                         "Edit the class defaults instead.")
    lift_kwargs = {"p": args.p} if args.p is not None else {}
    model_kwargs = {"gamma": args.gamma}
    if args.mu_a is not None:
        model_kwargs["mu_a"] = args.mu_a
    if args.kappa_nu is not None:
        model_kwargs["kappa_nu"] = args.kappa_nu
    if args.b_amp is not None:
        model_kwargs["b_amp"] = args.b_amp
    tcfg = TrainConfig(seed=args.seed, device=args.device,
                       homogeneous=True, inner=args.inner,
                       n_colloc=args.n_colloc,
                       dsgnar_residual_sketch=args.dsgnar_sketch,
                       dsgnar_parameter_sketch=args.dsgnar_sketch,
                       dsgnar_max_steps=args.dsgnar_max_steps,
                       dsgnar_min_radius=args.dsgnar_min_radius,
                       actor_dsgnar_rounds=args.actor_dsgnar_rounds,
                       actor_dsgnar_small_rounds=args.actor_dsgnar_small_rounds,
                       actor_dsgnar_small_sketch=args.actor_dsgnar_small_sketch,
                       actor_dsgnar_full_sketch=args.actor_dsgnar_full_sketch,
                       actor_target_batch=args.actor_target_batch,
                       actor_diag_points=args.actor_diag_points,
                       dsgnar_batch=args.dsgnar_batch,
                       dsgnar_srct_row_chunk=(args.dsgnar_srct_row_chunk
                                              or None),
                       dsgnar_probe_batch=args.dsgnar_probe_batch)
    if args.init_from and not args.floor:
        raise SystemExit("--init-from applies to --floor only")
    if args.floor:
        if (args.benchmark in ("B2", "A2", "M2")
                or args.mu_a is not None or args.kappa_nu is not None
                or args.b_amp is not None
                or args.gamma != Model.gamma):
            raise SystemExit("--floor needs an exact reference: benchmarks "
                             "G1, G2, B1, G3, A1, M1 at the production "
                             "parameters (B2/A2/M2 have none)")
        from dhgm_supervised import floor_job
        # floor_job appends the record to --out (or its default path) and
        # saves the fitted network next to it (or at --save-net)
        floor_job(args.benchmark, args.lifting, p=args.p,
                  device=args.device, seed=args.seed, tcfg=tcfg,
                  out=args.out, init_from=args.init_from,
                  save_net=args.save_net or None)
        return
    out, _net = run_experiment(args.lifting, args.benchmark, tcfg,
                               lift_kwargs=lift_kwargs,
                               model_kwargs=model_kwargs, scfg=None)
    if args.save_net:
        import torch
        mdl = Model(benchmark=args.benchmark, **model_kwargs)
        payload = {"state_dict": _net.state_dict(),
                   "lifting": args.lifting,
                   "benchmark": mdl.benchmark,
                   # incl. the quadrature grid (COLLOC_LIFT_GRID)
                   "lift_kwargs": out["lift_kwargs"],
                   "lift_kwargs_resolved": out["lift_kwargs_resolved"],
                   "model_kwargs": model_kwargs,
                   "T": mdl.T,
                   "cost_regime": COST_REGIME,
                   # the training (collocation) measure
                   "mass_range": out["mass_range"],
                   "mean_range": out["mean_range"],
                   "input_standardization": out["input_standardization"],
                   "tcfg": dataclasses.asdict(tcfg),
                   "actor_backend_generation": (
                       "double-dsgnar-v1"
                       if args.inner == "actor-dsgnar" else None)}
        actor = _net.__dict__.get("_actor")
        if actor is not None:
            payload["actor_state_dict"] = actor.state_dict()
        os.makedirs(os.path.dirname(args.save_net) or ".", exist_ok=True)
        torch.save(payload, args.save_net)
        print(f"checkpoint saved to {args.save_net}")

    out_path = args.out or "results.json"
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    results = []
    if os.path.exists(out_path):
        with open(out_path) as fh:
            results = json.load(fh)
    results.append(out)
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"appended to {out_path}")


if __name__ == "__main__":
    main()
