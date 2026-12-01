# Source code

The implementation behind *Deep Hilbert--Galerkin Methods for Partially
Observed Stochastic Control* (`../paper_poc_revised/`). See the repository
[`README.md`](../README.md) for installation.

These modules resolve artifact paths against the working directory, so
run them from `code/`. The generators of the paper's tables and figures
are in [`paper/`](#paper-tables-and-figures).

Supported benchmark identifiers are `G1`, `G2`, `G3`, `B1`, `B2`, `A1`,
`A2`, `M1`, and `M2`.

## Modules

| Module | Role |
|---|---|
| `dhgm_common.py` | Model, liftings, value/actor networks, residual assembly, training, and checkpoint I/O — the canonical implementation everything else imports |
| `dhgm_run.py` | Train one (lifting, benchmark) cell and write its job record and checkpoint |
| `dhgm_supervised.py` | Supervised approximation floors: direct fits of the hard Ansatz against a reference |
| `dhgm_tests.py` | Core verification (`--smoke`, `--mc`, `--mc-hp`) |
| `dhgm_rl_tests.py` | Focused RL/rollout regressions, including physical-measure and tracking diagnostics |
| `dhgm_fd_baseline.py` | Conditionally Gaussian finite-difference references for G2/G3, and the `RefControl` reduced-Hamiltonian argmin |
| `dhgm_fo_reference.py` | Fully observed (state-feedback) HJB references for every controlled benchmark; `load_fo_feedback` deploys them as the full-information leg of the rollouts |
| `dhgm_a1_reference.py`, `dhgm_b1_reference.py` | 2-D backward-Kolmogorov kernel references for A1 and B1 |
| `dhgm_m1_reference.py` | 3-D+time kernel reference for the carousel benchmark M1 |
| `dhgm_compare.py` | Open-loop scoring for the scalar-signal family: `--benchmark G1\|A1\|A2\|B1\|B2\|G2\|G3` (G1 against the closed form, including its Hermite order sweep) |
| `dhgm_compare_m.py` | Open-loop scoring for the carousel family: `--benchmark M1\|M2`; shares `dhgm_compare.py`'s core |
| `dhgm_rollout_lib.py` | Shared closed-loop primitives, including the CRN estimators (`leg_stats`, `paired_diff`, `gap_fraction`, `normalized_cost`) |
| `dhgm_rollout_g.py` | Closed-loop rollouts for the linear controlled benchmarks: `--benchmark G2\|G3`, with the reference-deployed leg |
| `dhgm_rollout_a2.py`, `dhgm_rollout_b2.py`, `dhgm_rollout_m2.py` | Closed-loop rollouts for A2, B2 and M2 |
| `dhgm_rl_env.py` | Batched RL environment plus the `--validate` gate battery |
| `dhgm_rl_train.py` | RL training CLI (belief-state SAC, recurrent PPO) |
| `dhgm_rl_links.py` | Restore machine-local `results_rl` links into RL scratch storage |
| `dhgm_compare_rl.py` | Final CRN-paired scoring of the RL and LTY baselines against DHGM, including the transfer scenarios |
| `dhgm_lty.py` | LTY baseline library: the reference-measure particle problem, the per-decision DeepSets policy, the fused/CUDA-graph training epoch, the deployment controller and the diagnostics |
| `dhgm_lty_train.py` | LTY training CLI (Algorithm 1 of Laurière–Tan–Yang at their published settings) and the backprop memory table |
| `dhgm_lty_tests.py` | LTY gates: the training simulator against the deployment filter (bitwise) and against true-system costs, the fast training path against eager PyTorch |
| `dhgm_lty_curve.py` | LTY checkpoint selection: scores the 30 snapshots of a run on the RL selection stream and keeps the lowest (the LTY learning curve) |
| `dhgm_compare_lty.py` | CRN-paired scoring of the LTY policies against DHGM (and the RL legs), LTY's own particle-problem metric, diagnostics |

`dhgm_common.LIFTINGS` is the authoritative lifting registry: the eight
scalar-signal representations (`hermite`, `mixture`, `fourier`, `cdf`,
`gaussmom`, `wquant`, `hell`, `entropic`) and the three tensor
dictionaries of the carousel benchmarks (`hermite2`, `mixture2`, `cdf2`).
Every scalar-signal map has p = 40 features by default (Hermite δ = 1;
RBF and smoothed-CDF centres, and the square-root/entropy frames, at 40
points on [-10, 10]; Fourier frequencies jπ/10, j = 1..20; 40 L-moment
windows), except the standardized moments, p = 20 (at p = 40 the residual
solve does not train); the grid-based maps use the one quadrature
table `COLLOC_LIFT_GRID` ([-20, 20] for every benchmark). The Hermite
order sweep uses p = 8, 16, 24, 32. An unregistered name raises a
`KeyError` naming the registered set and, when it came from a checkpoint,
the offending file.

## Input scaling

Since November 2026 the networks read their inputs (head features, y, t)
without standardisation (`dhgm_common.input_norm` returns the identity),
except two maps. The L-moment map (wquant) keeps centred columns and one
pooled scale for the feature block (`input_standardization` = "pooled";
its networks were not retrained). The standardized-moment map (gaussmom)
keeps the per-coordinate standardisation ("coordinatewise"): unscaled,
its high moments span standard deviations up to ~1e4 and the networks
failed (r9 run, RMS residuals 1e6-1e7). Every training and regression
record carries `input_standardization`, and `paper/make_tables.py`
refuses a mismatch (records without the field were coordinatewise). The
previous (coordinatewise-standardised) artifacts are archived on morph at
`/scratch/hebner/dhgm_rework_202610/r9_old_coordwise_std/` and in git
history; the retrained generation is job prefix `r9_`
(`campaign/rework_jobs.py ... --exclude-lift wquant --prefix r9_`), and
the gaussmom cells were rerun with coordinatewise scaling as prefix `r10_`
(the unscaled r9 gaussmom artifacts are in
`/scratch/hebner/dhgm_rework_202610/r9_gaussmom_unscaled/`).

## Training and evaluation measures

Training (collocation, the standardisation presample, actor-critic draws
and the supervised floors' fit) draws beliefs from
`dhgm_common.collocation_scfg(benchmark)`: unit-mass Gaussian mixtures with
up to ten components, sds in [0.2, 2] and component means in [-4, 4] on
B, in [-3, 3] on A and M (every coordinate on M) and in [-2, 2] on G
(`COLLOC_MEAN_HALFWIDTH`, per family; since 2026-10-20). The quadrature
grids are sized for the widest of these, B's [-4, 4]. Every held-out
accuracy number (the job records' evaluation, the floors' held-out error,
and `dhgm_compare*.py`) is measured on the
evaluation measure `dhgm_common.evaluation_scfg(benchmark)`: the
same measure with the means in [-2, 2] for every benchmark
(`EVAL_MEAN_HALFWIDTH`; seed 123, or 1234 for the single-Gaussian G2/G3
stream), narrower than the training measure on A, B and M and equal to
it on G. G trains on the evaluation range because the wider G range biased
the greedy critics' second derivatives at the beliefs the closed loop
visits (G2 closed-loop gap 0.25-0.56% at [-3, 3] against ~0.03% at
[-2, 2]); A trains on [-3, 3] because at [-4, 4] the p = 40 Hermite greedy
policy on A2 closed ~5 points less of the no-control-to-full-information
gap. Kernel
reference validations test a measure that contains the evaluation measure
(the collocation measure; the stored A1 validation is on A's former
[-4, 4]).

## Controlled modes

- `--inner exact`: pointwise box-constrained minimization. G2 and B2
  include a coupled two-dimensional box quadratic program; G3 separates
  into scalar clipped quadratics. A2/M2 use scalar quadratics at each
  observation-noise scale, nested in the shared `u_ν` grid-plus-golden
  search.
- `--inner actor-dsgnar`: eight DSGNAR actor updates interleaved with nine
  critic solves. The first six actor/critic pairs intentionally use 3,500
  sketch rows; the last two pairs and the closing critic use 7,000.

## Result directories

`results_<tag>/` holds the artifacts of benchmark `<tag>`: `ckpt_*.pt`
checkpoints, training records (`job_*.json`, or `g1_*.json` on G1),
`floor_*.json` supervised floors (warm fits; `floor_cold_*.json` the cold
fits) with their fitted networks (`floor_ckpt_*.pt`, or
`g1_floor_ckpt_*.pt` on G1, loadable by `dhgm_common.load_net`), `compare_*.json` scoring reports, and
`rollout_*.json` closed-loop studies plus their `*_costs.npz` sidecars.
`results_rl/` holds the RL curves
and comparison, and `results_lty/` the LTY policies (`ckpt_<B>_a<i>.pt`, the final
iterates, and `ckpt_<B>_a<i>_e<epoch>.pt`, kept checkpoints that are not),
their training records, selection curves, gates, memory table and comparison. Large reference `.npz` payloads and RL run directories are
gitignored; the validation and summary JSONs beside them are tracked.
Results come from the October 2026 campaign (horizons T = 1 on G, 5 on
A, 3 on B and M; B drift (1/3) tanh x; p = 40 maps, standardized moments
p = 20; training means U[-2, 2] on G, U[-3, 3] on A and M, U[-4, 4] on
B; 75,000 collocation points) on the pinned PyTorch 2.8.0 stack, with the
networks retrained in November 2026 (see Input scaling).

Use the root `pyproject.toml` to install the pinned environment. Preserve
eager execution (`TORCHDYNAMO_DISABLE=1`) for gaussmom/A2/M2 training and
smoke tests. The published supervised-floor protocol fits every cell
twice, from random initialization and with `--init-from` its
residual-trained checkpoint, and reports the smaller error
(`dhgm_supervised.py --all` runs both; the production matrix queues both).

## Verification

```bash
python dhgm_tests.py
TORCHDYNAMO_DISABLE=1 python dhgm_tests.py --smoke
python dhgm_rl_tests.py
python dhgm_lty_tests.py            # GPU; --full: the study's sizes
```

Reference-interpolation checks skip when their large reference payloads
are absent. `dhgm_tests.py` also offers the expensive `--mc` and `--mc-hp`
checks; it reads flags directly and has no `--help` mode.

## Individual runs

```bash
python dhgm_run.py --lifting mixture --benchmark G1 --device cuda:0
python dhgm_run.py --lifting mixture --benchmark G2 --inner exact --device cuda:0
python dhgm_run.py --lifting mixture --benchmark B2 --inner actor-dsgnar --device cuda:0
TORCHDYNAMO_DISABLE=1 python dhgm_run.py --lifting mixture --benchmark A2 --device cuda:0
TORCHDYNAMO_DISABLE=1 python dhgm_run.py --lifting mixture2 --benchmark M2 --device cuda:0
```

The production settings are 75,000 collocation beliefs per solve
(DSGNAR batches of 7,500, which divide it, so no ragged-chunk recompile);
7,000-row sketches for direct and supervised fits; and, for actor-critic
solves, six 3,500-row actor/critic pairs followed by two 7,000-row pairs
and a closing critic solve. Each job record (`job_*.json`) stores the
configuration of its run. `--kappa-nu` changes A2's sensing price.

## RL baselines

```bash
python dhgm_rl_train.py --algo sac-belief --benchmark B2 --anchor 0   # tag sacb_B2_a0_s0
python dhgm_rl_train.py --algo recppo --benchmark M2 --anchor 1       # tag rppo_M2_a1_s0
python dhgm_rl_env.py --validate --quick --smoke-sb3                  # environment gates
python dhgm_compare_rl.py --benchmarks B2 --device cuda:0             # then --merge
```

The defaults of `dhgm_rl_train.py` are the paper's configuration (no
tuning; one seed, 0): belief SAC observes `(t/T, Y)` and the 40 Hermite
features (delta = 1) of the 1024-particle filter (M2: 210 tensor Hermite
features), lr 1e-3, target entropy -q, discount 1, 32 gradient steps of
batch 4096 per 256 transitions, replay = the whole budget, updates from
1e4 transitions, width 256; recurrent PPO observes `(t/T, Y)`, the five
whitened increments and its previous action, lr 3e-4, no entropy bonus,
discount 1, rollouts of one episode per environment, 10 epochs, minibatch
3200, GAE 0.95, clip 0.2, LSTM 256. Both use 256 parallel episodes of
100 T decisions and a budget of 3e6 T transitions (G2/G3 3e6, A2 1.5e7,
B2/M2 9e6) with 30 log-spaced checkpoints scored on a 512-episode
selection stream. Curves land in `results_rl/curve_<tag>.json`,
checkpoints in `/scratch/hebner/rework_rl/<tag>/` (linked from
`results_rl/<tag>`; `dhgm_rl_links.py` restores the links), and
`dhgm_compare_rl.py` scores the best checkpoint of each run on the
50,000-episode evaluation streams into `results_rl/compare_rl.json`.

## LTY baseline

```bash
python dhgm_lty_train.py --bench B2 --anchor 0          # -> results_lty/ckpt_B2_a0.pt, train_B2_a0.json
python dhgm_lty_train.py --bench B2 --anchor 0 --snapshots 30 --out-dir /scratch/hebner/rework_lty/runs
python dhgm_lty_curve.py --bench B2 --anchor 0 --run-dir /scratch/hebner/rework_lty/runs
                                                         # -> results_lty/curve_lty_B2_a0.json (kept checkpoint)
python dhgm_lty_tests.py --full                          # simulator and fast-path gates
python dhgm_compare_rl.py --benchmarks B2 --legs lty     # LTY legs at every belief -> compare_rl parts
python dhgm_compare_lty.py --benchmarks B2 --legs crn,lty,particle
python dhgm_compare_lty.py --benchmarks B2 --legs zero,scale,mass   # diagnostics
python dhgm_compare_lty.py --merge                       # -> results_lty/compare_lty.json
python dhgm_lty_train.py --memory-table                  # -> results_lty/memory.json
```

The direct particle method of Laurière, Tan and Yang (arXiv:2606.09055,
Algorithm 1), one policy per benchmark and training belief, at their
published settings (no tuning; one seed): N = 1024 likelihood-weighted
particles under the reference measure (the particle equations of the
deployment filter, with a simulated Q-Brownian observation), log-Euler
weights without resampling, one DeepSets network per decision (every
0.01; Φ₁ R^{n+2} → 32 → 32 → 10, Φ₂ 10 → 32 → 32 → q, tanh,
inputs (X^k, Y, L^k), output clipped to the box), the discounted
particle-problem objective, Adam lr 1e-3 with batch 128 for 3000 epochs
and pathwise gradients through the Euler simulation, float64. Training
uses `torch.compile` (do not set `TORCHDYNAMO_DISABLE`; the stored
policies were trained on the compiled path, which `dhgm_lty_tests.py`
gate F checks against eager) and CUDA graphs; 5–30 min per run on one
H100. Checkpoints are selected as for the RL runs: a repeat of each run
with the same seeds (`--snapshots 30`, which reproduces it exactly)
saves the policy at 30 epochs spaced logarithmically from 20 to 3000 (the
RL grid as a fraction of the budget), `dhgm_lty_curve.py` scores them on
the 512-episode RL selection stream (the 3000th is the stored final
iterate) and keeps the lowest, and `dhgm_compare_rl.py` (legs `lty_a<i>`,
`lty_a<i>_final`) scores the kept checkpoints at every evaluation belief,
transfer beliefs included, and the final iterates at their training
beliefs. `dhgm_compare_lty.py` scores each kept policy through the 1024-particle
filter on the rollout scoring stream of its belief (the filter's
normalized weights r enter as L = N r), after checking that the u = 0
leg reproduces the rollout part bitwise, so every cost pairs episode by
episode with the DHGM, u = 0, full-information and RL legs; it also
computes LTY's own metric (the particle-problem objective, 100,000
systems) and diagnostics. The training settings were fixed before any
training run; the checkpoint selection was added afterwards. Scoring a stored policy is bitwise deterministic
(`results_lty/port_check.json`: this pipeline reproduces the costs of the
original LTY scoring scripts bitwise); retraining reproduces a policy to floating-point round-off
(`results_lty/repro.json`: parameters to 6e-14, deployed costs to 2e-14).

## Paper tables and figures

`paper/` regenerates every number, table and figure of the paper from the
saved results, writing into `../paper_poc_revised/`. Run from `code/paper/`:

```bash
python make_tables.py              # results_*/ -> tables_poc.tex, tables/*.tex
python make_tables.py --partial    # while results are missing: write what exists
python make_tables.py --list       # every key/macro the paper uses, its source, status
python fig_benchmarks.py           # likewise each fig_*.py -> figures/*.pdf
```

`make_tables.py` is the only table generator: it reads the result JSONs,
writes `\defres{key}{value}` for the `\res{key}` keys and `\newcommand`
for the `\BENCH...` macros that the paper's sources use, and fails if a
used name has no producer or (without `--partial`) waits for an artifact;
it also prints prose checks, statements of the text that the numbers must
support. The figure scripts import its accessors; the data figures take
`--partial` (blank cells/points for what is missing).
`DHGM_CODE_DIR` / `DHGM_PAPER_DIR` point all of them at another results
tree and paper copy. `fig_g2_slice.py` recomputes from checkpoints on the CPU
(`CUDA_VISIBLE_DEVICES=''`): it evaluates the 4.4 GB G2 reference and
saves `results_g2/g2_slice_fields.npz` (`--replot` reuses it), recording
the checkpoint hashes, so a stale cache is refused. `fig_rl_curves.py` simulates the no-control cost of the RL
selection streams once (seconds, GPU preferred) into
`results_rl/selection_u0.json`.
