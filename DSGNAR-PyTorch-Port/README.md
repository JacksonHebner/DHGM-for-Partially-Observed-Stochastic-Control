# DSGNAR for PyTorch

A PyTorch port of **DSGNAR** — *Doubly-Sketched Gauss–Newton with
Adaptive Ratio* — the optimisation framework for well-conditioned,
high-precision training of physics-informed neural networks (PINNs) from

> J. Webb, S. Jerad, C. Cartis,
> *An Optimisation Framework for the Well-Conditioned Training of
> Physics-Informed Neural Networks*, [arXiv:2607.02194](https://arxiv.org/abs/2607.02194), 2026.
> Reference JAX implementation: [wephy/physics-informed-neural-networks](https://github.com/wephy/physics-informed-neural-networks).

The port is a step-for-step reproduction of the reference optimiser that
plugs into PyTorch like any `torch.optim` optimiser, runs on **CPU and
CUDA**, in **float32 and float64**, and matches the JAX/XLA implementation in
both accuracy and wall-clock speed on identical hardware.

```python
import torch
from dsgnar import DSGNAR, SIREN, operators as op

model = SIREN(hidden_dims=(40, 40, 40, 40), n_inputs=2, n_outputs=1,
              x_min=-1.0, x_max=1.0, periodic=True).cuda()   # float64 weights

def pde_residual(u, xt):                   # one collocation point [x, t]
    nu = op.scalar_like(0.01, xt)
    s = lambda c: u(c)[0]
    ut, ux, uxx = op.grad(s, xt, 1), op.grad(s, xt, 0), op.grad2(s, xt, 0)
    return (ut + s(xt) * ux - nu * uxx).reshape(1)

def ic_residual(u, row):                   # row = [x, t0, u_target]
    return (u(row[:2])[0] - row[2]).reshape(1)

opt = DSGNAR(model, residual_sketch=2000, parameter_sketch=2000)

while opt.radius >= 1e-7:                  # Δ_min convergence criterion
    loss, metrics = opt.step(
        [(pde_residual, pde_points), (ic_residual, ic_points)],
        weights=[1e-2, 1.0], target_ratio=0.075)
```

The objective is the weighted least-squares PINN loss
`½ Σ_m w_m · Σ r_m² / n_m`, with `n_m` the collocation points of condition
`m` (the mean of `r_m²` for scalar residuals). One `step()` call performs a full DSGNAR
iteration: doubly-sketched Jacobian → SVD → radius probing at the target
decrease ratio ϱ\* → accept/reject with trust-region bookkeeping.

## Installation

```bash
pip install -e .            # requires torch>=2.4, numpy
pip install -e .[test]      # + pytest, scipy for the test suite
```

## The algorithm, briefly

Each iteration builds a small square sketch `B = C · J · ΩS` of the residual
Jacobian — `C` a CountSketch over residual rows, `ΩS` a subsampled
randomised cosine transform over parameter columns — without ever forming
`J` in full or `JᵀJ` at all. A single SVD of `B` then yields
Levenberg–Marquardt steps for *any* regularisation λ almost for free; the
optimiser probes a geometric window of trust-region radii, measures each
probe's true decrease ratio ϱ, and selects (by monotone PCHIP interpolation)
the step whose ratio matches the current target ϱ\*. A conservative first
stage (ϱ\* ≈ 0.075) drives the regularisation to the machine-precision
floor before an aggressive second stage (ϱ\* = 0.5) descends — the
"conditioning-first" strategy that reaches losses near the round-off limit.

## Package layout

| module | contents |
|---|---|
| `dsgnar.DSGNAR` | the optimiser (`torch.optim.Optimizer` subclass) |
| `dsgnar.operators` | `grad`, `grad2`, `grad_n`, `laplacian`, `derivatives` (one-pass derivative jets), `scalar_like` — forward-mode pointwise derivatives for writing residuals |
| `dsgnar.nn` | `SIREN`, `MLP`, `PeriodicEmbedding` with the paper's initialisations |
| `dsgnar.training` | `update_weights` (Alg. 4), `TargetRatioController` / `has_passed_minimum` (Alg. 5) |
| `dsgnar.solve` | `hybrid_solve` (two-pass precision slab solve), `march` (time marching, paper §4.4), `warmup` (JIT pre-compilation) |
| `dsgnar.sketch` | SRCT (FFT-based orthonormal DCT-II) and CountSketch primitives |
| `dsgnar.subproblem` | sketched SVD and the secular-equation Newton solver |
| `examples/burgers_double_precision.py` | the double-precision Burgers benchmark, written as an explicit training loop |
| `examples/kdv_double_precision.py` | Korteweg–de Vries with four-slab time marching, via `dsgnar.march` |
| `examples/lid_driven_cavity.py` | steady Navier–Stokes (Re = 100, three outputs, corner-clustered sampling), via `dsgnar.hybrid_solve` |

## Performance design

Matching XLA-compiled JAX from Python-dispatched PyTorch required three
deliberate choices, all transparent to the user:

1. **Flat-traced, Inductor-compiled kernels.** The Jacobian/sketch pass and
   the probe evaluations are written with `torch.func` (`vmap`, `jacrev`,
   nested `jvp`), traced *flat* with `make_fx`, and compiled with
   TorchInductor (`compile_mode="auto"`, CUDA only). This fuses the
   several-thousand-op functorch graphs into a handful of kernels. The first
   step per (shape, dtype) configuration pays a one-off compile cost —
   exactly like XLA's JIT warm-up in the reference — cached on disk by
   TorchInductor for subsequent runs.
2. **SVD via the Jordan–Wielandt eigendecomposition** (the float32
   default; float64 defaults to the normal equations, see below). cuSOLVER's SVD
   drivers are slow (and Jacobi drivers pathologically slow) on the
   rapidly-decaying spectra DSGNAR produces. Instead the square sketch `B`
   is factorised through `eigh` of `[[0, Bᵀ], [B, 0]]`, whose eigenpairs are
   exactly `±σ` with the singular vectors in the eigenvector blocks. This is
   backward stable — it never squares the spectrum like `BᵀB` would, which
   matters precisely because DSGNAR drives λ toward machine zero — and is
   ~2× faster than the SVD used by JAX on the same GPU. Steps agree with a
   reference SVD to the intrinsic factorisation noise floor (see
   `tests/test_subproblem.py`).
3. **Scalar control flow on the CPU.** The secular Newton solve runs
   vectorised on the GPU, but ratio bookkeeping, PCHIP radius selection and
   accept/reject logic run in numpy — two device syncs per step.

### Documented deviations from the JAX reference

All are behaviour-preserving or accuracy-improving, except the last, which
is a speed/accuracy trade:

* **Newton on the reciprocal secular equation** `1/‖p(λ)‖ = 1/δ`
  (Hebden/Moré–Sorensen) instead of plain Newton on `‖p(λ)‖ = δ`:
  monotone convergence from λ=0 in ~25 iterations instead of 80, verified
  to agree with the reference solver to 1e-8 relative.
* **Losses carry the conventional ½ factor** (the paper's Eq. 22; the JAX
  code omits it). Decrease ratios and the optimisation path are unaffected.
* **`Δ_min` is used directly**: training stops when `radius < Δ_min`,
  whereas the JAX trainer stops at `radius < 10·min_radius`. Set
  `Δ_min = 1e-7` to replicate the JAX double-precision behaviour.
* **Normal-equations factorisation in float64** (`factorisation=None`, the
  default): the step is built from an eigendecomposition of `BᵀB`, 2.8–6.8×
  faster than the Jordan–Wielandt embedding but squaring the condition
  number; measured neutral for accuracy at sketches 3500 and 7000 and worse
  from 10 000 (see the `DSGNAR` docstring). Pass `factorisation="jordan-wielandt"` for
  the embedding route.

### Numerical-precision rules for residual functions

Residuals run under forward-mode AD, where **Python scalar arithmetic
promotes tangents to float64** (`2.0 * x` on a float32 tensor yields a
float64 tangent and breaks float32 runs). Hoist constants into tensors with
`op.scalar_like(value, coords)` or pre-built buffers, as in the examples.

## Double precision, and the float32 warm-up

The optimiser adopts whatever dtype the model parameters carry: cast the
model to switch precision, even mid-run — internal state carries over and
kernels re-specialise automatically. Double precision is where DSGNAR
shines (losses ~1e-29, relative errors ~1e-12); following the paper (§4.2),
double-precision runs should execute their **first ~10 iterations in
float32** to stabilise poor initialisations, then cast to float64:

```python
model.float();  run_steps(10)     # cheap, robust warm-up
model.double(); run_until(opt.radius < 1e-7)
```

`examples/burgers_double_precision.py` implements the full two-pass recipe
with adaptive weights and stage switching, and reproduces the reference
notebook's accuracy and runtime (see below).

## Burgers benchmark (double precision)

Replication of the reference notebook (`SIREN (40,40,40,40)`, 5,125
parameters, sketch 2000×2000, `N_pde = 2¹⁵`, `N_ic = 2¹⁴`), three seeds per
framework, all on the same single NVIDIA H100 NVL (compute time excludes
JIT warm-up in both frameworks, as in the paper):

| implementation | rel. L2 error (seeds 0/1/2) | compute time | steps | min λ |
|---|---|---|---|---|
| JAX reference | 2.4e-11 / 2.7e-12 / 2.5e-12 | 74.2 / 69.6 / 69.1 s | 247 / 231 / 233 | 3.7e-23 … 6.9e-25 |
| **this port** | **1.4e-12 / 2.4e-12 / 2.1e-12** | **50.6 / 54.0 / 55.6 s** | 235 / 250 / 258 | 9.6e-25 … 8.8e-26 |

Identical optimisation signature (two-stage λ trajectory, ~0.075 → 0.5
ratio switch around step ~195, single rejected step per run), ~1.3× faster
wall-clock and slightly better final accuracy. Per-phase timing of one
float64 step (`benchmarks/profile_step.py`): sketch+Jacobian 55 ms, SVD
119 ms, probe evaluation 25 ms, secular/lift/final 5 ms — 208 ms end to end
vs ≈300 ms for the JAX reference step.

Single precision (`--precision single`, the trainer32 recipe): relative L2
error 2.1e-7 — the float32 round-off limit — in 24 s.

## KdV and Navier–Stokes benchmarks

The same head-to-head (both frameworks on the same otherwise-idle H100 NVL,
identical configurations to the reference notebooks, seed 0):

| problem | implementation | rel. L2 error | compute time | steps |
|---|---|---|---|---|
| KdV, double, 4 time slabs (sketch 4000²) | JAX reference | 3.3e-10 | 1,060 s | 1,117 |
| | **this port** | 3.5e-10 | **837 s** | 1,090 |
| Lid-driven cavity, double (sketch 4000²) | JAX reference | u 3.0e-4, v 6.1e-4 | 181 s | 114 |
| | **this port** | u 3.8e-4, v 7.0e-4 (vel 4.6e-4) | **109 s** | 112 |

Both match the paper's reported accuracy bands (KdV 8.2e-11; cavity
velocity 1.1e-4–6.3e-4 across its two sketch sizes). At sketch size 4000
the factorisation dominates the step, and the Jordan–Wielandt `eigh` route
pulls further ahead of cuSOLVER-based SVD.

```bash
python examples/kdv_double_precision.py      # 4-slab time marching
python examples/lid_driven_cavity.py         # steady Navier-Stokes, Re=100
```

Run it yourself:

```bash
python examples/burgers_double_precision.py \
    --reference jax-reference/src/pinn/references/burgers.npz
```

The head-to-head sweep is `benchmarks/run_comparison.sh` (expects the
reference repo cloned at `jax-reference/` with its venv installed).

## Tests

```bash
pytest tests/            # CPU; CUDA cases activate automatically when available
```

The suite validates every numerical component against an independent
reference: DCT/IDCT vs `scipy.fft`, sketches vs dense matrix construction,
Jacobians vs row-by-row autograd, the secular solver vs the reference's
80-iteration plain Newton, the eigh-SVD vs `torch.linalg.svd`, PCHIP vs
`scipy.interpolate`, plus end-to-end optimisation and precision-switching
tests.
