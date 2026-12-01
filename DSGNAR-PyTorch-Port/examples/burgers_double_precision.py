"""Burgers' equation in double precision with DSGNAR — PyTorch port.

Replicates the configuration of ``examples/burgers_double_precision.ipynb``
from the JAX reference (github.com/wephy/physics-informed-neural-networks):

    u_t + u·u_x − ν·u_xx = 0,   (x, t) ∈ (−1, 1) × (0, 1],   ν = 0.01,
    u(x, 0) = −sin(πx),          periodic in x (hard-constrained embedding)

* SIREN (40, 40, 40, 40) with periodic [cos 2πx̃, sin 2πx̃, t] embedding
  (5,125 parameters), sketch sizes 2000×2000, N_pde = 2¹⁵ uniform points,
  N_ic = 2¹⁴ linearly spaced points.
* Two-pass hybrid precision (paper §4.2): the first 10 iterations run in
  float32 to stabilise the raw initialisation, then training continues in
  float64 until the trust-region radius falls below Δ_min = 1e-7.
  (The JAX trainer stops at ``radius < 10·min_radius`` with
  ``min_radius = 1e-8``; we fold the factor 10 into Δ_min directly.)
* Adaptive condition weights (Algorithm 4, α = 0.05, PDE weight initialised
  to 1e-2) and automatic two-stage target-ratio escalation 0.075 → 0.5
  (Algorithm 5, window 30, grace period 80).

Like the JAX notebook, a short warm-up phase first triggers all JIT
compilation (TorchInductor here, XLA there); its wall time is excluded from
the reported solve time and its four optimisation steps are kept, mirroring
the reference trainer.

Expected result (NVIDIA H100 NVL; the JAX reference on the same machine
reaches 2.7e-12–2.4e-11 in 70–74 s): relative L2 error ~1e-12 to 1e-11 in
roughly 50–60 s of compute, ~250 iterations at ~0.22 s per float64 step.

Run:  python burgers_double_precision.py [--device cuda] [--seed 0]
      [--reference /path/to/burgers.npz]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from dsgnar import DSGNAR, SIREN, TargetRatioController, has_passed_minimum, \
    operators as op, update_weights

# ---------------------------------------------------------------------------
# Problem definition
# ---------------------------------------------------------------------------

X_MIN, X_MAX, T_MAX = -1.0, 1.0, 1.0
NU = 0.01
N_PDE, N_IC = 2**15, 2**14


def pde_residual(u, xt):
    """Viscous Burgers residual at one collocation point ``xt = [x, t]``."""
    nu = op.scalar_like(NU, xt)
    s = lambda c: u(c)[0]
    uval = s(xt)
    ut = op.grad(s, xt, 1)
    ux = op.grad(s, xt, 0)
    uxx = op.grad2(s, xt, 0)
    return (ut + uval * ux - nu * uxx).reshape(1)


def ic_residual(u, row):
    """Initial-condition residual; ``row = [x, t0, u_target]``."""
    return (u(row[:2])[0] - row[2]).reshape(1)


def sample_pde_points(n, gen, device, dtype):
    x = torch.rand(n, generator=gen, dtype=torch.float64) * (X_MAX - X_MIN) + X_MIN
    t = torch.rand(n, generator=gen, dtype=torch.float64) * T_MAX
    return torch.stack([x, t], dim=1).to(device=device, dtype=dtype)


def ic_points(n, device, dtype):
    x = torch.linspace(X_MIN, X_MAX, n + 1, dtype=torch.float64)[:-1]
    t = torch.zeros(n, dtype=torch.float64)
    target = -torch.sin(math.pi * x)
    return torch.stack([x, t, target], dim=1).to(device=device, dtype=dtype)


# ---------------------------------------------------------------------------
# Reference solution / error metric
# ---------------------------------------------------------------------------

def load_reference(path):
    z = np.load(path)
    return z["coords"], z["solution"].reshape(len(z["coords"]), -1)


@torch.no_grad()
def relative_l2(model, coords, solution, device, batch=65536):
    dtype = next(model.parameters()).dtype
    preds = []
    for i in range(0, len(coords), batch):
        c = torch.as_tensor(coords[i:i + batch], dtype=dtype, device=device)
        preds.append(model(c).double().cpu().numpy())
    pred = np.concatenate(preds, axis=0)
    err = np.sqrt(np.mean((pred - solution) ** 2))
    ref = np.sqrt(np.mean(solution ** 2))
    return float(err / (ref + 1e-17))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def make_conditions(gen, device, dtype):
    return [
        (pde_residual, sample_pde_points(N_PDE, gen, device, dtype)),
        (ic_residual, ic_points(N_IC, device, dtype)),
    ]


def run_pass(opt, model, gen, device, dtype, *, weights, controller,
             float32_pass, args, hist, timed=True):
    """One precision pass, mirroring the JAX trainer64 loop."""
    model.to(dtype=dtype)
    conditions = make_conditions(gen, device, dtype)

    lambda_history: list[float] = []
    t_pass, steps = 0.0, 0
    while True:
        t0 = time.perf_counter()
        loss, m = opt.step(conditions, weights=weights,
                           target_ratio=controller.target)
        dt = time.perf_counter() - t0
        t_pass += dt
        steps += 1

        # Snapshot before the update: the weights the step was actually taken
        # with belong in this step's history slot.  Logging after the update
        # records the *next* step's weights, so the configured initial pair
        # never appears and the curve leads the reference's by one iteration.
        w_used = list(weights)
        weights[:] = update_weights(m["condition_mse"], weights, alpha=0.05)
        lambda_history.append(m["lam"])
        if timed:
            hist["loss"].append(loss)
            hist["lam"].append(m["lam"])
            hist["radius"].append(opt.radius)
            hist["rho"].append(m["rho"])
            hist["step_time"].append(dt)
            hist["weights"].append(w_used)
            if len(hist["loss"]) % 10 == 1:
                hist.setdefault("probes", []).append(
                    dict(step=len(hist["loss"]) - 1,
                         radii=[float(x) for x in m["probe_radii"]],
                         rhos=[float(x) for x in m["probe_rhos"]],
                         lams=[float(x) for x in m["probe_lams"]]))

        if float32_pass:
            if steps >= args.float32_steps:
                return t_pass, steps, "float32 step limit"
            if opt.radius < 0.1:
                return t_pass, steps, "radius below 0.1"
            if len(lambda_history) > args.grace_period and \
                    has_passed_minimum(lambda_history, window_size=30):
                return t_pass, steps, "float32 lambda plateau"
        else:
            controller.update(m["lam"])
            if opt.radius < args.min_radius:
                return t_pass, steps, "radius below threshold"
            if args.max_steps and steps >= args.max_steps:
                return t_pass, steps, "debug step limit"


def train(args):
    device = torch.device(args.device)
    print(f"device: {device}"
          + (f" ({torch.cuda.get_device_name(device)})"
             if device.type == "cuda" else ""))

    gen_cpu = torch.Generator().manual_seed(args.seed)

    def fresh_model():
        return SIREN(hidden_dims=(40, 40, 40, 40), n_inputs=2, n_outputs=1,
                     x_min=X_MIN, x_max=X_MAX, periodic=True,
                     time_dependent=True, generator=gen_cpu).to(device)

    model = fresh_model()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"SIREN periodic embed(3)->40->40->40->40->1 | {n_params:,} params")

    opt = DSGNAR(
        model,
        residual_sketch=2000,
        parameter_sketch=2000,
        n_hashes=4,
        sub_batch_size=4,
        batch_size=2**13,
        probe_batch_size=None,     # evaluate each condition in one fused call
        n_probes=24,
        window_scale=3.0,
        max_radius=1e3,
        initial_radius=1.0,
        newton_iters=args.newton_iters,
        svd_method=args.svd_method,
        compile_mode=args.compile_mode,
        seed=args.seed,
    )

    single = args.precision == "single"
    final_dtype = torch.float32 if single else torch.float64
    hybrid = args.hybrid and not single
    if single and args.min_radius < 1e-4:
        args.min_radius = 1e-3   # trainer32 default: 10 x min_radius (1e-4)

    # ── Warm-up: trigger all compilation, as pinn.precompile64 does ──────
    # Mirrors the JAX dry run: 2 steps per precision on the real model; the
    # parameter progress is kept, optimiser state and weights are then reset.
    t0 = time.perf_counter()
    warm_weights = [args.pde_weight, 1.0]
    for dtype in ((torch.float32, final_dtype) if hybrid else (final_dtype,)):
        model.to(dtype=dtype)
        conds = make_conditions(gen_cpu, device, dtype)
        for _ in range(2):
            opt.step(conds, weights=warm_weights, target_ratio=0.075)
    print(f"warm-up/compile: {time.perf_counter() - t0:.1f}s")

    opt.state[opt._flat._params[0]].update(
        radius=1.0, rho=1.0, lam=1.0, n_iter=0)

    # ── Timed solve ───────────────────────────────────────────────────────
    hist = {k: [] for k in ["loss", "lam", "radius", "rho", "step_time",
                            "weights"]}
    weights = [args.pde_weight, 1.0]
    controller = TargetRatioController(args.target_ratio, 0.5,
                                       window_size=30,
                                       grace_period=args.grace_period)
    t_total = 0.0

    if hybrid:
        t32, n32, why = run_pass(opt, model, gen_cpu, device, torch.float32,
                                 weights=weights, controller=controller,
                                 float32_pass=True, args=args, hist=hist)
        t_total += t32
        print(f"pass 1/2 (float32): {n32} steps in {t32:.1f}s — {why}")

    t64, n64, why = run_pass(opt, model, gen_cpu, device, final_dtype,
                             weights=weights, controller=controller,
                             float32_pass=False, args=args, hist=hist)
    t_total += t64
    label = "pass 2/2 (float64)" if hybrid else f"single pass ({args.precision})"
    print(f"{label}: {n64} steps in {t64:.1f}s — {why}")
    print(f"total steps: {len(hist['loss'])} | compute time: {t_total:.2f}s "
          f"| final loss: {hist['loss'][-1]:.3e}")

    # ── Error against the pseudo-spectral reference ───────────────────────
    if os.path.exists(args.reference):
        coords, solution = load_reference(args.reference)
        rel = relative_l2(model, coords, solution, device)
        print(f"relative L2 error vs reference: {rel:.3e}")
    else:
        rel = None
        print(f"reference file not found at {args.reference}; skipping "
              "error evaluation")

    if args.output:
        out = dict(rel_l2=rel, wall_time=t_total, n_steps=len(hist["loss"]),
                   loss_hist=hist["loss"], lambda_hist=hist["lam"],
                   radius_hist=hist["radius"], rho_hist=hist["rho"],
                   step_times=hist["step_time"], weight_hist=hist["weights"],
                   probes=hist.get("probes", []), seed=args.seed)
        with open(args.output, "w") as f:
            json.dump(out, f, default=float)
        print(f"history written to {args.output}")

    return rel, t_total, model


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    default_ref = os.path.join(here, "..", "jax-reference", "src", "pinn",
                               "references", "burgers.npz")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available()
                   else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--precision", default="double",
                   choices=["double", "single"],
                   help="'single' runs one float32 pass with Δ_min=1e-3 "
                        "(the trainer32 recipe)")
    p.add_argument("--pde-weight", type=float, default=1e-2)
    p.add_argument("--target-ratio", type=float, default=0.075)
    p.add_argument("--min-radius", type=float, default=1e-7,
                   help="convergence tolerance Δ_min (equals the JAX "
                        "trainer's 10·min_radius)")
    p.add_argument("--float32-steps", type=int, default=10)
    p.add_argument("--grace-period", type=int, default=80)
    p.add_argument("--newton-iters", type=int, default=25)
    p.add_argument("--svd-method", default="auto",
                   choices=["auto", "eigh", "svd"])
    p.add_argument("--compile-mode", default="auto",
                   choices=["auto", "always", "off"])
    p.add_argument("--no-hybrid", dest="hybrid", action="store_false",
                   help="skip the float32 warm-up pass (not recommended)")
    p.add_argument("--reference", default=os.path.normpath(default_ref))
    p.add_argument("--output", default=None, help="write history JSON here")
    p.add_argument("--max-steps", type=int, default=0,
                   help="debug: cap float64 steps (0 = run to convergence)")
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
