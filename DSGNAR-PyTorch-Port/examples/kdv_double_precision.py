"""Korteweg–de Vries equation in double precision with DSGNAR — PyTorch port.

Replicates the configuration of ``examples/kdv.ipynb`` from the JAX
reference (github.com/wephy/physics-informed-neural-networks):

    u_t + η·u·u_x + μ²·u_xxx = 0,   (x, t) ∈ (−1, 1) × (0, 1],
    η = 1, μ = 0.022,  u(x, 0) = cos(πx),  periodic in x.

A dispersive third-order problem, solved by **time marching** (paper §4.4)
over four slabs of Δt = 0.25: each slab trains a fresh two-pass
(float32 warm-up → float64) solve, using the previous slab's network as its
initial condition, with the parameters perturbed by 0.01× a freshly
initialised network between slabs.

* SIREN (60, 60, 60, 60) with periodic embedding (11,285 parameters),
  sketch 4000×4000, N_pde = 2¹⁵ uniform per slab, N_ic = 2¹⁴ linearly
  spaced, PDE weight initialised to 1e-4.
* Paper benchmark (Table 1, KdV double): rel. L2 8.24e-11 in 1,209.7 s on
  an H100.

Run:  python kdv_double_precision.py [--device cuda] [--seed 0]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from dsgnar import DSGNAR, SIREN, march, operators as op, warmup

X_MIN, X_MAX, T_MAX = -1.0, 1.0, 1.0
ETA, MU = 1.0, 0.022
N_PDE, N_IC = 2**15, 2**14


def pde_residual(u, xt):
    """KdV residual at one collocation point ``xt = [x, t]``."""
    eta = op.scalar_like(ETA, xt)
    mu2 = op.scalar_like(MU * MU, xt)
    s = lambda c: u(c)[0]
    uval, ux, uxx, uxxx = op.derivatives(s, xt, axis=0, order=3)
    ut = op.grad(s, xt, 1)
    return (ut + eta * uval * ux + mu2 * uxxx).reshape(1)


def ic_residual(u, row):
    """Initial-condition residual; ``row = [x, t0, u_target]``."""
    return (u(row[:2])[0] - row[2]).reshape(1)


def sample_pde_points(n, t0, t1, gen, device, dtype):
    x = torch.rand(n, generator=gen, dtype=torch.float64) * (X_MAX - X_MIN) + X_MIN
    t = torch.rand(n, generator=gen, dtype=torch.float64) * (t1 - t0) + t0
    return torch.stack([x, t], dim=1).to(device=device, dtype=dtype)


@torch.no_grad()
def ic_points(n, t0, prev_model, device, dtype):
    """IC rows [x, t0, target]: analytic cos(πx) on the first slab, the
    previous slab's model afterwards."""
    x = torch.linspace(X_MIN, X_MAX, n + 1, dtype=torch.float64)[:-1]
    t = torch.full_like(x, t0)
    if prev_model is None:
        target = torch.cos(math.pi * x)
    else:
        dev = next(prev_model.parameters()).device
        coords = torch.stack([x, t], dim=1).to(device=dev)
        target = prev_model(coords)[:, 0].cpu()
    return torch.stack([x, t, target], dim=1).to(device=device, dtype=dtype)


def load_reference(path):
    z = np.load(path)
    coords = z["coords"]
    sol = z["solution"].reshape(len(coords), -1)
    return coords, sol


@torch.no_grad()
def stitched_relative_l2(slab_models, coords, solution, device, batch=65536):
    """Evaluate each slab's frozen model on its own time range and compute
    the relative L2 error over the full space-time reference grid."""
    t = coords[:, -1]
    pred = np.full((len(coords), 1), np.nan)
    for i, (t0, t1, m) in enumerate(slab_models):
        last = i == len(slab_models) - 1
        mask = (t >= t0) & ((t <= t1) if last else (t < t1))
        idx = np.nonzero(mask)[0]
        for j in range(0, len(idx), batch):
            sel = idx[j:j + batch]
            c = torch.as_tensor(coords[sel], dtype=torch.float64,
                                device=device)
            pred[sel] = m(c).double().cpu().numpy()
    err = np.sqrt(np.nanmean((pred - solution) ** 2))
    ref = np.sqrt(np.mean(solution ** 2))
    return float(err / (ref + 1e-17))


def train(args):
    device = torch.device(args.device)
    print(f"device: {device}"
          + (f" ({torch.cuda.get_device_name(device)})"
             if device.type == "cuda" else ""))

    gen = torch.Generator().manual_seed(args.seed)

    def model_factory():
        return SIREN(hidden_dims=(60, 60, 60, 60), n_inputs=2, n_outputs=1,
                     x_min=X_MIN, x_max=X_MAX, periodic=True,
                     time_dependent=True, generator=gen).to(device)

    model = model_factory()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"SIREN periodic embed(3)->60x4->1 | {n_params:,} params")

    opt = DSGNAR(
        model,
        residual_sketch=4000,
        parameter_sketch=4000,
        n_hashes=4,
        sub_batch_size=4,
        batch_size=2**14,
        probe_batch_size=None,
        n_probes=24,
        window_scale=3.0,
        max_radius=1e3,
        initial_radius=1.0,
        compile_mode=args.compile_mode,
        seed=args.seed,
    )

    # Slabs exactly as the reference: dt is nudged by 1e-7 so the final slab
    # is never empty, then clipped to t_max.
    dt = args.dt + 1e-7
    slabs, t = [], 0.0
    while t < T_MAX:
        slabs.append((t, min(t + dt, T_MAX)))
        t += dt
    print(f"slabs: {len(slabs)} (dt={args.dt})")

    weights = [args.pde_weight, 1.0]

    def make_conditions(dtype, t0, t1, prev_model):
        return [
            (pde_residual, sample_pde_points(N_PDE, t0, t1, gen, device, dtype)),
            (ic_residual, ic_points(N_IC, t0, prev_model, device, dtype)),
        ]

    t_warm = warmup(opt, model,
                    lambda dtype: make_conditions(dtype, *slabs[0], None),
                    weights)
    print(f"warm-up/compile: {t_warm:.1f}s")

    slab_models, hist = march(
        opt, model, model_factory, slabs, make_conditions,
        weights=weights, perturb=0.01,
        min_radius=args.min_radius, float32_steps=args.float32_steps,
        stage1=args.target_ratio, grace_period=args.grace_period,
        max_steps=args.max_steps,
    )
    t_total = hist["t_compute"]
    print(f"total steps: {len(hist['loss'])} | compute time: {t_total:.2f}s "
          f"| final slab loss: {hist['loss'][-1]:.3e}")

    if os.path.exists(args.reference):
        coords, solution = load_reference(args.reference)
        rel = stitched_relative_l2(slab_models, coords, solution, device)
        print(f"relative L2 error vs reference: {rel:.3e}")
    else:
        rel = None
        print(f"reference file not found at {args.reference}")

    if args.output:
        out = dict(rel_l2=rel, wall_time=t_total,
                   n_steps=len(hist["loss"]), loss_hist=hist["loss"],
                   lambda_hist=hist["lam"], radius_hist=hist["radius"],
                   rho_hist=hist["rho"], step_times=hist["step_time"],
                   seed=args.seed)
        with open(args.output, "w") as f:
            json.dump(out, f, default=float)
        print(f"history written to {args.output}")
    return rel, t_total


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    default_ref = os.path.join(here, "..", "jax-reference", "src", "pinn",
                               "references", "kdv.npz")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available()
                   else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dt", type=float, default=0.25)
    p.add_argument("--pde-weight", type=float, default=1e-4)
    p.add_argument("--target-ratio", type=float, default=0.075)
    p.add_argument("--min-radius", type=float, default=1e-7)
    p.add_argument("--float32-steps", type=int, default=10)
    p.add_argument("--grace-period", type=int, default=80)
    p.add_argument("--compile-mode", default="auto",
                   choices=["auto", "always", "off"])
    p.add_argument("--reference", default=os.path.normpath(default_ref))
    p.add_argument("--output", default=None)
    p.add_argument("--max-steps", type=int, default=0,
                   help="debug: cap float64 steps per slab")
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
