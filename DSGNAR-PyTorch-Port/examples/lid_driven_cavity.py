"""Steady lid-driven cavity (Navier–Stokes, Re = 100) with DSGNAR — PyTorch port.

Replicates the configuration of ``examples/ldc.ipynb`` from the JAX
reference (github.com/wephy/physics-informed-neural-networks):

    u·∇u + ∇p − (1/Re)·∇²u = 0,   ∇·u = 0   on Ω = [0, 1]²,

with the moving lid u(x, 1) = 4x(1−x), no-slip elsewhere, v = 0 on all
walls. The network outputs (u, v, p); since only pressure gradients appear,
p is determined up to a constant and left unpinned (paper Example 1 /
Appendix C.7). The steady problem is a single two-pass hybrid-precision
solve.

* SIREN (60, 60, 60, 60) on raw (x, y) coordinates, three outputs
  (11,347 parameters), sketch 4000×4000.
* N_pde = 2¹⁵ with 7/8 bulk + 1/16 near-lid + 1/16 top-corner clustering;
  N_bc = 2¹⁴ on the walls with extra points beside the lid corners — the
  reference notebook's samplers, reproduced exactly.
* The continuity residual is weighted ×2 and the boundary condition padded
  with a zero third component, as in the reference.
* Paper benchmark (Table 1, Navier–Stokes double, sketch 4000): velocity
  rel. L2 1.13e-4 in 402.9 s on an H100 (9,219-parameter network; the
  released notebook uses this slightly larger one).

Run:  python lid_driven_cavity.py [--device cuda] [--seed 0]
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from dsgnar import DSGNAR, SIREN, hybrid_solve, operators as op, warmup

RE = 100.0
N_PDE, N_BC = 2**15, 2**14


# ---------------------------------------------------------------------------
# Residuals
# ---------------------------------------------------------------------------

def pde_residual(model, xy):
    """Momentum-x, momentum-y and (twice) the continuity residual at one
    interior point. One second-order jet per spatial axis of the full
    (u, v, p) output supplies all ten required derivatives."""
    inv_re = op.scalar_like(1.0 / RE, xy)
    two = op.scalar_like(2.0, xy)
    uvp, d_x, d_xx = op.derivatives(model, xy, axis=0, order=2)
    _, d_y, d_yy = op.derivatives(model, xy, axis=1, order=2)
    u, v = uvp[0], uvp[1]
    res_u = (u * d_x[0] + v * d_y[0] + d_x[2]
             - inv_re * (d_xx[0] + d_yy[0]))
    res_v = (u * d_x[1] + v * d_y[1] + d_y[2]
             - inv_re * (d_xx[1] + d_yy[1]))
    res_div = d_x[0] + d_y[1]
    return torch.stack([res_u, res_v, two * res_div])


def bc_residual(model, xy):
    """Wall residual: u matches the (regularised) lid profile on y = 1 and
    vanishes elsewhere; v vanishes everywhere.  Padded with a zero third
    component to mirror the reference implementation."""
    x, y = xy[0], xy[1]
    four = op.scalar_like(4.0, xy)
    one = op.scalar_like(1.0, xy)
    zero = torch.zeros((), dtype=xy.dtype, device=xy.device)
    out = model(xy)
    u_target = torch.where(y >= one - op.scalar_like(1e-9, xy),
                           four * x * (one - x), zero)
    return torch.stack([out[0] - u_target, out[1], zero])


# ---------------------------------------------------------------------------
# Samplers (the reference notebook's corner-aware distributions)
# ---------------------------------------------------------------------------

def sample_pde_points(n, gen, device, dtype):
    """7/8 bulk, 1/16 near the moving lid, 1/16 in the top corners."""
    n_lid, n_corner = n // 16, n // 16
    n_bulk = n - n_lid - n_corner
    U = lambda *shape: torch.rand(*shape, generator=gen, dtype=torch.float64)
    bulk = U(n_bulk, 2)
    lid = torch.stack([U(n_lid), 0.9 + 0.1 * U(n_lid)], dim=1)
    half = n_corner // 2
    s1 = U(half, 2)
    left = torch.stack([0.1 * s1[:, 0] ** 2, 1.0 - 0.1 * s1[:, 1] ** 2], dim=1)
    s2 = U(half, 2)
    right = torch.stack([1.0 - 0.1 * s2[:, 0] ** 2,
                         1.0 - 0.1 * s2[:, 1] ** 2], dim=1)
    pts = torch.cat([bulk, lid, left, right], dim=0)
    return pts.to(device=device, dtype=dtype)


def sample_bc_points(n, gen, device, dtype):
    """Uniform points pinned to random walls, plus extra points on the lid
    beside its corners."""
    n_corner = n // 16
    n_uniform = n - n_corner
    half = n_corner // 2
    U = lambda *shape: torch.rand(*shape, generator=gen, dtype=torch.float64)
    pts = U(n_uniform, 2)
    face_dim = torch.randint(0, 2, (n_uniform,), generator=gen)
    face_val = torch.randint(0, 2, (n_uniform,), generator=gen).double()
    pts[torch.arange(n_uniform), face_dim] = face_val
    left = torch.stack([0.1 * U(half), torch.ones(half, dtype=torch.float64)],
                       dim=1)
    right = torch.stack([1.0 - 0.1 * U(half),
                         torch.ones(half, dtype=torch.float64)], dim=1)
    return torch.cat([pts, left, right], dim=0).to(device=device, dtype=dtype)


# ---------------------------------------------------------------------------
# Error metric
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, ref_path, device):
    z = np.load(ref_path)
    coords, sol = z["coords"], z["solution"]
    c = torch.as_tensor(coords, dtype=torch.float64, device=device)
    pred = model(c).double().cpu().numpy()

    rel = {}
    for i, ch in enumerate(["u", "v"]):
        err = np.sqrt(np.mean((pred[:, i] - sol[:, i]) ** 2))
        rel[ch] = float(err / np.sqrt(np.mean(sol[:, i] ** 2)))
    # velocity field error (both components jointly)
    dv = pred[:, :2] - sol[:, :2]
    rel["vel"] = float(np.sqrt((dv ** 2).sum(1).mean())
                       / np.sqrt((sol[:, :2] ** 2).sum(1).mean()))
    # pressure up to a constant: mean-shift both fields and, as the reference
    # trainer does, exclude the corner singularities (|p̃_ref| ≥ 0.4).  This
    # is the JAX reference's metric verbatim — gauge fitted on the *full*
    # field, error reported on the mask — and it stays that way so the
    # numbers emitted here remain comparable with the reference's.
    r_shift = sol[:, 2] - sol[:, 2].mean()
    p_shift = pred[:, 2] - pred[:, 2].mean()
    mask = np.abs(r_shift) < 0.4
    rel["p"] = float(np.sqrt(np.mean((p_shift[mask] - r_shift[mask]) ** 2))
                     / np.sqrt(np.mean(r_shift[mask] ** 2)))
    # Diagnostic companion, *not* a replacement: the same error with the
    # gauge refitted on the points that survive the mask.  Fitting on the
    # full field lets the excluded corners — exactly where the network is
    # worst — set the constant for points they are not scored on, so a
    # prediction exact everywhere the mask keeps can still report a large
    # rel["p"] if those corners are off (the reference p spans −1.55…8.77).
    # Masked means are the least-squares gauge for the set actually scored.
    r_keep = sol[mask, 2] - sol[mask, 2].mean()
    p_keep = pred[mask, 2] - pred[mask, 2].mean()
    rel["p_masked"] = float(np.sqrt(np.mean((p_keep - r_keep) ** 2))
                            / np.sqrt(np.mean(r_keep ** 2)))
    return rel


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(args):
    device = torch.device(args.device)
    print(f"device: {device}"
          + (f" ({torch.cuda.get_device_name(device)})"
             if device.type == "cuda" else ""))

    gen = torch.Generator().manual_seed(args.seed)
    model = SIREN(hidden_dims=(60, 60, 60, 60), n_inputs=2, n_outputs=3,
                  x_min=0.0, x_max=1.0, periodic=False,
                  time_dependent=False, generator=gen).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"SIREN raw(2)->60x4->3 | {n_params:,} params")

    opt = DSGNAR(
        model,
        residual_sketch=4000,
        parameter_sketch=4000,
        n_hashes=4,
        sub_batch_size=4,
        batch_size=2**12,
        probe_batch_size=args.probe_batch_size or None,
        n_probes=24,
        window_scale=3.0,
        max_radius=1e3,
        initial_radius=1.0,
        compile_mode=args.compile_mode,
        seed=args.seed,
    )

    def make_conditions(dtype):
        return [
            (pde_residual, sample_pde_points(N_PDE, gen, device, dtype)),
            (bc_residual, sample_bc_points(N_BC, gen, device, dtype)),
        ]

    weights = [args.pde_weight, 1.0]
    t_warm = warmup(opt, model, make_conditions, weights)
    print(f"warm-up/compile: {t_warm:.1f}s")

    hist = hybrid_solve(
        opt, model, make_conditions, weights=weights,
        min_radius=args.min_radius, float32_steps=args.float32_steps,
        stage1=args.target_ratio, grace_period=args.grace_period,
        max_steps=args.max_steps,
    )
    t_total = hist["t_compute"]
    print(f"total steps: {len(hist['loss'])} | compute time: {t_total:.2f}s "
          f"| final loss: {hist['loss'][-1]:.3e}")

    if os.path.exists(args.reference):
        model.to(torch.float64)
        rel = evaluate(model, args.reference, device)
        print("relative L2 error vs reference: "
              + "  ".join(f"{k}={v:.3e}" for k, v in rel.items()))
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
                               "references", "ldc.npz")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available()
                   else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pde-weight", type=float, default=1e-2)
    p.add_argument("--target-ratio", type=float, default=0.075)
    p.add_argument("--min-radius", type=float, default=1e-7)
    p.add_argument("--float32-steps", type=int, default=10)
    p.add_argument("--grace-period", type=int, default=80)
    p.add_argument("--probe-batch-size", type=int, default=0,
                   help="0 = evaluate probes in one call per condition")
    p.add_argument("--compile-mode", default="auto",
                   choices=["auto", "always", "off"])
    p.add_argument("--reference", default=os.path.normpath(default_ref))
    p.add_argument("--output", default=None)
    p.add_argument("--max-steps", type=int, default=0)
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
