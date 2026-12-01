"""Integration tests: Jacobian/sketch correctness against dense autograd, and
end-to-end optimisation of a small PINN-style problem on CPU (and CUDA when
available)."""

import math

import numpy as np
import pytest
import torch

from dsgnar import DSGNAR, SIREN, operators as op
from dsgnar.functional import FlatParams, ResidualKernels
from dsgnar.sketch import SRCT, CountSketch, apply_count_sketch, apply_srct, \
    make_count_sketch, make_srct
from dsgnar.subproblem import svd_square

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _model(device, dtype=torch.float64, hidden=(16, 16)):
    gen = torch.Generator().manual_seed(0)
    m = SIREN(hidden_dims=hidden, n_inputs=2, n_outputs=1,
              x_min=-1.0, x_max=1.0, periodic=True, generator=gen)
    return m.to(device=device, dtype=dtype)


def _pde_residual(u, xt):
    """Burgers with ν=0.01, written per the operators module."""
    nu = op.scalar_like(0.01, xt)
    scalar_u = lambda c: u(c)[0]
    uval = scalar_u(xt)
    ut = op.grad(scalar_u, xt, 1)
    ux = op.grad(scalar_u, xt, 0)
    uxx = op.grad2(scalar_u, xt, 0)
    return (ut + uval * ux - nu * uxx).reshape(1)


def _ic_residual(u, row):
    return (u(row[:2])[0] - row[2]).reshape(1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_sketch_matches_dense_jacobian(device, dtype):
    """B and r from the fused kernel must equal CountSketch(SRCT(J_dense))
    with J_dense built row by row from plain autograd."""
    torch.manual_seed(0)
    model = _model(device, dtype)
    flat = FlatParams(model)
    theta = flat.flatten()
    D = theta.shape[0]
    n, s_par, s_res = 16, 24, 12

    pts = (torch.rand(n, 2, generator=torch.Generator().manual_seed(1))
           .to(device=device, dtype=dtype) * 2 - 1)

    gen = torch.Generator(device=device)
    gen.manual_seed(2)
    srct = make_srct(D, s_par, dtype=dtype, device=device, generator=gen)
    cs = make_count_sketch(n, s_res, 4, dtype=dtype, device=device,
                           generator=gen)

    kern = ResidualKernels(flat, _pde_residual, sub_batch_size=4,
                           residual_sketch=s_res, compile_mode="off")
    B, r_sk, r = kern.sketch(theta, pts, srct, cs)

    # dense reference: row-by-row jacobian via torch.func.jacrev
    point = flat.point_fn(_pde_residual)
    J_rows, r_rows = [], []
    for i in range(n):
        J_rows.append(torch.func.jacrev(point, argnums=0)(theta, pts[i]))
        r_rows.append(point(theta, pts[i]))
    J_dense = torch.cat(J_rows, dim=0)
    r_dense = torch.cat(r_rows, dim=0)

    B_ref, r_sk_ref = apply_count_sketch(apply_srct(J_dense, srct), r_dense,
                                         cs, s_res)
    tol = 1e-4 if dtype == torch.float32 else 1e-11
    assert torch.allclose(r, r_dense, atol=tol)
    assert torch.allclose(B, B_ref, atol=tol * 10)
    assert torch.allclose(r_sk, r_sk_ref, atol=tol * 10)


@pytest.mark.parametrize("device", DEVICES)
def test_sumsq_matches_direct(device):
    torch.manual_seed(0)
    dtype = torch.float64
    model = _model(device, dtype)
    flat = FlatParams(model)
    theta = flat.flatten()
    kern = ResidualKernels(flat, _pde_residual, sub_batch_size=4,
                           residual_sketch=8, compile_mode="off")
    pts = torch.rand(32, 2, dtype=dtype, device=device) * 2 - 1
    thetas = theta.unsqueeze(0) + 0.01 * torch.randn(
        5, theta.shape[0], dtype=dtype, device=device)
    ss = kern.sumsq(thetas, pts)
    point = flat.point_fn(_pde_residual)
    for q in range(5):
        direct = sum(point(thetas[q], pts[i]).square().sum()
                     for i in range(32))
        assert torch.allclose(ss[q], direct, rtol=1e-10)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_optimizer_reduces_loss(device, dtype):
    """A short DSGNAR run must reduce the Burgers loss by a large factor."""
    model = _model(device, dtype, hidden=(16, 16, 16))
    gen = torch.Generator().manual_seed(3)
    n_pde, n_ic = 512, 256
    pde_pts = torch.stack([
        torch.rand(n_pde, generator=gen) * 2 - 1,
        torch.rand(n_pde, generator=gen)], dim=1).to(device, dtype)
    x_ic = torch.linspace(-1, 1, n_ic + 1)[:-1]
    ic_pts = torch.stack([x_ic, torch.zeros(n_ic),
                          -torch.sin(math.pi * x_ic)], dim=1).to(device, dtype)

    opt = DSGNAR(model, residual_sketch=128, parameter_sketch=128,
                 batch_size=256, sub_batch_size=4, n_probes=8,
                 compile_mode="off", seed=0)
    conditions = [(_pde_residual, pde_pts), (_ic_residual, ic_pts)]
    weights = [1e-2, 1.0]

    loss0, m0 = opt.step(conditions, weights=weights, target_ratio=0.1)
    losses = [loss0]
    for _ in range(40):
        loss, m = opt.step(conditions, weights=weights, target_ratio=0.1)
        losses.append(loss)

    factor = 5e-3 if dtype == torch.float64 else 3e-2
    assert losses[-1] < losses[0] * factor, losses
    assert all(b <= a * (1 + 1e-9) for a, b in zip(losses, losses[1:])), \
        "loss must be monotonically non-increasing (accept-only-on-decrease)"
    assert np.isfinite(m["rho"])
    # The reported loss and per-condition MSEs must describe the parameters
    # actually left in the model — an accept/rollback path that writes θ and
    # reports the other candidate's objective passes every check above.
    with torch.no_grad():
        direct = [torch.func.vmap(lambda p: fn(model, p))(pts).square().sum()
                  .item() / pts.shape[0] for fn, pts in conditions]
    tol = 1e-13 if dtype == torch.float64 else 1e-6
    for got, want in zip(m["condition_mse"], direct):
        assert abs(got - want) <= tol * abs(want), (got, want)
    obj = 0.5 * sum(w * d for w, d in zip(weights, direct))
    assert abs(losses[-1] - obj) <= tol * obj, (losses[-1], obj)
    # metrics are post-decision: the docstring promises this exact identity
    assert m["radius"] == opt.radius


@pytest.mark.parametrize("device", DEVICES)
def test_rectangular_sketch_runs_on_both_svd_routes(device):
    """``residual_sketch != parameter_sketch`` must work on either route.

    The Jordan–Wielandt route — :func:`svd_square`'s default under CUDA —
    sized its embedding from B's *column* count alone, so a rectangular
    sketch (the JAX reference's own default is 4096×2048) raised on the very
    first step on GPU while running fine on CPU.  Both routes are forced
    explicitly here so the regression bites on whichever device is present.
    """
    B = torch.randn(96, 48, dtype=torch.float64, device=device,
                    generator=torch.Generator(device=device).manual_seed(0))
    for method in ("eigh", "svd"):
        U, S, V = svd_square(B, method=method)
        assert U.shape == (96, 48) and S.shape == (48,) and V.shape == (48, 48)
        assert (S >= 0).all()
        assert torch.allclose((U * S) @ V.T, B, atol=1e-11)

    losses = {}
    for method in ("eigh", "svd"):
        model = _model(device, torch.float64, hidden=(16, 16))
        gen = torch.Generator().manual_seed(3)
        pde_pts = torch.stack([
            torch.rand(384, generator=gen) * 2 - 1,
            torch.rand(384, generator=gen)], dim=1).to(device, torch.float64)
        x_ic = torch.linspace(-1, 1, 193)[:-1]
        ic_pts = torch.stack([x_ic, torch.zeros(192),
                              -torch.sin(math.pi * x_ic)],
                             dim=1).to(device, torch.float64)
        opt = DSGNAR(model, residual_sketch=96, parameter_sketch=48,
                     batch_size=256, sub_batch_size=4, n_probes=8,
                     svd_method=method, compile_mode="off", seed=0)
        conditions = [(_pde_residual, pde_pts), (_ic_residual, ic_pts)]
        losses[method] = [opt.step(conditions, weights=[1e-2, 1.0],
                                   target_ratio=0.1)[0] for _ in range(4)]
        assert all(np.isfinite(l) for l in losses[method]), losses[method]
        assert losses[method][-1] < losses[method][0]

    # Two exact factorisations of the same B drive the same trajectory; a
    # transposed or truncated block would show up here even without a raise.
    assert np.allclose(losses["eigh"], losses["svd"], rtol=1e-9), losses


def test_dtype_switch_mid_run():
    """float32 warm-up then float64 continuation (the paper's hybrid trick)."""
    device = "cpu"
    model = _model(device, torch.float32, hidden=(8, 8))
    gen = torch.Generator().manual_seed(4)
    pde_pts = (torch.rand(64, 2, generator=gen) * 2 - 1).to(device)
    x_ic = torch.linspace(-1, 1, 33)[:-1]
    ic_pts = torch.stack([x_ic, torch.zeros(32),
                          -torch.sin(math.pi * x_ic)], dim=1).to(device)

    opt = DSGNAR(model, residual_sketch=32, parameter_sketch=32,
                 batch_size=64, n_probes=6, compile_mode="off", seed=0)

    conds32 = [(_pde_residual, pde_pts.float()),
               (_ic_residual, ic_pts.float())]
    for _ in range(3):
        loss32, _ = opt.step(conds32, weights=[1e-2, 1.0])

    model.double()
    conds64 = [(_pde_residual, pde_pts.double()),
               (_ic_residual, ic_pts.double())]
    loss64, m = opt.step(conds64, weights=[1e-2, 1.0])
    assert np.isfinite(loss64) and loss64 > 0.0
    assert next(model.parameters()).dtype == torch.float64
    # It is the same objective, continued: an accepted float64 step lowers it
    # and a rejected one returns the pre-step value, which differs from
    # ``loss32`` only by the float32 rounding it was evaluated under.  A
    # restart-on-dtype-change (fresh θ, fresh trust region) would climb here.
    assert loss64 <= loss32 * (1 + 1e-5), (loss32, loss64)


def test_rejects_bad_dtype_points():
    model = _model("cpu", torch.float64, hidden=(8, 8))
    opt = DSGNAR(model, residual_sketch=16, parameter_sketch=16,
                 compile_mode="off")
    pts32 = torch.rand(16, 2, dtype=torch.float32)
    with pytest.raises(ValueError, match="float32"):
        opt.step([(_pde_residual, pts32)])
