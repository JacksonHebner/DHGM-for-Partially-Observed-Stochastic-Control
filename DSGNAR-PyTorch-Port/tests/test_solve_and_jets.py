"""Tests for the derivative-jet helper and the solve/march drivers."""

import math

import numpy as np
import pytest
import torch

from dsgnar import DSGNAR, SIREN, hybrid_solve, march, warmup, operators as op


def test_derivatives_matches_individual_ops():
    torch.manual_seed(0)
    c = torch.randn(2, dtype=torch.float64)

    def f(x):
        return torch.sin(x[0] * x[0]) * torch.cos(x[1]) + x[0] ** 3

    vals = op.derivatives(f, c, axis=0, order=3)
    assert len(vals) == 4
    assert torch.allclose(vals[0], f(c))
    assert torch.allclose(vals[1], op.grad(f, c, 0), rtol=1e-12)
    assert torch.allclose(vals[2], op.grad2(f, c, 0), rtol=1e-12)
    assert torch.allclose(vals[3], op.grad_n(f, c, 0, 3), rtol=1e-12)


def test_derivatives_vector_valued():
    c = torch.tensor([0.3, -0.7], dtype=torch.float64)

    def f(x):
        return torch.stack([x[0] ** 2 * x[1], torch.exp(x[0]), x[1]])

    val, d1, d2 = op.derivatives(f, c, axis=0, order=2)
    assert val.shape == (3,)
    expect_d1 = torch.tensor([2 * 0.3 * -0.7, math.exp(0.3), 0.0],
                             dtype=torch.float64)
    expect_d2 = torch.tensor([2 * -0.7, math.exp(0.3), 0.0],
                             dtype=torch.float64)
    assert torch.allclose(d1, expect_d1, rtol=1e-12)
    assert torch.allclose(d2, expect_d2, rtol=1e-12)


def test_derivatives_under_vmap():
    cs = torch.randn(8, 2, dtype=torch.float64)

    def f(x):
        return (x[0] ** 3 + x[1]).reshape(())

    def per_point(c):
        _, d1, d2 = op.derivatives(f, c, axis=0, order=2)
        return torch.stack([d1, d2])

    out = torch.func.vmap(per_point)(cs)
    assert torch.allclose(out[:, 0], 3 * cs[:, 0] ** 2)
    assert torch.allclose(out[:, 1], 6 * cs[:, 0])


def _burgers_setup(device="cpu"):
    gen = torch.Generator().manual_seed(0)
    model = SIREN(hidden_dims=(12, 12), n_inputs=2, n_outputs=1,
                  periodic=True, generator=gen).to(device)
    opt = DSGNAR(model, residual_sketch=48, parameter_sketch=48,
                 batch_size=128, n_probes=6, compile_mode="off", seed=0)

    def pde(u, xt):
        nu = op.scalar_like(0.01, xt)
        s = lambda c: u(c)[0]
        uval, ux, uxx = op.derivatives(s, xt, axis=0, order=2)
        ut = op.grad(s, xt, 1)
        return (ut + uval * ux - nu * uxx).reshape(1)

    def ic(u, row):
        return (u(row[:2])[0] - row[2]).reshape(1)

    return model, opt, gen, pde, ic


def test_hybrid_solve_smoke():
    model, opt, gen, pde, ic = _burgers_setup()

    def make_conditions(dtype):
        pts = (torch.rand(128, 2, generator=gen) * 2 - 1).to(dtype=dtype)
        x = torch.linspace(-1, 1, 65, dtype=torch.float64)[:-1]
        rows = torch.stack([x, torch.zeros(64, dtype=torch.float64),
                            -torch.sin(math.pi * x)], dim=1).to(dtype=dtype)
        return [(pde, pts), (ic, rows)]

    t = warmup(opt, model, make_conditions, [1e-2, 1.0], steps=1)
    assert t > 0 and opt.radius == 1.0

    hist = hybrid_solve(opt, model, make_conditions, weights=[1e-2, 1.0],
                        float32_steps=3, max_steps=8, min_radius=1e-9,
                        log=None)
    assert len(hist["loss"]) == 3 + 8
    assert hist["loss"][-1] < hist["loss"][0]
    assert hist["t_compute"] > 0
    assert next(model.parameters()).dtype == torch.float64
    # weights were adapted and renormalised to mean one
    assert abs(sum(hist["final_weights"]) / 2 - 1.0) < 1e-9


def test_march_chains_slabs():
    model, opt, gen, pde, ic = _burgers_setup()
    calls = []

    def model_factory():
        return SIREN(hidden_dims=(12, 12), n_inputs=2, n_outputs=1,
                     periodic=True, generator=gen)

    def make_conditions(dtype, t0, t1, prev):
        calls.append((t0, t1, prev is not None))
        pts = torch.stack([
            torch.rand(128, generator=gen) * 2 - 1,
            torch.rand(128, generator=gen) * (t1 - t0) + t0], dim=1
        ).to(dtype=dtype)
        x = torch.linspace(-1, 1, 65, dtype=torch.float64)[:-1]
        if prev is None:
            tgt = -torch.sin(math.pi * x)
        else:
            with torch.no_grad():
                c = torch.stack([x, torch.full_like(x, t0)], dim=1)
                tgt = prev(c)[:, 0]
        rows = torch.stack([x, torch.full_like(x, t0), tgt], dim=1
                           ).to(dtype=dtype)
        return [(pde, pts), (ic, rows)]

    theta_before = torch.cat([p.detach().flatten() for p in model.parameters()])
    slab_models, hist = march(
        opt, model, model_factory, [(0.0, 0.5), (0.5, 1.0)], make_conditions,
        weights=[1e-2, 1.0], float32_steps=2, max_steps=4, min_radius=1e-12,
        log=None)

    assert len(slab_models) == 2
    assert slab_models[0][0] == 0.0 and slab_models[1][1] == 1.0
    # second slab must have received the first slab's snapshot as IC source
    assert any(t0 == 0.5 and used_prev for t0, _, used_prev in calls)
    # snapshots are frozen float64 models
    for _, _, m in slab_models:
        p = next(m.parameters())
        assert p.dtype == torch.float64 and not p.requires_grad
    # 2 slabs x (2 float32 + 4 float64) steps recorded
    assert len(hist["loss"]) == 2 * (2 + 4)
    # optimiser state was reset between slabs
    assert opt._st["n_iter"] == 6
    # the live model must have moved off its starting parameters, and each
    # snapshot must hold its own slab's state rather than alias the live one
    theta_after = torch.cat([p.detach().flatten() for p in model.parameters()])
    moved = (theta_after.double() - theta_before.double()).norm()
    assert moved > 1e-3 * theta_before.double().norm()
    s0, s1 = (torch.cat([p.flatten() for p in m.parameters()]).double()
              for _, _, m in slab_models)
    assert (s1 - s0).norm() > 1e-3 * s0.norm()
