"""Inductor-compiled kernels must produce the same numbers as eager mode.

CUDA-only (compilation is disabled on CPU by default); uses a small model so
tracing+compilation stays fast.
"""

import math

import pytest
import torch

from dsgnar import SIREN, operators as op
from dsgnar.functional import FlatParams, ResidualKernels
from dsgnar.sketch import make_count_sketch, make_srct

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="requires CUDA")


def _pde_residual(u, xt):
    nu = op.scalar_like(0.01, xt)
    s = lambda c: u(c)[0]
    ut = op.grad(s, xt, 1)
    ux = op.grad(s, xt, 0)
    uxx = op.grad2(s, xt, 0)
    return (ut + s(xt) * ux - nu * uxx).reshape(1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_compiled_kernels_match_eager(dtype):
    device = "cuda"
    gen = torch.Generator().manual_seed(0)
    model = SIREN(hidden_dims=(12, 12), n_inputs=2, n_outputs=1,
                  periodic=True, generator=gen).to(device=device, dtype=dtype)
    flat = FlatParams(model)
    theta = flat.flatten()
    D = theta.shape[0]

    pts = (torch.rand(64, 2, dtype=dtype, device=device) * 2 - 1)
    dgen = torch.Generator(device=device)
    dgen.manual_seed(1)
    srct = make_srct(D, 32, dtype=dtype, device=device, generator=dgen)
    cs = make_count_sketch(64, 24, 4, dtype=dtype, device=device,
                           generator=dgen)

    eager = ResidualKernels(flat, _pde_residual, sub_batch_size=4,
                            residual_sketch=24, compile_mode="off")
    comp = ResidualKernels(flat, _pde_residual, sub_batch_size=4,
                           residual_sketch=24, compile_mode="always")

    B_e, rs_e, r_e = eager.sketch(theta, pts, srct, cs)
    B_c, rs_c, r_c = comp.sketch(theta, pts, srct, cs)
    tol = 1e-5 if dtype == torch.float32 else 1e-12
    assert torch.allclose(r_c, r_e, atol=tol, rtol=tol)
    assert torch.allclose(B_c, B_e, atol=tol * 100, rtol=tol * 100)
    assert torch.allclose(rs_c, rs_e, atol=tol * 100, rtol=tol * 100)

    thetas = theta.unsqueeze(0) + 1e-3 * torch.randn(
        5, D, dtype=dtype, device=device)
    ss_e = eager.sumsq(thetas, pts)
    ss_c = comp.sumsq(thetas, pts)
    assert torch.allclose(ss_c, ss_e, rtol=tol * 10)

    # results must be value-correct for *new* inputs through the same
    # compiled graph (no constant baking of theta/points)
    theta2 = theta + 0.05 * torch.randn(D, dtype=dtype, device=device,
                                        generator=None)
    pts2 = (torch.rand(64, 2, dtype=dtype, device=device) * 2 - 1)
    B_e2, rs_e2, r_e2 = eager.sketch(theta2, pts2, srct, cs)
    B_c2, rs_c2, r_c2 = comp.sketch(theta2, pts2, srct, cs)
    assert torch.allclose(r_c2, r_e2, atol=tol, rtol=tol)
    assert torch.allclose(B_c2, B_e2, atol=tol * 100, rtol=tol * 100)
    assert not torch.allclose(B_e2, B_e)   # inputs actually changed
