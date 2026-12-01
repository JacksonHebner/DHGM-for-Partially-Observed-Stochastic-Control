import math

import numpy as np
import pytest
import scipy.fft as sfft
import torch

from dsgnar.sketch import (SRCT, apply_count_sketch, apply_srct, dct2_ortho,
                           smooth_length,
                           idct2_ortho, lift_srct, make_count_sketch,
                           make_srct)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
TOL = {torch.float32: 2e-5, torch.float64: 5e-13}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("n", [8, 9, 257, 2000, 5125])
def test_dct_matches_scipy(device, dtype, n):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, n))
    xt = torch.tensor(x, dtype=dtype, device=device)

    ours = dct2_ortho(xt).cpu().numpy()
    ref = sfft.dct(x, type=2, norm="ortho", axis=-1)
    assert np.abs(ours - ref).max() < TOL[dtype]

    iours = idct2_ortho(xt).cpu().numpy()
    iref = sfft.idct(x, type=2, norm="ortho", axis=-1)
    assert np.abs(iours - iref).max() < TOL[dtype]

    roundtrip = idct2_ortho(dct2_ortho(xt)).cpu().numpy()
    assert np.abs(roundtrip - x).max() < TOL[dtype]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_srct_lift_is_adjoint(device, dtype):
    torch.manual_seed(0)
    D, s = 517, 200
    gen = torch.Generator(device=device)
    gen.manual_seed(1)
    srct = make_srct(D, s, dtype=dtype, device=device, generator=gen)

    X = torch.randn(7, D, dtype=dtype, device=device)
    Y = torch.randn(7, s, dtype=dtype, device=device)
    lhs = (apply_srct(X, srct) * Y).sum()
    rhs = (X * lift_srct(Y, srct, D)).sum()
    assert torch.allclose(lhs, rhs, rtol=100 * torch.finfo(dtype).eps,
                          atol=100 * torch.finfo(dtype).eps)

    # The SRCT is a restriction of an orthogonal map: apply(lift(y)) == y.
    back = apply_srct(lift_srct(Y, srct, D), srct)
    assert torch.allclose(back, Y, rtol=1e-4 if dtype == torch.float32 else 1e-10,
                          atol=1e-5 if dtype == torch.float32 else 1e-11)


@pytest.mark.parametrize("device", DEVICES)
def test_count_sketch_matches_dense(device):
    torch.manual_seed(0)
    dtype = torch.float64
    n_rows, n_cols, s_res, K = 64, 13, 10, 4
    gen = torch.Generator(device=device)
    gen.manual_seed(2)
    cs = make_count_sketch(n_rows, s_res, K, dtype=dtype, device=device,
                           generator=gen)
    J = torch.randn(n_rows, n_cols, dtype=dtype, device=device)
    r = torch.randn(n_rows, dtype=dtype, device=device)
    B, r_sk = apply_count_sketch(J, r, cs, s_res)

    # Dense C: sum over hashes of signed indicator rows.
    C = torch.zeros(s_res, n_rows, dtype=dtype, device=device)
    for h in range(K):
        C[cs.buckets[h], torch.arange(n_rows, device=device)] += cs.signs[h]
    assert torch.allclose(B, C @ J, atol=1e-12)
    assert torch.allclose(r_sk, C @ r, atol=1e-12)


def test_count_sketch_linearity():
    """C(J₁ + J₂) == C J₁ + C J₂ — the property the accumulation relies on."""
    torch.manual_seed(0)
    dtype = torch.float64
    gen = torch.Generator()
    gen.manual_seed(3)
    cs = make_count_sketch(32, 10, 4, dtype=dtype, device="cpu", generator=gen)
    J1, J2 = torch.randn(2, 32, 5, dtype=dtype)
    r1, r2 = torch.randn(2, 32, dtype=dtype)
    B12, r12 = apply_count_sketch(J1 + J2, r1 + r2, cs, 10)
    B1, s1 = apply_count_sketch(J1, r1, cs, 10)
    B2, s2 = apply_count_sketch(J2, r2, cs, 10)
    assert torch.allclose(B12, B1 + B2, atol=1e-12)
    assert torch.allclose(r12, s1 + s2, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("row_chunk", [64, 7, 1])
def test_srct_row_chunk_bit_identical_at_smooth_length(device, row_chunk):
    """Chunking the column sketch over rows changes no bit — when the
    transform length is one the FFT backend plans the same way at every
    batch size.

    The row index is free in every stage of the SRCT, so in exact arithmetic
    chunking is a no-op.  In practice the DCT is an FFT and the backend
    picks a plan per ``(length, batch)``, so bit-identity is a property of
    the backend, not of the algebra; see the companion test for what happens
    at an awkward length.
    """
    D, s = 1000, 128          # 2³·5³
    assert smooth_length(D) == D
    gen = torch.Generator(device=device).manual_seed(5)
    srct = make_srct(D, s, dtype=torch.float64, device=torch.device(device),
                     generator=gen)
    J = torch.randn(200, D, dtype=torch.float64, device=device, generator=gen)
    assert torch.equal(apply_srct(J, srct), apply_srct(J, srct, row_chunk))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("row_chunk", [64, 7, 1])
def test_srct_row_chunk_matches_to_fft_roundoff(device, row_chunk):
    """At a length the FFT backend does not plan uniformly across batch
    sizes — a prime, say — chunking perturbs the transform at the level of
    its own roundoff, and no further.

    Measured worst cases across chunkings of 200 rows in float64:
    N = 997 gives 2.5e-17 (CPU) / 6.1e-16 (CUDA); N = 36228 = 2²·3·3019,
    the DHGM production parameter count, gives 1.2e-13 on CPU and is
    bit-identical on CUDA.  So the production path is exact, and the
    general guarantee is roundoff-level agreement.
    """
    D, s = 997, 128           # prime: cuFFT/pocketfft fall back to Bluestein
    gen = torch.Generator(device=device).manual_seed(5)
    srct = make_srct(D, s, dtype=torch.float64, device=torch.device(device),
                     generator=gen)
    J = torch.randn(200, D, dtype=torch.float64, device=device, generator=gen)
    a = apply_srct(J, srct)
    b = apply_srct(J, srct, row_chunk)
    assert float((a - b).abs().max() / a.abs().max()) < 1e-12


@pytest.mark.parametrize("device", DEVICES)
def test_srct_padded_is_still_an_exact_adjoint_pair(device):
    """``pad=True`` runs the DCT at a smooth length; ``lift`` must remain the
    exact adjoint of ``apply``, since that is what makes the sketched
    subproblem the correct restriction of the true one."""
    D, s = 997, 128
    gen = torch.Generator(device=device).manual_seed(3)
    srct = make_srct(D, s, dtype=torch.float64, device=torch.device(device),
                     generator=gen, pad=True)
    assert srct.perm.shape[0] == smooth_length(D) == 1000
    assert srct.signs.shape[0] == D
    X = torch.randn(6, D, dtype=torch.float64, device=device, generator=gen)
    Y = torch.randn(6, s, dtype=torch.float64, device=device, generator=gen)
    lhs = (apply_srct(X, srct) * Y).sum()
    rhs = (X * lift_srct(Y, srct, D)).sum()
    assert abs(float(lhs - rhs)) <= 1e-12 * abs(float(lhs))


def test_smooth_length():
    assert smooth_length(4096) == 4096          # already smooth: a no-op
    assert smooth_length(36228) == 36288        # 2²·3·3019 -> 2⁶·3⁴·7
    for n in (1, 2, 3, 97, 997, 4001, 50000):
        m = smooth_length(n)
        assert m >= n
        rem = m
        for p in (2, 3, 5, 7):
            while rem % p == 0:
                rem //= p
        assert rem == 1, (n, m)
