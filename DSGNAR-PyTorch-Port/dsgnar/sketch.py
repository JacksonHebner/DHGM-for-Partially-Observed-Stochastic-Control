"""Sketching primitives: SRCT (right/column sketch) and CountSketch (rows).

The doubly-sketched Jacobian is ``B = C · J · Ω S`` where

* ``Ω S`` is a subsampled randomised cosine transform (SRCT): a random sign
  flip ``D``, a random permutation ``Π``, an orthonormal DCT-II ``F`` and a
  random column restriction ``S``.  Because all factors are orthogonal (up to
  the restriction), the exact adjoint is used to lift steps from the sketched
  parameter space back to the full space.
* ``C`` is a CountSketch: each Jacobian row is hashed into one of
  ``residual_sketch`` buckets with a random sign, repeated over ``n_hashes``
  independent hash functions and scaled by ``1/sqrt(n_hashes)``.

The DCT is implemented with :mod:`torch.fft` (Makhoul's single-FFT method),
works for any length, and matches ``scipy.fft.dct(type=2, norm="ortho")`` to
machine precision in both float32 and float64, on CPU and CUDA.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor

__all__ = ["dct2_ortho", "idct2_ortho", "SRCT", "make_srct", "apply_srct",
           "lift_srct", "CountSketch", "make_count_sketch",
           "apply_count_sketch"]


# ---------------------------------------------------------------------------
# When a freshly built constant may be kept
# ---------------------------------------------------------------------------

def _materialised(*ts: Tensor) -> bool:
    """True when ``ts`` are ordinary tensors of a real, untransformed run —
    i.e. when it is safe to keep them past the end of the present call.

    Four ways a freshly built tensor can fail to be a value one may cache:

    * a FakeTensor or other subclass, produced under a shapes-only mode:
      caught by ``type(t) is Tensor``, which admits nothing but the base
      class;
    * an ordinary Tensor that is nevertheless wired into a live FX graph,
      which is what ``make_fx(..., tracing_mode="real")`` produces — and
      :mod:`dsgnar.functional` traces exactly these kernels before handing
      them to TorchInductor.  Caught by the proxy-mode probe;
    * a functorch ``TensorWrapper``.  This is the subtle one: ``vmap`` and
      ``jacrev`` wrap at the C++ dispatcher, so ``type()`` still says
      ``Tensor`` and there is no Python subclass to test — but the wrapper
      is bound to an interpreter level and becomes an invalid handle the
      moment that level pops ("bad optional access" at the next use).  The
      residual kernels of :mod:`dsgnar.functional` run under
      ``vmap(jacrev(...))`` and :class:`dsgnar.nn.PeriodicEmbedding` builds
      its constants down inside them, so this case is reached constantly.
      Caught by ``maybe_get_level``.  (Plain ``vmap`` is not a problem: a
      factory op under it produces an unbatched, unwrapped tensor, which
      reports level −1 and is a genuine constant.)
    * an *inference tensor*, built under ``torch.inference_mode()``.  Its
      value is perfectly good, but the tensor carries no version counter,
      so autograd refuses to save it for backward: caching one here
      poisons every later grad-recording call with "Inference tensors
      cannot be saved for backward".  Caught by ``is_inference``.

    Failing the test costs one recomputation — exactly what the code did
    unconditionally before — so a false negative is free and a false
    positive is fatal.  When in doubt, say no.
    """
    if not all(type(t) is Tensor for t in ts):
        return False
    if any(t.is_inference() for t in ts):
        return False
    try:
        from torch._C import _functorch
        from torch.fx.experimental.proxy_tensor import get_proxy_mode
    except ImportError:                    # pragma: no cover - defensive
        return False
    if any(_functorch.maybe_get_level(t) != -1 for t in ts):
        return False
    return get_proxy_mode() is None


# ---------------------------------------------------------------------------
# Orthonormal DCT-II and its inverse, along the last dimension
# ---------------------------------------------------------------------------

# Twiddle factors and orthonormal scaling depend on nothing but the transform
# length, the dtype and the device, yet the forward DCT runs inside the sketch
# kernel on every optimiser step and the inverse runs (eagerly, twice) on every
# step's lift.  Rebuilding an ``arange`` + ``polar`` + ``full`` + item-assign
# each time is four kernel launches and a blocking host→device copy of pure
# overhead — 2.5–3.8× the whole inverse transform at (24, 36097) and (1, 36097)
# float64 on an H100.  So memoise them; entries are N-vectors and a run touches
# one or two keys.  Purely an allocation saving: the values are identical, and
# the transforms remain bit-for-bit what they were.
_DCT_CONSTS: dict[tuple, tuple[Tensor, Tensor]] = {}


def _dct_consts(N: int, dtype: torch.dtype, device: torch.device,
                inverse: bool) -> tuple[Tensor, Tensor]:
    """Cached ``(phase, scale)`` for a length-``N`` orthonormal DCT-II/III.

    The scaling vector absorbs the transform's leading factor — the ``2.0``
    of the forward direction, the ``0.5`` of the inverse — which saves a
    full-tensor pass over the (n_rows × N) transform output.  Both factors
    are exact powers of two, so folding them changes no bit: rounding
    commutes with scaling by a power of two, hence ``fl(2/√(2N)) =
    2·fl(1/√(2N))`` and ``(2X)·s`` and ``X·(2s)`` are the same float.
    """
    key = (N, dtype, device, inverse)
    got = _DCT_CONSTS.get(key)
    if got is not None:
        return got
    k = torch.arange(N, device=device, dtype=dtype)
    w = math.pi / (2 * N)
    phase = torch.polar(torch.ones_like(k), k * (w if inverse else -w))
    if inverse:
        scale = torch.full((N,), 0.5 * math.sqrt(2 * N), device=device,
                           dtype=dtype)
        scale[0] = 0.5 * math.sqrt(4 * N)
    else:
        scale = torch.full((N,), 2.0 / math.sqrt(2 * N), device=device,
                           dtype=dtype)
        scale[0] = 2.0 / math.sqrt(4 * N)
    if _materialised(phase, scale):
        _DCT_CONSTS[key] = (phase, scale)
    return phase, scale


def dct2_ortho(x: Tensor) -> Tensor:
    """DCT-II with ``norm="ortho"`` along the last dimension (any length)."""
    N = x.shape[-1]
    # Makhoul reordering: even entries ascending, then odd entries descending.
    v = torch.cat([x[..., 0:N:2], x[..., 1:N:2].flip(-1)], dim=-1)
    V = torch.fft.fft(v, dim=-1)
    phase, scale = _dct_consts(N, x.dtype, x.device, False)
    return (V * phase).real * scale


def idct2_ortho(X: Tensor) -> Tensor:
    """Inverse of :func:`dct2_ortho` (orthonormal DCT-III)."""
    N = X.shape[-1]
    half = (N + 1) // 2
    phase, scale = _dct_consts(N, X.dtype, X.device, True)
    Xs = X * scale
    # Rebuild the complex FFT of the reordered sequence: V_k = (X_k - i X_{N-k}) e^{iπk/2N}
    Xflip = torch.cat([torch.zeros_like(Xs[..., :1]), Xs[..., 1:].flip(-1)],
                      dim=-1)
    V = torch.complex(Xs, -Xflip) * phase
    v = torch.fft.ifft(V, dim=-1).real
    out = torch.empty_like(v)
    out[..., 0:N:2] = v[..., :half]
    out[..., 1:N:2] = v[..., half:].flip(-1)
    return out


# ---------------------------------------------------------------------------
# SRCT
# ---------------------------------------------------------------------------

def smooth_length(n: int, max_factor: int = 7) -> int:
    """Smallest ``N ≥ n`` whose prime factors are all ``≤ max_factor``.

    The DCT below is an FFT, and cuFFT is fast only for lengths built from
    small radices; a length carrying a large prime factor falls back to
    Bluestein's algorithm, which pads to a power of two ``≥ 2N-1`` and runs
    *three* transforms of that length.  ``n_params`` is whatever the
    architecture happens to give, so this is a coin flip nobody chose:
    DHGM's mixture/G3 has ``D = 36228 = 2²·3·3019`` with 3019 prime, and
    pays 62.4 ms per (10 000, D) float64 transform against 13.8 ms at the
    nearest 7-smooth length, 36 288 = 2⁶·3⁴·7 — 0.17 % more coefficients.

    Returns ``n`` itself when ``n`` is already smooth, which is what makes
    padding a no-op (bit-identical) on architectures that happen to land
    well.
    """
    if n <= 1:
        return max(n, 1)
    while True:
        m = n
        for p in (2, 3, 5, 7):
            if p > max_factor:
                break
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


class SRCT(NamedTuple):
    """Right-sketch operators: sign flip, permutation, column restriction.

    ``signs`` is indexed by the *parameter* dimension ``D``; ``perm`` and
    ``indices`` live in the (possibly larger) *transform* dimension ``D′``,
    into which the parameter axis is zero-padded before the DCT.  ``D′ = D``
    recovers the unpadded operator exactly.  Both dimensions are recoverable
    from the tensors themselves, so nothing downstream needs a new field.
    """
    signs:   Tensor   # (n_params,)  values in {-1, +1}
    perm:    Tensor   # (transform,) int64 permutation
    indices: Tensor   # (sketch,)    int64, sampled without replacement


def make_srct(n_params: int, sketch: int, *, dtype: torch.dtype,
              device: torch.device, generator: torch.Generator | None = None,
              pad: bool = False) -> SRCT:
    """Draw fresh SRCT operators (one per optimiser iteration).

    ``pad`` runs the transform at :func:`smooth_length` of ``n_params``
    instead of at ``n_params`` itself, which is worth **2.0x on the whole
    column sketch** at the production shape (94.0 → 46.4 ms at
    ``D = 36 228``, ``sketch = 7000``, 10 000 rows, float64, H100).

    **It is off by default because it is not free, and the cost is not the
    obvious one.**  The padded operator is still an SRCT and is still an
    exact adjoint pair with :func:`lift_srct` (verified to 8e-16), and the
    resulting ``B`` is still a valid sketch.  What changes is the
    *trust-region metric*.  Write the operator as the ``sketch × D`` matrix
    ``M``.  Unpadded, ``M = S F P D`` selects ``sketch`` rows of an
    orthogonal matrix, so ``M Mᵀ = I`` exactly and the optimiser's
    constraint ``‖y‖ ≤ δ`` means exactly ``‖Mᵀ y‖ ≤ δ`` in parameter space.
    Padded, ``M = S F P E D`` with ``E`` the ``D′ × D`` zero-padding
    isometry, and ``M Mᵀ = A Π Aᵀ`` with ``Π`` a rank-``D`` projection —
    which is not the identity.  Measured eigenvalues of ``M Mᵀ``:

    ==================== ========= ====== ====== ======
    (D → D′, sketch)     dropped   min    p01    max
    ==================== ========= ====== ====== ======
    997 → 1000, 200      3         0.786  0.813  1.000
    4001 → 4032, 800     31        0.736  0.779  1.000
    36228 → 36288, 7000  60        0.776  1.000  1.000
    ==================== ========= ====== ====== ======

    So exactly ``D′ − D`` of the ``sketch`` directions — 60 of 7000 at the
    production shape, the other 6940 being exactly 1 — carry a parameter-
    space step up to 12 % *shorter* than the radius says.  The deficit per
    dropped direction is ``≈ sketch/D′``, so it shrinks with the sketch
    fraction, not with the padding fraction: 60 extra coordinates out of
    36 288 is 0.17 % of the transform but 0.86 % of the sketch directions at
    full strength.

    That is a legitimate trust-region metric — it is one-sided (``max`` is
    exactly 1, so no step is ever *longer* than the radius claims, only
    shorter), and trust-region methods in a scaled norm are standard and
    convergent.  It is not, however, the metric the shipped optimiser uses,
    and it is not something to switch on silently.  Padding also redraws the
    projection (``perm`` and ``indices`` are drawn over ``D′``), so
    trajectories move regardless.

    ``pad=True`` is a bitwise no-op when ``n_params`` is already 7-smooth.
    """
    transform = smooth_length(n_params) if pad else n_params
    if sketch > transform:
        raise ValueError(f"sketch={sketch} exceeds the transform length "
                         f"{transform}")
    # ``b ↦ 2b − 1`` folded in place: the dtype conversion already produced a
    # private temporary, so writing through it drops two n_params-length
    # allocations and two kernel launches.  Bit-identical — 2b is exact and
    # 2·1 − 1 = 1 exactly — so this costs nothing numerically.
    signs = torch.randint(0, 2, (n_params,), device=device,
                          generator=generator).to(dtype).mul_(2.0).sub_(1.0)
    perm = torch.randperm(transform, device=device, generator=generator)
    # The restriction indices must be a uniform sample *without* replacement
    # and independent of ``perm``, which leaves the second permutation as the
    # only exact primitive torch offers.  The obvious cheaper draws were
    # measured at n_params = 36097, sketch = 7000 on an H100 and are not
    # cheaper: the unbiased ones (float64 keys + topk, or + argsort, or
    # multinomial without replacement, which is that same trick internally)
    # run 218/238/439 µs against randperm's 170, and the one that does win —
    # float32 keys + topk, 155 µs — draws ~40 colliding keys per call, whose
    # index-order tie-break biases the sample.  Kept as is.
    indices = torch.randperm(transform, device=device,
                             generator=generator)[:sketch]
    return SRCT(signs, perm, indices)


def _srct_rows(J: Tensor, srct: SRCT) -> Tensor:
    """One block of :func:`apply_srct` — the whole operator on some rows."""
    n_params = srct.signs.shape[-1]
    transform = srct.perm.shape[-1]
    J = J * srct.signs
    if transform != n_params:
        J = torch.nn.functional.pad(J, (0, transform - n_params))
    J = J[..., srct.perm]
    J = dct2_ortho(J)
    return J[..., srct.indices]


def apply_srct(J: Tensor, srct: SRCT, row_chunk: int | None = None) -> Tensor:
    """Column sketch ``J ↦ J Ω S``: signs → pad → permute → DCT → subsample.

    J : (n_rows, n_params) → (n_rows, sketch)

    ``row_chunk`` bounds the peak allocation by running the transform on at
    most that many rows at a time.  The row index is a *free* index of every
    stage — sign flip, pad, gather, FFT along the last axis, gather — so in
    exact arithmetic chunking is a no-op.

    Whether it is a no-op *bitwise* is a property of the FFT backend, which
    plans per ``(length, batch)``, not of the algebra.  Measured worst
    relative discrepancy over chunkings of 200 rows in float64:

    ========  ======================  =========  =========
    N         factors                 CPU        CUDA
    ========  ======================  =========  =========
    1000      2³·5³                   **0**      **0**
    997       prime                   2.5e-17    6.1e-16
    36228     2²·3·3019               1.2e-13    **0**
    36288     2⁶·3⁴·7                 8.1e-16    **0**
    ========  ======================  =========  =========

    So the production path — CUDA at ``D = 36 228``, verified by
    ``torch.equal`` at chunk lengths 5000/2048/1000/1 for the whole operator
    and for ``dct2_ortho`` alone — is exact, and the general guarantee is
    agreement to the transform's own roundoff.

    It is worth having because the peak is severe: at the production shape
    (10 000 × 36 228 float64) ``J`` is 2.70 GiB and the unchunked transform
    peaks at **27.06 GiB** — a chain of full-size temporaries, two of them
    complex.  That 10× is what forces the memory-tight cells down to a
    smaller macro-batch, which costs both extra calls and a second
    ``pts.shape``, hence a second full trace and Inductor compile of every
    kernel.
    """
    if row_chunk is None or J.ndim != 2 or J.shape[0] <= row_chunk:
        return _srct_rows(J, srct)
    if row_chunk <= 0:
        raise ValueError(f"row_chunk must be positive, got {row_chunk}")
    return torch.cat([_srct_rows(J[i:i + row_chunk], srct)
                      for i in range(0, J.shape[0], row_chunk)])


def lift_srct(y: Tensor, srct: SRCT, n_params: int) -> Tensor:
    """Adjoint of :func:`apply_srct`: map sketch-space vectors back to
    parameter space.  ``y`` has shape ``(..., sketch)``; returns
    ``(..., n_params)``.

    The adjoint of the zero-padding embedding is truncation, so the padded
    coordinates are dropped after the permutation is undone.
    """
    transform = srct.perm.shape[-1]
    v = y.new_zeros(*y.shape[:-1], transform)
    v[..., srct.indices] = y
    v = idct2_ortho(v)
    out = torch.empty_like(v)
    out[..., srct.perm] = v
    return out[..., :n_params] * srct.signs


# ---------------------------------------------------------------------------
# CountSketch
# ---------------------------------------------------------------------------

class CountSketch(NamedTuple):
    """Row-sketch operators for one batch of rows."""
    signs:   Tensor   # (n_hashes, n_rows)  values in {-scale, +scale}
    buckets: Tensor   # (n_hashes, n_rows)  int64 in [0, residual_sketch)


def make_count_sketch(n_rows: int, residual_sketch: int, n_hashes: int, *,
                      dtype: torch.dtype, device: torch.device,
                      generator: torch.Generator | None = None) -> CountSketch:
    """Draw fresh CountSketch hashes for a batch of ``n_rows`` rows."""
    scale = 1.0 / math.sqrt(n_hashes)
    # ``b ↦ (2b − 1)·scale`` as one fused in-place affine map, saving two
    # (n_hashes × n_rows) allocations and two launches.  Bit-identical: the
    # doubled scale is exact, so b = 1 gives 2s − s = s and b = 0 gives −s,
    # the same two floats the three-step form produced.
    signs = torch.randint(0, 2, (n_hashes, n_rows), device=device,
                          generator=generator).to(dtype).mul_(
                              2.0 * scale).sub_(scale)
    buckets = torch.randint(0, residual_sketch, (n_hashes, n_rows),
                            device=device, generator=generator)
    return CountSketch(signs, buckets)


def apply_count_sketch(J: Tensor, r: Tensor, cs: CountSketch,
                       residual_sketch: int) -> tuple[Tensor, Tensor]:
    """Row-compress ``(J, r)`` into ``residual_sketch`` buckets.

    J : (n_rows, n_cols), r : (n_rows,)
    returns (residual_sketch, n_cols), (residual_sketch,)
    """
    n_hashes = cs.buckets.shape[0]
    n_cols = J.shape[-1]
    B = J.new_zeros(residual_sketch, n_cols)
    r_sk = r.new_zeros(residual_sketch)
    for h in range(n_hashes):
        B.index_add_(0, cs.buckets[h], cs.signs[h].unsqueeze(1) * J)
        r_sk.index_add_(0, cs.buckets[h], cs.signs[h] * r)
    return B, r_sk
