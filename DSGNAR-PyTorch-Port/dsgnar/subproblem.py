"""Trust-region subproblem machinery.

* :func:`svd_square` — SVD of the sketched Jacobian.  On CUDA the default
  route is a symmetric eigendecomposition of the Jordan–Wielandt embedding
  ``[[0, Bᵀ], [B, 0]]``, whose eigenpairs are exactly ``±σ`` with the
  singular vectors in the eigenvector blocks.  This is backward stable
  (it never forms ``BᵀB``, so small singular values keep full absolute
  accuracy ``~eps·σ_max``) and is several times faster than cuSOLVER's SVD
  drivers on the rapidly-decaying spectra this optimiser produces.
* :func:`solve_secular` — vectorised Newton iteration on the *reciprocal*
  secular equation ``1/‖p(λ)‖ = 1/δ`` (the Hebden/Moré–Sorensen form), which
  converges monotonically from ``λ = 0`` and needs far fewer iterations than
  Newton on ``‖p(λ)‖ - δ`` itself.
* :func:`step_and_pred` — the Levenberg–Marquardt step in sketch space and
  its predicted reduction, for a batch of ``λ`` values.
"""

from __future__ import annotations

import torch
from torch import Tensor

__all__ = ["svd_square", "solve_secular", "step_and_pred", "normal_factor"]


def normal_factor(B: Tensor, r: Tensor, *, rank: int | None = None,
                  power: int = 1, oversample: int = 32,
                  generator: torch.Generator | None = None
                  ) -> tuple[Tensor, Tensor, Tensor]:
    """``(S², g, V)`` for the trust-region subproblem, via the normal equations.

    Everything the DSGNAR step consumes downstream of the factorisation is a
    function of ``G = BᵀB`` and ``c = Bᵀr`` alone::

        p(λ)    = -(G + λI)⁻¹ c        = -V (g / (S² + λ))
        ‖p(λ)‖² = Σ g_j² / (S²_j + λ)²,   g = Vᵀc = Vᵀ(Bᵀr) = S·(Uᵀr)
        pred(λ) = ½ Σ g_j² (S²_j + 2λ) / (S²_j + λ)²

    so ``U`` is never needed and the factorisation can work on the ``n × n``
    Gram matrix instead of the ``(m+n) × (m+n)`` Jordan–Wielandt embedding of
    :func:`svd_square` — 8x fewer flops, measured 4.60 s → 0.85 s at
    ``n = 7000`` in float64 on an H100.

    ``rank`` is one dial with the full factorisation at one end:

    * ``None`` (or ``>= n``) — the exact eigendecomposition of ``G``.
    * ``k < n`` — a randomised Nyström sketch of the top ``k`` eigenpairs,
      with the discarded tail lumped into ONE extra mode at ``S² = 0``
      carrying ``g = ‖c_⊥‖`` and the ``V``-column ``c_⊥/‖c_⊥‖``.  Under the
      truncation's own approximation ``σ_j ≈ 0`` for ``j > k`` that single
      mode reproduces the tail's contribution to ‖p‖, to ``pred`` and to the
      step exactly, so the returned triple is a drop-in of width ``k + 1``
      and nothing downstream changes.

    The two ends are the *same algorithm*, but running the randomised path at
    ``k = n`` is strictly worse than taking the direct one: it is an
    orthogonal congruence ``QᵀGQ`` that changes nothing (the two agree to
    2.3e-13) for 1.5–1.8x the cost.  Hence the dispatch.

    ``power`` is the number of power iterations in the range finder, and
    matters far more than it looks: at ``k = 1024`` on a real production
    core, ``power=0`` gives a step error of 4.1e-8 and ``power=1`` gives
    2.2e-12, for 0.06 s.  ``power=0`` is almost never what you want.

    **Accuracy.**  Forming ``BᵀB`` squares the condition number, so the
    eigenvalues carry an absolute error ``~eps·σ²_max`` and the step a
    relative error ``≈ eps·σ²_max/λ``.  That is negligible early in a solve
    and is not negligible late in one: the trust-region radius *grows* as
    steps succeed, so λ *falls*, and a converging solve reaches
    ``λ/σ²_max ≈ 1e-13…1e-10``.  Measured over full solves to Δ_min on a
    production cell at three sketch seeds, this route converges to **2.2x**
    the reference's final residual — outside the reference's own
    seed-to-seed spread — and a rank-2048 truncation with ``power=1`` lands
    in the same place (2.35x), so the cost is the squaring, not the
    truncation.  It is a speed/accuracy trade, not a free win.
    """
    n = B.shape[-1]
    G = B.T @ B
    G = 0.5 * (G + G.T)
    c = B.T @ r

    def trim(S2, g):
        """Reproduce ``svd_square``'s ``g_j = 0 at σ_j = 0``.

        Not cosmetic: below the eigendecomposition's own noise floor the
        eigenvalue carries no information, and a direction with ``S²_j = 0``
        but ``g_j != 0`` is exactly the case :func:`solve_secular` has to
        defend itself against.  Truncating here is both the numerically
        correct rank and the drop-in behaviour.
        """
        floor = S2.max() * (S2.numel() * torch.finfo(S2.dtype).eps)
        keep = S2 > floor
        z = torch.zeros((), dtype=S2.dtype, device=S2.device)
        return torch.where(keep, S2, z), torch.where(keep, g, z)

    if rank is None or rank >= n:
        S2, V = torch.linalg.eigh(G)
        S2, g = trim(S2.clamp_min(0.0), V.T @ c)
        return S2, g, V

    k = max(int(rank), 1)
    O = torch.randn(n, min(k + oversample, n), device=G.device,
                    dtype=G.dtype, generator=generator)
    Q = torch.linalg.qr(G @ O)[0]
    for _ in range(max(int(power), 0)):
        Q = torch.linalg.qr(G @ Q)[0]
    Cm = Q.T @ G @ Q
    w, W = torch.linalg.eigh(0.5 * (Cm + Cm.T))
    idx = torch.argsort(w, descending=True)[:k]
    S2, V = w[idx].clamp_min(0.0), Q @ W[:, idx]
    S2, g = trim(S2, V.T @ c)
    # The lumped tail.  Its eigenvalue is 0 — the faithful choice, and the
    # one that makes the (k+1)-wide triple reproduce the truncated model
    # exactly.  Using the smallest *retained* eigenvalue instead (on the
    # reasoning that it upper-bounds the discarded ones) makes the tail look
    # stiffer than it is, shrinks ‖p(0)‖, and lets the secular solve return
    # interior solutions it should not have — a materially different
    # optimiser, which in a production run drove the radius to its upper
    # bound.  ``g_tail != 0`` at ``S² = 0`` is precisely the overflow case
    # :func:`solve_secular` is hardened for.
    c_perp = c - V @ g
    nrm = c_perp.norm()
    tiny = torch.finfo(B.dtype).tiny
    V = torch.cat([V, (c_perp / (nrm + tiny)).unsqueeze(1)], dim=1)
    S2 = torch.cat([S2, S2.new_zeros(1)])
    g = torch.cat([g, nrm.reshape(1)])
    return S2, g, V


def svd_square(B: Tensor, method: str = "auto") -> tuple[Tensor, Tensor, Tensor]:
    """Thin SVD ``B = U diag(S) Vᵀ``, optimised for GPU.

    Parameters
    ----------
    B : (m, n) tensor
        Square whenever ``residual_sketch == parameter_sketch`` (every
        shipped configuration), but rectangular sketches are supported —
        the JAX reference's own defaults are 4096 × 2048.
    method : "auto" | "eigh" | "svd"
        "eigh" uses the Jordan–Wielandt eigendecomposition (CUDA default);
        "svd" calls :func:`torch.linalg.svd` (CPU default).

    Returns
    -------
    U : (m, k), S : (k,) non-negative (unsorted for "eigh"; the optimiser is
    order-agnostic), V : (n, k), with ``k = min(m, n)``
    """
    if method == "auto":
        method = "eigh" if B.is_cuda else "svd"

    if method == "svd":
        U, S, Vh = torch.linalg.svd(B, full_matrices=False)
        return U, S, Vh.mT

    # The embedding is (m+n)×(m+n): the leading n coordinates carry V, the
    # trailing m carry U.  Its spectrum is ±σ_1…±σ_k together with |m−n|
    # zeros, so the k largest eigenvalues are exactly the singular values.
    # For square B this is the familiar 2s×2s embedding and the slices below
    # reduce to its top half.
    m, n = B.shape[-2], B.shape[-1]
    k = min(m, n)
    M = B.new_zeros(m + n, m + n)
    M[:n, n:] = B.T
    M[n:, :n] = B
    w, Z = torch.linalg.eigh(M)
    # Top k: eigenvalues +σ (ascending).  Eigenvector [v; u]/√2.
    S = w[-k:].clamp_min(0.0)
    V = Z[:n, -k:]
    U = Z[n:, -k:]
    # For (near-)zero σ the ± eigenspaces mix and the blocks lose their 1/√2
    # normalisation; renormalise columns.  Those directions carry g ≈ 0 and
    # are masked out of the step by :func:`step_and_pred`.
    eps = torch.finfo(B.dtype).tiny
    V = V / (V.norm(dim=0, keepdim=True) + eps)
    U = U / (U.norm(dim=0, keepdim=True) + eps)
    return U, S, V


def solve_secular(S2: Tensor, g: Tensor, radii: Tensor, n_iters: int = 25
                  ) -> Tensor:
    """Find ``λ_i ≥ 0`` with ``‖p(λ_i)‖ = radii_i`` for each target radius.

    ``‖p(λ)‖² = Σ_j g_j² / (S²_j + λ)²``.  Newton runs on the reciprocal form
    ``φ(λ) = 1/‖p(λ)‖ - 1/δ``, which is nearly linear in ``λ``, so it
    converges monotonically (and quadratically) from ``λ = 0``.  If the
    unregularised step is already inside the radius the iteration stays at
    ``λ = 0``, matching the interior solution.

    A direction with ``S²_j = 0`` and ``g_j ≠ 0`` is admissible — it says the
    unregularised step is unbounded, so ``‖p(0)‖ = ∞`` and Newton must move λ
    up from zero, which the reciprocal form handles: ``φ(0) = -1/δ`` is
    finite.  In floating point it is not: ``g_j²/denom²`` overflows to ``inf``
    at ``λ = 0``, the update evaluates ``∞·∞/∞`` and returns NaN, and every
    later iterate — hence every step of the optimiser — is NaN.  The failure
    is silent and total; ``step_and_pred``'s ``ok = denom > 0`` mask then
    zeroes the whole step, so the caller sees ``rho = 0`` and unanimous
    rejection rather than a numerical error.

    At full rank the caller never presents such a pair: :func:`svd_square`
    returns ``g_j = σ_j·(Uᵀr̃)_j``, which is exactly zero wherever ``σ_j``
    is, and :func:`normal_factor` reproduces that.  A truncated
    :func:`normal_factor` (``factor_rank``) does present it, lumping its
    tail into one ``S² = 0`` mode with ``g ≠ 0``.  It is a property of the
    factorisation route, not of the secular equation, so this routine
    defends itself: ``denom`` is floored at the smallest value whose
    cube keeps ``Σ_j g_j²/denom³`` representable.  The floor is derived from
    the data rather than fixed.

    **The floor's size is strongly precision-dependent, because it is set by
    the overflow threshold rather than by the spectrum.**  At ``g ~ 1``,
    ``s = 128``, ``δ_min = 1e-4``:

    ==========  ===========  ========================================
    dtype       floor        bites?
    ==========  ===========  ========================================
    float64     ~2e-100      no — some eighty orders below anything a
                             real spectrum reaches (the tightest seen
                             here is ``S²_min/S²_max ≈ 5e-24``), so
                             every float64 result is bit-for-bit
                             unchanged
    float32     ~1.6e-10     **possibly** — ``finfo.max`` is 3.4e38, so
                             the cube root lands 90 orders higher, and
                             a float32 spectrum can carry ``S²`` below
                             this.  Where it does, λ moves.
    ==========  ===========  ========================================

    That is a real limit of doing this in single precision, not an
    implementation choice: below that denominator ``Σ g²/denom³`` is simply
    not representable as a float32.  A caller who needs the float32
    small-``S²`` regime resolved exactly should use float64 for the solve.
    The alternative — reassociating the Newton update as
    ``(‖p‖²/Σ) · (1 - ‖p‖/δ)``, which is overflow-free with no floor at all —
    is not bit-identical to the shipped form and so is not taken here.

    Parameters
    ----------
    S2    : (s,) squared singular values
    g     : (s,) ``σ · (Uᵀ r̃)``
    radii : (q,) target radii
    """
    if g.dtype == torch.float64:
        return _secular_floored(S2, g, radii, n_iters)
    return _secular_rescaled(S2, g, radii, n_iters)


def _secular_floored(S2: Tensor, g: Tensor, radii: Tensor, n_iters: int
                     ) -> Tensor:
    """The shipped arithmetic, with ``denom`` floored against overflow.

    Used in float64, where the floor lands ~2e-100 and is provably inert on
    any real spectrum, so every float64 result is bit-for-bit what it was
    before the floor existed.
    """
    tiny = torch.finfo(g.dtype).tiny
    g2 = (g * g).unsqueeze(0)                     # (1, s)
    huge = torch.finfo(g.dtype).max
    sg2 = g2.max() * g2.shape[-1]
    d_min = radii.min().clamp_min(tiny)
    floor = torch.maximum((100.0 * sg2 / huge) ** (1.0 / 3.0),
                          (100.0 / (d_min * huge)) ** (1.0 / 3.0) * sg2.sqrt())
    lam = torch.zeros_like(radii)                 # (q,)
    for _ in range(n_iters):
        denom = (S2.unsqueeze(0) + lam.unsqueeze(1)).clamp_min(floor)
        inv2 = g2 / (denom * denom + tiny)                  # p_j²
        norm2 = inv2.sum(dim=1)                             # ‖p‖²
        norm = torch.sqrt(norm2 + tiny)
        # dφ/dλ with φ = 1/‖p‖ - 1/δ:  φ' = (Σ g²/(S²+λ)³) / ‖p‖³
        dsum = (inv2 / (denom + tiny)).sum(dim=1)
        # Newton update: λ ← λ - φ/φ' = λ - (1/‖p‖ - 1/δ)·‖p‖³ / Σ…
        step = (1.0 / norm - 1.0 / radii) * norm2 * norm / (dsum + tiny)
        lam = (lam - step).clamp_min(0.0)
    return lam


def _secular_rescaled(S2: Tensor, g: Tensor, radii: Tensor, n_iters: int
                      ) -> Tensor:
    """Overflow-free reassociation of the same Newton update — no floor.

    Used below float64, where an overflow floor is *not* inert: it is set by
    ``finfo.max``, which in float32 puts it at ~1.6e-10, well inside the range
    a real ``S²`` reaches.  Flooring there silently moves λ.

    The update is algebraically identical.  Writing ``d_j = S²_j + λ`` and
    factoring out ``d_min = min_j d_j``, with ``u_j = d_min/d_j ∈ (0, 1]``::

        A = Σ g² u²          ‖p‖² = A / d_min²
        B = Σ g² u³          Σ g²/d³ = B / d_min³

        step = (‖p‖²/Σ)·(1 - ‖p‖/δ) = d_min·A/B  -  A^{3/2}/(B·δ)

    Every quantity there is bounded by the data: ``u ≤ 1`` so ``A, B ≤ Σ g²``,
    and the two terms are formed separately so the ``0·∞`` that the factored
    form produces at ``d_min = 0`` never arises.  Setting ``u_j = 1`` on the
    argmin set makes the ``d_min = 0`` case exact rather than merely finite:
    it yields ``λ ← √(Σ_{j∈argmin} g_j²)/δ``, the correct Newton step from
    ``λ = 0`` when ``‖p(0)‖ = ∞``.
    """
    g2 = (g * g).unsqueeze(0)                     # (1, s)
    lam = torch.zeros_like(radii)                 # (q,)
    one = torch.ones((), dtype=g.dtype, device=g.device)
    zero = torch.zeros((), dtype=g.dtype, device=g.device)
    big = torch.full((), torch.finfo(g.dtype).max, dtype=g.dtype,
                     device=g.device)
    # Only modes with g_j != 0 contribute to either sum, and the scale must
    # be taken over THOSE alone.  Taking it over all modes is wrong whenever
    # a zero-g mode holds the minimum -- then d_min/d_j is 0 for every
    # contributing mode and both sums collapse to 0, freezing λ at 0.
    has = g2 > 0                                            # (1, s)
    for _ in range(n_iters):
        denom = S2.unsqueeze(0) + lam.unsqueeze(1)          # (q, s)
        d_min = torch.where(has, denom, big).min(dim=1, keepdim=True).values
        u = torch.where(has,
                        torch.where(denom <= d_min, one, d_min / denom),
                        zero)
        u2 = u * u
        A = (g2 * u2).sum(dim=1)
        Bq = (g2 * u2 * u).sum(dim=1)
        ok = Bq > 0
        Bs = torch.where(ok, Bq, one)
        step = torch.where(
            ok,
            d_min.squeeze(1) * A / Bs - A * A.sqrt() / (Bs * radii),
            torch.zeros_like(A))
        lam = (lam - step).clamp_min(0.0)
    return lam


def step_and_pred(S: Tensor, g: Tensor, V: Tensor,
                  lams: Tensor) -> tuple[Tensor, Tensor]:
    """LM steps in sketch space and predicted reductions for a batch of λ.

    Parameters
    ----------
    S    : (k,) singular values
    g    : (k,) ``σ · (Uᵀ r̃)``
    V    : (n, k) right singular vectors
    lams : (q,) regularisation values

    Returns
    -------
    steps : (q, n)  ``-V (g / (S² + λ))``
    preds : (q,)    predicted reduction of the *halved* objective,
                    ``½ Σ g² (S² + 2λ) / (S² + λ)²``
    """
    denom = (S * S).unsqueeze(0) + lams.unsqueeze(1)        # (q, k)
    # A direction with σ_j = 0 (the eigh route clamps the spurious negative
    # members of the ±σ pairs to exactly zero) has g_j = σ_j·(Uᵀr̃)_j = 0 too,
    # so at an interior solution (λ = 0 exactly, which solve_secular returns
    # whenever the Gauss–Newton step already fits inside the radius) the
    # quotient is 0/0 and NaN-poisons the whole step.  Its pseudo-inverse
    # contribution is 0; mask it rather than perturbing the denominator, so
    # every non-degenerate entry stays bit-identical.
    ok = denom > 0
    safe = torch.where(ok, denom, torch.ones_like(denom))
    zero = torch.zeros_like(denom)
    coeff = torch.where(ok, g.unsqueeze(0) / safe, zero)    # (q, k)
    steps = -coeff @ V.T                                    # (q, n)
    preds = 0.5 * torch.where(
        ok, g * g * ((S * S).unsqueeze(0) + 2.0 * lams.unsqueeze(1))
        / (safe * safe), zero).sum(dim=1)
    return steps, preds
