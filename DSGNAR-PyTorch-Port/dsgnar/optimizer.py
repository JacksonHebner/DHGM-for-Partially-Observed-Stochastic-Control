"""DSGNAR: Doubly-Sketched Gauss–Newton with Adaptive Ratio, in PyTorch.

A faithful, performance-focused port of the optimiser from

    Webb, Jerad & Cartis, "An Optimisation Framework for the Well-Conditioned
    Training of Physics-Informed Neural Networks", arXiv:2607.02194 (2026),

matching the released JAX implementation step for step.  Documented
deviations (all behaviour-preserving or accuracy-improving):

* The secular equation ``‖p(λ)‖ = δ`` is solved by Newton on its
  *reciprocal* form (Hebden/Moré–Sorensen), which converges monotonically
  from ``λ=0`` in far fewer iterations than Newton on the direct form.
* Losses and predicted reductions carry the conventional least-squares
  ``1/2`` factor (the paper's convention; the JAX code omits it).  Decrease
  ratios are unaffected.
* The sketched core is factorised through the *normal equations* by default
  (``factorisation="normal"``).  Everything the step consumes — ``p(λ)``,
  ``‖p(λ)‖``, the predicted reduction — is a function of ``G = BᵀB`` and
  ``c = Bᵀr`` alone, so ``U`` is never formed and the eigendecomposition runs
  on ``G`` (``n × n``) rather than on the Jordan–Wielandt embedding
  (``(m+n) × (m+n)``).  **This is a speed/accuracy trade, not a free win —
  see the WARNING below and :func:`dsgnar.subproblem.normal_factor`.**
  Pass ``factorisation="jordan-wielandt"`` for the embedding route, which
  is backward stable in ``B`` (it never squares) and is what earlier
  releases used.

.. warning::
   **The default factorisation trades accuracy for speed, and the trade
   depends on your problem.**  Forming ``BᵀB`` squares the condition number,
   so the step carries a relative error ``≈ eps·σ²_max/λ``.  Both sides of
   that scale with the sketch:

   =========  ==================  ==========================================
   sketch s   speed vs embedding  accuracy vs embedding (measured, DHGM/G1)
   =========  ==================  ==========================================
   1 000      2.8x                 —
   2 000      4.0x                 —
   3 500      4.6x                 neutral
   7 000      5.6x                 neutral (0.96x on a kernel-referenced cell)
   10 000     6.8x                 **1.85x worse**
   14 000     —                    **2.45x worse**
   =========  ==================  ==========================================

   So the route is free at moderate sketches and harmful at large ones.  It
   also degrades as ``λ → 0``: solves whose Gauss–Newton step fits inside the
   trust region run at ``λ/σ²_max ~ 1e-12``, where the step error reaches
   ~1e-3.  That was measured not to change converged accuracy on the problems
   tested, but it has not been characterised for every problem.  **If you are
   running a large sketch (roughly ≥ 10 000), or you need the small-λ regime
   resolved exactly, set ``factorisation="jordan-wielandt"``.**

Usage
-----
::

    model = SIREN(...).double().cuda()
    opt = DSGNAR(model, residual_sketch=2000, parameter_sketch=2000)

    def pde_residual(u, xt):    # u(c) evaluates the model at one point
        ...
        return torch.stack([...])

    while opt.radius >= 1e-7:
        loss, metrics = opt.step(
            [(pde_residual, pde_points), (ic_residual, ic_points)],
            weights=weights, target_ratio=rho_target)

``conditions`` is a sequence of ``(residual_fn, points)`` pairs, one per loss
term.  Each ``residual_fn(u, coords)`` maps a *single* collocation point to
its residual vector; the optimiser batches it internally with ``vmap``.

The objective is ``½ Σ_m w_m · (Σ r_m² / n_m)``: the sum of squares over
*all* residual rows of condition ``m``, divided by its *collocation-point*
count ``n_m`` — that is, ``k_m · mean(r_m²)`` for a residual of width
``k_m``.  The JAX reference divides by the row count ``n_m·k_m`` instead.
The two coincide for width-1 residuals, and for a single condition of any
width they produce identical iterates (the sketch rescales by ``√k``, the
secular solution reparametrises as ``λ → k λ``, and step, ϱ and radius are
unchanged) — only the magnitudes of the reported ``loss``, ``lam`` and
``condition_mse`` differ, by the constant factor ``k``.  They differ
materially only across *several* conditions of *unequal* width, where
``w_m`` here scales a per-point row sum rather than a per-row mean; supply
``w_m / k_m`` to recover the reference weighting in that case.

The optimiser adopts the dtype and device of the model's parameters: run in
float32 or float64, on CPU or CUDA, by moving/casting the model.  Casting the
model between steps (e.g. the float32 warm-up recommended by the paper for
double-precision runs) is supported transparently.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np
import torch
from torch import Tensor

from .functional import FlatParams, ResidualKernels
from .interpolate import pchip_interpolate
from .sketch import make_count_sketch, make_srct, lift_srct
from .subproblem import (normal_factor, solve_secular, step_and_pred,
                         svd_square)

__all__ = ["DSGNAR"]

Condition = tuple[Callable, Tensor]


class DSGNAR(torch.optim.Optimizer):
    """Doubly-Sketched Gauss–Newton with Adaptive Ratio.

    Parameters
    ----------
    model : torch.nn.Module
        The network to train.  All parameters with ``requires_grad=True``
        are optimised jointly (parameter groups are not supported, as in
        :class:`torch.optim.LBFGS`).
    residual_sketch : int
        Rows of the CountSketch (residual-side compression).
    parameter_sketch : int
        Columns retained by the SRCT (parameter-side compression).
    n_hashes : int
        Independent hash functions in the CountSketch.
    sub_batch_size : int
        Rows per ``jacrev`` chunk inside the Jacobian build.  Collocation
        counts must be divisible by this.
    batch_size : int
        Macro-batch of collocation points per sketch accumulation step
        (memory knob).  An *upper bound*, not an exact chunk length: the
        points are split into equal chunks of at most this many whenever
        the count allows (see :meth:`_split`).  Results are statistically
        but not bitwise independent of it — each chunk draws its own
        CountSketch, so the value chosen selects one draw among equally
        valid ones.
    probe_batch_size : int | None
        Collocation points per probe-evaluation call (memory knob, likewise
        an upper bound split into equal chunks).  ``None`` evaluates each
        condition in a single call.  The single-candidate trial pass scales
        this budget by ``n_probes``, the peak intermediate being the same.
    n_probes : int
        Candidate trust-region radii probed per step.
    window_scale : float
        Probe radii span ``[Δ/window_scale, Δ·window_scale]``.
    min_radius, max_radius : float
        Hard bounds on the trust-region radius.  ``min_radius=None`` resolves
        by dtype: ``1e-4`` (float32) / ``1e-8`` (float64).
    initial_radius : float
        Trust-region radius at the first step.
    target_ratio : float
        Default target decrease ratio ϱ* (may be overridden per step).
    pchip_grid : int
        Fine-grid size for the PCHIP crossing search.
    newton_iters : int
        Newton iterations for the (reciprocal) secular equation.
    svd_method : "auto" | "eigh" | "svd"
        Factorisation route for the sketched Jacobian (see
        :func:`dsgnar.subproblem.svd_square`).  Ignored when
        ``factorisation="normal"``.
    factorisation : None | "normal" | "jordan-wielandt"
        Which factorisation the step is built from.  ``None`` (the default)
        selects **by working precision, resolved at every step**: ``"normal"``
        in float64 and ``"jordan-wielandt"`` in anything narrower.  That is
        the split the error model demands — the normal route costs a factor
        ``sqrt(kappa_lambda)`` of accuracy (see the warning above), which
        float64's ~16 digits absorb and float32's ~7 do not.  It also makes
        the paper's hybrid recipe do the right thing without being told:
        :func:`dsgnar.solve.hybrid_solve` casts the model to float32 for its
        warm pass and back to float64 for the main pass, and the route
        follows automatically.  Passing a string forces it in both
        precisions.

        One consequence is worth knowing: because the routes differ, **at
        medium-to-large sketches float64 is likely to be both faster and more
        accurate than float32** — the ``s x s`` eigendecomposition float64
        gets beats the ``2s x 2s`` one float32 gets by more than float32's
        ~1.2-1.4x per-flop edge on that kernel recovers.  See
        :func:`dsgnar.solve.hybrid_solve` for the crossover.  With
        ``"normal"``:
        everything the step consumes is a function of ``BᵀB`` and ``Bᵀr``,
        so ``U`` is never needed and the eigendecomposition runs on ``n x n``
        instead of the ``(m+n) x (m+n)`` embedding — 2.8x to 6.8x faster
        depending on the sketch.  It is a **trade**: see the warning in the
        module docstring and :func:`dsgnar.subproblem.normal_factor` for the
        error model and the measured accuracy at each sketch size.
        ``"jordan-wielandt"`` is the embedding route — slower, backward
        stable in ``B``, and the right choice for large sketches or when the
        ``λ → 0`` regime must be exact.
    factor_rank : int | None
        Only for ``factorisation="normal"``.  ``None`` is the exact
        eigendecomposition; an int truncates to that many modes plus a
        lumped tail.
    factor_power : int
        Power iterations in the truncated route's range finder.  Irrelevant
        at full rank; at ``factor_rank=1024`` the difference between 0 and 1
        is four orders of magnitude in the step.
    compile_mode : "auto" | "always" | "off"
        "auto" compiles the hot kernels with TorchInductor on CUDA and runs
        eagerly on CPU.  The first step per configuration pays a one-off
        tracing/compilation cost, akin to XLA's JIT warm-up.
    srct_pad : bool
        Run the SRCT's DCT at :func:`dsgnar.sketch.smooth_length` of the
        parameter count rather than at the parameter count itself, so cuFFT
        never falls back to Bluestein on an awkward ``n_params`` (measured
        2.0x on the whole column sketch at ``D = 36 228``).  **Off by
        default**: it makes the sketch rows non-orthonormal in ``D′ − D`` of
        the ``parameter_sketch`` directions, so the trust region becomes a
        (one-sided conservative) ellipsoid rather than a ball.  See
        :func:`dsgnar.sketch.make_srct` for the measured spectrum before
        turning it on.  A bitwise no-op when ``n_params`` is 7-smooth.
    srct_row_chunk : int | None
        Rows per column-sketch block.  ``None`` transforms the whole
        Jacobian block at once, which at the production shape peaks at
        ~10x the size of the Jacobian itself; a chunk bounds that.
        Bit-identical either way — the row index is free.
    seed : int | None
        Seed for the sketch randomness (per-optimiser generator).
    """

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        residual_sketch:  int = 2000,
        parameter_sketch: int = 2000,
        n_hashes:         int = 4,
        sub_batch_size:   int = 4,
        batch_size:       int = 8192,
        probe_batch_size: int | None = None,
        n_probes:         int = 24,
        window_scale:     float = 3.0,
        min_radius:       float | None = None,
        max_radius:       float = 1e3,
        initial_radius:   float = 1.0,
        target_ratio:     float = 0.075,
        pchip_grid:       int = 512,
        newton_iters:     int = 25,
        svd_method:       str = "auto",
        factorisation:    str | None = None,
        factor_rank:      int | None = None,
        factor_power:     int = 1,
        compile_mode:     str = "auto",
        srct_pad:         bool = False,
        srct_row_chunk:   int | None = None,
        seed:             int | None = None,
    ):
        self._flat = FlatParams(model)
        defaults = dict(
            residual_sketch=residual_sketch, parameter_sketch=parameter_sketch,
            n_hashes=n_hashes, sub_batch_size=sub_batch_size,
            batch_size=batch_size, probe_batch_size=probe_batch_size,
            n_probes=n_probes, window_scale=window_scale,
            min_radius=min_radius, max_radius=max_radius,
            initial_radius=initial_radius, target_ratio=target_ratio,
            pchip_grid=pchip_grid, newton_iters=newton_iters,
            svd_method=svd_method, compile_mode=compile_mode,
            factorisation=factorisation, factor_rank=factor_rank,
            factor_power=factor_power,
            srct_pad=srct_pad, srct_row_chunk=srct_row_chunk,
        )
        super().__init__(self._flat._params, defaults)
        if len(self.param_groups) != 1:
            raise ValueError("DSGNAR does not support per-parameter groups")

        self.model = model
        self._seed = seed
        self._generators: dict[torch.device, torch.Generator] = {}
        self._kernels: dict[int, ResidualKernels] = {}

        st = self.state.setdefault(self._flat._params[0], {})
        st.setdefault("radius", float(initial_radius))
        st.setdefault("rho", 1.0)
        st.setdefault("lam", 1.0)
        st.setdefault("n_iter", 0)

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    def add_param_group(self, param_group: dict) -> None:  # type: ignore[override]
        if hasattr(self, "_flat") and self.param_groups:
            raise ValueError("DSGNAR does not support additional parameter "
                             "groups; optimise a single model")
        super().add_param_group(param_group)

    @property
    def _st(self) -> dict:
        return self.state[self._flat._params[0]]

    def reset(self, initial_radius: float | None = None) -> None:
        """Reset the trust-region state (radius, ρ, λ) to its initial values,
        e.g. between time-marching slabs.  Compiled kernels are kept."""
        if initial_radius is None:
            initial_radius = self.param_groups[0]["initial_radius"]
        self._st.update(radius=float(initial_radius), rho=1.0, lam=1.0,
                        n_iter=0)

    @property
    def radius(self) -> float:
        """Current trust-region radius (training usually stops once this
        falls below the convergence tolerance Δ_min)."""
        return self._st["radius"]

    @property
    def lam(self) -> float:
        """Regularisation λ of the last accepted step."""
        return self._st["lam"]

    @property
    def rho(self) -> float:
        """Achieved decrease ratio of the last step."""
        return self._st["rho"]

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _generator(self, device: torch.device) -> torch.Generator:
        gen = self._generators.get(device)
        if gen is None:
            gen = torch.Generator(device=device)
            if self._seed is not None:
                gen.manual_seed(self._seed)
            else:
                gen.seed()
            self._generators[device] = gen
        return gen

    def _kernels_for(self, idx: int, residual_fn: Callable) -> ResidualKernels:
        opts = self.param_groups[0]
        k = self._kernels.get(idx)
        if k is None or k._residual_fn is not residual_fn:
            k = ResidualKernels(
                self._flat, residual_fn,
                sub_batch_size=opts["sub_batch_size"],
                residual_sketch=opts["residual_sketch"],
                compile_mode=opts["compile_mode"],
                srct_row_chunk=opts["srct_row_chunk"],
            )
            k._residual_fn = residual_fn
            self._kernels[idx] = k
        return k

    @staticmethod
    def _split(pts: Tensor, batch: int | None, multiple: int = 1):
        """Yield ``pts`` in chunks of at most ``batch`` points.

        ``batch`` is an *upper bound*, not the chunk length: the points are
        spread evenly over the fewest chunks that respect it whenever they
        divide that way, and only otherwise fall back to fixed-``batch``
        chunks with a short tail.  An even split is worth having because a
        second chunk length is a second ``pts.shape``, and ``pts.shape`` is
        part of the kernel cache key in :mod:`~dsgnar.functional` — so a
        ragged split pays a *second* full ``make_fx`` trace plus Inductor
        compile, for every kernel it touches, to serve the handful of points
        that did not fit in the last full batch.

        What it is emphatically *not* worth is an extra call.  Every residual
        kernel here carries a large fixed cost per invocation — measured on
        an H100 at ~6 ms for ``sketch`` and ~3.5 ms for ``sumsq``, against
        marginal costs of ~2.3 µs and ~0.4 µs per point — because the
        several-thousand-op functorch graph does not lower to a single
        kernel.  Spreading 50 000 points over ten equal chunks of 5 000
        instead of six of 8 192 plus a tail of 848 measured *slower* by
        ~20–60 ms per step, permanently, to save one one-off compile.  So
        the chunk count is pinned at ``q = ceil(n / batch)`` and evenness is
        taken only when it comes free at that count.

        ``multiple`` is a divisibility the chunk length must also satisfy
        (the sketch kernel reshapes its batch into ``sub_batch_size`` rows
        per ``jacrev`` chunk); it is 1 for the probe and trial passes, which
        impose nothing.

        Re-chunking is *not* numerically inert.  It reassociates whatever
        the caller accumulates across chunks — fp64 sums of squares, sketch
        contributions — so losses move in their last bits; and the sketch
        loop draws a fresh CountSketch per chunk, so it also changes the
        realised random projection.  Both are permitted: the sketch is a
        random projection whose distribution does not depend on where the
        chunk boundaries fall, and the accumulation order was never part of
        the mathematics.  Trajectories are therefore *not* byte-stable
        against artifacts trained before this chunking.
        """
        n = pts.shape[0]
        if batch is None or n <= batch:
            # One chunk: nothing to balance, and the ``batch <= 0`` guard
            # below is deliberately not reached for a point count that
            # never needed splitting in the first place.
            yield pts
            return
        if batch <= 0:
            # Reached only for a non-positive budget with points to split.
            # Worth an explicit raise: ``range(0, n, 0)`` fails with an
            # opaque message, and ``range(0, n, -1)`` is *empty*, so a
            # negative budget would report a zero sum of squares as the loss.
            raise ValueError(f"chunk budget must be positive, got {batch}")
        q = -(-n // batch)            # fewest chunks that respect the budget
        # ``n // q <= batch`` by construction, so the even split — when the
        # remainders allow one at all — always fits the memory budget it
        # replaces, and fits it more tightly.
        size = n // q if (n % q == 0 and (n // q) % multiple == 0) else batch
        for i in range(0, n, size):
            yield pts[i:i + size]

    def _factorisation(self, dtype: torch.dtype) -> str:
        """Resolve the factorisation route for this step's working precision.

        ``None`` means "normal in float64, Jordan–Wielandt otherwise".  The
        split is not a heuristic: the normal route's step error is
        ``~ eps * sigma_max^2 / lambda``, i.e. it gives up a factor
        ``sqrt(kappa_lambda)`` against the embedding route, and float32 does
        not have the digits to spare.  Resolved per step rather than at
        construction because the model's dtype is allowed to change between
        steps — which is exactly what the hybrid warm-up recipe does.
        """
        f = self.param_groups[0]["factorisation"]
        if f is None:
            return "normal" if dtype == torch.float64 else "jordan-wielandt"
        if f not in ("normal", "jordan-wielandt"):
            raise ValueError("factorisation must be None, 'normal' or "
                             f"'jordan-wielandt', got {f!r}")
        return f

    def _min_radius(self, dtype: torch.dtype) -> float:
        mr = self.param_groups[0]["min_radius"]
        if mr is not None:
            return mr
        return 1e-8 if dtype == torch.float64 else 1e-4

    # ------------------------------------------------------------------
    # The optimisation step
    # ------------------------------------------------------------------

    @torch.no_grad()
    def step(  # type: ignore[override]
        self,
        conditions: Sequence[Condition],
        weights: Sequence[float] | None = None,
        target_ratio: float | None = None,
    ) -> tuple[float, dict]:
        """Run one DSGNAR iteration.

        Parameters
        ----------
        conditions : sequence of ``(residual_fn, points)``
            One entry per loss term.  ``points`` is ``(n_m, dim_m)`` on the
            model's device/dtype; ``residual_fn(u, coords)`` returns the
            residual vector of a single point.
        weights : per-condition weights ``w_m`` (default: all ones).
        target_ratio : target decrease ratio ϱ*; defaults to the constructor
            value.

        Returns
        -------
        loss : float
            ``½ Σ_m w_m · (Σ r_m² / n_m)`` after the step (pre-step value if
            the step was rejected) — the sum of squares over all residual
            rows of condition ``m`` over its *collocation-point* count, not
            its row count; see the module docstring for the distinction and
            for how it relates to the JAX reference's normalisation.
        metrics : dict
            Diagnostics: ``accepted``, ``rho``, ``lam``, ``radius``,
            ``condition_mse`` (per-condition ``Σ r² / n_points``, see the
            module docstring), ``probe_radii``, ``probe_rhos``,
            ``sigma_max``, ``n_iter``.  ``lam``, ``radius`` and
            ``condition_mse`` are all post-decision: on a rejected step they
            report the values actually left in force (``radius`` is then the
            shrunk ``Δ/window_scale``, not the probed candidate), so
            ``metrics["radius"]`` always agrees with :attr:`radius`.
        """
        opts = self.param_groups[0]
        if weights is None:
            weights = [1.0] * len(conditions)
        if len(weights) != len(conditions):
            raise ValueError("len(weights) != len(conditions)")
        rho_target = float(opts["target_ratio"] if target_ratio is None
                           else target_ratio)

        flat = self._flat
        theta = flat.flatten()
        dtype, device = theta.dtype, theta.device
        D = theta.shape[0]
        gen = self._generator(device)
        tiny = torch.finfo(dtype).tiny

        s_res = opts["residual_sketch"]
        s_par = opts["parameter_sketch"]

        for i, (fn, pts) in enumerate(conditions):
            if pts.device != device or pts.dtype != dtype:
                raise ValueError(
                    f"condition {i}: points are {pts.dtype} on {pts.device}, "
                    f"but the model parameters are {dtype} on {device}")

        # ── 1. Doubly-sketched Jacobian, accumulated over conditions ──
        srct = make_srct(D, s_par, dtype=dtype, device=device, generator=gen,
                         pad=opts["srct_pad"])
        B = theta.new_zeros(s_res, s_par)
        r_sk = theta.new_zeros(s_res)
        cond_sumsq: list[Tensor] = []
        n_pts = [pts.shape[0] for _, pts in conditions]

        for i, (fn, pts) in enumerate(conditions):
            kern = self._kernels_for(i, fn)
            scale = math.sqrt(weights[i] / n_pts[i])
            ss = theta.new_zeros(())
            rows_per_pt = getattr(kern, "rows_per_point", None)
            # Evening this split changes the *sketch itself*, not merely the
            # order in which its contributions are summed: ``cs`` below is
            # drawn fresh per chunk and sized to the chunk, so moving the
            # boundaries redraws the CountSketch — and it also shifts every
            # later draw off this generator.  What comes out is a different
            # draw from the same distribution, not a different operator:
            # ``make_count_sketch`` hashes each of its ``n_rows`` rows into
            # exactly one of ``s_res`` buckets per hash function with a
            # ±1/√n_hashes sign at every chunk length, and the per-chunk
            # blocks stack into a CountSketch of the full row set exactly as
            # the ragged blocks did.  B and r_sk therefore move by the
            # sketch's own O(1/√s_res) noise, not merely in the last bits;
            # the step taken is a different admissible sketched step.
            # ``sub_batch_size`` is passed because the sketch kernel
            # reshapes its batch into that many rows per ``jacrev`` chunk
            # and rejects a chunk length that is not a multiple of it.
            for batch in self._split(pts, opts["batch_size"],
                                     opts["sub_batch_size"]):
                if rows_per_pt is None:
                    sub = opts["sub_batch_size"]
                    probe_r = kern._residual_rows(theta, batch[:sub])
                    rows_per_pt = probe_r.shape[0] // sub
                    kern.rows_per_point = rows_per_pt
                n_rows = batch.shape[0] * rows_per_pt
                cs = make_count_sketch(n_rows, s_res, opts["n_hashes"],
                                       dtype=dtype, device=device, generator=gen)
                Bb, rb_sk, rb = kern.sketch(theta, batch, srct, cs)
                B += scale * Bb
                r_sk += scale * rb_sk
                ss = ss + rb.square().sum()
            cond_sumsq.append(ss)

        w_t = torch.tensor(list(weights), dtype=dtype, device=device)
        n_t = torch.tensor([float(n) for n in n_pts], dtype=dtype, device=device)
        cond_mse_cur = torch.stack(cond_sumsq) / n_t                  # (M,)
        loss_cur = 0.5 * (w_t * cond_mse_cur).sum()

        # ── 2. Factorise the sketched core ──
        if self._factorisation(dtype) == "normal":
            S2, g, V = normal_factor(B, r_sk, rank=opts["factor_rank"],
                                     power=opts["factor_power"],
                                     generator=gen)
            S = S2.sqrt()
        else:
            U, S, V = svd_square(B, opts["svd_method"])
            g = S * (U.T @ r_sk)
            S2 = S * S

        # ── 3. Probe radii window ──
        min_r = self._min_radius(dtype)
        max_r = opts["max_radius"]
        cur_r = min(max(self._st["radius"], min_r), max_r)
        r_lo = max(cur_r / opts["window_scale"], min_r)
        r_hi = min(cur_r * opts["window_scale"], max_r)
        probe_radii = np.geomspace(r_lo, r_hi, opts["n_probes"])
        radii_t = torch.as_tensor(probe_radii, dtype=dtype, device=device)

        # ── 4. Secular solve, probe steps, probe losses ──
        probe_lams = solve_secular(S2, g, radii_t, opts["newton_iters"])
        steps_sk, preds = step_and_pred(S, g, V, probe_lams)
        cand = theta.unsqueeze(0) + lift_srct(steps_sk, srct, D)      # (q, D)

        probe_loss = theta.new_zeros(opts["n_probes"])
        for i, (fn, pts) in enumerate(conditions):
            kern = self._kernels_for(i, fn)
            ss = theta.new_zeros(opts["n_probes"])
            # Evening this split reassociates the fp64 sum of squares across
            # chunks, so ``probe_loss`` — hence ``probe_rhos``, hence the
            # PCHIP crossing and possibly the accepted radius — moves in its
            # last bits.  Bought with one ``sumsq`` trace+compile instead of
            # two, at an unchanged call count.
            for batch in self._split(pts, opts["probe_batch_size"]):
                ss = ss + kern.sumsq(cand, batch)
            probe_loss += (0.5 * weights[i] / n_pts[i]) * ss

        probe_rhos_t = (loss_cur - probe_loss) / (preds + tiny)

        # ── 5. Sync #1: pick the radius achieving the target ratio ──
        probe_rhos = probe_rhos_t.double().cpu().numpy()
        probe_lams_np = probe_lams.double().cpu().numpy()

        safe_rhos = np.minimum.accumulate(np.clip(probe_rhos, -1.0, 1.0))
        log_radii = np.log(probe_radii)
        fine_log_r = np.linspace(math.log(r_lo), math.log(r_hi),
                                 opts["pchip_grid"])
        fine_rho = pchip_interpolate(log_radii, safe_rhos, fine_log_r)

        is_above = fine_rho >= rho_target
        crossings = is_above[:-1] & ~is_above[1:]
        if crossings.any():
            last = int(np.nonzero(crossings)[0].max())
            final_rad = math.exp(0.5 * (fine_log_r[last] + fine_log_r[last + 1]))
        elif bool(is_above.all()):
            final_rad = r_hi
        else:
            final_rad = r_lo

        # ── 6. Final step at the chosen radius ──
        f_lam_t = solve_secular(
            S2, g, torch.tensor([final_rad], dtype=dtype, device=device),
            opts["newton_iters"])
        f_step_sk, f_pred = step_and_pred(S, g, V, f_lam_t)
        theta_trial = theta + lift_srct(f_step_sk, srct, D)[0]

        # ``probe_batch_size`` is the wrong budget for this pass.  It sizes
        # the probe pass's (q, b, k) residual intermediate at q = n_probes
        # candidates; here q = 1, so the same peak allocation buys n_probes
        # times the points per call.  Reusing the probe budget instead left
        # this pass dispatch-bound: ``sumsq`` at q = 1 is nearly flat in the
        # point count on an H100 (6.5 ms at 848 points, 7.5 ms at 16 384, so
        # ~3.5 ms of fixed cost against ~0.4 µs per point), which makes the
        # chunk count, not the work, the whole bill.  Measured on the
        # Burgers configuration at 50 000 + 10 000 points, probe batch 8 192,
        # 24 probes: this pass went from 9 calls / 32.5 ms to 2 calls /
        # 7.9 ms.  No whole-step figure is quoted: the change touches only
        # this pass, and the box it was measured on was contended enough
        # that a step-level A/B did not separate a ~25 ms effect from the
        # per-side spread (±70 ms).  Budget headroom against the pass, not
        # against the step.
        #
        # Numerically: the wider chunks reassociate the fp64 sum of squares
        # accumulated across batches, so ``loss_trial`` moves in its last
        # bits, and the acceptance test below is the strict
        # ``loss_trial_f < loss_cur_f`` — a marginal step can flip
        # accept/reject and take the trajectory elsewhere.  Nothing here is
        # byte-stable against artifacts trained before this change.
        #
        # ``max(1, n_probes)`` keeps the budget positive for a degenerate
        # ``n_probes <= 0`` (which fails later in the PCHIP search, not
        # here, and must not be turned into a confusing chunking error);
        # a ``None`` probe budget still means "one call per condition".
        pbs = opts["probe_batch_size"]
        trial_batch = (None if pbs is None
                       else pbs * max(1, opts["n_probes"]))
        trial_sumsq = []
        for i, (fn, pts) in enumerate(conditions):
            kern = self._kernels_for(i, fn)
            ss = theta.new_zeros(1)
            for batch in self._split(pts, trial_batch):
                ss = ss + kern.sumsq(theta_trial.unsqueeze(0), batch)
            trial_sumsq.append(ss[0])
        cond_mse_trial = torch.stack(trial_sumsq) / n_t
        loss_trial = 0.5 * (w_t * cond_mse_trial).sum()

        # ── 7. Sync #2: accept / reject ──
        scalars = torch.stack([loss_cur, loss_trial, f_pred[0], f_lam_t[0],
                               S.max()]).double().cpu().numpy()
        loss_cur_f, loss_trial_f, f_pred_f, f_lam_f, sigma_max = map(
            float, scalars)
        f_rho = (loss_cur_f - loss_trial_f) / (f_pred_f + float(tiny))
        accepted = math.isfinite(loss_trial_f) and loss_trial_f < loss_cur_f

        st = self._st
        if accepted:
            flat.write_(theta_trial)
            st["radius"] = final_rad
            st["lam"] = f_lam_f
            new_loss = loss_trial_f
            cond_mse = cond_mse_trial
        else:
            st["radius"] = r_lo
            new_loss = loss_cur_f
            cond_mse = cond_mse_cur
        st["rho"] = f_rho
        st["n_iter"] += 1

        metrics = {
            "loss": new_loss,
            "accepted": accepted,
            "rho": f_rho,
            "lam": st["lam"],
            "radius": st["radius"],
            "condition_mse": [float(x) for x in
                              cond_mse.double().cpu().numpy()],
            "probe_radii": probe_radii,
            "probe_rhos": safe_rhos,
            "probe_lams": probe_lams_np,
            "sigma_max": sigma_max,
            "n_iter": st["n_iter"],
        }
        return new_loss, metrics
