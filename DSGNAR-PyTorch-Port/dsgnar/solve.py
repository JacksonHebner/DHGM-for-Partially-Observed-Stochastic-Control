"""High-level solve drivers: hybrid-precision training and time marching.

These reproduce the training loops of the reference implementation
(``trainer64.py``) as small, composable functions:

* :func:`warmup` — trigger JIT compilation on the real shapes (the analogue
  of the reference's dry run / ``precompile64``); optimiser state is reset
  afterwards, parameter progress from the warm-up steps is kept, matching
  the reference trainer.
* :func:`hybrid_solve` — one "slab": an optional short float32 pass (the
  paper's §4.2 hybrid-precision trick), then the main pass in the target
  precision until the trust-region radius reaches the convergence tolerance,
  with adaptive condition weights (Algorithm 4) and automatic two-stage
  target-ratio escalation (Algorithm 5).
* :func:`march` — sequential time marching (paper §4.4): each time slab is
  a fresh :func:`hybrid_solve`, initialised from the previous slab's model
  as its initial condition, with the parameters perturbed by a small
  multiple of a freshly initialised network between slabs.

``make_conditions`` callbacks return ``[(residual_fn, points), ...]`` for a
requested dtype; they are re-invoked at every pass, so collocation points
are resampled exactly as in the reference trainer.
"""

from __future__ import annotations

import copy
import time
from typing import Callable, Sequence

import torch

from .optimizer import DSGNAR
from .training import TargetRatioController, has_passed_minimum, update_weights

__all__ = ["warmup", "hybrid_solve", "march"]

MakeConditions = Callable[[torch.dtype], list]


def warmup(opt: DSGNAR, model: torch.nn.Module, make_conditions: MakeConditions,
           weights: Sequence[float], *, dtypes=(torch.float32, torch.float64),
           steps: int = 2, target_ratio: float = 0.075) -> float:
    """Run ``steps`` optimiser steps per dtype to trigger compilation.

    Returns the wall time spent. The optimiser state is reset afterwards;
    the parameter progress is kept (mirroring the reference dry run).
    """
    t0 = time.perf_counter()
    for dtype in dtypes:
        model.to(dtype=dtype)
        conds = make_conditions(dtype)
        for _ in range(steps):
            opt.step(conds, weights=list(weights), target_ratio=target_ratio)
    opt.reset()
    return time.perf_counter() - t0


def hybrid_solve(
    opt: DSGNAR,
    model: torch.nn.Module,
    make_conditions: MakeConditions,
    *,
    weights: Sequence[float],
    min_radius: float | None = None,
    final_dtype: torch.dtype = torch.float64,
    float32_steps: int = 10,
    stage1: float = 0.075,
    stage2: float = 0.5,
    lambda_window: int = 30,
    grace_period: int = 80,
    alpha: float = 0.05,
    history: dict | None = None,
    log: Callable[[str], None] | None = print,
    max_steps: int = 0,
) -> dict:
    """Train one slab: optional float32 pass, then ``final_dtype`` to
    convergence (``radius < min_radius``).

    .. note::
       **At medium-to-large sketches float64 is likely to be both faster and
       more accurate than float32, so the float32 warm pass buys less than it
       looks.**  The reason is that the two precisions take different
       factorisation routes (see :class:`dsgnar.DSGNAR`'s ``factorisation``):
       float64 gets the normal-equations route, an ``s x s`` eigendecom-
       position, while float32 gets the Jordan-Wielandt embedding, a
       ``2s x 2s`` one.  That route difference is worth 2.8x at ``s = 1000``
       rising to 6.8x at ``s = 10 000``, and float32 recovers very little of
       it: cuSOLVER's symmetric eigensolver is only ~1.2-1.4x faster in
       float32 than in float64 on an H100 (measured 0.119 vs 0.163 s at
       ``s = 3500``; 0.731 vs 0.864 s at ``s = 7000``), because it is
       dominated by tridiagonalisation traffic rather than by fp64 throughput.

       Float32 does keep a genuine ~2x on the residual/Jacobian side, which
       is memory-bound and *independent of the sketch*.  So this is an
       Amdahl crossover: below it the residual dominates and float32 is
       faster; above it the factorisation dominates and float64 wins on both
       speed and accuracy.  Equating the two puts the crossover where the
       residual cost falls below roughly twice the float32/float64
       factorisation gap — for a DHGM-scale residual (~1 s/step) that is
       around ``s ~ 3000-4000``, and by ``s = 7000`` float64 is ahead
       outright.

       The eigendecomposition ratios above are measured; the float32 cost of
       the ``2s x 2s`` embedding at large ``s`` is extrapolated from them
       rather than measured directly, so treat the crossover as an estimate.
       If your sketch is large, benchmark ``float32_steps=0`` before assuming
       the warm pass helps.

    ``min_radius`` is the *convergence tolerance*, which must sit strictly
    above the optimiser's own radius floor (``DSGNAR``'s ``min_radius``,
    1e-8 in float64 and 1e-4 in float32 by default): the step clamps the
    radius from below by that floor, so a tolerance at or below it can
    never be reached.  ``None`` resolves it from the optimiser — 1e-7 when
    that is reachable (the float64 default, and the historical value), and
    otherwise ten times the floor, the reference trainer's rule.

    Returns a history dict with per-step ``loss``, ``lam``, ``radius``,
    ``rho``, ``step_time``, ``weights`` lists plus ``t_compute`` and
    ``final_weights``.  Pass ``history`` to accumulate across slabs.
    """
    floor = opt._min_radius(final_dtype)
    if min_radius is None:
        min_radius = 1e-7 if floor < 1e-7 else 10.0 * floor
    elif min_radius <= floor and not max_steps:
        raise ValueError(
            f"min_radius={min_radius:g} is at or below the optimiser's "
            f"radius floor ({floor:g}) for {final_dtype}, so the "
            "convergence test can never fire; raise min_radius (e.g. to "
            f"{10.0 * floor:g}), lower DSGNAR's own min_radius, or pass "
            "max_steps to cap the pass")

    hist = history if history is not None else {}
    for k in ("loss", "lam", "radius", "rho", "step_time", "weights"):
        hist.setdefault(k, [])
    hist.setdefault("t_compute", 0.0)

    w = list(weights)
    controller = TargetRatioController(stage1, stage2,
                                       window_size=lambda_window,
                                       grace_period=grace_period)
    hybrid = float32_steps > 0 and final_dtype != torch.float32
    passes = ([(torch.float32, True)] if hybrid else []) + \
        [(final_dtype, False)]

    for dtype, is_warm_pass in passes:
        model.to(dtype=dtype)
        conditions = make_conditions(dtype)
        lam_history: list[float] = []
        steps = 0
        t_pass = 0.0
        while True:
            t0 = time.perf_counter()
            loss, m = opt.step(conditions, weights=w,
                               target_ratio=controller.target)
            dt = time.perf_counter() - t0
            t_pass += dt
            steps += 1

            # log before reweighting: like every other per-step field,
            # hist["weights"][k] must be what step k actually ran with
            # (the reference trainer logs in this order too)
            hist["weights"].append(list(w))
            w[:] = update_weights(m["condition_mse"], w, alpha=alpha)
            lam_history.append(m["lam"])
            hist["loss"].append(loss)
            hist["lam"].append(m["lam"])
            hist["radius"].append(opt.radius)
            hist["rho"].append(m["rho"])
            hist["step_time"].append(dt)

            if is_warm_pass:
                if steps >= float32_steps:
                    reason = f"float32 step limit ({float32_steps})"
                    break
                if opt.radius < 0.1:
                    reason = "radius below 0.1"
                    break
                if len(lam_history) > grace_period and has_passed_minimum(
                        lam_history, window_size=lambda_window):
                    reason = "float32 lambda plateau"
                    break
            else:
                controller.update(m["lam"])
                if opt.radius < min_radius:
                    reason = "radius below threshold"
                    break
                if max_steps and steps >= max_steps:
                    reason = f"step limit ({max_steps})"
                    break

        hist["t_compute"] += t_pass
        if log is not None:
            name = "float32 warm pass" if is_warm_pass else str(dtype)
            log(f"  {name}: {steps} steps in {t_pass:.1f}s — {reason} "
                f"| loss {loss:.3e}")

    hist["final_weights"] = list(w)
    return hist


def march(
    opt: DSGNAR,
    model: torch.nn.Module,
    model_factory: Callable[[], torch.nn.Module],
    slabs: Sequence[tuple[float, float]],
    make_conditions: Callable,
    *,
    weights: Sequence[float],
    perturb: float = 0.01,
    log: Callable[[str], None] | None = print,
    **solve_kwargs,
) -> tuple[list, dict]:
    """Sequential time marching over ``slabs = [(t0, t1), ...]``.

    ``make_conditions(dtype, t0, t1, prev_model)`` builds the conditions for
    one slab; ``prev_model`` is a frozen float64 snapshot of the previous
    slab's network (``None`` on the first slab) for initial-condition
    targets.  After each slab the parameters are perturbed in place by
    ``perturb`` times a freshly initialised network from ``model_factory``
    (paper §4.4), and the optimiser state is reset.

    Returns ``(slab_models, history)`` where ``slab_models`` is a list of
    ``(t0, t1, frozen_model)`` for stitched evaluation.
    """
    hist: dict = {}
    slab_models: list = []
    prev: torch.nn.Module | None = None

    for i, (t0, t1) in enumerate(slabs):
        if log is not None:
            log(f"slab {i + 1}/{len(slabs)}  t = {t0:.4f} → {t1:.4f}")
        hybrid_solve(
            opt, model,
            lambda dtype: make_conditions(dtype, t0, t1, prev),
            weights=weights, history=hist, log=log, **solve_kwargs)

        snapshot = copy.deepcopy(model).to(torch.float64)
        for p in snapshot.parameters():
            p.requires_grad_(False)
        slab_models.append((t0, t1, snapshot))
        prev = snapshot

        if i + 1 < len(slabs):
            fresh = model_factory()
            with torch.no_grad():
                for p, pf in zip(model.parameters(), fresh.parameters()):
                    p.add_(perturb * pf.to(device=p.device, dtype=p.dtype))
            opt.reset()

    return slab_models, hist
