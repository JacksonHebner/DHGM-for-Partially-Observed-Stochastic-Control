"""Training-loop utilities: adaptive condition weights and stage switching.

These implement ``UpdateWeights`` (Algorithm 4) and ``UpdateTargetRatio``
(Algorithm 5) of the paper, exactly as in the JAX reference trainer:

* :func:`update_weights` multiplicatively pulls each condition's weighted
  loss towards the mean and renormalises the weights to mean 1.
* :class:`TargetRatioController` watches the recent history of the
  regularisation λ; once its log-scale trend turns consistently upward
  (λ has passed its minimum), the target decrease ratio is escalated from
  the conservative first-stage value to the aggressive second-stage value.

They are deliberately small, framework-free pieces so the training loop
stays explicit and hackable — see ``examples/burgers_double_precision.py``
for the canonical two-pass (float32 warm-up → float64) loop.
"""

from __future__ import annotations

import numpy as np

__all__ = ["update_weights", "has_passed_minimum", "TargetRatioController"]


def update_weights(condition_mse: list[float], weights: list[float],
                   alpha: float = 0.05, eps: float = 1e-8) -> list[float]:
    """One multiplicative re-weighting step (paper Algorithm 4).

    ``condition_mse`` holds the *unweighted* per-condition mean squared
    residuals (as returned in ``metrics["condition_mse"]``); ``weights`` the
    current condition weights.  Returns the updated weights, renormalised so
    their mean is exactly 1.
    """
    weighted = [float(mse) * w for mse, w in zip(condition_mse, weights)]
    mean_wl = sum(weighted) / len(weighted)
    new = [w * (mean_wl / (wl + eps)) ** alpha
           for w, wl in zip(weights, weighted)]
    mean_w = sum(new) / len(new)
    return [w / mean_w for w in new]


def has_passed_minimum(sequence: list[float], window_size: int = 30,
                       min_slope: float = 1e-4,
                       min_correlation: float = 0.1) -> bool:
    """Detect whether a (λ) history has bottomed out and begun rising.

    Fits a line to the last ``window_size`` log₁₀ values; triggers when both
    the slope and the Pearson correlation of the upward trend exceed their
    thresholds.  Mirrors the JAX reference trainer bit for bit.
    """
    if len(sequence) < window_size:
        return False
    window = np.asarray(sequence[-window_size:], dtype=float)
    window = np.maximum(window, np.finfo(float).tiny)
    log_window = np.log10(window)
    x = np.arange(window_size)
    slope = np.polyfit(x, log_window, 1)[0]
    r = np.corrcoef(x, log_window)[0, 1]
    if np.isnan(r):
        return False
    return bool(slope > min_slope and r > min_correlation)


class TargetRatioController:
    """Two-stage target-ratio schedule (paper Algorithm 5).

    Feed it λ after every optimiser step; ``target`` starts at ``stage1`` and
    escalates permanently to ``stage2`` once the λ history (after a grace
    period) shows a sustained upward trend.
    """

    def __init__(self, stage1: float = 0.075, stage2: float = 0.5, *,
                 window_size: int = 30, grace_period: int = 80,
                 min_slope: float = 1e-4, min_correlation: float = 0.1):
        self.stage1 = stage1
        self.stage2 = stage2
        self.window_size = window_size
        self.grace_period = grace_period
        self.min_slope = min_slope
        self.min_correlation = min_correlation
        self.history: list[float] = []
        self.stage = 1

    @property
    def target(self) -> float:
        return self.stage1 if self.stage == 1 else self.stage2

    def update(self, lam: float) -> float:
        """Record λ from the last step; returns the (possibly escalated)
        target ratio to use for the next step."""
        self.history.append(float(lam))
        if (self.stage == 1 and len(self.history) > self.grace_period
                and has_passed_minimum(self.history, self.window_size,
                                       self.min_slope, self.min_correlation)):
            self.stage = 2
        return self.target
