"""DSGNAR — Doubly-Sketched Gauss–Newton with Adaptive Ratio, for PyTorch.

A high-performance port of the optimiser of Webb, Jerad & Cartis,
"An Optimisation Framework for the Well-Conditioned Training of
Physics-Informed Neural Networks" (arXiv:2607.02194), usable like any other
``torch.optim`` optimiser::

    from dsgnar import DSGNAR

    opt = DSGNAR(model, residual_sketch=2000, parameter_sketch=2000)
    loss, metrics = opt.step(conditions, weights=w, target_ratio=0.075)

Runs on CPU and CUDA, in float32 and float64.
"""

from .optimizer import DSGNAR
from . import operators
from .nn import MLP, SIREN, PeriodicEmbedding
from .solve import hybrid_solve, march, warmup
from .training import TargetRatioController, has_passed_minimum, update_weights

__version__ = "0.1.0"

__all__ = [
    "DSGNAR",
    "operators",
    "MLP",
    "SIREN",
    "PeriodicEmbedding",
    "TargetRatioController",
    "has_passed_minimum",
    "update_weights",
    "hybrid_solve",
    "march",
    "warmup",
    "__version__",
]
