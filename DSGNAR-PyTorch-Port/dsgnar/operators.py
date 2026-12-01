"""Pointwise derivative helpers for writing PDE residuals.

A residual function acts on a single coordinate vector ``coords`` (shape
``(dim,)``); the optimiser vmaps it over a batch. ``u`` is a scalar field
written as a plain function of that vector, e.g. ``u = lambda c: model(c)[0]``.
The helpers below then read like the maths::

    u_t  = grad(u, coords, t_axis)
    u_x  = grad(u, coords, x_axis)
    u_xx = grad2(u, coords, x_axis)

All helpers use forward-mode AD (:func:`torch.func.jvp`), so they compose
freely under :func:`torch.func.vmap` and reverse-mode parameter Jacobians.

.. warning::
   **Python scalars and forward-mode AD do not mix.** Under ``torch.func.jvp``
   an expression such as ``2.0 * x`` on a float32 tensor produces a float32
   value but a *float64 tangent*, which breaks (or silently up-casts) the
   computation. Inside residual functions, hoist every scalar constant into a
   tensor of the right dtype/device (created *outside* any transformed code),
   or use :func:`scalar_like`. See the package README for details.
"""

from __future__ import annotations

from typing import Callable, Sequence

import torch
from torch import Tensor

__all__ = ["scalar_like", "basis", "grad", "grad2", "grad_n", "laplacian",
           "value_and_grad", "derivatives"]


def scalar_like(value: float, ref: Tensor) -> Tensor:
    """A 0-d constant tensor with the dtype/device of ``ref``.

    Safe to call inside transformed (vmap/jvp/jacrev) code: the tensor is
    created fresh from a Python scalar, so no wrapped tensor is captured.
    """
    return torch.tensor(value, dtype=ref.dtype, device=ref.device)


def basis(coords: Tensor, axis: int) -> Tensor:
    """The unit tangent vector :math:`e_{\\text{axis}}` matching ``coords``."""
    e = torch.zeros(coords.shape[-1], dtype=coords.dtype, device=coords.device)
    e[axis] = 1.0
    return e


def grad(u: Callable[[Tensor], Tensor], coords: Tensor, axis: int) -> Tensor:
    """First derivative ``∂u/∂x_axis`` at ``coords`` (forward mode)."""
    return torch.func.jvp(u, (coords,), (basis(coords, axis),))[1]


def grad2(u: Callable[[Tensor], Tensor], coords: Tensor, axis: int) -> Tensor:
    """Second derivative ``∂²u/∂x_axis²`` at ``coords``."""
    e = basis(coords, axis)

    def du(c: Tensor) -> Tensor:
        return torch.func.jvp(u, (c,), (e,))[1]

    return torch.func.jvp(du, (coords,), (e,))[1]


def grad_n(u: Callable[[Tensor], Tensor], coords: Tensor, axis: int,
           order: int) -> Tensor:
    """n-th derivative ``∂ⁿu/∂x_axisⁿ`` at ``coords``."""
    e = basis(coords, axis)
    g = u
    for _ in range(order):
        g = (lambda f: lambda c: torch.func.jvp(f, (c,), (e,))[1])(g)
    return g(coords)


def laplacian(u: Callable[[Tensor], Tensor], coords: Tensor,
              axes: Sequence[int] | None = None) -> Tensor:
    """Sum of second derivatives over ``axes`` (all axes by default)."""
    if axes is None:
        axes = tuple(range(coords.shape[-1]))
    out = None
    for a in axes:
        g2 = grad2(u, coords, a)
        out = g2 if out is None else out + g2
    return out


def value_and_grad(u: Callable[[Tensor], Tensor], coords: Tensor,
                   axis: int) -> tuple[Tensor, Tensor]:
    """``(u(coords), ∂u/∂x_axis)`` sharing one forward pass."""
    return torch.func.jvp(u, (coords,), (basis(coords, axis),))


def derivatives(u: Callable[[Tensor], Tensor], coords: Tensor, axis: int,
                order: int) -> tuple[Tensor, ...]:
    """``(u, ∂u, ∂²u, …, ∂ᵒu)`` along one axis, sharing all forward passes.

    Considerably cheaper than separate :func:`grad`/:func:`grad2`/... calls
    when several derivative orders of the same quantity are needed — each
    extra order reuses the whole lower-order jet instead of rebuilding it.
    ``u`` may be vector-valued (e.g. the full model), in which case every
    entry of the returned tuple has the output's shape.

    Example (viscous Burgers, one point)::

        u_val, u_x, u_xx = derivatives(u, xt, axis=0, order=2)
        u_t = grad(u, xt, axis=1)
    """
    e = basis(coords, axis)

    def jet(k: int) -> Callable[[Tensor], tuple[Tensor, ...]]:
        if k == 0:
            return lambda c: (u(c),)
        lower = jet(k - 1)

        def g(c: Tensor) -> tuple[Tensor, ...]:
            vals, tans = torch.func.jvp(lower, (c,), (e,))
            return tuple(vals) + (tans[-1],)

        return g

    return jet(order)(coords)
