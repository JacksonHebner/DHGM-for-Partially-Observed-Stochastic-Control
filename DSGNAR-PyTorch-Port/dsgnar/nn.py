"""Reference network architectures for PINN training with DSGNAR.

These mirror the architectures of the JAX reference implementation,
including their initialisation schemes, so results are directly comparable.
All networks share one calling convention: the forward pass takes a *single*
coordinate vector ``(n_inputs,)`` and returns ``(n_outputs,)`` — the
optimiser batches with ``vmap``.  (The modules also work on batched inputs
``(batch, n_inputs)`` for plain evaluation, since every layer is written with
right-matmuls.)

The spatial input embedding maps each normalised coordinate to a
``[cos(2πx̃), sin(2πx̃)]`` pair (``periodic=True``), enforcing exact spatial
periodicity — the "hard constraint" used for Burgers/KdV/KS in the paper.
The trailing time coordinate, when present, passes through unchanged.

.. note::
   Constants inside ``forward`` are registered as buffers, never Python
   scalars: under forward-mode AD (used for the PDE derivatives) a Python
   scalar would silently promote tangents to float64.  Follow the same rule
   in custom architectures.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

# Shared with the sketching primitives: the one predicate that says whether a
# freshly built tensor belongs to a real run or to somebody's trace, and may
# therefore be memoised.  See :func:`dsgnar.sketch._materialised`.
from .sketch import _materialised

__all__ = ["PeriodicEmbedding", "SIREN", "MLP"]


class PeriodicEmbedding(nn.Module):
    """``x ↦ [cos(2πx̃), sin(2πx̃)] (+ t)`` with ``x̃`` normalised to [0, 1].

    ``time_dependent=True`` treats the last input coordinate as time and
    leaves it untransformed.

    The domain constants are kept as exact Python floats and materialised at
    the *working* dtype — deliberately not as buffers.  A buffer would be
    silently round-tripped through float32 by the hybrid warm-up recipe
    (``model.float()`` … ``model.double()``), corrupting π to eight
    significant digits; the embedding would then be minutely aperiodic and
    cap the achievable double-precision accuracy near √eps ≈ 1e-8.

    Materialising them on *every* forward pass, however, is two tensor
    constructions per call, and on CUDA each one is a blocking host→device
    copy out of pageable memory — a stream synchronisation for sixteen
    bytes.  So they are memoised per ``(dtype, device)`` instead.  The cache
    is a plain attribute, not a buffer or parameter, so ``.float()`` /
    ``.double()`` and ``state_dict`` still cannot see it: each precision
    gets its own entry built afresh from the Python floats, which is exactly
    the property the warm-up recipe needs.  It is also skipped whenever the
    constants would be built inside a transform that owns them (see
    :func:`dsgnar.sketch._materialised`) — notably under ``jacrev``, so the
    Jacobian kernels keep rebuilding them and only the plain and ``vmap``-ed
    evaluation paths take the cache.  Numerically nothing moves either way:
    the constants are the same floats.
    """

    def __init__(self, x_min: float | list, x_max: float | list,
                 n_inputs: int, time_dependent: bool = True):
        super().__init__()
        n_spatial = n_inputs - 1 if time_dependent else n_inputs
        as_list = lambda v: ([float(v)] * n_spatial if not hasattr(v, "__len__")
                             else [float(x) for x in v][:n_spatial])
        self.n_inputs = n_inputs
        self.n_spatial = n_spatial
        self.time_dependent = time_dependent
        self._lo = as_list(x_min)
        self._scale = [2.0 * math.pi / (hi - lo)
                       for lo, hi in zip(self._lo, as_list(x_max))]
        # (dtype, device) → the same two constants at that precision.  Not a
        # buffer: see the class docstring.
        self._consts: dict[tuple, tuple[Tensor, Tensor]] = {}

    @property
    def out_dim(self) -> int:
        return 2 * self.n_spatial + (1 if self.time_dependent else 0)

    def forward(self, coords: Tensor) -> Tensor:
        key = (coords.dtype, coords.device)
        got = self._consts.get(key)
        if got is None:
            # Rounded once, from the Python floats, straight to the working
            # dtype — never from a lower-precision tensor.
            lo = torch.tensor(self._lo, dtype=coords.dtype,
                              device=coords.device)
            scale = torch.tensor(self._scale, dtype=coords.dtype,
                                 device=coords.device)
            if _materialised(lo, scale):
                self._consts[key] = (lo, scale)
        else:
            lo, scale = got
        x = coords[..., :self.n_spatial]
        theta = (x - lo) * scale
        parts = [torch.cos(theta), torch.sin(theta)]
        if self.time_dependent:
            parts.append(coords[..., self.n_spatial:self.n_inputs])
        return torch.cat(parts, dim=-1)


class _SIRENLayer(nn.Module):
    """``h ↦ sin(exp(log ω) · (h Wᵀ + b))`` with per-layer trainable ω."""

    def __init__(self, in_dim: int, out_dim: int, omega: float, is_first: bool,
                 learnable_omega: bool = True,
                 generator: torch.Generator | None = None):
        super().__init__()
        W = torch.empty(out_dim, in_dim, dtype=torch.float64)
        b = torch.empty(out_dim, dtype=torch.float64)
        if is_first:
            limit = 1.0 / in_dim
            W.uniform_(-limit, limit, generator=generator)
            b.uniform_(-1.0, 1.0, generator=generator)
        else:
            limit = math.sqrt(6.0 / in_dim) / omega
            W.uniform_(-limit, limit, generator=generator)
            b.normal_(0.0, 0.01, generator=generator)
        self.W = nn.Parameter(W)
        self.b = nn.Parameter(b)
        log_omega = torch.tensor(math.log(omega), dtype=torch.float64)
        if learnable_omega:
            self.log_omega = nn.Parameter(log_omega)
        else:
            self.register_buffer("log_omega", log_omega)

    def forward(self, h: Tensor) -> Tensor:
        return torch.sin(torch.exp(self.log_omega) * (h @ self.W.mT + self.b))


class SIREN(nn.Module):
    """Sinusoidal representation network (Sitzmann et al., 2020) with the
    per-layer learnable frequency of the DSGNAR reference implementation.

    Parameters mirror the JAX reference: ``hidden_dims`` layer widths,
    ``omega_0``/``omega_hidden`` initial frequencies, optional periodic
    spatial embedding.  Weights are created in float64; cast the module
    (``.float()``/``.double()``) to select the working precision.
    """

    def __init__(
        self,
        *,
        hidden_dims: tuple[int, ...],
        n_inputs: int = 2,
        n_outputs: int = 1,
        x_min: float | list = -1.0,
        x_max: float | list = 1.0,
        periodic: bool = True,
        time_dependent: bool = True,
        omega_0: float = 1.0,
        omega_hidden: float = 1.0,
        learnable_omega: bool = True,
        generator: torch.Generator | None = None,
    ):
        super().__init__()
        self.embed = (PeriodicEmbedding(x_min, x_max, n_inputs, time_dependent)
                      if periodic else None)
        in_dim = self.embed.out_dim if periodic else n_inputs

        layers = []
        for i, h in enumerate(hidden_dims):
            layers.append(_SIRENLayer(
                in_dim, h,
                omega=omega_0 if i == 0 else omega_hidden,
                is_first=(i == 0), learnable_omega=learnable_omega,
                generator=generator))
            in_dim = h
        self.layers = nn.ModuleList(layers)

        W_out = torch.empty(n_outputs, in_dim, dtype=torch.float64)
        limit = math.sqrt(3.0 / in_dim)
        W_out.uniform_(-limit, limit, generator=generator)
        self.W_out = nn.Parameter(W_out)
        self.b_out = nn.Parameter(torch.zeros(n_outputs, dtype=torch.float64))

    def forward(self, coords: Tensor) -> Tensor:
        h = self.embed(coords) if self.embed is not None else coords
        for layer in self.layers:
            h = layer(h)
        return h @ self.W_out.mT + self.b_out


class MLP(nn.Module):
    """Tanh MLP with a trainable activation scale per hidden layer, matching
    the JAX reference (orthogonal hidden init with gain 5/3, LeCun-normal
    output, small-noise biases)."""

    def __init__(
        self,
        *,
        hidden_dims: tuple[int, ...],
        n_inputs: int = 2,
        n_outputs: int = 1,
        x_min: float | list = -1.0,
        x_max: float | list = 1.0,
        periodic: bool = False,
        time_dependent: bool = True,
        generator: torch.Generator | None = None,
    ):
        super().__init__()
        self.embed = (PeriodicEmbedding(x_min, x_max, n_inputs, time_dependent)
                      if periodic else None)
        in_dim = self.embed.out_dim if periodic else n_inputs
        gain = 5.0 / 3.0 if time_dependent else 1.0
        bias_scale = 0.01 if time_dependent else 0.05

        dims = (in_dim, *hidden_dims, n_outputs)
        weights, biases, scales = [], [], []
        for i, (d_in, d_out) in enumerate(zip(dims[:-1], dims[1:])):
            W = torch.empty(d_out, d_in, dtype=torch.float64)
            if i == len(hidden_dims):  # output layer: LeCun normal
                W.normal_(0.0, 1.0 / math.sqrt(d_in), generator=generator)
            else:
                torch.nn.init.orthogonal_(W, gain=gain, generator=generator)
            b = torch.empty(d_out, dtype=torch.float64)
            b.normal_(0.0, bias_scale, generator=generator)
            weights.append(nn.Parameter(W))
            biases.append(nn.Parameter(b))
            if i < len(hidden_dims):
                scales.append(nn.Parameter(torch.ones((), dtype=torch.float64)))
        self.weights = nn.ParameterList(weights)
        self.biases = nn.ParameterList(biases)
        self.act_scales = nn.ParameterList(scales)

    def forward(self, coords: Tensor) -> Tensor:
        h = self.embed(coords) if self.embed is not None else coords
        for W, b, a in zip(self.weights[:-1], self.biases[:-1], self.act_scales):
            h = torch.tanh(a * (h @ W.mT + b))
        return h @ self.weights[-1].mT + self.biases[-1]
