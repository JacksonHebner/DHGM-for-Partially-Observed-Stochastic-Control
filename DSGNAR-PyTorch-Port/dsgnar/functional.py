"""Functional bridges between ``nn.Module`` models and the optimiser core.

The optimiser works on a single flat parameter vector ``θ`` and needs to

* evaluate per-point residuals as pure functions of ``θ`` (for probes),
* build row-blocks of the residual Jacobian ``∂r/∂θ`` (for the sketch).

Both are expressed with :mod:`torch.func` transforms over *per-point*
residual functions, so batching happens through ``vmap`` and produces large,
GPU-friendly kernels.  On CUDA the resulting call graphs are traced flat with
``make_fx`` and compiled with ``torch.compile`` (TorchInductor), which fuses
the several-thousand-op functorch graphs into a handful of kernels — this is
what makes the port competitive with the JIT-compiled JAX reference.
"""

from __future__ import annotations

import contextlib
import logging
import time
import warnings
import weakref
from typing import Any, Callable, Sequence

import torch
from torch import Tensor
from torch.func import functional_call, jacrev, vmap

from .sketch import SRCT, CountSketch, apply_count_sketch, apply_srct

log = logging.getLogger(__name__)

__all__ = ["FlatParams", "ResidualKernels"]

# Kernel signatures TorchInductor has already refused, shared across the
# ``ResidualKernels`` instances built for one and the same residual.  A
# caller that drives several optimisers off a single residual closure (DHGM
# keeps one per role and switches optimiser as the sketch width changes)
# gets a fresh ``ResidualKernels`` — hence a fresh, empty ``_cache`` — for
# each of them, and Inductor's own on-disk cache stores successes only, so
# without this the dead trace-and-fail cost is paid again per optimiser.
#
# Keyed by the residual *callable itself*, mapped to the set of signatures
# refused for it.  Identity is the right granularity: it is what
# ``DSGNAR._kernels_for`` already uses to decide whether kernels may be
# reused, and every callable the ``step`` contract admits — plain function,
# closure, ``functools.partial``, callable instance, ``nn.Module`` — is
# hashable and weak-referenceable by identity.  Keying on the *code object*
# instead would be wrong twice over: it collapses to the type for anything
# without ``__code__`` (all partials would collide), and it merges every
# closure a factory emits, so a failure recorded for one would suppress
# compilation of a sibling closure computing different mathematics.
#
# The mapping is weak-keyed so a retired residual — which typically closes
# over a whole model, i.e. live GPU tensors — is not pinned for the life of
# the process.  Entries therefore last exactly as long as somebody can
# still present that residual to ``step``.  A stale hit only costs an eager
# run: nothing here can change a computed value.
#
# Each residual's set holds refusals at two granularities, because the
# exact signature alone would not in fact deliver the saving above.  The
# ``sketch`` signature embeds the sketch widths (they are not implied by
# ``pts``), and the swap that motivates the memo is precisely a change of
# width: DHGM's actor–critic schedule runs the small-sketch rounds at
# ``actor_dsgnar_small_sketch`` and the rest at ``actor_dsgnar_full_sketch``
# (3 500 → 7 000 by default), holding one residual closure per role across
# both.  A refusal recorded only at width 3 500 would leave the width-7 000
# trace to be paid in full — the swap the memo exists to cover.  So an
# *observed* refusal is also recorded under a shape-free secondary key,
# ``(kind, dtype, device)``, and lookups consult both.
#
# Dropping the shapes cannot suppress compilation of genuinely different
# mathematics.  The secondary key is still scoped to one residual callable
# and one kernel kind, and within those the FX graph ``make_fx`` produces
# is the same op sequence at every signature — only the constant extents
# differ.  Inductor's refusals are properties of that op sequence together
# with the dtype and device, all of which the secondary key retains.  It is
# also strictly *more* conservative than the extrapolation ``_maybe_compile``
# already performs, which carries a refusal across kinds (a ``sketch``
# refusal disables the instance's ``sumsq`` compile too).  And the worst
# case remains what it is for every entry here — a needless eager run,
# never a wrong number — so the trade is worth taking.
#
# One entry family in these sets is not a refusal at all: ``_PLAIN_CAT``
# below records that a residual compiles once a specific Inductor lowering
# is suppressed.  It rides in the same map because it has exactly the same
# lifetime and scope — one verdict per residual callable, dead the moment
# nobody can present that residual again.
_compile_failed: "weakref.WeakKeyDictionary[Callable, set]" = \
    weakref.WeakKeyDictionary()

# Prefix marking a secondary, shape-free entry.  Exact signature keys begin
# with the kernel kind (``"sketch"``/``"sumsq"``), so the two families of
# entry can share one set without any chance of collision.
_ANY_SHAPE = "any-shape"

# Marker recorded in the same per-residual set when Inductor refused the
# graph but accepted it with the ``cat`` lowering below forced down its
# ordinary path.  Deliberately carries neither shapes nor kernel kind: the
# offending pattern is a property of the *residual's* op sequence, and the
# forced lowering is always valid, so extrapolating it costs at worst a
# little fusion, whereas not extrapolating costs a dead Inductor attempt
# (minutes, at production shapes) on every other signature of the same
# residual.
_PLAIN_CAT = ("plain-cat",)


def _coarse_key(key: tuple) -> tuple:
    """Shape-free companion to an exact signature key.

    Relies on the convention every key builder below follows — a signature
    is ``(kind, *shapes, dtype, device)`` — and keeps everything but the
    shapes, which are the only part of the graph that varies across the
    optimiser swap this memo has to survive."""
    return (_ANY_SHAPE, key[0], key[-2], key[-1])


def _is_backend_failure(exc: BaseException) -> bool:
    """True for the wrapper ``torch.compile`` raises when its *backend*
    refused the graph, as opposed to an error in the computation itself.
    Resolved by class where the private module exposes it (so subclasses
    match too) and by name otherwise, so a torch release that moves the
    symbol degrades to the name test rather than to re-raising."""
    try:
        from torch._dynamo.exc import BackendCompilerFailed
    except Exception:          # pragma: no cover - private module moved
        pass
    else:
        if isinstance(exc, BackendCompilerFailed):
            return True
    return type(exc).__name__ == "BackendCompilerFailed"


@contextlib.contextmanager
def _plain_cat_lowering():
    """Force TorchInductor's ``cat`` down its ordinary ``ConcatKernel``
    path for the duration of the block.  Yields True if the override took.

    TorchInductor 2.6 has a second, fused lowering for ``cat``
    (``lowering.pointwise_cat``) that materialises no intermediate: it
    emits the concatenation as one masked-load pointwise kernel, indexing
    input ``i`` at ``Identity(idx - offset_i)``.  The ``Identity`` wrapper
    is there to stop SymPy expanding the index expression, and it is fine
    until two such lowerings nest.  When the *inner* operand of a
    ``cat``-of-``cat`` is lowered the same way, its ``ops.index_expr``
    receives the outer ``Identity`` and Inductor's index propagation tries
    to constant-fold it, i.e. calls ``int()`` on a SymPy expression whose
    head is ``Identity`` — and SymPy raises ``TypeError: Expected a number
    but got Identity:``, surfaced as ``BackendCompilerFailed``.  Nothing
    about the graph is wrong; the fused lowering simply cannot express it.
    (DHGM's A2 residual hits this in its exact-minimiser branch, which
    assembles the 2x2 box-QP system as a stack of stacks.)

    ``ConcatKernel`` is the *only* other lowering ``cat`` has, is what
    Inductor already uses unconditionally on CPU, and performs the same
    copy.  Cost of the override: none arithmetically — a concatenation
    moves values, it does not combine them — but the concatenated buffer
    is materialised rather than fused into its consumer, so the graph
    splits into different kernels and reductions downstream of it can
    reassociate.  Results therefore move in the last bits against a run
    that used the fused form (they move against eager in the last bits
    either way; see ``_maybe_compile``).

    Scope: the swap is a module attribute of ``torch._inductor.lowering``,
    resolved by name at lowering time, so it is process-global while the
    block runs.  It is only ever entered around a single Inductor
    compilation on the calling thread, and restored in ``finally``.
    Inductor's on-disk graph cache does not key on it, so an entry
    compiled under the override may later be reused outside one (and vice
    versa) — harmless, since both lowerings compute the same values.
    """
    try:
        from torch._inductor import ir
        from torch._inductor import lowering as _lowering
        from torch._inductor.ir import TensorBox
    except Exception:          # pragma: no cover - private module moved
        yield False
        return
    orig = getattr(_lowering, "pointwise_cat", None)
    if orig is None:           # pragma: no cover - lowering renamed
        yield False
        return

    def _concat_kernel_cat(inputs, dim=0):
        return TensorBox(ir.ConcatKernel.create(inputs, dim))

    _lowering.pointwise_cat = _concat_kernel_cat
    try:
        yield True
    finally:
        _lowering.pointwise_cat = orig


class FlatParams:
    """Flatten a module's trainable parameters into one vector (and back).

    Only parameters with ``requires_grad=True`` participate; everything else
    (frozen parameters, buffers) is treated as a constant of the model.
    """

    def __init__(self, module: torch.nn.Module):
        self.module = module
        self.names: list[str] = []
        self.shapes: list[torch.Size] = []
        self.numels: list[int] = []
        params = []
        for name, p in module.named_parameters():
            if p.requires_grad:
                self.names.append(name)
                self.shapes.append(p.shape)
                self.numels.append(p.numel())
                params.append(p)
        if not params:
            raise ValueError("model has no trainable parameters")
        devices = {p.device for p in params}
        dtypes = {p.dtype for p in params}
        if len(devices) != 1:
            raise ValueError(f"parameters live on multiple devices: {devices}")
        if len(dtypes) != 1:
            raise ValueError(
                f"parameters have mixed dtypes: {dtypes}; DSGNAR requires a "
                "uniform floating dtype (call model.float()/model.double())")
        self._params = params
        self.n_params = sum(self.numels)

    @property
    def device(self) -> torch.device:
        return self._params[0].device

    @property
    def dtype(self) -> torch.dtype:
        return self._params[0].dtype

    def refresh(self) -> None:
        """Re-read parameter tensors from the module (after dtype/device moves)."""
        self.__init__(self.module)

    def flatten(self) -> Tensor:
        """Current parameter values as one detached vector."""
        return torch.cat([p.detach().reshape(-1) for p in self._params])

    def unflatten_dict(self, theta: Tensor) -> dict[str, Tensor]:
        """Split ``θ`` into a name→tensor dict of parameter views."""
        out: dict[str, Tensor] = {}
        off = 0
        for name, shape, n in zip(self.names, self.shapes, self.numels):
            out[name] = theta[off:off + n].view(shape)
            off += n
        return out

    def write_(self, theta: Tensor) -> None:
        """Copy ``θ`` back into the module parameters (in place)."""
        with torch.no_grad():
            off = 0
            for p, n in zip(self._params, self.numels):
                p.copy_(theta[off:off + n].view(p.shape))
                off += n

    def point_fn(self, residual_fn: Callable) -> Callable[[Tensor, Tensor], Tensor]:
        """``(θ, coords) → residual`` for a single collocation point.

        ``residual_fn(u, coords)`` receives ``u``, a plain function evaluating
        the model at ``coords`` with parameters ``θ``.
        """
        module = self.module
        unflatten = self.unflatten_dict

        def fn(theta: Tensor, coords: Tensor) -> Tensor:
            params = unflatten(theta)
            u = lambda c: functional_call(module, params, (c,))
            r = residual_fn(u, coords)
            return r.reshape(-1)

        return fn


class ResidualKernels:
    """Builds (and optionally compiles) the batched kernels for one condition.

    Three kernels per condition:

    * ``sketch(θ, pts, srct…, cs…) → (B_contrib, r_sketch_contrib, r)`` —
      Jacobian rows via ``vmap(jacrev(chunk))``, SRCT column sketch, and
      CountSketch row compression, fused in one graph.
    * ``sumsq(Θ, pts) → (q,)`` — residual sum-of-squares for a batch of
      candidate parameter vectors (used for probe and final-step evaluation).

    Kernels are cached per input signature (shapes/dtype/device), so the
    cost of tracing + compiling is paid once per configuration, mirroring
    XLA's JIT warm-up in the JAX reference.
    """

    def __init__(self, flat: FlatParams, residual_fn: Callable, *,
                 sub_batch_size: int, residual_sketch: int,
                 compile_mode: str = "auto",
                 srct_row_chunk: int | None = None):
        self.flat = flat
        self.residual_sketch = residual_sketch
        self.sub_batch_size = sub_batch_size
        self.compile_mode = compile_mode
        self.srct_row_chunk = srct_row_chunk
        self._cache: dict[tuple, Callable] = {}
        self._compile_disabled = False
        # Set once this residual has been shown to need Inductor's unfused
        # ``cat`` lowering (see ``_plain_cat_lowering``).
        self._plain_cat = False
        # Key into the shared failure memo: the residual callable itself,
        # which this instance keeps alive for as long as it can be used.
        self._fn_id = residual_fn

        point = flat.point_fn(residual_fn)

        def chunk(theta: Tensor, xs: Tensor) -> tuple[Tensor, Tensor]:
            r = vmap(point, in_dims=(None, 0))(theta, xs).reshape(-1)
            return r, r

        jac_chunk = vmap(jacrev(chunk, argnums=0, has_aux=True),
                         in_dims=(None, 0))
        sub = sub_batch_size
        s_res = residual_sketch
        row_chunk = srct_row_chunk

        # Plain fixed-arity closures: make_fx cannot trace bound methods.
        def sketch_fn(theta: Tensor, pts: Tensor, signs: Tensor,
                      perm: Tensor, indices: Tensor, cs_signs: Tensor,
                      cs_buckets: Tensor) -> tuple[Tensor, Tensor, Tensor]:
            n = pts.shape[0]
            xs = pts.view(n // sub, sub, pts.shape[-1])
            J, r = jac_chunk(theta, xs)        # (nc, sub·k, D), (nc, sub·k)
            J = J.reshape(-1, theta.shape[0])
            r = r.reshape(-1)
            J_right = apply_srct(J, SRCT(signs, perm, indices), row_chunk)
            B, r_sk = apply_count_sketch(
                J_right, r, CountSketch(cs_signs, cs_buckets), s_res)
            return B, r_sk, r

        def sumsq_fn(thetas: Tensor, pts: Tensor) -> Tensor:
            r = vmap(vmap(point, in_dims=(None, 0)), in_dims=(0, None)
                     )(thetas, pts)             # (q, b, k)
            return r.reshape(r.shape[0], -1).square().sum(dim=1)

        self._point = point
        self._sketch_fn = sketch_fn
        self._sumsq_fn = sumsq_fn

    def _residual_rows(self, theta: Tensor, pts: Tensor) -> Tensor:
        """Plain residual rows for one parameter vector (diagnostics)."""
        return vmap(self._point, in_dims=(None, 0))(theta, pts).reshape(-1)

    # -- compile machinery ------------------------------------------------

    def _failed_before(self, key: tuple) -> bool:
        """Has Inductor already refused this residual's graph — at this exact
        signature, or at any shape of the same kernel kind?  The second test
        is what carries a refusal across a change of sketch width; see the
        note on ``_compile_failed``."""
        try:
            seen = _compile_failed.get(self._fn_id, ())
        except TypeError:      # residual not hashable / weak-referenceable
            return False
        return key in seen or _coarse_key(key) in seen

    def _record_failure(self, key: tuple, *, observed: bool) -> None:
        """Persist a refusal, so a later ``ResidualKernels`` built for the
        same residual skips this signature instead of rediscovering it.

        ``observed`` says whether compilation of *this* signature was really
        attempted and refused, in which case the shape-free key is recorded
        alongside it and every other shape of the same kind is pre-empted
        too.  A verdict merely extrapolated from a sibling kernel records
        the exact signature only: it is already a guess, and widening a
        guess into a shape-free rule would let one refusal silence kernels
        two inferences away from any measurement."""
        try:
            seen = _compile_failed.setdefault(self._fn_id, set())
        except TypeError:      # residual not hashable / weak-referenceable
            return             # memoisation is an optimisation, not a rule
        seen.add(key)
        if observed:
            seen.add(_coarse_key(key))

    def _needs_plain_cat(self) -> bool:
        """Has this residual already been seen to need the unfused ``cat``
        lowering — on this instance, or on any earlier one?"""
        if self._plain_cat:
            return True
        try:
            return _PLAIN_CAT in _compile_failed.get(self._fn_id, ())
        except TypeError:      # residual not hashable / weak-referenceable
            return False

    def _record_plain_cat(self) -> None:
        """Persist that verdict, so every later signature of this residual
        compiles with the override on the first attempt instead of paying
        a doomed Inductor run to rediscover it."""
        self._plain_cat = True
        try:
            _compile_failed.setdefault(self._fn_id, set()).add(_PLAIN_CAT)
        except TypeError:      # residual not hashable / weak-referenceable
            pass               # memoisation is an optimisation, not a rule

    def _retry_plain_cat(self, gm, args: tuple):
        """Second Inductor attempt with the fused ``cat`` lowering
        suppressed; see ``_plain_cat_lowering`` for what that costs.

        Returns ``(compiled_fn, result)`` on success and None if Inductor
        refuses this graph too, in which case the caller falls back to
        eager exactly as before.  A non-backend exception is an error in
        the residual or its inputs and propagates untouched.
        """
        try:
            with _plain_cat_lowering() as active:
                if not active:
                    return None
                retried = torch.compile(gm, fullgraph=True, dynamic=False)
                out = retried(*args)
        except Exception as exc:
            if not _is_backend_failure(exc):
                raise
            log.debug("DSGNAR: retry without the fused cat lowering also "
                      "refused (%s)", exc)
            return None
        self._record_plain_cat()
        return retried, out

    def _maybe_compile(self, key: tuple, fn: Callable, args: tuple) -> Callable:
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        mode = self.compile_mode
        use_compile = (mode == "always") or (
            mode == "auto" and args[0].is_cuda)
        # Tracing costs tens of seconds and the Inductor attempt hundreds,
        # so never re-pay it for a graph already known to be unlowerable.
        if self._compile_disabled:
            # Some signature of this residual has already been refused, and
            # empirically all of a failing residual's signatures fail; skip
            # this one too, and persist the extrapolated verdict — at this
            # signature only — so a later ``ResidualKernels`` for this
            # residual skips it outright.  The worst case — a residual whose
            # ``sketch`` graph is refused but whose ``sumsq`` graph would
            # have lowered — costs an eager run, never a wrong number.
            use_compile = False
            self._record_failure(key, observed=False)
        elif self._failed_before(key):
            use_compile = False
        wrapped = fn
        if use_compile:
            try:
                from torch.fx.experimental.proxy_tensor import make_fx
                t_trace = time.perf_counter()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    gm = make_fx(fn, tracing_mode="real")(*args)
                    compiled = torch.compile(gm, fullgraph=True,
                                             dynamic=False)
                t_trace = time.perf_counter() - t_trace
                # torch.compile is lazy: TorchInductor only runs on the
                # first invocation, so backend failures (e.g. Inductor
                # mis-compiling a traced graph) surface as
                # BackendCompilerFailed at call time, past the guard
                # above.  Resolve the winner on the first call and pin it.
                # ``state`` is written only after a call returns, so a
                # concurrent or re-entrant first call at worst repeats the
                # (idempotent, side-effect-free) resolution; and an
                # unrelated exception leaves it unset, so the compiled
                # candidate is retried rather than silently retired.
                state: dict = {"fn": None}
                # If some earlier signature of this residual already needed
                # the unfused ``cat`` lowering, go straight to it: the first
                # attempt would refuse the graph for the same reason and
                # cost the whole Inductor run to say so.  The override only
                # has to cover the call that *compiles* — lowering runs
                # once per graph, and the pinned artifact below re-executes
                # without touching it.
                plain = self._plain_cat = self._needs_plain_cat()

                def wrapped(*a, _c=compiled, _e=fn, _k=key, _s=state,
                            _self=self, _t=t_trace, _g=gm, _p=plain):
                    if _s["fn"] is not None:
                        return _s["fn"](*a)
                    t0 = time.perf_counter()
                    try:
                        if _p:
                            with _plain_cat_lowering():
                                out = _c(*a)
                        else:
                            out = _c(*a)
                    except Exception as exc:
                        # Only a *backend* refusal may be swallowed: the
                        # graph never ran, so re-running it eagerly is
                        # exact.  Anything else is an error in the residual
                        # or its inputs and must reach the caller intact.
                        if not _is_backend_failure(exc):
                            raise
                        # One refusal mode is a lowering bug, not a real
                        # limit on the graph: retry with Inductor's fused
                        # ``cat`` suppressed before giving up.  Compiled
                        # numbers still match eager to roundoff, so the
                        # only cost of the retry succeeding is that this
                        # kernel now runs compiled — it moves in the last
                        # bits against the eager run it used to be.
                        if not _p:
                            again = _self._retry_plain_cat(_g, a)
                            if again is not None:
                                _s["fn"], out = again
                                log.info(
                                    "DSGNAR: TorchInductor refused %s with "
                                    "its fused cat lowering (%s); "
                                    "recompiled without it", _k, exc)
                                return out
                        _self._compile_disabled = True
                        _self._record_failure(_k, observed=True)
                        log.warning(
                            "DSGNAR: TorchInductor failed for %s after "
                            "%.0f s of trace+compile (%s); falling back to "
                            "eager execution and skipping compilation for "
                            "the remaining kernels of this residual, at "
                            "this and every other shape — pass "
                            "compile_mode='off' to skip it up front",
                            _k, _t + time.perf_counter() - t0, exc)
                        _s["fn"] = _e
                        return _e(*a)
                    _s["fn"] = _c
                    return out
            except Exception as exc:  # pragma: no cover - defensive fallback
                self._compile_disabled = True
                self._record_failure(key, observed=True)
                log.warning("DSGNAR: compilation failed for %s (%s); "
                            "falling back to eager execution", key, exc)
                wrapped = fn
        self._cache[key] = wrapped
        return wrapped

    # -- public entry points ----------------------------------------------

    def sketch(self, theta: Tensor, pts: Tensor, srct: SRCT, cs: CountSketch
               ) -> tuple[Tensor, Tensor, Tensor]:
        if pts.shape[0] % self.sub_batch_size:
            raise ValueError(f"batch of {pts.shape[0]} points not divisible "
                             f"by sub_batch_size={self.sub_batch_size}")
        args = (theta, pts, srct.signs, srct.perm, srct.indices,
                cs.signs, cs.buckets)
        # The key must name everything make_fx bakes into the graph.  Not
        # just shapes (traced with ``dynamic=False``) and dtype: factory
        # ops carry a *device* too — ``dct2_ortho``'s ``arange``/``full``,
        # ``apply_count_sketch``'s ``new_zeros`` — so a graph traced on one
        # device is invalid on any other.  The sketch widths and the hash
        # count are not implied by ``pts``, so they are keyed via the
        # operator shapes.
        key = ("sketch", theta.shape, pts.shape, srct.indices.shape,
               cs.buckets.shape, theta.dtype, theta.device)
        fn = self._maybe_compile(key, self._sketch_fn, args)
        return fn(*args)

    def sumsq(self, thetas: Tensor, pts: Tensor) -> Tensor:
        args = (thetas, pts)
        key = ("sumsq", thetas.shape, pts.shape, thetas.dtype,
               thetas.device)
        fn = self._maybe_compile(key, self._sumsq_fn, args)
        return fn(*args)
