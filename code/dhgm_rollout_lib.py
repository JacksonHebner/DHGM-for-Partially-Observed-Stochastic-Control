r"""
Shared primitives of the closed-loop evaluation: the rollout drivers
(dhgm_rollout_g.py, dhgm_rollout_a2.py, dhgm_rollout_b2.py,
dhgm_rollout_m2.py), the RL environment dhgm_rl_env.BeliefRLEnv (their
simulation loop), dhgm_rl_train.py and dhgm_compare_rl.py.

Contents:
  * initial beliefs: the two training beliefs of every controlled
    benchmark and the transfer beliefs of the RL comparison;
  * the random-number stream registry (score_seeds, select_seeds,
    transfer_seeds, train_seeds) and the closed-loop stream configuration
    (STREAM: 50,000 episodes x 1024 particles x 500 Euler steps);
  * the systematic resampler and the CRN-load-bearing initial draws;
  * the checkpoint-as-controller wrapper and the checkpoint/model guard;
  * the estimators: raw mean and se, paired differences, and the
    fraction of the no-control-to-full-information gap with its
    delta-method se;
  * the per-leg part files and the merge engine shared by the four
    rollout drivers (rollout_main).

Streams (one generator triple = physics, filter, resampling; every leg
at a condition consumes the SAME triple at the SAME batch shape, so
episode i of every leg sees the same X_0, B, W and filter randomness):
  score     training belief a:  (10_000 + a, 20_000 + a, 30_000 + a),
            shared by every rollout leg (DHGM, u = 0, full information,
            reference feedback) and by the RL scoring legs there;
  select    training belief a:  (110_000 + a, 120_000 + a, 130_000 + a),
            the 512-episode RL checkpoint-selection stream;
  transfer  per (benchmark, belief): (b, b + 10_000, b + 20_000) with
            b in 40_000..45_000 (TRANSFER_SEED_BASE);
  train     RL training: (7e6, 8e6, 9e6) + 1000 seed + a.
All seeds are distinct, so the streams are disjoint.  Episode draws
depend on the batch shape, so a stream is (seeds, n_roll) and n_roll is
recorded with every result.
"""

from __future__ import annotations

import dataclasses
import glob
import hashlib
import json
import os
import time

import numpy as np
import torch

from dhgm_common import (Model, actor_control, argmin_control, assemble_x,
                         batch_from_params, batch_from_params_torch,
                         terminal_G_params, to_torch)

# Table order of the 1-d liftings and of the 2-d tensor dictionaries.
LIFT_ORDER = ["hermite", "mixture", "fourier", "cdf", "gaussmom",
              "wquant", "hell", "entropic"]
LIFT_ORDER_2D = ["hermite2", "mixture2", "cdf2"]
MODES = ("exact", "actor")

# ---------------------------------------------------------------------------
# Initial beliefs
# ---------------------------------------------------------------------------

# Gaussian anchors (m0, v0) (v0 a variance) of B2, G2, G3; y0 = t0 = 0.
GAUSS_ANCHORS = [(0.0, 0.50), (1.5, 0.25)]
Y0 = 0.0
# Component width of the balanced two-mode anchors of A2 and M2.
MIX_SD = 0.25
# A2: (kind, m0, v0); "mix" is the 50/50 well mixture N(+-x_star, MIX_SD^2)
A2_ANCHORS = [("gauss", 0.0, 0.5 ** 2), ("mix", None, None)]
# M2: (kind, m0, v0) with 2-vector m0 and per-axis variances v0; "mix" is
# the two-branch mixture N((0, +-x_star), MIX_SD^2 I)
M2_ANCHORS = [("gauss", (0.0, 0.0), (1.0, 1.0)), ("mix", None, None)]

CONTROL_NAMES = {"A2": ("u_p", "u_s", "u_nu"),
                 "B2": ("u_p", "u_obs", "u_s"),
                 "G2": ("u_th", "u_ka", "u_h1", "u_h2", "u_s"),
                 "G3": ("u_1", "u_2", "u_3"),
                 "M2": ("u_r", "u_t", "u_s", "u_nu")}


def train_anchors(benchmark):
    """The two training (rollout) beliefs of a controlled benchmark."""
    return {"A2": A2_ANCHORS, "M2": M2_ANCHORS}.get(benchmark,
                                                    GAUSS_ANCHORS)


def _x_star(benchmark):
    return Model(benchmark=benchmark).x_star


# Transfer beliefs of the RL comparison (each with its own stream).
TRANSFER_BELIEFS = {
    "G2": {"mirror": (-1.5, 0.25)},
    "G3": {"mirror": (-1.5, 0.25)},
    "B2": {"mirror": (-1.5, 0.25)},
    "A2": {"well": ("gauss", -_x_star("A2"), 0.25 ** 2)},
    "M2": {"branchplus": ("gauss", (0.0, _x_star("M2")),
                          (0.25 ** 2, 0.25 ** 2)),
           "branchminus": ("gauss", (0.0, -_x_star("M2")),
                           (0.25 ** 2, 0.25 ** 2))},
}
TRANSFER_SEED_BASE = {("G2", "mirror"): 40_000, ("G3", "mirror"): 41_000,
                      ("B2", "mirror"): 42_000, ("A2", "well"): 43_000,
                      ("M2", "branchplus"): 44_000,
                      ("M2", "branchminus"): 45_000}

# ---------------------------------------------------------------------------
# Streams
# ---------------------------------------------------------------------------

# The closed-loop stream configuration: every leg at a condition uses it,
# so a change here changes every stream (and must be recorded).  Fixed
# physical step lengths: Euler step dt = 1/steps_per_unit = 1/500 and a
# decision every u_every = 5 steps (1/100 time units), so an episode has
# n_steps = 500 T Euler steps and 100 T decisions (G2/G3, T = 1: 500 and
# 100; A2, T = 5: 2500 and 500; B2/M2, T = 3: 1500 and 300).
STREAM = {"n_roll": 50_000, "n_particles": 1024, "steps_per_unit": 500,
          "u_every": 5}
N_SELECT = 512                 # RL checkpoint-selection episodes
QUICK_STREAM = {"n_roll": 256, "n_particles": 128, "steps_per_unit": 100,
                "u_every": 5}


def n_steps_for(mdl, steps_per_unit=500):
    """Euler steps per episode at a fixed step length 1/steps_per_unit."""
    n = int(round(steps_per_unit * mdl.T))
    assert abs(n - steps_per_unit * mdl.T) < 1e-9, (mdl.T, steps_per_unit)
    return n


def stream_config(mdl, base=None, **over):
    """The concrete stream configuration of a benchmark: base (STREAM)
    with n_steps derived from mdl.T, dt and the decision count."""
    cfg = dict(base or STREAM)
    cfg.update(over)
    cfg["n_steps"] = n_steps_for(mdl, cfg["steps_per_unit"])
    cfg["dt"] = mdl.T / cfg["n_steps"]
    cfg["n_decisions"] = cfg["n_steps"] // cfg["u_every"]
    cfg["T"] = mdl.T
    return cfg


# Controller belief-batch chunk per benchmark (peak-VRAM knob).  The
# controller is a per-belief map, but its outputs depend on the chunk
# shape at the last ulp (GEMM tiling), so every leg of a stream uses the
# same chunk and it is recorded in each result.  Measured to fit the
# heaviest leg of the benchmark in <= 40 GB at 1024 particles.
DEFAULT_CHUNK = {"G2": 4096, "G3": 4096, "B2": 4096, "A2": 4096,
                 "M2": 2048}


def score_seeds(a_i):
    """Scoring stream of training belief a_i (rollouts + RL scoring)."""
    return (10_000 + a_i, 20_000 + a_i, 30_000 + a_i)


def select_seeds(a_i):
    """RL checkpoint-selection stream of training belief a_i."""
    return (110_000 + a_i, 120_000 + a_i, 130_000 + a_i)


def transfer_seeds(benchmark, name):
    b = TRANSFER_SEED_BASE[(benchmark, name)]
    return (b, b + 10_000, b + 20_000)


def train_seeds(seed, a_i):
    """RL training streams of (seed, training belief a_i)."""
    return tuple(b + 1000 * seed + a_i
                 for b in (7_000_000, 8_000_000, 9_000_000))


def conditions(benchmark):
    """Evaluation conditions of a benchmark in table order:
    name -> {"anchor", "seeds", "train_index"} with names "a0", "a1"
    (training beliefs, scoring streams) and the transfer beliefs."""
    out = {}
    for a_i, anc in enumerate(train_anchors(benchmark)):
        out[f"a{a_i}"] = {"anchor": anc, "seeds": score_seeds(a_i),
                          "train_index": a_i}
    for name, anc in TRANSFER_BELIEFS[benchmark].items():
        out[name] = {"anchor": anc, "seeds": transfer_seeds(benchmark, name),
                     "train_index": None}
    return out


def all_seed_triples():
    """Every distinct registered seed triple (for the disjointness test;
    the training-belief scoring and selection triples are shared by all
    benchmarks by design, e.g. u = 0 on G2 and G3 is the same G1 run)."""
    trip = []
    for b in CONTROL_NAMES:
        for a in (0, 1):
            trip += [score_seeds(a), select_seeds(a)]
        trip += [transfer_seeds(b, n) for n in TRANSFER_BELIEFS[b]]
    for s in range(3):
        for a in (0, 1):
            trip.append(train_seeds(s, a))
    return sorted(set(trip))


def anchor_label(anchor):
    """JSON-safe description of an initial belief."""
    if isinstance(anchor[0], str):
        kind, m0, v0 = anchor
    else:
        kind, (m0, v0) = "gauss", anchor
    to = (lambda z: None if z is None else
          (list(z) if isinstance(z, (tuple, list)) else float(z)))
    return {"kind": kind, "m0": to(m0), "v0": to(v0), "y0": Y0}


def anchor_params(mdl: Model, anchor):
    """The belief as padded mixture parameters (r, m, v): K = 1 or 2,
    m and v of shape (1, K) (1-d) or (1, K, 2) (M2)."""
    if isinstance(anchor[0], str):
        kind, m0, v0 = anchor
    else:
        kind, (m0, v0) = "gauss", anchor
    if mdl.is_carousel():
        if kind == "gauss":
            return (np.array([[1.0]]), np.array([[list(m0)]]),
                    np.array([[list(v0)]]))
        s2 = MIX_SD ** 2
        return (np.array([[0.5, 0.5]]),
                np.array([[[0.0, mdl.x_star], [0.0, -mdl.x_star]]]),
                np.array([[[s2, s2], [s2, s2]]]))
    if kind == "gauss":
        return np.array([[1.0]]), np.array([[m0]]), np.array([[v0]])
    return (np.array([[0.5, 0.5]]),
            np.array([[-mdl.x_star, mdl.x_star]]),
            np.array([[MIX_SD ** 2, MIX_SD ** 2]]))


# ---------------------------------------------------------------------------
# Simulation primitives (CRN-load-bearing)
# ---------------------------------------------------------------------------

def _systematic_resample(x, logw, gen, thresh):
    """Systematic resampling of the beliefs with ESS < thresh.  One uniform
    per row is drawn on every call, so the generator stream does not
    depend on the data-dependent resampling times."""
    B, N = x.shape[0], x.shape[1]
    w = torch.softmax(logw, dim=1)
    ess = 1.0 / (w ** 2).sum(dim=1)
    u0 = torch.rand(B, 1, generator=gen, device=x.device)
    need = ess < thresh
    if not bool(need.any()):
        return x, logw
    pos = (torch.arange(N, device=x.device)[None, :] + u0) / N
    cdf = torch.cumsum(w, dim=1)
    idx = torch.searchsorted(cdf.contiguous(), pos).clamp(max=N - 1)
    if x.ndim == 3:
        # 2-d clouds (B, N, 2): gather whole particles
        x_rs = torch.gather(x, 1, idx[:, :, None].expand(-1, -1,
                                                         x.shape[2]))
        x = torch.where(need[:, None, None], x_rs, x)
    else:
        x_rs = torch.gather(x, 1, idx)
        x = torch.where(need[:, None], x_rs, x)
    logw = torch.where(need[:, None], torch.zeros_like(logw), logw)
    return x, logw


def _sample_init(mdl: Model, kind, m0, v0, shape, gen, dev):
    """Initial draws for a 1-d anchor: N(m0, v0) for "gauss", the 50/50
    mixture of N(+-x_star, MIX_SD^2) for "mix".  The draw order (normal,
    then component uniform, one generator) is load-bearing: every leg of
    an anchor must consume the CRN stream identically."""
    z = torch.randn(*shape, generator=gen, device=dev)
    if kind == "gauss":
        return m0 + np.sqrt(v0) * z
    comp = torch.rand(*shape, generator=gen, device=dev) < 0.5
    sign = 1.0 - 2.0 * comp.to(z.dtype)
    return sign * mdl.x_star + MIX_SD * z


def _sample_init_m2(kind, m0, v0, shape, gen, dev, mdl):
    """Carousel analogue of _sample_init, shape (..., 2): N(m0, diag v0)
    for "gauss", the 50/50 mixture of N((0, +-x_star), MIX_SD^2 I) for
    "mix".  Same load-bearing draw order (2-d normal, then component)."""
    z = torch.randn(*shape, 2, generator=gen, device=dev)
    if kind == "gauss":
        m = torch.tensor(m0, device=dev)
        sd = torch.tensor(v0, device=dev).sqrt()
        return m + sd * z
    comp = torch.rand(*shape, generator=gen, device=dev) < 0.5
    sign = 1.0 - 2.0 * comp.to(z.dtype)
    base = torch.stack([torch.zeros_like(sign), sign * mdl.x_star],
                       dim=-1)
    return base + MIX_SD * z


# ---------------------------------------------------------------------------
# Controllers
# ---------------------------------------------------------------------------

def make_controller(lift, net, mdl, mode, dev, use_fast=True):
    """Wrap a checkpoint as the rollout controller
    controller(r, x, Y, t_k) -> u of shape (n_env, n_ctrl).  The weighted
    cloud is read as the atomic empirical measure sum_i r_i delta_{x_i}
    (v = 0); the control is argmin_control (mode "exact"; the nested u_nu
    search on A2/M2) or the persisted actor through actor_control (which
    clamps it to the per-control box).  The cloud is passed to
    batch_from_params_torch as device tensors; a lifting whose torch path
    still reads numpy inputs gets host copies instead (decided on the
    first call; the values, hence the controls, are the same).  The
    wquant/hell/entropic charts use the fused atomic fast path
    (fast_chart_torch), verified against chart_torch on the first call
    (controller.fast_info reports the check); use_fast=False forces
    chart_torch."""
    actor = net.__dict__.get("_actor")
    if mode == "actor" and actor is None:
        raise RuntimeError("checkpoint carries no actor")
    host = {"on": None}
    fast = {"on": None if (use_fast and lift.name in FAST_CHARTS
                           and not mdl.is_carousel()) else False}

    def batch(r, x, Y, tn):
        if fast["on"] is None:
            # first call: verify the fused fast path against chart_torch
            # on (up to) 8 beliefs of this very cloud
            ok, err, key = fast_chart_check(lift, mdl, r[:8], x[:8], Y[:8])
            fast["on"] = ok
            fast["check"] = {"max_rel_err": err, "key": key, "ok": ok}
            print(f"    [fast chart {lift.name}] check vs chart_torch: "
                  f"max rel err {err:.1e} ({key}) -> "
                  f"{'fused path' if ok else '** chart_torch fallback **'}",
                  flush=True)
        if fast["on"]:
            return _fast_batch(lift, mdl, r, x, Y, tn, dev)
        if (getattr(lift, "kind", "linear") == "chart"
                and r.shape[0] > CHART_SLOW_ROWS):
            # chart_torch materializes (rows x N x n_grid) temporaries:
            # bound them (fixed sub-blocks, deterministic)
            parts = [batch(r[i:i + CHART_SLOW_ROWS],
                           x[i:i + CHART_SLOW_ROWS],
                           Y[i:i + CHART_SLOW_ROWS],
                           tn[i:i + CHART_SLOW_ROWS])
                     for i in range(0, r.shape[0], CHART_SLOW_ROWS)]
            return {k: torch.cat([p_[k] for p_ in parts], dim=0)
                    for k in parts[0]}
        v = torch.zeros_like(x)
        if host["on"] is None:
            try:
                out = batch_from_params_torch(lift, mdl, r, x, v, Y, tn,
                                              dev)
                host["on"] = False
                return out
            except (TypeError, RuntimeError) as exc:
                if "numpy" not in str(exc):
                    raise
                host["on"] = True
        if host["on"]:
            r, x, v, Y, tn = (a.cpu().numpy() for a in (r, x, v, Y, tn))
        return batch_from_params_torch(lift, mdl, r, x, v, Y, tn, dev)

    def controller(r, x, Y, t_k):
        tn = torch.full((r.shape[0],), float(t_k), device=r.device)
        bt = batch(r.detach(), x.detach(), Y.detach(), tn)
        if mode == "actor":
            with torch.no_grad():
                return actor_control(actor, assemble_x(bt))
        return argmin_control(mdl, net, bt).detach()

    controller.fast_info = fast
    return controller


# ---------------------------------------------------------------------------
# Atomic fast path of the nonlinear charts (wquant, hell, entropic)
# ---------------------------------------------------------------------------
#
# On a particle cloud (v = 0) every grid field of these charts is a
# weighted Gaussian kernel sum over the N atoms,
#     S[w, kappa](x_g) = sum_k w_k kappa((x_g - x_k)/s),
# with kernels phi/s, -(d/s) phi/s, ((d^2 - 1)/s^2) phi/s and Phi, and
# weights r, r x, r b1(x), r h(x, y).  chart_torch materializes ~300
# (rows x N x n_grid) float64 temporaries per call (13 h per 50,000-episode
# leg at N = 1024, n_grid = 2400).  _atomic_kernel_sums evaluates all
# sums in ONE fused Triton pass (no temporaries; fixed reduction order,
# deterministic); fast_chart_torch then repeats the chart's own
# (rows x n_grid) algebra.  make_controller checks the fast path against
# the lifting's chart_torch on the first chunk of every leg (relative
# 1e-9 on every key) and falls back to chart_torch if it disagrees, so a
# change of the chart code in dhgm_common cannot silently diverge.

try:                                   # the fused kernel needs Triton
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except Exception:                      # pragma: no cover
    triton = None

if triton is not None:
    @triton.jit
    def _ksum(X, WT, XG, O1, O2, O3, OF, PAR, K, G,
              NEED_F: tl.constexpr, BLOCK_G: tl.constexpr,
              BLOCK_K: tl.constexpr):
        # float scalars would be specialized to fp32: read (1/s,
        # 1/(sqrt(2 pi) s), cut) from a float64 tensor instead.  X rows
        # are sorted ascending, so a particle tile whose whole range lies
        # more than cut = KCUT s from the grid block contributes exactly
        # (to < 1e-20 relative) 0 to the phi-kernels and 0 or 1 to Phi
        inv_s = tl.load(PAR)
        cnorm = tl.load(PAR + 1)
        cut = tl.load(PAR + 2)
        row = tl.program_id(0)
        gb = tl.program_id(1)
        og = gb * BLOCK_G + tl.arange(0, BLOCK_G)
        gm = og < G
        xg = tl.load(XG + og, mask=gm, other=0.0)
        g_lo = tl.load(XG + gb * BLOCK_G)
        g_hi = tl.load(XG + tl.minimum(gb * BLOCK_G + BLOCK_G, G) - 1)
        a10 = tl.zeros([BLOCK_G], dtype=tl.float64)
        a11 = tl.zeros([BLOCK_G], dtype=tl.float64)
        a12 = tl.zeros([BLOCK_G], dtype=tl.float64)
        a13 = tl.zeros([BLOCK_G], dtype=tl.float64)
        a20 = tl.zeros([BLOCK_G], dtype=tl.float64)
        a21 = tl.zeros([BLOCK_G], dtype=tl.float64)
        a22 = tl.zeros([BLOCK_G], dtype=tl.float64)
        a30 = tl.zeros([BLOCK_G], dtype=tl.float64)
        f0 = tl.zeros([BLOCK_G], dtype=tl.float64)
        f1 = tl.zeros([BLOCK_G], dtype=tl.float64)
        xrow = X + row * K
        wrow = WT + row * 4 * K
        for k0 in range(0, K, BLOCK_K):
            x_lo = tl.load(xrow + k0)
            x_hi = tl.load(xrow + tl.minimum(k0 + BLOCK_K, K) - 1)
            near = (x_hi >= g_lo - cut) & (x_lo <= g_hi + cut)
            left = x_hi < g_lo - cut
            ok = k0 + tl.arange(0, BLOCK_K)
            km = ok < K
            if near:
                xk = tl.load(xrow + ok, mask=km, other=0.0)
                w0 = tl.load(wrow + ok, mask=km, other=0.0)
                w1 = tl.load(wrow + K + ok, mask=km, other=0.0)
                w2 = tl.load(wrow + 2 * K + ok, mask=km, other=0.0)
                w3 = tl.load(wrow + 3 * K + ok, mask=km, other=0.0)
                d = (xg[:, None] - xk[None, :]) * inv_s
                e = libdevice.exp(-0.5 * d * d) * cnorm      # phi(d)/s
                e2 = -d * inv_s * e                          # -(d/s)phi/s
                a10 += tl.sum(e * w0[None, :], axis=1)
                a11 += tl.sum(e * w1[None, :], axis=1)
                a12 += tl.sum(e * w2[None, :], axis=1)
                a13 += tl.sum(e * w3[None, :], axis=1)
                a20 += tl.sum(e2 * w0[None, :], axis=1)
                a21 += tl.sum(e2 * w1[None, :], axis=1)
                a22 += tl.sum(e2 * w2[None, :], axis=1)
                e3 = (d * d - 1.0) * inv_s * inv_s * e
                a30 += tl.sum(e3 * w0[None, :], axis=1)
                if NEED_F:
                    # Phi(d) = erfc(-d/sqrt2)/2: one ulp absolute
                    # everywhere, relative in the lower tail
                    P = 0.5 * libdevice.erfc(-d * 0.7071067811865476)
                    f0 += tl.sum(P * w0[None, :], axis=1)
                    f1 += tl.sum(P * w1[None, :], axis=1)
            if NEED_F:
                if left:
                    # the whole tile is far left of the block: Phi = 1
                    w0 = tl.load(wrow + ok, mask=km, other=0.0)
                    w1 = tl.load(wrow + K + ok, mask=km, other=0.0)
                    f0 += tl.sum(w0, axis=0)
                    f1 += tl.sum(w1, axis=0)
        tl.store(O1 + 4 * row * G + og, a10, mask=gm)
        tl.store(O1 + 4 * row * G + G + og, a11, mask=gm)
        tl.store(O1 + 4 * row * G + 2 * G + og, a12, mask=gm)
        tl.store(O1 + 4 * row * G + 3 * G + og, a13, mask=gm)
        tl.store(O2 + 3 * row * G + og, a20, mask=gm)
        tl.store(O2 + 3 * row * G + G + og, a21, mask=gm)
        tl.store(O2 + 3 * row * G + 2 * G + og, a22, mask=gm)
        tl.store(O3 + row * G + og, a30, mask=gm)
        if NEED_F:
            tl.store(OF + 2 * row * G + og, f0, mask=gm)
            tl.store(OF + 2 * row * G + G + og, f1, mask=gm)


# kernel cutoff in units of the mollifier width: phi(10)/phi(0) = 2e-22,
# 10^2 phi(10)/phi(0) < 1e-19, 1 - Phi(10) = 8e-24 (rounds to 0 in fp64)
KCUT = 10.0


def _ksum_triton():
    return None if triton is None else (_ksum, triton)


def _atomic_kernel_sums(x, wts, xg, s, need_f):
    """Fused kernel sums of an atomic batch.  x (n, K) atoms, wts
    (n, 4, K) weights [r, r x, r b1, r h], xg (G,), kernel width s.
    Returns K1 (n, 4, G) = sum_k w_ak phi(d)/s, K2 (n, 3, G) = sum_k w_ak
    (-d/s) phi(d)/s (a < 3), K3 (n, G) = sum_k r_k ((d^2-1)/s^2) phi/s and
    (need_f) KF (n, 2, G) = sum_k w_ak Phi(d) (a < 2), d = (x_g - x_k)/s.
    The Triton path sorts the atoms and skips particle tiles farther than
    KCUT s from a grid block (their terms are below 1e-19 relative);
    torch fallback (einsums, all pairs) without Triton.  xg must be
    ascending."""
    n, K = x.shape
    G = xg.shape[0]
    kt = _ksum_triton() if x.is_cuda else None
    if kt is None:
        d = (xg[None, None, :] - x[:, :, None]) / s
        e = torch.exp(-d ** 2 / 2.0) / (np.sqrt(2.0 * np.pi) * s)
        K1 = torch.einsum("nak,nkg->nag", wts, e)
        K2 = torch.einsum("nak,nkg->nag", wts[:, :3], -(d / s) * e)
        K3 = torch.einsum("nk,nkg->ng", wts[:, 0], (d ** 2 - 1.0) / s ** 2
                          * e)
        KF = (torch.einsum("nak,nkg->nag", wts[:, :2],
                           torch.special.ndtr(d)) if need_f else None)
        return K1, K2, K3, KF
    kern, triton = kt
    # sort the atoms per row (sums are order-free) so that tiles are
    # narrow and far tiles can be skipped
    x, idx = torch.sort(x, dim=1)
    wts = torch.gather(wts, 2, idx[:, None, :].expand(-1, wts.shape[1], -1))
    x = x.contiguous()
    wts = wts.contiguous()
    xg = xg.contiguous()
    K1 = torch.empty(n, 4, G, dtype=x.dtype, device=x.device)
    K2 = torch.empty(n, 3, G, dtype=x.dtype, device=x.device)
    K3 = torch.empty(n, G, dtype=x.dtype, device=x.device)
    KF = (torch.empty(n, 2, G, dtype=x.dtype, device=x.device)
          if need_f else K3)
    BLOCK_G, BLOCK_K = 64, 32
    grid = (n, triton.cdiv(G, BLOCK_G))
    par = torch.tensor([1.0 / s, 1.0 / (np.sqrt(2.0 * np.pi) * s),
                        KCUT * s], dtype=torch.float64, device=x.device)
    kern[grid](x, wts, xg, K1, K2, K3, KF, par, K, G, NEED_F=bool(need_f),
               BLOCK_G=BLOCK_G, BLOCK_K=BLOCK_K)
    return K1, K2, K3, (KF if need_f else None)


def _fast_fields(lift, mdl, r, x, y, s, need_f):
    """The chart grid fields of an atomic batch (v = 0)."""
    xg = lift._tt("xgrid", r.device)
    z = torch.zeros_like(x)
    if mdl.is_bimodal():
        b = mdl.drift_pair(x[:, :, None])[0][:, :, 0]
        h = (torch.tanh(mdl.h1 * x + mdl.h2 * y[:, None]) / mdl.sigma2)
    else:
        b, h = z, z
    wts = torch.stack([r, r * x, r * b, r * h], dim=1)
    K1, K2, K3, KF = _atomic_kernel_sums(x, wts, xg, s, need_f)
    return {"P0": K1[:, 0], "P1": K1[:, 1], "FP": K1[:, 2],
            "HP": K1[:, 3], "dP0": K2[:, 0], "dP1": K2[:, 1],
            "dFP": K2[:, 2], "ddP0": K3,
            "F": None if KF is None else KF[:, 0],
            "T1": None if KF is None else KF[:, 1]}


def _fast_wquant(lift, mdl, r, x, y):
    """WindowedQuantileLifting.chart_torch for v = 0 (same algebra)."""
    from dhgm_common import _legendre_windows_torch
    dev = r.device
    xg = lift._tt("xgrid", dev)
    W = lift._tt("wgrid", dev)
    fl = _fast_fields(lift, mdl, r, x, y, float(lift.eps), True)
    F, P0, dP0, P1, T1 = fl["F"], fl["P0"], fl["dP0"], fl["P1"], fl["T1"]
    M0 = P0 @ W
    M1 = P0 @ (W * xg)
    M2 = P0 @ (W * xg ** 2) - lift.eps ** 2 * M0
    c0 = M0
    Fbar = F / c0[:, None]
    om, omp = _legendre_windows_torch(Fbar, lift.p)
    wx = (W * xg)[None, :] * P0 / c0[:, None]
    coords = torch.einsum("ng,ngp->np", wx, om)
    a = mdl.a_tot()
    yc = y[:, None]
    if mdl.is_bimodal():
        S_G = -fl["FP"] + 0.5 * a * dP0
    else:
        S_G = -mdl.theta * P1 - mdl.kappa * yc * P0 + 0.5 * a * dP0
    T1c = T1 - Fbar * M1[:, None]
    if mdl.is_bimodal():
        HP = fl["HP"]
        # spectral cumulative integral on the chart grid, as chart_torch
        KH = HP @ lift._tt("khmat", dev).T
        mu0 = HP @ W
        S_z0 = KH - Fbar * mu0[:, None] - mdl.sigma12 * P0
    else:
        S_z0 = mdl.h1 * T1c / mdl.sigma2 - mdl.sigma12 * P0
        mu0 = (mdl.h1 * M1 + mdl.h2 * y * M0) / mdl.sigma2

    def dco(S):
        return -torch.einsum("ng,ngp->np", W[None, :] * S, om) / c0[:, None]

    def d2co(S1, S2, mua, mub, D1, D2):
        Gm = torch.einsum("ng,ngp->np", W[None, :] * S1 * S2, omp)
        return -Gm / c0[:, None] ** 2 \
            - (mua[:, None] * D2 + mub[:, None] * D1) / c0[:, None]

    aG, b0 = dco(S_G), dco(S_z0)
    g00 = d2co(S_z0, S_z0, mu0, mu0, b0, b0)
    out = dict(c=coords, aG=aG, b0=b0, g00=g00, M0=M0, M1=M1, M2=M2,
               OM0=mu0)
    if mdl.has_control():
        zz = torch.zeros_like(M1)
        dH1, dP, dDD = dco(T1c), dco(-P0), dco(dP0)
        out.update(dH1=dH1, dP=dP, dDD=dDD, dPI=torch.zeros_like(b0),
                   homq=torch.zeros_like(M0))
        if mdl.benchmark == "G2":
            out["dTH"] = dco(-P1)
        out["g0H1"] = d2co(S_z0, T1c, mu0, M1, b0, dH1)
        out["g0P"] = d2co(S_z0, -P0, mu0, zz, b0, dP)
        out["gH1H1"] = d2co(T1c, T1c, M1, M1, dH1, dH1)
        out["gH1P"] = d2co(T1c, -P0, M1, zz, dH1, dP)
        out["gPP"] = d2co(-P0, -P0, zz, zz, dP, dP)
    return out


def _fast_hell_entropic(lift, mdl, r, x, y):
    """HellingerLifting / EntropicLifting.chart_torch for v = 0."""
    dev = r.device
    xg = lift._tt("xgrid", dev)
    W = lift._tt("wgrid", dev)
    fl = _fast_fields(lift, mdl, r, x, y, float(lift.delta), False)
    P0, dP0, ddP0, P1, dP1 = (fl[k] for k in ("P0", "dP0", "ddP0", "P1",
                                              "dP1"))
    M0 = P0 @ W
    M1 = P0 @ (W * xg)
    M2 = P0 @ (W * xg ** 2) - lift.delta ** 2 * M0
    c0 = M0[:, None]
    ub = P0 / c0
    root = torch.sqrt(ub ** 2 + 4.0 * lift.eta ** 2)
    sp = 0.5 * (ub + root)
    a = mdl.a_tot()
    yc = y[:, None]
    if mdl.is_bimodal():
        Gd = -fl["dFP"] + 0.5 * a * ddP0
        HP = fl["HP"]
        z0d = HP - mdl.sigma12 * dP0
        om0 = HP @ W
    else:
        Gd = -mdl.theta * dP1 - mdl.kappa * yc * dP0 + 0.5 * a * ddP0
        z0d = (mdl.h1 * P1 + mdl.h2 * yc * P0) / mdl.sigma2 \
            - mdl.sigma12 * dP0
        om0 = (mdl.h1 * M1 + mdl.h2 * y * M0) / mdl.sigma2
    Wr = W[None, :]
    PsiT = lift._tt("Psi", dev).T
    if lift.name == "entropic":
        q1 = 0.5 * (1.0 + ub / root) / sp
        q2 = 2.0 * lift.eta ** 2 / (root ** 3 * sp) - q1 ** 2
        ell = torch.log(sp)
        Lam = ub * ell
        k1 = ell + ub * q1
        k2 = 2.0 * q1 + ub * q2
        mu0 = om0[:, None]

        def Dn(field, mass):
            return (field - ub * mass) / c0 if mass is not None \
                else field / c0

        def p1(D):
            return ((k1 * D) * Wr) @ PsiT

        def p2(Da, Db, ma, mb, Dxa, Dxb):
            Gm = ((k2 * Da * Db) * Wr) @ PsiT
            return Gm - (ma * Dxb + mb * Dxa) / c0

        zz = torch.zeros_like(mu0)
        DG, D0 = Dn(Gd, None), Dn(z0d, mu0)
        aG, b0 = p1(DG), p1(D0)
        out = dict(c=(Lam * Wr) @ PsiT, aG=aG, b0=b0,
                   g00=p2(D0, D0, mu0, mu0, b0, b0),
                   M0=M0, M1=M1, M2=M2, OM0=mu0[:, 0])
        if mdl.has_control():
            mH1 = M1[:, None]
            DH1, DP, DDD = Dn(P1, mH1), Dn(-dP0, None), Dn(ddP0, None)
            dH1, dP, dDD = p1(DH1), p1(DP), p1(DDD)
            out.update(dH1=dH1, dP=dP, dDD=dDD, dPI=torch.zeros_like(b0),
                       homq=torch.zeros_like(M0))
            if mdl.benchmark == "G2":
                out["dTH"] = p1(Dn(-dP1, None))
            out["g0H1"] = p2(D0, DH1, mu0, mH1, b0, dH1)
            out["g0P"] = p2(D0, DP, mu0, zz, b0, dP)
            out["gH1H1"] = p2(DH1, DH1, mH1, mH1, dH1, dH1)
            out["gH1P"] = p2(DH1, DP, mH1, zz, dH1, dP)
            out["gPP"] = p2(DP, DP, zz, zz, dP, dP)
        return out
    sp1 = 0.5 * (1.0 + ub / root)
    sp2 = 2.0 * lift.eta ** 2 / root ** 3
    phi = torch.sqrt(sp)
    phi1 = sp1 / (2.0 * phi)
    phi2 = sp2 / (2.0 * phi) - sp1 ** 2 / (4.0 * sp * phi)
    sqrtc = torch.sqrt(c0)
    rho = sqrtc * phi

    def direction_data(f):
        nu = (f * Wr).sum(dim=1, keepdim=True)
        return (f - ub * nu) / c0, nu / c0

    def p1(f):
        Du, aa = direction_data(f)
        return ((sqrtc * phi1 * Du + 0.5 * aa * rho) * Wr) @ PsiT

    def p2(f, g):
        Df, af = direction_data(f)
        Dg, ag = direction_data(g)
        val = sqrtc * (phi2 * Df * Dg - 0.5 * phi1 * (af * Dg + ag * Df)
                       - 0.25 * af * ag * phi)
        return (val * Wr) @ PsiT

    out = dict(c=(rho * Wr) @ PsiT, aG=p1(Gd), b0=p1(z0d),
               g00=p2(z0d, z0d), M0=M0, M1=M1, M2=M2, OM0=om0)
    if mdl.has_control():
        out["dP"] = p1(-dP0)
        out["dDD"] = p1(ddP0)
        out["dH1"] = p1(P1)
        out["dPI"] = p1(P0)
        out["homq"] = torch.full((y.shape[0],), 0.5, dtype=y.dtype,
                                 device=dev)
        if mdl.benchmark == "G2":
            out["dTH"] = p1(-dP1)
        out["g0H1"] = p2(z0d, P1)
        out["g0P"] = p2(z0d, -dP0)
        out["gH1H1"] = p2(P1, P1)
        out["gH1P"] = p2(P1, -dP0)
        out["gPP"] = p2(dP0, dP0)
    return out


# row block of the chart_torch fallback (~25 GB of temporaries at
# N = 1024, n_grid = 2400)
CHART_SLOW_ROWS = 64

FAST_CHARTS = {"wquant": _fast_wquant, "hell": _fast_hell_entropic,
               "entropic": _fast_hell_entropic}


def fast_chart_torch(lift, mdl, r, x, y):
    """chart_torch of a wquant/hell/entropic lifting on an atomic batch
    (r, x (n, N) device tensors, y (n,)), via the fused kernel sums."""
    return FAST_CHARTS[lift.name](lift, mdl, r, x, y)


def fast_chart_check(lift, mdl, r, x, y, rtol=1e-9):
    """Compare fast_chart_torch with lift.chart_torch on a batch: returns
    (ok, worst relative error, key).  Errors are relative to each key's
    max |value| (floor 1e-300)."""
    ref = lift.chart_torch(mdl, r, x, torch.zeros_like(x), y, r.device)
    got = fast_chart_torch(lift, mdl, r, x, y)
    worst, wk = 0.0, None
    if set(ref) != set(got):
        return False, float("inf"), sorted(set(ref) ^ set(got))
    for k in ref:
        a, b = ref[k], got[k]
        if a.shape != b.shape:
            return False, float("inf"), k
        sc = max(float(a.abs().max()), 1e-300)
        e = float((a - b).abs().max()) / sc
        if e > worst:
            worst, wk = e, k
    return worst < rtol, worst, wk


def _fast_batch(lift, mdl, r, x, y, tn, dev):
    """batch_from_params_torch for an atomic batch with the fast chart."""
    from dhgm_common import (bump_moments_torch,
                             mixture_raw_moments_torch)
    v = torch.zeros_like(x)
    d = fast_chart_torch(lift, mdl, r, x, y)
    d["y"] = y
    d["t"] = tn
    d.update(mixture_raw_moments_torch(r, x, v, dev))
    if mdl.has_bump_costs():
        d.update(bump_moments_torch(r, x, v, mdl, dev))
    return d


def chunk_controller(ctrl, max_chunk=1024):
    """Evaluate controller(r, x, Y, t) in belief-batch chunks of max_chunk
    (peak-memory knob: the lifting pairings materialize
    O(chunk x n_particles x n_features) float64 intermediates).  Exact up
    to last-ulp GEMM tiling effects, which depend on the chunk size."""
    def f(r, x, Y, t_k):
        n = r.shape[0]
        if n <= max_chunk:
            return ctrl(r, x, Y, t_k)
        return torch.cat(
            [ctrl(r[i:i + max_chunk], x[i:i + max_chunk],
                  Y[i:i + max_chunk], t_k)
             for i in range(0, n, max_chunk)], dim=0)
    return f


def clip_box(mdl: Model, u: torch.Tensor) -> torch.Tensor:
    """Per-control clamp to Model.u_bounds()."""
    lo, hi = mdl.u_bounds()
    return u.clamp(torch.as_tensor(lo, dtype=u.dtype, device=u.device),
                   torch.as_tensor(hi, dtype=u.dtype, device=u.device))


def fi_state_controller(benchmark, dev, fo_dir="results_fo"):
    """Full-information feedback controller(X, Y, t) -> u (n, n_ctrl) on
    the TRUE state: dhgm_fo_reference.load_fo_feedback (u_nu at its fully
    observed optimum 0 on A2/M2, clamped to Model.u_bounds()).  Returns
    (controller, ref); raises FileNotFoundError when no reference has
    been built and AssertionError when it is stale (load_fo)."""
    import dhgm_fo_reference as fo
    path = fo.fo_path(benchmark, fo_dir)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    fb = fo.load_fo_feedback(benchmark, dev, fo_dir)
    return fb, fb.ref


# Control-configuration fields: inert at u = 0, so a checkpoint may carry
# its own (e.g. a kappa_nu sweep) without changing the u = 0 leg or its
# kernel reference.  Every other field fixes the uncontrolled law or cost.
CONTROL_ONLY = ("kappa_u", "kappa_nu", "nu_gain", "nu_nodes", "nu_refine",
                "u_lo", "u_hi", "unu_lo", "unu_hi", "g_th", "g_ka", "g_h1",
                "g_h2", "g_s12", "g_push", "g_obs")


def sim_model(mdl_ck: Model, mdl_ref: Model, path: str, *,
              controlled_reference: bool = False) -> Model:
    """Return the checkpoint model for simulation after checking it
    against the reference model: only CONTROL_ONLY fields may differ, and
    none may with controlled_reference=True (an optimal-control reference
    or a fixed RL comparison)."""
    bad = [f.name for f in dataclasses.fields(mdl_ck)
           if (controlled_reference or f.name not in CONTROL_ONLY)
           and getattr(mdl_ck, f.name) != getattr(mdl_ref, f.name)]
    if bad:
        raise ValueError(f"{path}: checkpoint model disagrees with the "
                         "reference model on " + ", ".join(bad))
    return mdl_ck


def file_sha256(path):
    """Content identity for checkpoints and reproducibility certificates."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def net_prior_value(lift, net, mdl, r0, m0a, v0a, dev):
    """V_net = G + (T - t) N at the anchor belief, given as padded
    mixture parameters (K = 1 or 2); G via terminal_G_params."""
    y0 = np.array([Y0])
    t0 = np.array([0.0])
    bn = batch_from_params(lift, mdl, r0, m0a, v0a, y0, t0)
    with torch.no_grad():
        N = net(assemble_x(to_torch(bn, dev))).cpu().numpy()
    G = terminal_G_params(mdl, r0, m0a, v0a, y0)
    return float((G + (mdl.T - bn["t"]) * N)[0])


def gauss_prior_params(m0, v0):
    """The K = 1 Gaussian anchor as padded mixture parameters."""
    return np.array([[1.0]]), np.array([[m0]]), np.array([[v0]])


# ---------------------------------------------------------------------------
# Estimators (raw means and paired differences; no regression adjustment)
# ---------------------------------------------------------------------------

def _np(c):
    if isinstance(c, torch.Tensor):
        c = c.detach().cpu().numpy()
    return np.asarray(c, dtype=np.float64)


def leg_stats(cost):
    """Raw mean J and se = sd / sqrt(n) (ddof = 1) of one leg."""
    c = _np(cost)
    n = len(c)
    return {"J": float(c.mean()), "se": float(c.std(ddof=1) / np.sqrt(n)),
            "n": int(n)}


def paired_diff(cost_a, cost_b):
    """Paired difference a - b of two legs on one stream, {mean, se}
    (ddof = 1)."""
    d = _np(cost_a) - _np(cost_b)
    return {"mean": float(d.mean()),
            "se": float(d.std(ddof=1) / np.sqrt(len(d)))}


def gap_fraction(cost0, cost, cost_fi):
    """Fraction of the no-control-to-full-information gap closed,
    f = mean(J0 - J) / mean(J0 - J_FI), all three legs on one stream.
    Delta-method se from the paired differences d1 = J0 - J and
    d2 = J0 - J_FI:  se(f) = sd(d1 - f d2) / (sqrt(n) |mean d2|)."""
    c0, c, cf = _np(cost0), _np(cost), _np(cost_fi)
    d1, d2 = c0 - c, c0 - cf
    D2 = float(d2.mean())
    f = float(d1.mean()) / D2
    se = float((d1 - f * d2).std(ddof=1) / (np.sqrt(len(d1)) * abs(D2)))
    return {"mean": f, "se": se}


def normalized_cost(cost, cost0, cost_fi):
    """(J - J_FI) / (J0 - J_FI) = 1 - gap_fraction, same se."""
    g = gap_fraction(cost0, cost, cost_fi)
    return {"mean": 1.0 - g["mean"], "se": g["se"]}


# ---------------------------------------------------------------------------
# Leg runner, part files and merge (shared by the four rollout drivers)
# ---------------------------------------------------------------------------

def device_info(dev):
    dev = torch.device(dev)
    if dev.type == "cuda":
        return {"device": torch.cuda.get_device_name(dev),
                "torch": torch.__version__}
    return {"device": "cpu", "torch": torch.__version__}


def leg_slug(leg):
    return leg.replace("/", "-")


def part_paths(parts_dir, benchmark, cond, leg):
    base = os.path.join(parts_dir, benchmark.lower(),
                        f"{cond}__{leg_slug(leg)}")
    return base + ".json", base + ".npz"


def write_part(parts_dir, benchmark, cond, leg, row, cost):
    """Atomic write of one leg: <cond>__<leg>.json (stats, diagnostics,
    provenance) and .npz (per-episode float64 costs)."""
    jp, npz = part_paths(parts_dir, benchmark, cond, leg)
    os.makedirs(os.path.dirname(jp), exist_ok=True)
    tmp = npz + ".tmp.npz"
    np.savez_compressed(tmp, cost=_np(cost))
    os.replace(tmp, npz)
    with open(jp + ".tmp", "w") as fh:
        json.dump(row, fh, indent=1)
    os.replace(jp + ".tmp", jp)


def load_part(parts_dir, benchmark, cond, leg):
    jp, npz = part_paths(parts_dir, benchmark, cond, leg)
    if not (os.path.exists(jp) and os.path.exists(npz)):
        return None, None
    with open(jp) as fh:
        row = json.load(fh)
    return row, np.load(npz)["cost"]


def list_parts(parts_dir, benchmark):
    """{cond: {leg: json path}} of the parts present."""
    out = {}
    for jp in sorted(glob.glob(os.path.join(parts_dir, benchmark.lower(),
                                            "*__*.json"))):
        cond, slug = os.path.basename(jp)[:-5].split("__", 1)
        with open(jp) as fh:
            leg = json.load(fh)["leg"]
        out.setdefault(cond, {})[leg] = jp
    return out


def peak_mem_gb(dev):
    dev = torch.device(dev)
    if dev.type != "cuda":
        return None
    return round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2)


def progress_hook(tag, every=0.25):
    """block_hook printing the elapsed time at every `every` fraction of
    the decisions (long legs: 500 decisions x 50,000 episodes)."""
    t0 = [None]

    def hook(env, k, u):
        if t0[0] is None:
            t0[0] = time.perf_counter()
        step = max(1, int(round(every * env.n_blocks)))
        if k > 0 and k % step == 0:
            print(f"    [{tag}] decision {k}/{env.n_blocks}  "
                  f"{time.perf_counter() - t0[0]:.0f}s", flush=True)

    return hook


def run_leg(env, controller=None, state_controller=None, policy=None,
            block_hook=None):
    """One leg on a fresh stream (env reseeded): per-episode float64
    costs and the run_episodes info, plus wall time and peak memory."""
    from dhgm_rl_env import run_episodes
    dev = env.device
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    env.reseed(env.seeds)
    cost, info = run_episodes(env, controller=controller,
                              state_controller=state_controller,
                              policy=policy, block_hook=block_hook)
    cost = cost.detach().cpu().numpy().astype(np.float64)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    info = dict(info)
    info.pop("episode_cost", None)
    pv = info.pop("terminal_postvar", None)
    if pv is not None:
        info["terminal_mean_postvar"] = float(pv.mean())
    return cost, info, round(time.perf_counter() - t0, 1), peak_mem_gb(dev)


# ---------------------------------------------------------------------------
# Rollout engine: legs -> part files -> merged JSON (all four drivers)
# ---------------------------------------------------------------------------

def kernel_refs(path, bench, mdl, anchors):
    """u = 0 kernel value (B1/A1: dhgm_b1_reference, M1:
    dhgm_m1_reference) at each anchor; None entries when the reference is
    missing or unusable.  The loaders check the cost regime and, given the
    benchmark's Model, its kernel fields (dhgm_b1_reference.kernel_fields:
    T, the noise/observation/drift dials, b_amp on B only), so a kernel of
    another horizon or drift amplitude is refused."""
    if not os.path.exists(path):
        print(f"[refs] no kernel reference {path}", flush=True)
        return [{"V_kernel": None} for _ in anchors]
    try:
        if bench == "M2":
            from dhgm_m1_reference import load_m1, reference_value_m1
            interp, fn = load_m1(path, mdl), reference_value_m1
        else:
            from dhgm_b1_reference import load_b1, reference_value_b1
            interp, fn = load_b1(path, mdl), reference_value_b1
        out = []
        for anc in anchors:
            r0, m0a, v0a = anchor_params(mdl, anc)
            out.append({"V_kernel": float(fn(interp, r0, m0a, v0a,
                                             np.array([Y0]),
                                             np.array([0.0]))[0]),
                        "kernel_reference": path,
                        "kernel_sha256": file_sha256(path)})
        return out
    except Exception as exc:
        print(f"[refs] kernel reference {path} unusable: {exc!r}",
              flush=True)
        return [{"V_kernel": None} for _ in anchors]


class BenchSpec:
    """What distinguishes the four rollout drivers.

      benchmark       G2 | G3 | B2 | A2 | M2
      lifts           the DHGM feature maps (LIFT_ORDER / LIFT_ORDER_2D)
      family          "G" (reference value + reference-feedback leg) or
                      "N" (nonlinear: gap fraction vs full information)
      refs(args, mdl) -> per-anchor dict of reference values for the
                      merge (G: W_A, V_ref; N: V_kernel), entries None
                      when unavailable
      terminal_diag(env) -> dict of benchmark-specific terminal
                      statistics of a leg (e.g. A2 well commitment)
      ref_controller(args, mdl, dev) -> (controller, reset_oob,
                      oob_report) for the "ref" leg (G only)
      add_args(ap)    driver-specific CLI options (reference paths)
      post_merge(report) -> None: checks/annotations on the merged
                      report before it is written (G: reference gates)"""

    def __init__(self, benchmark, lifts, family, refs, terminal_diag=None,
                 ref_controller=None, add_args=None, post_merge=None):
        self.benchmark = benchmark
        self.lifts = list(lifts)
        self.family = family
        self.refs = refs
        self.terminal_diag = terminal_diag or (lambda env: {})
        self.ref_controller = ref_controller
        self.add_args = add_args
        self.post_merge = post_merge


def rollout_argparser(spec: BenchSpec, doc=None):
    import argparse
    tag = spec.benchmark.lower()
    ap = argparse.ArgumentParser(
        description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--ckpt-dir", default=f"results_{tag}")
    ap.add_argument("--anchors", default="0,1",
                    help="training-belief indices to run (default both)")
    ap.add_argument("--legs", default="all",
                    help="comma list of leg selectors: all | u0 | fi | ref "
                         "(G2/G3) | dhgm | exact | actor | <mode>/<lift> "
                         "(e.g. exact/hermite); DHGM selectors are "
                         "intersected with --lifts")
    ap.add_argument("--lifts", default=",".join(spec.lifts),
                    help="DHGM feature maps (default all of the benchmark)")
    ap.add_argument("--chunk", type=int,
                    default=DEFAULT_CHUNK[spec.benchmark],
                    help="controller belief-batch chunk; must be the same "
                         "for every leg of the stream (recorded; the merge "
                         "refuses mixed chunks)")
    ap.add_argument("--n-roll", type=int, default=None,
                    help=f"episodes per leg (default {STREAM['n_roll']}; "
                         "changes the stream)")
    ap.add_argument("--parts-dir", default=None,
                    help="per-leg part files (default "
                         "run_state/rollout_parts, quick: "
                         "run_state/rollout_parts_quick)")
    ap.add_argument("--fo-dir", default="results_fo",
                    help="full-information references (dhgm_fo_reference)")
    ap.add_argument("--force", action="store_true",
                    help="recompute legs whose part file already exists "
                         "with the same provenance")
    ap.add_argument("--merge", action="store_true",
                    help="score nothing: merge the part files into --out "
                         "and its _costs.npz sidecar")
    ap.add_argument("--out", default=None,
                    help=f"merged JSON (default results_{tag}/rollout_{tag}"
                         ".json; quick: <parts-dir>/rollout_"
                         f"{tag}_quick.json)")
    ap.add_argument("--quick", action="store_true",
                    help=f"smoke stream {QUICK_STREAM} (own parts dir)")
    if spec.add_args is not None:
        spec.add_args(ap)
    return ap


def _resolve_legs(spec, args):
    sel = [s.strip() for s in args.legs.split(",") if s.strip()]
    lifts = [s for s in args.lifts.split(",") if s]
    bad = [lf for lf in lifts if lf not in spec.lifts]
    if bad:
        raise SystemExit(f"unknown lift(s) {bad}; {spec.benchmark} has "
                         f"{spec.lifts}")
    base = ["u0", "fi"] + (["ref"] if spec.family == "G" else [])
    dhgm = [f"{m}/{lf}" for m in MODES for lf in spec.lifts
            if lf in lifts]
    out = []
    for s in sel:
        if s == "all":
            out += base + dhgm
        elif s in ("u0", "fi", "ref"):
            if s == "ref" and spec.family != "G":
                raise SystemExit("the ref leg exists on G2/G3 only")
            out.append(s)
        elif s == "dhgm":
            out += dhgm
        elif s in MODES:
            out += [d for d in dhgm if d.startswith(s + "/")]
        elif "/" in s and s.split("/")[0] in MODES:
            if s.split("/")[1] not in spec.lifts:
                raise SystemExit(f"unknown lift in leg {s}")
            out.append(s)
        else:
            raise SystemExit(f"unknown leg selector {s!r}")
    seen, legs = set(), []
    for lg in out:
        if lg not in seen:
            seen.add(lg)
            legs.append(lg)
    return legs


def _stream_cfg(mdl, args):
    cfg = stream_config(mdl, QUICK_STREAM if args.quick else STREAM)
    if args.n_roll is not None:
        cfg["n_roll"] = args.n_roll
    cfg["chunk"] = args.chunk
    return cfg


def _same_stream(a, b):
    keys = ("n_roll", "n_particles", "n_steps", "u_every", "chunk")
    return all(a.get(k) == b.get(k) for k in keys)


def run_rollout_legs(spec: BenchSpec, args):
    """Run the selected legs at the selected training beliefs and write
    one part file per (belief, leg)."""
    from dhgm_common import COST_REGIME, load_net
    from dhgm_rl_env import BeliefRLEnv
    bench = spec.benchmark
    dev = torch.device(args.device)
    mdl = Model(benchmark=bench)
    cfg = _stream_cfg(mdl, args)
    legs = _resolve_legs(spec, args)
    anchors = train_anchors(bench)
    a_sel = [int(a) for a in args.anchors.split(",") if a != ""]
    print(f"[{bench}] stream {cfg}  legs {legs}  anchors {a_sel}",
          flush=True)
    fi = None
    ref_ctrl = None
    for a_i in a_sel:
        anc = anchors[a_i]
        cond = f"a{a_i}"
        seeds = score_seeds(a_i)
        base = {"benchmark": bench, "cond": cond, "anchor_index": a_i,
                "anchor": anchor_label(anc), "seeds": list(seeds),
                "config": cfg, "cost_regime": COST_REGIME,
                **device_info(dev)}
        for leg in legs:
            prov = {}
            if "/" in leg:
                mode, lf = leg.split("/")
                suffix = "" if mode == "exact" else "_actor"
                path = os.path.join(args.ckpt_dir, f"ckpt_{lf}{suffix}.pt")
                if not os.path.exists(path):
                    print(f"  [{cond} {leg}] no checkpoint {path} -- "
                          f"skipped", flush=True)
                    continue
                prov = {"ckpt": path, "ckpt_sha256": file_sha256(path)}
            old, _ = load_part(args.parts_dir, bench, cond, leg)
            if (old is not None and not args.force
                    and _same_stream(old["config"], cfg)
                    and old.get("ckpt_sha256") == prov.get("ckpt_sha256")):
                print(f"  [{cond} {leg}] part present -- skipped "
                      f"(--force recomputes)", flush=True)
                continue
            row = dict(base, leg=leg, **prov)
            env_kw = dict(n_steps=cfg["n_steps"], u_every=cfg["u_every"],
                          n_particles=cfg["n_particles"], device=dev,
                          seeds=seeds)
            if leg == "u0":
                env = BeliefRLEnv(mdl, cfg["n_roll"], anchor=anc,
                                  obs_mode="raw", **env_kw)
                cost, info, wall, peak = run_leg(env)
            elif leg == "fi":
                if fi is None:
                    try:
                        fi = fi_state_controller(bench, dev, args.fo_dir)
                    except (FileNotFoundError, AssertionError) as exc:
                        print(f"  [{cond} fi] no usable full-information "
                              f"reference ({str(exc)[:160]}) -- skipped",
                              flush=True)
                        fi = False
                if fi is False:
                    continue
                from dhgm_fo_reference import fo_anchor_value, fo_path
                ctrl, ref = fi
                env = BeliefRLEnv(mdl, cfg["n_roll"], anchor=anc,
                                  obs_mode="raw", **env_kw)
                ref["pol"].oob = 0
                cost, info, wall, peak = run_leg(env,
                                                 state_controller=ctrl)
                fop = fo_path(bench, args.fo_dir)
                row.update(fo_reference=fop,
                           fo_sha256=file_sha256(fop),
                           V_FO=fo_anchor_value(ref, mdl, anc),
                           fo_policy_oob=int(ref["pol"].oob))
            elif leg == "ref":
                if ref_ctrl is None:
                    ref_ctrl = spec.ref_controller(args, mdl, dev)
                ctrl, interp_reset, interp_report = ref_ctrl
                interp_reset()
                env = BeliefRLEnv(mdl, cfg["n_roll"], anchor=anc,
                                  obs_mode="filter", **env_kw)
                cost, info, wall, peak = run_leg(env, controller=ctrl)
                row["oob"] = interp_report()
            else:
                mode, lf = leg.split("/")
                lift, net, mdl_ck = load_net(prov["ckpt"], dev)
                assert mdl_ck.benchmark == bench, (prov["ckpt"],
                                                   mdl_ck.benchmark)
                mdl_sim = sim_model(
                    mdl_ck, mdl, prov["ckpt"],
                    controlled_reference=(spec.family == "G"))
                inner = make_controller(lift, net, mdl_ck, mode, dev)
                ctrl = chunk_controller(inner, cfg["chunk"])
                env = BeliefRLEnv(mdl_sim, cfg["n_roll"], anchor=anc,
                                  obs_mode="filter", **env_kw)
                cost, info, wall, peak = run_leg(
                    env, controller=ctrl,
                    block_hook=progress_hook(f"{cond} {leg}"))
                if "check" in inner.fast_info:
                    row["fast_chart"] = {"used": bool(inner.fast_info["on"]),
                                         **inner.fast_info["check"]}
                r0, m0a, v0a = anchor_params(mdl_ck, anc)
                row.update(V_net=net_prior_value(lift, net, mdl_ck, r0,
                                                 m0a, v0a, dev),
                           model_kwargs=dataclasses.asdict(mdl_ck))
                del net, lift
            row.update(leg_stats(cost))
            row.update({k: v for k, v in info.items()
                        if k in ("usage", "track_ratio",
                                 "terminal_mean_postvar",
                                 "terminal_track_mse")})
            row.update(spec.terminal_diag(env))
            row.update(wall_s=wall, peak_mem_gb=peak)
            write_part(args.parts_dir, bench, cond, leg, row, cost)
            print(f"  [{cond} {leg:16s}] J {row['J']:.5f} (se "
                  f"{row['se']:.4f})  wall {wall:.0f}s  peak "
                  f"{peak} GB" + (f"  track {row['track_ratio']:.2f}"
                                  if "track_ratio" in row else ""),
                  flush=True)
            del env
            if dev.type == "cuda":
                torch.cuda.empty_cache()


def _row_core(part):
    """Leg statistics and diagnostics of a part, without provenance."""
    drop = ("benchmark", "cond", "anchor_index", "anchor", "seeds",
            "config", "cost_regime", "leg", "model_kwargs", "device",
            "torch")
    return {k: v for k, v in part.items() if k not in drop}


def merge_rollout_parts(spec: BenchSpec, args):
    """Merge every part of the benchmark into the rollout JSON and the
    float32 per-episode cost sidecar; computes the paired statistics.
    Every leg at a condition must share the stream configuration."""
    from dhgm_common import COST_REGIME
    bench = spec.benchmark
    mdl = Model(benchmark=bench)
    have = list_parts(args.parts_dir, bench)
    if not have:
        raise SystemExit(f"no parts for {bench} under {args.parts_dir}")
    refs = spec.refs(args, mdl)
    costs_path = os.path.splitext(args.out)[0] + "_costs.npz"
    report = {"schema": "rollout-v2", "benchmark": bench,
              "cost_regime": COST_REGIME, "family": spec.family,
              "control_names": list(CONTROL_NAMES[bench]),
              "lifts": spec.lifts, "anchors": []}
    store, cfg0, kw0 = {}, None, None
    for a_i, anc in enumerate(train_anchors(bench)):
        cond = f"a{a_i}"
        if cond not in have:
            print(f"[merge] {bench} {cond}: no parts", flush=True)
            continue
        parts = {}
        for leg in have[cond]:
            row, cost = load_part(args.parts_dir, bench, cond, leg)
            if cfg0 is None:
                cfg0 = row["config"]
                report["config"] = dict(cfg0, device=row.get("device"),
                                        torch=row.get("torch"))
            if not _same_stream(row["config"], cfg0):
                raise SystemExit(
                    f"[merge] {bench} {cond}/{leg}: stream config "
                    f"{row['config']} differs from {cfg0}; rerun the leg")
            if row.get("model_kwargs") is not None:
                if kw0 is None:
                    kw0 = row["model_kwargs"]
                elif row["model_kwargs"] != kw0:
                    raise SystemExit(f"[merge] {bench} {cond}/{leg}: "
                                     "checkpoint model kwargs disagree")
            parts[leg] = (row, cost)
        ref = refs[a_i] if refs else {}
        arep = {"index": a_i, "anchor": anchor_label(anc),
                "seeds": list(score_seeds(a_i)), "refs": ref,
                "configs": {}}
        c0 = parts["u0"][1] if "u0" in parts else None
        cfi = parts["fi"][1] if "fi" in parts else None
        cref = parts["ref"][1] if "ref" in parts else None
        v_ref = ref.get("V_ref")
        for leg, (row, cost) in parts.items():
            store[f"{cond}/{leg}"] = cost.astype(np.float32)
            out = _row_core(row)
            if c0 is not None and leg != "u0":
                out["dJ_vs_u0"] = paired_diff(cost, c0)
                out["impr_vs_u0"] = {"mean": -out["dJ_vs_u0"]["mean"],
                                     "se": out["dJ_vs_u0"]["se"]}
            if cfi is not None and leg != "fi":
                out["dJ_vs_fi"] = paired_diff(cost, cfi)
            if (spec.family == "N" and c0 is not None and cfi is not None
                    and leg not in ("u0", "fi")):
                out["frac_closed"] = gap_fraction(c0, cost, cfi)
            if v_ref is not None and leg != "u0":
                out["gap_pct_vs_Vref"] = 100 * (out["J"] - v_ref) \
                    / abs(v_ref)
                out["gap_se_pct"] = 100 * out["se"] / abs(v_ref)
            if cref is not None and "/" in leg:
                out["dJ_vs_ref"] = paired_diff(cost, cref)
            if "V_net" in out:
                out["J_minus_Vnet"] = out["J"] - out["V_net"]
            if "/" in leg:
                mode, lf = leg.split("/")
                arep["configs"].setdefault(mode, {})[lf] = out
            elif leg == "ref":
                arep["ref_leg"] = out
            else:
                arep[leg] = out
        if c0 is not None:
            vk = ref.get("V_kernel", ref.get("W_A"))
            if vk is not None:
                u = arep["u0"]
                u["J_minus_Vu0"] = u["J"] - vk
                u["n_se_vs_Vu0"] = (u["J"] - vk) / u["se"]
        # order configs as in the tables
        arep["configs"] = {m: {lf: arep["configs"][m][lf]
                               for lf in spec.lifts
                               if lf in arep["configs"][m]}
                           for m in MODES if m in arep["configs"]}
        arep["exact_minus_actor_paired"] = {
            lf: paired_diff(parts[f"exact/{lf}"][1],
                            parts[f"actor/{lf}"][1])
            for lf in spec.lifts
            if f"exact/{lf}" in parts and f"actor/{lf}" in parts}
        report["anchors"].append(arep)
        miss = [lg for lg in (["u0", "fi"]
                              + (["ref"] if spec.family == "G" else [])
                              + [f"{m}/{lf}" for m in MODES
                                 for lf in spec.lifts])
                if lg not in parts]
        arep["missing_legs"] = miss
        if miss:
            print(f"[merge] {bench} {cond}: missing legs {miss}",
                  flush=True)
    report["model_kwargs"] = kw0 or dataclasses.asdict(mdl)
    report["config"]["costs_file"] = os.path.basename(costs_path)
    report["config"]["costs_dtype"] = "float32"
    if spec.post_merge is not None:
        spec.post_merge(report)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out + ".tmp", "w") as fh:
        json.dump(report, fh, indent=2)
    os.replace(args.out + ".tmp", args.out)
    np.savez_compressed(costs_path, **store)
    print(f"[merge] written {args.out} (+ {costs_path}, "
          f"{os.path.getsize(costs_path) / 2 ** 20:.1f} MiB)", flush=True)
    return report


def rollout_main(spec: BenchSpec, doc=None, argv=None):
    """CLI shared by the four rollout drivers."""
    ap = rollout_argparser(spec, doc)
    args = ap.parse_args(argv)
    tag = spec.benchmark.lower()
    if args.parts_dir is None:
        args.parts_dir = ("run_state/rollout_parts_quick" if args.quick
                          else "run_state/rollout_parts")
    if args.out is None:
        args.out = (os.path.join(args.parts_dir, f"rollout_{tag}_quick.json")
                    if args.quick else f"results_{tag}/rollout_{tag}.json")
    if args.merge:
        return merge_rollout_parts(spec, args)
    run_rollout_legs(spec, args)
    return None
