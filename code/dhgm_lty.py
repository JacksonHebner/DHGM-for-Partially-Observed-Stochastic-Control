r"""
The LTY baseline of the paper: the direct particle method of Lauriere, Tan
& Yang (arXiv:2606.09055, Algorithm 1 of Sec. 3.1) on the controlled
benchmarks G2, G3, A2, B2, M2, as the model-based counterpart of the RL
baselines (dhgm_rl_*.py).  This module is the shared library of
dhgm_lty_train.py (training), dhgm_compare_lty.py (CRN-paired scoring
against DHGM, u = 0 and full information, LTY's own metric, diagnostics)
and dhgm_lty_tests.py (simulator and fast-path gates).  The configuration
was fixed before any training run.

Particle problem (LTY (2.14)-(2.16), with our Y-dependent coefficients and
the discount lambda = Model.gamma).  Under the reference measure Q the
whitened observation Ybar is a Brownian motion; N particles start from
i.i.d. draws of the initial belief, all with weight L = 1, and follow the
particle form of the Zakai equation (the paper's eq. particle-filter), Euler
step dt = 1/500, with log-Euler weights and NO resampling:

    X^k <- X^k + (b1 - sigma12(u) h)(X^k, Y, u) dt + sigma1 dB^k
                + sigma12(u) dYbar,
    log L^k <- log L^k + h(X^k, Y, u) dYbar - h(X^k, Y, u)^2 dt / 2,
    Y <- Y + s(u) dYbar        (s = sigma2, or sigma2(u_nu) on A2/M2),

with dB^k, dYbar i.i.d. N(0, dt).  These are the update lines of the
deployment filter dhgm_rl_env.BeliefRLEnv.step (same coefficients, same
order of floating-point operations; gate S0 checks it), with the true
observation increment replaced by the simulated Q-Brownian increment.
The objective of a policy is

    J^N = E^Q[ sum_j e^{-lambda t_j} dt (1/N) sum_k L^k_j f(X^k_j, Y_j, u_j)
               + e^{-lambda T} (1/N) sum_k L^k_T g(X^k_T, Y_T) ],

the running cost at each substep's left endpoint as in the deployed cost
of BeliefRLEnv.  For a control adapted to the observation alone (u = 0, a
constant, a function of the Y path) E^Q[J^N] is exactly the expected Euler
cost of the true system (discrete Girsanov), which gates S1-S3 check.

Policy (LTY Sec. 3.1, (3.1)): one permutation-invariant DeepSets network
per decision time, u_i = clip_U( Phi2^i( (1/N) sum_k Phi1^i(X^k, Y, L^k) ) ),
Phi1: R^{n+2} -> R^32 -> R^32 -> R^10, Phi2: R^10 -> R^32 -> R^32 -> R^q
(2 hidden layers of width 32, tanh, affine output), Xavier-uniform weights,
zero biases.  Y enters every particle's input as a coordinate of its state
(LTY's own liquidation example puts U in the particle state, d_0 = 4).
A decision every 5 Euler steps (every 0.01 time units), the control held in
between, exactly as deployed: 100 T networks.

Training: Adam on the batch mean of J^N over M i.i.d. particle systems,
pathwise gradients through the Euler simulation; each decision block is
recomputed in the backward pass (torch.utils.checkpoint), which changes
memory only, not the gradient.

Fast path (memory and speed only; dhgm_lty_tests.py gate F checks it
against eager PyTorch): each block is compiled by torch.compile with
Inductor's fusion capped at 5 nodes, and an epoch is replayed as CUDA
graphs in segments of at most 100 decisions (GraphEpoch).

Deployment: controller(r, x, Y, t) for dhgm_rl_env.run_episodes, reading
the deployment filter's normalized cloud with L^k = N r^k (mean weight 1).
Diagnostics (dhgm_compare_lty.py, post hoc): ZeroControl
(one control forced to 0), NormalizedFeed (the policy at L / mean L) and
MassTrackEnv / mass_controller (deployment on the filter's tracked
unnormalized mass, L^k = c0 N r^k).
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch._inductor.config as _inductor_config
from torch.utils.checkpoint import checkpoint

from dhgm_common import (Model, bump_cost_derivs, carousel_g,
                         obs_cost_derivs)
from dhgm_rollout_lib import (Y0, _sample_init, _sample_init_m2,
                              train_anchors)

BENCHMARKS = ("G2", "G3", "A2", "B2", "M2")
# Inductor's default fusion merges the backward of a whole decision block
# into one kernel with ~22 fp64 reductions over the particles (register
# spills: 1.6 ms per call on A2); capping the fusion size at 5 nodes makes
# A2/M2 epochs 2.3x faster and changes no expression (dhgm_lty_tests.py
# gate F)
_inductor_config.max_fusion_size = 5
# one compiled block per (benchmark, grad mode, leaf inputs): a process that
# trains or tests several benchmarks (dhgm_lty_tests.py) needs more cache
# entries than Dynamo's default 8; the count changes no kernel
import torch._dynamo.config as _dynamo_config  # noqa: E402
_dynamo_config.cache_size_limit = max(_dynamo_config.cache_size_limit, 64)
STEPS_PER_UNIT = 500           # Euler step 1/500 (deployment step)
U_EVERY = 5                    # a decision every 5 steps (0.01 time units)


# ---------------------------------------------------------------------------
# Benchmark coefficients (the BeliefRLEnv.step filter lines)
# ---------------------------------------------------------------------------

def n_steps(md: Model) -> int:
    n = int(round(STEPS_PER_UNIT * md.T))
    assert abs(n - STEPS_PER_UNIT * md.T) < 1e-9
    return n


def signal_dim(md: Model) -> int:
    return 2 if md.benchmark == "M2" else 1


def block_consts(md: Model, u: torch.Tensor) -> dict:
    """Per-row constants of a decision block held at control u (M, q),
    named and computed as in BeliefRLEnv.step."""
    b = md.benchmark
    c = {}
    if b == "B2":
        u_push, u_obs, u_s = u[:, 0], u[:, 1], u[:, 2]
        c["s12_u"] = md.sigma12 + md.g_s12 * u_s
        c["b_push"] = md.g_push * u_push
        c["obs_shift"] = (md.g_obs / md.sigma2) * u_obs
    elif b == "A2":
        u_p, u_s, unu = u[:, 0], u[:, 1], u[:, 2]
        c["s12_u"] = md.sigma12 + md.g_s12 * u_s
        c["b_push"] = md.g_push * u_p
        c["s_u"] = md.sigma2_u(unu)
    elif b == "M2":
        u_r, u_t, u_s, unu = u[:, 0], u[:, 1], u[:, 2], u[:, 3]
        c["s12_u"] = md.sigma12 + md.g_s12 * u_s
        c["s_u"] = md.sigma2_u(unu)
        c["u_r"], c["u_t"] = u_r, u_t
    elif b == "G2":
        c["th_u"] = md.theta + md.g_th * u[:, 0]
        c["ka_u"] = md.kappa + md.g_ka * u[:, 1]
        c["h1_u"] = md.h1 + md.g_h1 * u[:, 2]
        c["h2_u"] = md.h2 + md.g_h2 * u[:, 3]
        c["s12_u"] = md.sigma12 + md.g_s12 * u[:, 4]
    elif b == "G3":
        u_1, u_2, u_3 = u[:, 0], u[:, 1], u[:, 2]
        c["s12_u"] = md.sigma12 + md.g_s12 * u_3
        c["b_push"] = md.g_push * u_1
        c["h_shift"] = md.g_obs * u_2
    else:
        raise ValueError(b)
    return c


def y_vol(md: Model, c: dict):
    """Volatility of Y per unit whitened increment: dY = s dYbar."""
    return c["s_u"] if md.benchmark in ("A2", "M2") else md.sigma2


def h_and_drift(md: Model, c: dict, x: torch.Tensor, Y: torch.Tensor):
    """Whitened observation function h and signal drift b1 at the particles
    x (M, N) (M2: (M, N, 2)) and the shared Y (M,), with the block
    constants c (rows (M,)); BeliefRLEnv.step's filter expressions."""
    b = md.benchmark
    if b == "B2":
        h_i = md.observation_fn(x, Y[:, None]) + c["obs_shift"][:, None]
        drift_i = md.b_amp * md.mu_b * torch.tanh(md.mu_b * x) \
            + c["b_push"][:, None]
    elif b == "A2":
        h_i = md.sigma2 * md.observation_fn(x, Y[:, None]) \
            / c["s_u"][:, None]
        drift_i = md.drift_fn(x) + c["b_push"][:, None]
    elif b == "M2":
        h_i = md.sigma2 * md.observation_fn(x[..., 0], Y[:, None]) \
            / c["s_u"][:, None]
        dr_i, dt_i = md.carousel_push_dirs(x)
        drift_i = md.drift_fn(x) \
            + c["u_r"][:, None, None] * dr_i \
            + c["u_t"][:, None, None] * dt_i
    elif b == "G2":
        h_i = (c["h1_u"][:, None] * x
               + c["h2_u"][:, None] * Y[:, None]) / md.sigma2
        drift_i = c["th_u"][:, None] * x + c["ka_u"][:, None] * Y[:, None]
    else:
        h_i = (md.h1 * x + md.h2 * Y[:, None]
               + c["h_shift"][:, None]) / md.sigma2
        drift_i = md.theta * x + md.kappa * Y[:, None] \
            + c["b_push"][:, None]
    return h_i, drift_i


def particle_move(md, c, x, h_i, drift_i, dB_i, dYh, dt):
    """Particle transport of one Euler substep, BeliefRLEnv.step's lines
    (dYh (M,) the whitened observation increment, dB_i like x)."""
    s12 = c["s12_u"]
    if md.benchmark == "M2":
        x1n = x[..., 0] + drift_i[..., 0] * dt + md.sigma1 * dB_i[..., 0]
        x2n = x[..., 1] \
            + (drift_i[..., 1] - s12[:, None] * h_i) * dt \
            + md.sigma1 * dB_i[..., 1] \
            + s12[:, None] * dYh[:, None]
        return torch.stack([x1n, x2n], dim=-1)
    return x + (drift_i - s12[:, None] * h_i) * dt + md.sigma1 * dB_i \
        + s12[:, None] * dYh[:, None]


def state_cost(md: Model, x, Y):
    """Running state cost f(x, Y) without the control price, per particle
    (M, N); the deployed cost of BeliefRLEnv.step at the particles."""
    b = md.benchmark
    if b == "A2":
        return bump_cost_derivs(md, x)[0]
    if b == "M2":
        return carousel_g(md, x)
    if b == "B2":
        return bump_cost_derivs(md, x)[0] + obs_cost_derivs(md, Y)[0][:, None]
    Yb = Y[:, None]
    return md.qx * x ** 2 + 2 * md.qxy * x * Yb + md.qy * Yb ** 2


def control_cost(md: Model, u):
    """Control price per row (M,), as in BeliefRLEnv.step."""
    b = md.benchmark
    if b == "A2":
        return md.kappa_u * (u[:, 0] ** 2 + u[:, 1] ** 2) \
            + md.kappa_nu * u[:, 2] ** 2
    if b == "M2":
        return md.kappa_u * (u[:, 0] ** 2 + u[:, 1] ** 2 + u[:, 2] ** 2) \
            + md.kappa_nu * u[:, 3] ** 2
    return md.kappa_u * (u ** 2).sum(dim=1)


def terminal_cost(md: Model, x, Y):
    """Terminal cost g(x, Y) per particle (M, N)."""
    b = md.benchmark
    if b == "A2":
        return bump_cost_derivs(md, x)[0]
    if b == "M2":
        return carousel_g(md, x)
    if b == "B2":
        return bump_cost_derivs(md, x)[0] + obs_cost_derivs(md, Y)[0][:, None]
    Yb = Y[:, None]
    return md.qTx * x ** 2 + 2 * md.qTxy * x * Yb + md.qTy * Yb ** 2


# ---------------------------------------------------------------------------
# Initial beliefs
# ---------------------------------------------------------------------------

def parse_anchor(anchor):
    if isinstance(anchor[0], str):
        return anchor[0], anchor[1], anchor[2]
    return "gauss", anchor[0], anchor[1]


def sample_particles(md: Model, anchor, shape, gen, dev):
    """i.i.d. draws of the initial belief (dhgm_rollout_lib._sample_init*,
    the deployment filter's own initialization)."""
    kind, m0, v0 = parse_anchor(anchor)
    if md.benchmark == "M2":
        return _sample_init_m2(kind, m0, v0, shape, gen, dev, md)
    return _sample_init(md, kind, m0, v0, shape, gen, dev)


def anchor_name(bench, a_i):
    kind, m0, v0 = parse_anchor(train_anchors(bench)[a_i])
    if kind == "mix":
        return "mixture"
    if bench == "M2":
        return "N(0,I2)"
    return f"N({m0:g},{v0:g})"


# ---------------------------------------------------------------------------
# Policy: one DeepSets network per decision time (stacked parameters)
# ---------------------------------------------------------------------------

class DeepSetsPolicy(torch.nn.Module):
    """u_i = clip_U(Phi2^i(mean_k Phi1^i(x^k, Y, L^k))), i = decision index.
    Parameters of all n_dec networks are stacked along dim 0 (Adam is
    elementwise, so this is the same optimizer as n_dec separate nets)."""

    def __init__(self, n_dec, n_sig, q, lo, hi, d_h=32, d_m=10, n_hidden=2,
                 seed=0, dtype=torch.float64, device="cpu"):
        super().__init__()
        self.n_dec, self.n_sig, self.q = n_dec, n_sig, q
        self.d_in = n_sig + 2
        self.d_h, self.d_m, self.n_hidden = d_h, d_m, n_hidden
        g = torch.Generator(device="cpu")
        g.manual_seed(int(seed))
        dims1 = [self.d_in] + [d_h] * n_hidden + [d_m]
        dims2 = [d_m] + [d_h] * n_hidden + [q]

        def stack(dims, tag):
            Ws, bs = torch.nn.ParameterList(), torch.nn.ParameterList()
            for a, b in zip(dims[:-1], dims[1:]):
                bound = math.sqrt(6.0 / (a + b))          # Xavier uniform
                W = (torch.rand(n_dec, a, b, generator=g, dtype=torch.float64)
                     * 2.0 - 1.0) * bound
                Ws.append(torch.nn.Parameter(W.to(dtype)))
                bs.append(torch.nn.Parameter(torch.zeros(n_dec, b,
                                                         dtype=dtype)))
            return Ws, bs

        self.W1, self.b1 = stack(dims1, "phi1")
        self.W2, self.b2 = stack(dims2, "phi2")
        self.register_buffer("lo", torch.as_tensor(lo, dtype=dtype))
        self.register_buffer("hi", torch.as_tensor(hi, dtype=dtype))
        self.to(device)

    def config(self):
        return {"n_dec": self.n_dec, "n_sig": self.n_sig, "q": self.q,
                "d_h": self.d_h, "d_m": self.d_m, "n_hidden": self.n_hidden,
                "lo": self.lo.tolist(), "hi": self.hi.tolist()}

    def slices(self, i: int):
        """The parameters of decision i, (Phi1 W, b, ..., Phi2 W, b, ...)."""
        out = []
        for Ws, bs in ((self.W1, self.b1), (self.W2, self.b2)):
            for W, b in zip(Ws, bs):
                out += [W[i], b[i]]
        return tuple(out)

    def forward(self, i: int, x, Y, L):
        """x (M, N) or (M, N, 2), Y (M,), L (M, N) -> u (M, q) in the box."""
        return policy_apply(self.slices(i), len(self.W1), x, Y, L, self.lo,
                            self.hi)


def policy_apply(prm, n1, x, Y, L, lo, hi):
    """DeepSets control of one decision from its parameter slices prm
    (DeepSetsPolicy.slices; n1 = number of Phi1 layers)."""
    M, N = L.shape
    xs = x[..., None] if x.ndim == 2 else x
    z = torch.cat([xs, Y[:, None, None].expand(M, N, 1), L[..., None]],
                  dim=-1)
    n2 = len(prm) // 2 - n1
    for j in range(n1):
        z = torch.matmul(z, prm[2 * j]) + prm[2 * j + 1]
        if j < n1 - 1:
            z = torch.tanh(z)
    z = z.mean(dim=1)                                      # (M, d_m)
    for j in range(n2):
        z = torch.matmul(z, prm[2 * (n1 + j)]) + prm[2 * (n1 + j) + 1]
        if j < n2 - 1:
            z = torch.tanh(z)
    return torch.clamp(z, min=lo, max=hi)


def make_policy(bench, seed=0, dtype=torch.float64, device="cpu", **kw):
    md = Model(benchmark=bench)
    lo, hi = md.u_bounds()
    return DeepSetsPolicy(n_steps(md) // U_EVERY, signal_dim(md),
                          md.n_ctrl(), lo, hi, seed=seed, dtype=dtype,
                          device=device, **kw)


def save_policy(path, policy, bench, a_i, meta=None):
    torch.save({"bench": bench, "a_i": a_i, "config": policy.config(),
                "dtype": str(next(policy.parameters()).dtype),
                "state_dict": policy.state_dict(), "meta": meta or {}},
               path)


def load_policy(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    dtype = torch.float64 if "float64" in ck["dtype"] else torch.float32
    pol = DeepSetsPolicy(cfg["n_dec"], cfg["n_sig"], cfg["q"], cfg["lo"],
                         cfg["hi"], d_h=cfg["d_h"], d_m=cfg["d_m"],
                         n_hidden=cfg["n_hidden"], dtype=dtype)
    pol.load_state_dict(ck["state_dict"])
    return pol.to(device), ck


# ---------------------------------------------------------------------------
# The particle problem (training system under Q)
# ---------------------------------------------------------------------------

class ParticleProblem:
    """M independent N-particle systems of one benchmark and initial belief
    under Q.  objective(policy, ...) returns the per-system particle cost
    (M,); a policy is policy(i, x, Y, L) -> u (M, q) (DeepSetsPolicy, or a
    fixed control for the gates)."""

    def __init__(self, bench, a_i, dtype=torch.float64, device="cuda",
                 fused=False):
        self.md = md = Model(benchmark=bench)
        self.bench, self.a_i = bench, a_i
        self.anchor = train_anchors(bench)[a_i]
        self.dev = torch.device(device)
        self.dtype = dtype
        self.n_steps = n_steps(md)
        self.n_dec = self.n_steps // U_EVERY
        self.dt = md.T / self.n_steps
        self.sq = math.sqrt(self.dt)
        self.n_sig = signal_dim(md)
        self.disc = [math.exp(-md.gamma * (k * self.dt))
                     for k in range(self.n_steps)]
        self.disc_T = math.exp(-md.gamma * md.T)
        # fused=True: the training path (run_segment) evaluates the Euler
        # substeps of each decision block through torch.compile (Inductor)
        # of euler_core, the same expressions as block(); checked against
        # it by dhgm_lty_tests.py gate F
        self.fused = fused
        self.disc_blk = torch.tensor(self.disc, dtype=dtype,
                                     device=self.dev).view(self.n_dec,
                                                           U_EVERY)
        self._fused_fn = None

    def euler_core(self, u, x, logL, Y, J, dB, dY, disc5):
        """The U_EVERY Euler substeps of block() at the held control u, the
        substep discounts as a tensor (traceable by torch.compile)."""
        md, dt = self.md, self.dt
        L = torch.exp(logL)
        c = block_consts(md, u)
        cu = control_cost(md, u)
        sY = y_vol(md, c)
        for s in range(U_EVERY):
            if s > 0:
                L = torch.exp(logL)
            J = J + disc5[s] * dt * (
                (L * state_cost(md, x, Y)).mean(dim=1) + cu * L.mean(dim=1))
            h_i, drift_i = h_and_drift(md, c, x, Y)
            dYh = dY[s]
            x = particle_move(md, c, x, h_i, drift_i, dB[s], dYh, dt)
            logL = logL + h_i * dYh[:, None] - 0.5 * h_i ** 2 * dt
            Y = Y + sY * dYh
        return x, logL, Y, J

    def block_core(self, n1, x, logL, Y, J, dB, dY, disc5, lo, hi, *prm):
        """block() with the policy given by its parameter slices and the
        substep discounts as a tensor (traceable by torch.compile)."""
        u = policy_apply(prm, n1, x, Y, torch.exp(logL), lo, hi)
        return self.euler_core(u, x, logL, Y, J, dB, dY, disc5)

    def fused_block(self, i, policy, x, logL, Y, J, dB, dY):
        """block() compiled by torch.compile (Inductor): policy and Euler
        substeps in one graph."""
        if self._fused_fn is None:
            import functools
            self._fused_fn = torch.compile(
                functools.partial(self.block_core, len(policy.W1)),
                fullgraph=True, dynamic=False)
        return self._fused_fn(x, logL, Y, J, dB, dY, self.disc_blk[i],
                              policy.lo, policy.hi, *policy.slices(i))

    def init(self, M, N, gen):
        x = sample_particles(self.md, self.anchor, (M, N), gen, self.dev)
        x = x.to(self.dtype)
        logL = torch.zeros(M, N, dtype=self.dtype, device=self.dev)
        Y = torch.full((M,), Y0, dtype=self.dtype, device=self.dev)
        J = torch.zeros(M, dtype=self.dtype, device=self.dev)
        return x, logL, Y, J

    def noise(self, M, N, gen):
        """(dB (U_EVERY, M, N[, 2]), dYbar (U_EVERY, M)) of one block."""
        shp = (U_EVERY, M, N) + ((2,) if self.n_sig == 2 else ())
        dB = self.sq * torch.randn(*shp, generator=gen, device=self.dev,
                                   dtype=self.dtype)
        dY = self.sq * torch.randn(U_EVERY, M, generator=gen,
                                   device=self.dev, dtype=self.dtype)
        return dB, dY

    def block(self, i, policy, x, logL, Y, J, dB, dY, u_hook=None):
        """Decision i: u = policy(i, ...) held for U_EVERY substeps."""
        md, dt = self.md, self.dt
        L = torch.exp(logL)
        u = policy(i, x, Y, L)
        if u_hook is not None:
            u_hook(i, u)
        c = block_consts(md, u)
        cu = control_cost(md, u)
        sY = y_vol(md, c)
        for s in range(U_EVERY):
            k = i * U_EVERY + s
            if s > 0:
                L = torch.exp(logL)
            J = J + self.disc[k] * dt * (
                (L * state_cost(md, x, Y)).mean(dim=1) + cu * L.mean(dim=1))
            h_i, drift_i = h_and_drift(md, c, x, Y)
            dYh = dY[s]
            x = particle_move(md, c, x, h_i, drift_i, dB[s], dYh, dt)
            logL = logL + h_i * dYh[:, None] - 0.5 * h_i ** 2 * dt
            Y = Y + sY * dYh
        return x, logL, Y, J

    def draw(self, M, N, gen, out=None):
        """All random inputs of M systems at once (training batches):
        x0 (M, N[, 2]), dB (n_dec, U_EVERY, M, N[, 2]), dY (n_dec,
        U_EVERY, M); written into `out` (static buffers) if given."""
        x0 = sample_particles(self.md, self.anchor, (M, N), gen, self.dev)
        shp = (self.n_dec, U_EVERY, M, N) + ((2,) if self.n_sig == 2
                                             else ())
        if out is None:
            out = {"x0": torch.empty(x0.shape, dtype=self.dtype,
                                     device=self.dev),
                   "dB": torch.empty(shp, dtype=self.dtype, device=self.dev),
                   "dY": torch.empty(self.n_dec, U_EVERY, M,
                                     dtype=self.dtype, device=self.dev)}
        out["x0"].copy_(x0)
        out["dB"].normal_(0.0, self.sq, generator=gen)
        out["dY"].normal_(0.0, self.sq, generator=gen)
        return out

    def state0(self, nz):
        x = nz["x0"]
        M, N = x.shape[0], x.shape[1]
        return (x, torch.zeros(M, N, dtype=self.dtype, device=self.dev),
                torch.full((M,), Y0, dtype=self.dtype, device=self.dev),
                torch.zeros(M, dtype=self.dtype, device=self.dev))

    def run_segment(self, policy, i0, i1, x, logL, Y, J, nz, ckpt=True):
        """Decisions i0..i1-1 on the pre-drawn inputs nz."""
        blk = self.fused_block if self.fused else self.block
        for i in range(i0, i1):
            dB, dY = nz["dB"][i], nz["dY"][i]
            if ckpt:
                x, logL, Y, J = checkpoint(blk, i, policy, x, logL,
                                           Y, J, dB, dY, use_reentrant=False,
                                           preserve_rng_state=False)
            else:
                x, logL, Y, J = blk(i, policy, x, logL, Y, J, dB, dY)
        return x, logL, Y, J

    def terminal(self, x, logL, Y, J):
        L = torch.exp(logL)
        return J + self.disc_T * (L * terminal_cost(self.md, x, Y)).mean(
            dim=1)

    def objective_pre(self, policy, nz, ckpt=True):
        """Per-system particle cost (M,) on pre-drawn random inputs nz
        (draw); the eager training path."""
        st = self.run_segment(policy, 0, self.n_dec, *self.state0(nz), nz,
                              ckpt)
        return self.terminal(*st)

    def objective(self, policy, M, N, gen, ckpt=False, ess_out=None,
                  u_hook=None):
        """Per-system particle cost (M,), random inputs drawn block by
        block (gates, validation, LTY-metric evaluation).  ckpt: recompute
        each decision block in the backward pass.  ess_out (list): ESS/N
        of each system at every decision time and at T (no resampling).
        u_hook(i, u): called with the control of each decision."""
        x, logL, Y, J = self.init(M, N, gen)
        for i in range(self.n_dec):
            if ess_out is not None:
                ess_out.append(ess_frac(logL))
            dB, dY = self.noise(M, N, gen)
            if ckpt:
                x, logL, Y, J = checkpoint(self.block, i, policy, x, logL,
                                           Y, J, dB, dY, use_reentrant=False,
                                           preserve_rng_state=False)
            else:
                x, logL, Y, J = self.block(i, policy, x, logL, Y, J, dB, dY,
                                           u_hook=u_hook)
        if ess_out is not None:
            ess_out.append(ess_frac(logL))
        L = torch.exp(logL)
        J = J + self.disc_T * (L * terminal_cost(self.md, x, Y)).mean(dim=1)
        return J


class GraphEpoch:
    """The training forward + backward of objective_pre on static random
    buffers, captured as CUDA graphs and replayed every epoch (the same
    kernels as eager, without the per-op CPU launch cost).  The horizon is
    cut into segments of at most seg_len decisions, one graph each (a
    single graph of ~250k kernels segfaults on its second replay): a
    no-grad graph F writes the segment boundary states, then the backward
    graphs G[K-1], ..., G[0] each recompute their segment from a leaf copy
    of its boundary state and backpropagate the gradient handed down by
    the next segment (G[K-1]: the batch-mean loss).  Every parameter slice
    belongs to one decision, so this is the monolithic gradient.

    Usage per epoch: draw(gen) fills the buffers from the training
    generator, replay() recomputes the loss and leaves the gradients in
    the parameters' .grad tensors (G[K-1] overwrites them, the other
    segments add), then the caller runs opt.step() eagerly.  Never call
    opt.zero_grad() on these parameters: the graphs own their .grad."""

    def __init__(self, prob, policy, M, N, ckpt=True, seg_len=100):
        self.prob, self.policy, self.ckpt = prob, policy, ckpt
        self.M, self.N = M, N
        nd = prob.n_dec
        self.cuts = list(range(0, nd, seg_len)) + [nd]
        wgen = cuda_gen(987_654_321, prob.dev)
        self.nz = prob.draw(M, N, wgen)
        self.s0 = prob.state0(self.nz)
        cur = torch.cuda.current_stream(prob.dev)
        side = torch.cuda.Stream(device=prob.dev)
        side.wait_stream(cur)
        with torch.cuda.stream(side):
            # warm-up: the exact sequence, eagerly (cuBLAS workspaces and,
            # with fused blocks, every torch.compile variant are created
            # here, outside capture)
            for _ in range(2):
                self._sequence(None)
        cur.wait_stream(side)
        for p in policy.parameters():
            p.grad = None
        self._sequence([])

    def _sequence(self, graphs):
        """F, then G[K-1] ... G[0]; graphs = None runs them eagerly (with
        fresh leaves), a list captures each into a new CUDA graph."""
        prob, policy, cuts, nz = self.prob, self.policy, self.cuts, self.nz
        K = len(cuts) - 1
        cap = graphs is not None

        def region():
            if not cap:
                return _nullctx()
            g = torch.cuda.CUDAGraph()
            graphs.append(g)
            return torch.cuda.graph(g)

        bnd = [self.s0]
        if K > 1:
            with torch.no_grad(), region():
                st = self.s0
                for k in range(K - 1):
                    st = prob.run_segment(policy, cuts[k], cuts[k + 1], *st,
                                          nz, ckpt=False)
                    bnd.append(st)
        leaf_next = None
        keep = []          # leaves live outside the graphs' private pools:
        for k in reversed(range(K)):          # they must outlive them
            leaves = (list(bnd[k]) if k == 0 else
                      [torch.empty_like(t).requires_grad_(True)
                       for t in bnd[k]])
            keep.append(leaves)
            with region():
                if k > 0:
                    with torch.no_grad():
                        for lf, t in zip(leaves, bnd[k]):
                            lf.copy_(t)
                out = prob.run_segment(policy, cuts[k], cuts[k + 1],
                                       *leaves, nz, self.ckpt)
                if k == K - 1:
                    loss = prob.terminal(*out).mean()
                    loss.backward()
                else:
                    # outputs that do not depend on the parameters (Y when
                    # sigma2 is uncontrolled, in the first segment) carry
                    # no gradient upstream
                    pairs = [(o, lf.grad) for o, lf in zip(out, leaf_next)
                             if o.requires_grad]
                    torch.autograd.backward([o for o, _ in pairs],
                                            grad_tensors=[g_ for _, g_ in
                                                          pairs])
            if k == K - 1:
                self.loss = loss
            leaf_next = leaves
        if cap:
            self.graphs = graphs
            self.bnd = bnd
            self.leaves = keep

    def draw(self, gen):
        self.prob.draw(self.M, self.N, gen, out=self.nz)

    def replay(self):
        for g in self.graphs:
            g.replay()
        return self.loss


class _nullctx:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def ess_frac(logL):
    """(sum L)^2 / (N sum L^2) per system, (M,)."""
    with torch.no_grad():
        w = torch.softmax(logL, dim=1)
        return (1.0 / (w ** 2).sum(dim=1) / logL.shape[1]).detach()


class FixedControl:
    """Gate policies adapted to the observation alone: u = clip(a + b Y)
    per channel (b = 0: a constant)."""

    def __init__(self, md: Model, a, b=None, dtype=torch.float64,
                 device="cuda"):
        lo, hi = md.u_bounds()
        self.a = torch.as_tensor(a, dtype=dtype, device=device)
        self.b = torch.as_tensor(np.zeros(len(a)) if b is None else b,
                                 dtype=dtype, device=device)
        self.lo = torch.as_tensor(lo, dtype=dtype, device=device)
        self.hi = torch.as_tensor(hi, dtype=dtype, device=device)

    def __call__(self, i, x, Y, L):
        u = self.a[None, :] + self.b[None, :] * Y[:, None]
        return torch.clamp(u, min=self.lo, max=self.hi)

    def obs_policy(self, env):
        """The same control as an observation policy of BeliefRLEnv
        (raw-mode obs column 1 is Y)."""
        def pol(obs, k):
            Y = obs[:, 1].to(self.a.dtype)
            u = self.a[None, :] + self.b[None, :] * Y[:, None]
            return torch.clamp(u, min=self.lo, max=self.hi).to(env.Y.dtype)
        return pol


# ---------------------------------------------------------------------------
# Deployment
# ---------------------------------------------------------------------------

def deploy_controller(policy: DeepSetsPolicy, dt_decision=0.01,
                      record=None):
    """controller(r, x, Y, t) -> u for dhgm_rl_env.run_episodes: the
    decision index is t / 0.01; the deployment filter's normalized weights
    r enter as L^k = N r^k.  Evaluated in the policy's dtype, returned in
    the env's."""
    dtype = next(policy.parameters()).dtype

    def controller(r, x, Y, t):
        i = int(round(t / dt_decision))
        assert 0 <= i < policy.n_dec and abs(i * dt_decision - t) < 1e-9, t
        N = r.shape[1]
        with torch.no_grad():
            u = policy(i, x.to(dtype), Y.to(dtype), (N * r).to(dtype))
        if record is not None:
            record(i, u)
        return u.to(r.dtype)

    return controller


def sync(dev):
    if torch.device(dev).type == "cuda":
        torch.cuda.synchronize(dev)


def now():
    return time.perf_counter()


# ---------------------------------------------------------------------------
# Seed registry of this study (disjoint from dhgm_rollout_lib's streams:
# scoring 10_000-30_001, transfer 40_000-65_000, selection 110_000-130_001,
# RL training 7e6-9e6 + small)
# ---------------------------------------------------------------------------

BENCH_INDEX = {"G2": 0, "G3": 1, "A2": 2, "B2": 3, "M2": 4}


def _sid(base, bench, a_i, j=0):
    return base + 1000 * BENCH_INDEX[bench] + 10 * a_i + j


def init_seed(bench, a_i):          # network initialization (CPU)
    return _sid(4_000_000, bench, a_i)


def train_seed(bench, a_i):         # training batches
    return _sid(1_000_000, bench, a_i)


def valid_seed(bench, a_i):         # fixed validation systems
    return _sid(2_000_000, bench, a_i)


def eval_seed(bench, a_i):          # LTY metric (fresh particle MC)
    return _sid(3_000_000, bench, a_i)


def gate_particle_seed(bench, a_i, j):
    return _sid(5_000_000, bench, a_i, j)


def gate_env_seeds(bench, a_i, j):
    b = _sid(500_000, bench, a_i, j)
    return (b, b + 100_000, b + 200_000)


def cuda_gen(seed, dev):
    g = torch.Generator(device=dev)
    g.manual_seed(int(seed))
    return g


# ---------------------------------------------------------------------------
# Diagnostics (post hoc; dhgm_compare_lty.py legs zero, scale,
# mass)
# ---------------------------------------------------------------------------

class ZeroControl:
    """policy(i, x, Y, L) with control k set to 0 (inside its box), every
    other control unchanged."""

    def __init__(self, policy, k):
        self.policy, self.k = policy, k
        self.n_dec = policy.n_dec

    def parameters(self):
        return self.policy.parameters()

    def __call__(self, i, x, Y, L):
        u = self.policy(i, x, Y, L).clone()
        u[:, self.k] = 0.0
        return u


class NormalizedFeed:
    """The policy evaluated at L / mean_k L (the weight scale the
    pre-registered deployment feeds it)."""

    def __init__(self, policy):
        self.policy = policy
        self.n_dec = policy.n_dec

    def parameters(self):
        return self.policy.parameters()

    def __call__(self, i, x, Y, L):
        return self.policy(i, x, Y, L / L.mean(dim=1, keepdim=True))


def zero_channel(md: Model):
    """The observation-side control of a benchmark that the zero
    diagnostic forces to 0: u_nu on A2/M2, u_obs on B2 (None elsewhere)."""
    return {"A2": 2, "M2": 3, "B2": 1}.get(md.benchmark)


def _mass_track_env_class():
    from dhgm_rl_env import BeliefRLEnv

    class MassTrackEnv(BeliefRLEnv):
        """BeliefRLEnv that also tracks the filter's unnormalized mass c0
        (log c0 <- log c0 + logsumexp_k(log r^k + h^k dYbar - (h^k)^2 dt/2)
        per substep; resampling preserves the mass).  Advances step() one
        substep at a time with the same random-number consumption and only
        observes the cloud, so its legs stay paired with every other leg;
        episode costs are summed per substep instead of per block (last-ulp
        differences)."""

        def reset(self):
            obs = super().reset()
            self.logc0 = torch.zeros(self.n_env, device=self.device)
            return obs

        def step(self, u):
            md, dt = self.mdl, self.dt
            u = self.clip(u)
            c = block_consts(md, u)
            sY = y_vol(md, c)
            ue = self.u_every
            total = None
            self.u_every = 1
            try:
                for _ in range(ue):
                    x0, lw0, Y0_ = self._x, self._logw, self.Y
                    h_i, _ = h_and_drift(md, c, x0, Y0_)
                    obs, rew, done, info = super().step(u)
                    dYh = (self.Y - Y0_) / sY
                    lw = torch.log_softmax(lw0, dim=1) + h_i * dYh[:, None] \
                        - 0.5 * h_i ** 2 * dt
                    self.logc0 = self.logc0 + torch.logsumexp(lw, dim=1)
                    total = rew if total is None else total + rew
            finally:
                self.u_every = ue
            return obs, total, done, info

    return MassTrackEnv


def mass_track_env(*args, **kw):
    return _mass_track_env_class()(*args, **kw)


def mass_controller(policy, env, chunk):
    """controller(r, x, Y, t) feeding L^k = c0 N r^k, c0 from
    env.logc0 (a MassTrackEnv); .stats records (decision, mean, sd, min,
    max) of log c0."""
    dtype = next(policy.parameters()).dtype
    stats = []

    def controller(r, x, Y, t):
        i = int(round(t / 0.01))
        N = r.shape[1]
        out = []
        with torch.no_grad():
            for s in range(0, r.shape[0], chunk):
                sl = slice(s, s + chunk)
                c0 = torch.exp(env.logc0[sl])[:, None]
                L = (c0 * N * r[sl]).to(dtype)
                out.append(policy(i, x[sl].to(dtype), Y[sl].to(dtype), L))
        lc = env.logc0
        stats.append((i, float(lc.mean()), float(lc.std()),
                      float(lc.min()), float(lc.max())))
        return torch.cat(out).to(r.dtype)

    controller.stats = stats
    return controller

