r"""
Batched RL environment for the controlled DHGM benchmarks, and its
validation gates.

BeliefRLEnv runs n_env episodes of A2, B2, G2, G3 or M2 in lockstep with
piecewise-constant controls: one env step is one control decision held
for u_every Euler substeps.  It is also the simulation loop of the
closed-loop rollout drivers (dhgm_rollout_{a2,b2,g,m2}.py) and of the RL
scoring (dhgm_compare_rl.py), so its generator discipline is
load-bearing for CRN pairing: X_0 and per-substep (dB, dW) on the
physics stream; particle init and dB_i on the filter stream; resampling
uniforms on their own stream every substep.  The physics stream does not
depend on the observation mode or the filter, so raw-mode legs (u = 0,
full information, recurrent PPO) share (X_0, B, W) with belief-mode legs.

Action order (the dhgm_common control order) and box (Model.u_bounds()):
  A2 (u_p, u_s, u_nu)           B2 (u_p, u_obs, u_s)
  G2 (u_th, u_ka, u_h1, u_h2, u_s)   G3 (u_1, u_2, u_3)
  M2 (u_r, u_t, u_s, u_nu)
every control in [-1, 1] except the sensing control u_nu in [0, 1].
step() clamps each coordinate to its box.  A2/M2 control sigma2 through
u_nu, sigma2(u_nu) = sigma2 (1 - nu_gain u_nu) in [1/2, 1], and run the
sampled self-whitening loop: the reference increment dO = dY /
sigma2(u_nu) is reconstructed from the agent's own applied control and
drives both the filter and the raw observation.  B2's filter uses the
whitened coefficient observation_fn(x, Y) + (g_obs/sigma2) u_obs.

Reward: minus the discounted block cost
    sum_substeps e^{-gamma t} dt (f(X, Y) + control price),
plus e^{-gamma T} g(X_T, Y_T) on the terminal block, with the
benchmark's own state costs.  The physical discount lives in the reward;
the intended algorithm discount is 1 with t/T in the observation (finite
horizon, no bootstrap at done).

Observations (obs_mode):
  raw     (t/T, Y, the u_every whitened increments dYbar/sqrt(dt) of the
          last decision interval, the control u_{k-1} applied over that
          interval (clipped to the box; zeros at k = 0)): recurrent PPO;
  belief  (t/T, Y, Hermite features of the normalized particle filter):
          belief SAC.  1-d: c_j / c_0 = sum_i r_i eta_{j-1}(x_i),
          j = 1..p (p = herm_p = 40), the HermiteLifting(p, delta = 1)
          dictionary on the atomic cloud: obs dim 42.  M2: the tensor
          Hermite chart Hermite2Lifting(deg = herm2_deg = 19, delta = 1),
          total degree <= 19 (210 features), order d1-major: obs dim 212.
          Fixed affine scaling (no running statistics): the 1-d features
          are multiplied by pi^{1/4} and the tensor features by pi^{1/2},
          so each lies in [-1, 1] (Cramer's bound |eta_k| <= pi^{-1/4}).
  filter  the particle filter runs but the observation is (t/T, Y) only:
          the DHGM rollout legs, which read the cloud via cloud().

Validation (python3 dhgm_rl_env.py --validate [--quick] [--gates ...]):
  A/F/I  u = 0 on B2/A2/M2: the B1/A1/M1 kernel value within MC error
         (skipped when the reference is missing or stale) and, in
         full mode, bitwise CRN identity with the merged rollout JSON's
         u0 leg (skipped when the rollout JSON is absent or of an older
         schema).
  B/G/J  B2/A2/M2 Hermite checkpoint (M2: hermite2), greedy and actor,
         through the env at the rollout JSON's stream
         configuration: bitwise CRN identity with the JSON (skipped
         without a matching JSON; full mode only).
  C/H    G3/G2: u = 0 vs the analytic G1 value W_A within MC error; the
         Hermite checkpoint lands at/above the FD reference V* with a
         gap below 5%.
  D      determinism, physics/filter stream separation, the per-control
         box clamp (u_nu < 0 acts as u_nu = 0), the previous-action
         observation, and the Hermite observation features against
         HermiteLifting / Hermite2Lifting (delta = 1).
  O      full-information feedback (dhgm_fo_reference) on the true state
         vs the belief-averaged E_pi0[V_FO].
  E      (--smoke-sb3) SB3 VecEnv adaptor smoke test: action spaces from
         u_bounds(), SAC.learn and RecurrentPPO.learn on B2 and A2.
The report is written to --out (default results_rl/env_gates.json).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path

import numpy as np
import torch

from dhgm_common import (Model, bump_cost_derivs, carousel_g, load_net,
                         obs_cost_derivs)
from dhgm_rollout_lib import (GAUSS_ANCHORS as ANCHORS, Y0, n_steps_for,
                              stream_config,
                              _sample_init, _sample_init_m2,
                              _systematic_resample, anchor_params,
                              chunk_controller, file_sha256,
                              gauss_prior_params, make_controller,
                              net_prior_value, score_seeds, train_anchors)

torch.set_default_dtype(torch.float64)

OBS_MODES = ("raw", "belief", "filter")
HERM_P = 40                     # 1-d Hermite features of the SAC obs
HERM2_DEG = 19                  # M2: tensor Hermite total degree (210)
HERM_DELTA = 1.0                # basis scale delta of the SAC features


def validation_source_fingerprint():
    """Bind a validation result to every DHGM source in this installation."""
    return {path.name: file_sha256(path)
            for path in sorted(Path(__file__).parent.glob("dhgm_*.py"))}


def validation_versions():
    """Runtime provenance without importing optional RL packages."""
    versions = {}
    for package in ("numpy", "scipy", "torch", "gymnasium",
                    "stable-baselines3", "sb3-contrib"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


# ---------------------------------------------------------------------------
# Hermite observation features of a weighted particle cloud
# ---------------------------------------------------------------------------

def hermite_cloud_features(r, x, p, delta=HERM_DELTA):
    """E_r[psi_j(x)], psi_j = delta^{-1/2} eta_{j-1}(x / delta), j = 1..p:
    the HermiteLifting(p, delta) features of the atomic measure
    sum_i r_i delta_{x_i} divided by its mass.  r, x (n, N), r normalized.
    Three-term recurrence with two live (n, N) rows (no (n, N, p)
    intermediate), so it is cheap at scoring batch sizes."""
    xs = x / delta
    h0 = np.pi ** (-0.25) * torch.exp(-xs ** 2 / 2.0)
    out = [(r * h0).sum(dim=1)]
    if p > 1:
        h1 = np.sqrt(2.0) * xs * h0
        out.append((r * h1).sum(dim=1))
        for k in range(2, p):
            h0, h1 = h1, xs * np.sqrt(2.0 / k) * h1 \
                - np.sqrt((k - 1) / k) * h0
            out.append((r * h1).sum(dim=1))
    return torch.stack(out, dim=1) / np.sqrt(delta)


def _hermite_axis(x, D, delta):
    """eta_0..eta_{D-1}(x / delta) / sqrt(delta), (..., D)."""
    xs = x / delta
    H = [np.pi ** (-0.25) * torch.exp(-xs ** 2 / 2.0)]
    if D > 1:
        H.append(np.sqrt(2.0) * xs * H[0])
    for k in range(2, D):
        H.append(xs * np.sqrt(2.0 / k) * H[k - 1]
                 - np.sqrt((k - 1) / k) * H[k - 2])
    return torch.stack(H, dim=-1) / np.sqrt(delta)


def hermite2_cloud_features(r, x, D, delta=HERM_DELTA, rows=2048):
    """Tensor Hermite features E_r[psi_{d1}(x_1) psi_{d2}(x_2)],
    d1 + d2 <= D - 1, order d1-major / d2 ascending (Hermite2Lifting with
    deg = D - 1), of the normalized atomic cloud; r (n, N), x (n, N, 2).
    Computed in row chunks of `rows` (the per-axis bases are
    (rows, N, D))."""
    pairs = [(d1, d2) for d1 in range(D) for d2 in range(D - d1)]
    flat = torch.tensor([a * D + b for a, b in pairs], device=x.device)
    outs = []
    for i in range(0, r.shape[0], rows):
        ri, xi = r[i:i + rows], x[i:i + rows]
        U = _hermite_axis(xi[..., 0], D, delta)          # (n, N, D)
        V = _hermite_axis(xi[..., 1], D, delta)
        C = torch.bmm((ri[:, :, None] * U).transpose(1, 2), V)  # (n,D,D)
        outs.append(C.reshape(C.shape[0], -1)[:, flat])
    return torch.cat(outs, dim=0)


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class BeliefRLEnv:
    """n_env episodes in lockstep (fixed horizon), float64 torch core.
    Generators are seeded at construction or by reseed(); reset() does
    not reseed, so training streams continue across episodes."""

    def __init__(self, mdl: Model, n_env: int, anchor=(0.0, 0.5),
                 y0: float = Y0, n_steps: int = None, u_every: int = 5,
                 n_particles: int = 1024, obs_mode: str = "belief",
                 herm_p: int = HERM_P, herm2_deg: int = HERM2_DEG,
                 device="cpu", seeds=(10_000, 20_000, 30_000)):
        assert mdl.benchmark in ("B2", "G3", "A2", "G2", "M2"), \
            mdl.benchmark
        assert obs_mode in OBS_MODES, obs_mode
        if n_steps is None:
            # fixed physical step lengths: dt = 1/500, a decision every
            # u_every = 5 steps (1/100 time units), so 500 T steps
            n_steps = n_steps_for(mdl)
        assert n_steps % u_every == 0
        assert herm_p >= 1 and herm2_deg >= 0, (herm_p, herm2_deg)
        self.mdl = mdl
        self.n_env = n_env
        # anchor: (m0, v0) Gaussian, or (kind, m0, v0) with kind in
        # {"gauss", "mix"}; "mix" (A2/M2 only) is the balanced two-well
        # or two-branch mixture
        if isinstance(anchor[0], str):
            self.kind = anchor[0]
            m0, v0 = anchor[1], anchor[2]
        else:
            self.kind = "gauss"
            m0, v0 = anchor
        assert self.kind in ("gauss", "mix"), self.kind
        assert self.kind == "gauss" or mdl.benchmark in ("A2", "M2")
        if mdl.benchmark == "M2":
            # m0/v0 are per-axis 2-tuples (None for "mix")
            self.m0 = None if m0 is None else tuple(float(c) for c in m0)
            self.v0 = None if v0 is None else tuple(float(c) for c in v0)
        else:
            self.m0 = None if m0 is None else float(m0)
            self.v0 = None if v0 is None else float(v0)
        self.y0 = float(y0)
        self.n_steps, self.u_every = n_steps, u_every
        self.n_blocks = n_steps // u_every
        self.n_part = n_particles
        self.obs_mode = obs_mode
        self.herm_p, self.herm2_deg = herm_p, herm2_deg
        self.device = torch.device(device) if device else torch.device("cpu")
        self.dt = mdl.T / n_steps
        self.sq = float(np.sqrt(self.dt))
        self.filter_on = obs_mode in ("belief", "filter")
        self.n_ctrl = mdl.n_ctrl()
        lo, hi = mdl.u_bounds()
        self.u_lo = torch.as_tensor(lo, device=self.device)
        self.u_hi = torch.as_tensor(hi, device=self.device)
        n_incr = u_every
        if mdl.benchmark == "M2":
            belief_dim = (herm2_deg + 1) * (herm2_deg + 2) // 2
            self._feat_scale = float(np.sqrt(np.pi))
        else:
            belief_dim = herm_p
            self._feat_scale = float(np.pi ** 0.25)
        self.obs_dim = {"belief": 2 + belief_dim, "filter": 2,
                        "raw": 2 + n_incr + self.n_ctrl}[obs_mode]
        self._n_incr = n_incr
        # physical discount at each substep's left endpoint, tabulated
        self._disc = [float(np.exp(-mdl.gamma * (k * self.dt)))
                      for k in range(n_steps)]
        self._disc_T = float(np.exp(-mdl.gamma * mdl.T))
        self.reseed(seeds)

    def reseed(self, seeds):
        """Fresh (physics, filter, resampling) generator streams."""
        self.seeds = tuple(int(s) for s in seeds)
        dev = self.device
        self._gen_ph = torch.Generator(device=dev)
        self._gen_ph.manual_seed(self.seeds[0])
        self._gen_pf = torch.Generator(device=dev)
        self._gen_pf.manual_seed(self.seeds[1])
        self._gen_rs = torch.Generator(device=dev)
        self._gen_rs.manual_seed(self.seeds[2])

    # -- state ------------------------------------------------------------
    @property
    def t(self) -> float:
        """Physical time at the current decision point."""
        return self._k * self.dt

    def cloud(self):
        """(normalized weights, particles) of the filter cloud."""
        assert self.filter_on
        return torch.softmax(self._logw, dim=1), self._x

    def clip(self, u: torch.Tensor) -> torch.Tensor:
        """Per-control clamp to the box Model.u_bounds()."""
        return u.to(self.device).clamp(self.u_lo, self.u_hi)

    def reset(self):
        md, dev = self.mdl, self.device
        self._k = 0                              # substep counter
        # the _sample_init* draw order is load-bearing for CRN pairing
        if md.benchmark == "M2":
            self.X = _sample_init_m2(self.kind, self.m0, self.v0,
                                     (self.n_env,), self._gen_ph, dev, md)
        else:
            self.X = _sample_init(md, self.kind, self.m0, self.v0,
                                  (self.n_env,), self._gen_ph, dev)
        self.Y = torch.full((self.n_env,), self.y0, device=dev)
        self._ep_cost = torch.zeros(self.n_env, device=dev)
        self.u_prev = torch.zeros(self.n_env, self.n_ctrl, device=dev)
        if self.filter_on:
            if md.benchmark == "M2":
                self._x = _sample_init_m2(self.kind, self.m0, self.v0,
                                          (self.n_env, self.n_part),
                                          self._gen_pf, dev, md)
            else:
                self._x = _sample_init(md, self.kind, self.m0, self.v0,
                                       (self.n_env, self.n_part),
                                       self._gen_pf, dev)
            self._logw = torch.zeros(self.n_env, self.n_part, device=dev)
        else:
            self._incr = torch.zeros(self.n_env, self._n_incr, device=dev)
        return self._obs()

    # -- dynamics ---------------------------------------------------------
    def step(self, u: torch.Tensor):
        """One decision block: u (n_env, n_ctrl) held for u_every substeps
        (clamped per coordinate to the box).  Returns (obs, reward, done,
        info); reward = -(block cost)."""
        md, dev, dt, sq = self.mdl, self.device, self.dt, self.sq
        u = self.clip(u)
        self.u_prev = u
        bench = md.benchmark
        if bench == "B2":
            u_push, u_obs, u_s = u[:, 0], u[:, 1], u[:, 2]
            s12_u = md.sigma12 + md.g_s12 * u_s
            b_push = md.g_push * u_push
            obs_shift = (md.g_obs / md.sigma2) * u_obs
        elif bench == "A2":                      # three channels, s(u_nu)
            u_p, u_s, unu = u[:, 0], u[:, 1], u[:, 2]
            s12_u = md.sigma12 + md.g_s12 * u_s
            b_push = md.g_push * u_p
            s_u = md.sigma2_u(unu)               # controlled sigma2(u_nu)
        elif bench == "M2":                      # carousel, s(u_nu)
            u_r, u_t, u_s, unu = u[:, 0], u[:, 1], u[:, 2], u[:, 3]
            s12_u = md.sigma12 + md.g_s12 * u_s
            s_u = md.sigma2_u(unu)
        elif bench == "G2":                      # five coefficient controls
            th_u = md.theta + md.g_th * u[:, 0]
            ka_u = md.kappa + md.g_ka * u[:, 1]
            h1_u = md.h1 + md.g_h1 * u[:, 2]
            h2_u = md.h2 + md.g_h2 * u[:, 3]
            s12_u = md.sigma12 + md.g_s12 * u[:, 4]
        else:                                    # G3: additive shifts
            u_1, u_2, u_3 = u[:, 0], u[:, 1], u[:, 2]
            s12_u = md.sigma12 + md.g_s12 * u_3
            b_push = md.g_push * u_1
            h_shift = md.g_obs * u_2
        X, Y = self.X, self.Y
        cost_blk = torch.zeros(self.n_env, device=dev)
        incr = [] if not self.filter_on else None

        for _ in range(self.u_every):
            disc = self._disc[self._k]
            if bench == "A2":
                cost_blk = cost_blk + disc * dt * (
                    bump_cost_derivs(md, X)[0]
                    + md.kappa_u * (u_p ** 2 + u_s ** 2)
                    + md.kappa_nu * unu ** 2)
            elif bench == "M2":
                cost_blk = cost_blk + disc * dt * (
                    carousel_g(md, X)
                    + md.kappa_u * (u_r ** 2 + u_t ** 2 + u_s ** 2)
                    + md.kappa_nu * unu ** 2)
            elif bench == "B2":
                # bump_B X^2 + phi(Y); the y-cost makes u_obs useful
                cost_blk = cost_blk + disc * dt * (
                    bump_cost_derivs(md, X)[0]
                    + obs_cost_derivs(md, Y)[0]
                    + md.kappa_u * (u ** 2).sum(dim=1))
            else:
                cost_blk = cost_blk + disc * dt * (
                    md.qx * X ** 2 + 2 * md.qxy * X * Y + md.qy * Y ** 2
                    + md.kappa_u * (u ** 2).sum(dim=1))

            dB = sq * torch.randn(
                *((self.n_env, 2) if bench == "M2" else (self.n_env,)),
                generator=self._gen_ph, device=dev)
            dW = sq * torch.randn(self.n_env, generator=self._gen_ph,
                                  device=dev)
            if bench == "B2":
                h_true = md.observation_fn(X, Y) + obs_shift
                Xn = X + (md.b_amp * md.mu_b * torch.tanh(md.mu_b * X)
                          + b_push) * dt \
                    + md.sigma1 * dB + s12_u * dW
            elif bench == "A2":
                # self-whitened: s(u_nu) * h_true is the physical drift
                h_true = md.sigma2 * md.observation_fn(X, Y) / s_u
                Xn = X + (md.drift_fn(X) + b_push) * dt \
                    + md.sigma1 * dB + s12_u * dW
            elif bench == "M2":
                # self-whitened; the observation reads X_1 only and the
                # shared noise W loads only the hidden coordinate e_2
                h_true = md.sigma2 * md.observation_fn(X[:, 0], Y) / s_u
                dr_d, dt_d = md.carousel_push_dirs(X)
                drift_u = md.drift_fn(X) + u_r[:, None] * dr_d \
                    + u_t[:, None] * dt_d
                Xn = X + drift_u * dt + md.sigma1 * dB
                Xn = torch.cat([Xn[:, :1],
                                (Xn[:, 1] + s12_u * dW)[:, None]], dim=1)
            elif bench == "G2":
                h_true = (h1_u * X + h2_u * Y) / md.sigma2
                Xn = X + (th_u * X + ka_u * Y) * dt \
                    + md.sigma1 * dB + s12_u * dW
            else:
                h_true = (md.h1 * X + md.h2 * Y + h_shift) / md.sigma2
                Xn = X + (md.theta * X + md.kappa * Y + b_push) * dt \
                    + md.sigma1 * dB + s12_u * dW
            if bench in ("A2", "M2"):
                Yn = Y + s_u * h_true * dt + s_u * dW
                dYh = h_true * dt + dW           # = (Yn - Y)/s(u_nu)
            else:
                Yn = Y + md.sigma2 * h_true * dt + md.sigma2 * dW
                dYh = h_true * dt + dW           # = (Yn - Y)/sigma2

            if self.filter_on:
                x = self._x
                if bench == "B2":
                    h_i = md.observation_fn(x, Y[:, None]) \
                        + obs_shift[:, None]
                    drift_i = md.b_amp * md.mu_b * torch.tanh(md.mu_b * x) \
                        + b_push[:, None]
                elif bench == "A2":
                    h_i = md.sigma2 * md.observation_fn(x, Y[:, None]) \
                        / s_u[:, None]
                    drift_i = md.drift_fn(x) + b_push[:, None]
                elif bench == "M2":
                    h_i = md.sigma2 * md.observation_fn(
                        x[..., 0], Y[:, None]) / s_u[:, None]
                    dr_i, dt_i = md.carousel_push_dirs(x)
                    drift_i = md.drift_fn(x) \
                        + u_r[:, None, None] * dr_i \
                        + u_t[:, None, None] * dt_i
                elif bench == "G2":
                    h_i = (h1_u[:, None] * x
                           + h2_u[:, None] * Y[:, None]) / md.sigma2
                    drift_i = th_u[:, None] * x \
                        + ka_u[:, None] * Y[:, None]
                else:
                    h_i = (md.h1 * x + md.h2 * Y[:, None]
                           + h_shift[:, None]) / md.sigma2
                    drift_i = md.theta * x + md.kappa * Y[:, None] \
                        + b_push[:, None]
                if bench == "M2":
                    dB_i = sq * torch.randn(self.n_env, self.n_part, 2,
                                            generator=self._gen_pf,
                                            device=dev)
                    # correlated transport acts on e_2 only
                    x1n = x[..., 0] + drift_i[..., 0] * dt \
                        + md.sigma1 * dB_i[..., 0]
                    x2n = x[..., 1] \
                        + (drift_i[..., 1]
                           - s12_u[:, None] * h_i) * dt \
                        + md.sigma1 * dB_i[..., 1] \
                        + s12_u[:, None] * dYh[:, None]
                    x = torch.stack([x1n, x2n], dim=-1)
                else:
                    dB_i = sq * torch.randn(self.n_env, self.n_part,
                                            generator=self._gen_pf,
                                            device=dev)
                    x = x + (drift_i - s12_u[:, None] * h_i) * dt \
                        + md.sigma1 * dB_i \
                        + s12_u[:, None] * dYh[:, None]
                logw = self._logw + h_i * dYh[:, None] - 0.5 * h_i ** 2 * dt
                logw = logw - logw.max(dim=1, keepdim=True).values
                self._x, self._logw = _systematic_resample(
                    x, logw, self._gen_rs, self.n_part / 2)
            else:
                incr.append(dYh / sq)
            X, Y = Xn, Yn
            self._k += 1

        self.X, self.Y = X, Y
        done = self._k == self.n_steps
        if done:
            if bench == "A2":
                cost_blk = cost_blk + self._disc_T \
                    * bump_cost_derivs(md, X)[0]
            elif bench == "M2":
                cost_blk = cost_blk + self._disc_T \
                    * carousel_g(md, X)
            elif bench == "B2":
                cost_blk = cost_blk + self._disc_T * (
                    bump_cost_derivs(md, X)[0] + obs_cost_derivs(md, Y)[0])
            else:
                cost_blk = cost_blk + self._disc_T * (
                    md.qTx * X ** 2 + 2 * md.qTxy * X * Y
                    + md.qTy * Y ** 2)
        self._ep_cost = self._ep_cost + cost_blk
        if not self.filter_on:
            self._incr = torch.stack(incr, dim=1)

        info = {}
        if done:
            info["episode_cost"] = self._ep_cost.clone()
            if self.filter_on:
                r = torch.softmax(self._logw, dim=1)
                if self._x.ndim == 3:
                    # 2-d: posterior variance = trace of the covariance
                    xbar2 = (r[:, :, None] * self._x).sum(dim=1)
                    pv = (r[:, :, None]
                          * (self._x - xbar2[:, None, :]) ** 2) \
                        .sum(dim=1).sum(dim=1)
                    xbar = xbar2
                else:
                    xbar = (r * self._x).sum(dim=1)
                    pv = (r * (self._x - xbar[:, None]) ** 2).sum(dim=1)
                # per-episode export: the SB3 adaptor auto-resets at done
                info["terminal_postvar"] = pv
                info["terminal_track_mse"] = float(
                    ((xbar - X) ** 2).sum(dim=-1).mean()
                    if self._x.ndim == 3 else ((xbar - X) ** 2).mean())
                info["terminal_mean_postvar"] = float(pv.mean())
                info["track_ratio"] = (info["terminal_track_mse"]
                                       / max(info["terminal_mean_postvar"],
                                             1e-12))
        return self._obs(), -cost_blk, done, info

    # -- observations -----------------------------------------------------
    def belief_features(self):
        """Scaled Hermite features of the normalized filter cloud,
        (n_env, belief_dim) (see the module docstring)."""
        r, x = self.cloud()
        if x.ndim == 3:
            f = hermite2_cloud_features(r, x, self.herm2_deg + 1)
        else:
            f = hermite_cloud_features(r, x, self.herm_p)
        return self._feat_scale * f

    def _obs(self):
        tcol = torch.full((self.n_env, 1), self.t / self.mdl.T,
                          device=self.device)
        ycol = self.Y[:, None]
        if self.obs_mode == "raw":
            return torch.cat([tcol, ycol, self._incr, self.u_prev], dim=1)
        if self.obs_mode == "filter":
            return torch.cat([tcol, ycol], dim=1)
        return torch.cat([tcol, ycol, self.belief_features()], dim=1)


def make_env(benchmark: str, anchor_idx: int, obs_mode: str, n_env: int,
             device="cpu", seeds=None, **kw):
    """BeliefRLEnv at the benchmark's anchor_idx-th training belief, on the
    scoring stream of that belief unless `seeds` is given."""
    mdl = Model(benchmark=benchmark)
    anchors = train_anchors(benchmark)
    if seeds is None:
        seeds = score_seeds(anchor_idx)
    return BeliefRLEnv(mdl, n_env, anchor=anchors[anchor_idx],
                       obs_mode=obs_mode, device=device, seeds=seeds, **kw)


# ---------------------------------------------------------------------------
# SB3 face: float32 numpy VecEnv over the float64 torch core
# ---------------------------------------------------------------------------

def make_sb3_env(core: BeliefRLEnv):
    """Wrap the core as a float32 stable-baselines3 VecEnv (lockstep
    episodes; auto-reset with terminal_observation in infos).

    The action space is the per-control box Model.u_bounds(): SAC
    tanh-squashes its action into [-1, 1] and SB3 maps it affinely onto
    each coordinate's [lo, hi]; PPO's Gaussian actions are clipped to the
    box (and the core clamps again).

    SB3 policies run under a float32 default dtype, while the core creates
    tensors off the ambient default and needs float64, so reset() and
    step_wait() switch the default to float64 around core calls."""
    import gymnasium as gym
    from stable_baselines3.common.vec_env.base_vec_env import VecEnv

    class SB3VecAdapter(VecEnv):
        def __init__(self, core):
            self.core = core
            obs_sp = gym.spaces.Box(-np.inf, np.inf, (core.obs_dim,),
                                    np.float32)
            lo, hi = core.mdl.u_bounds()
            act_sp = gym.spaces.Box(lo.astype(np.float32),
                                    hi.astype(np.float32),
                                    (core.n_ctrl,), np.float32)
            super().__init__(core.n_env, obs_sp, act_sp)
            self.render_mode = None
            self._actions = None

        def _np(self, obs):
            return obs.detach().cpu().numpy().astype(np.float32)

        def reset(self):
            prev = torch.get_default_dtype()
            torch.set_default_dtype(torch.float64)
            try:
                return self._np(self.core.reset())
            finally:
                torch.set_default_dtype(prev)

        def step_async(self, actions):
            self._actions = actions

        def step_wait(self):
            prev = torch.get_default_dtype()
            torch.set_default_dtype(torch.float64)
            try:
                return self._step_wait()
            finally:
                torch.set_default_dtype(prev)

        def _step_wait(self):
            u = torch.as_tensor(np.asarray(self._actions),
                                dtype=torch.float64,
                                device=self.core.device)
            obs, rew, done, info = self.core.step(u)
            obs_np = self._np(obs)
            rew_np = rew.detach().cpu().numpy().astype(np.float32)
            dones = np.full(self.num_envs, done, dtype=bool)
            infos = [{} for _ in range(self.num_envs)]
            if done:
                ep = info["episode_cost"].detach().cpu().numpy()
                pv = (info["terminal_postvar"].detach().cpu().numpy()
                      if "terminal_postvar" in info else None)
                for i in range(self.num_envs):
                    infos[i]["terminal_observation"] = obs_np[i]
                    infos[i]["episode_cost"] = float(ep[i])
                    if pv is not None:
                        infos[i]["terminal_postvar"] = float(pv[i])
                obs_np = self._np(self.core.reset())
            return obs_np, rew_np, dones, infos

        def close(self):
            pass

        def get_attr(self, attr_name, indices=None):
            n = self.num_envs if indices is None else len(indices)
            return [getattr(self, attr_name, None)] * n

        def set_attr(self, attr_name, value, indices=None):
            setattr(self, attr_name, value)

        def env_method(self, method_name, *args, indices=None, **kwargs):
            n = self.num_envs if indices is None else len(indices)
            return [None] * n

        def env_is_wrapped(self, wrapper_class, indices=None):
            n = self.num_envs if indices is None else len(indices)
            return [False] * n

        def seed(self, seed=None):
            return [seed] * self.num_envs

        def get_images(self):
            raise NotImplementedError

    return SB3VecAdapter(core)


# ---------------------------------------------------------------------------
# Episode driver
# ---------------------------------------------------------------------------

def run_episodes(env: BeliefRLEnv, controller=None, state_controller=None,
                 policy=None, block_hook=None):
    """Run one lockstep episode batch from env.reset(); returns
    (per-episode costs, info).  At most one of:

      controller(r, x, Y, t)   driven from the env's filter cloud (DHGM);
      state_controller(X, Y, t) the full-information feedback on the true
                               state (use a raw-mode env: the physics
                               stream is the one of every other leg);
      policy(obs, k)           an observation policy (RL scoring), called
                               with the env observation at decision k;
    none of them: u = 0.  block_hook(env, k, u) is called with the clipped
    control of each decision before it is applied.

    info: the env's terminal info plus "usage", the per-control time
    averages over the episodes of u, |u| and of u over each half of the
    horizon (lists in the control order)."""
    assert sum(c is not None for c in (controller, state_controller,
                                       policy)) <= 1
    obs = env.reset()
    dev, q = env.device, env.n_ctrl
    zeros = torch.zeros(env.n_env, q, device=dev)
    acc = torch.zeros(4, q, device=dev)       # u, |u|, u (1st half), 2nd
    n_h1 = env.n_steps // 2
    done, info = False, {}
    for k in range(env.n_blocks):
        if state_controller is not None:
            u = state_controller(env.X, env.Y, env.t)
        elif policy is not None:
            u = policy(obs, k)
        elif controller is None:
            u = zeros
        else:
            r, x = env.cloud()
            u = controller(r, x, env.Y, env.t)
        u = env.clip(u)
        if block_hook is not None:
            block_hook(env, k, u)
        w1 = max(0, min(env.u_every, n_h1 - k * env.u_every))
        ub = u.mean(dim=0)
        acc[0] += env.u_every * ub
        acc[1] += env.u_every * u.abs().mean(dim=0)
        acc[2] += w1 * ub
        acc[3] += (env.u_every - w1) * ub
        obs, _, done, info = env.step(u)
    assert done
    a = acc.cpu().numpy()
    info = dict(info)
    info["usage"] = {"u_mean": (a[0] / env.n_steps).tolist(),
                     "u_abs_mean": (a[1] / env.n_steps).tolist(),
                     "u_mean_first_half": (a[2] / n_h1).tolist(),
                     "u_mean_second_half":
                         (a[3] / (env.n_steps - n_h1)).tolist()}
    return info["episode_cost"], info


# ---------------------------------------------------------------------------
# Validation gates
# ---------------------------------------------------------------------------

def _stats(cost):
    J = float(cost.mean())
    se = float(cost.std() / np.sqrt(len(cost)))
    return J, se


def _identity(tag, J, J_ref, tol=0.0):
    rel = abs(J - J_ref) / max(abs(J_ref), 1e-12)
    ok = rel <= tol
    print(f"    CRN identity vs {tag}: J {J:.12f} vs {J_ref:.12f} "
          f"(rel {rel:.2e})  {'PASS' if ok else '** FAIL **'}", flush=True)
    return ok, rel


def _mc_anchor(tag, J, se, ref, n_se=4.0):
    ns = (J - ref) / se
    ok = abs(ns) < n_se
    print(f"    MC check vs {tag}: J {J:.5f} (se {se:.1e}) vs {ref:.5f}  "
          f"({ns:+.1f} se)  {'PASS' if ok else '** FAIL **'}", flush=True)
    return ok, ns


def _rollout_json(path):
    """The merged rollout JSON at `path` if it is of the current schema,
    else None (with a note)."""
    if not os.path.exists(path):
        print(f"    no rollout JSON {path} -- CRN identity skipped",
              flush=True)
        return None
    prod = json.load(open(path))
    if prod.get("schema") != "rollout-v2":
        print(f"    {path} predates the 50,000-episode schema -- CRN "
              f"identity skipped", flush=True)
        return None
    return prod


def _kernel_value(bench, path, mdl, anchor):
    """u = 0 reference value (B1/A1/M1 kernel) at an initial belief, or
    None when the reference is missing or does not load (another cost
    regime, or kernel fields of `mdl` -- T, b_amp on B -- that differ)."""
    if not os.path.exists(path):
        print(f"    no kernel reference {path} -- kernel check skipped",
              flush=True)
        return None
    try:
        r0, m0a, v0a = anchor_params(mdl, anchor)
        if bench == "M2":
            from dhgm_m1_reference import load_m1, reference_value_m1
            interp = load_m1(path, mdl)
            return float(reference_value_m1(interp, r0, m0a, v0a,
                                            np.array([Y0]),
                                            np.array([0.0]))[0])
        from dhgm_b1_reference import load_b1, reference_value_b1
        interp = load_b1(path, mdl)
        return float(reference_value_b1(interp, r0, m0a, v0a,
                                        np.array([Y0]),
                                        np.array([0.0]))[0])
    except Exception as exc:                      # stale / old horizon
        print(f"    kernel reference {path} unusable ({exc!r}) -- kernel "
              f"check skipped", flush=True)
        return None


def _gate_u0(args, dev, report, bench, gate, ref_path, json_path):
    """u = 0 on B2/A2/M2: kernel value within MC error, and CRN identity
    with the merged rollout JSON's u0 leg (full mode)."""
    print(f"[check {gate}] {bench} u=0 vs kernel + rollout JSON",
          flush=True)
    mdl = Model(benchmark=bench)
    prod = None if args.quick else _rollout_json(json_path)
    cfg = prod["config"] if prod else stream_config(mdl)
    rows, ok = [], True
    for a_i, anc in enumerate(train_anchors(bench)):
        n_env = 8192 if args.quick else cfg["n_roll"]
        env = BeliefRLEnv(mdl, n_env, anchor=anc, obs_mode="raw",
                          n_steps=cfg["n_steps"], u_every=cfg["u_every"],
                          device=dev, seeds=score_seeds(a_i))
        cost, _ = run_episodes(env, controller=None)
        J, se = _stats(cost)
        print(f"  initial belief {anc}:", flush=True)
        row = {"anchor": repr(anc), "J": J, "se": se, "n": n_env}
        v = _kernel_value(bench, ref_path, mdl, anc)
        if v is not None:
            ok_mc, ns = _mc_anchor(f"{bench[0]}1 kernel", J, se, v)
            row.update(V_kernel=v, n_se_vs_kernel=ns)
            ok &= ok_mc
        if prod is not None:
            J_prod = prod["anchors"][a_i]["u0"]["J"]
            ok_id, rel = _identity(f"{json_path} u0", J, J_prod)
            row.update(J_prod=J_prod, rel_vs_prod=rel)
            ok &= ok_id
        rows.append(row)
    report[f"gate_{gate}"] = {"pass": ok, "rows": rows}
    return ok


def _gate_ckpt(args, dev, report, bench, gate, ckpt_dir, json_path):
    """Hermite checkpoint (M2: hermite2) through the env at the rollout
    JSON's stream configuration: bitwise CRN identity (full mode)."""
    print(f"[check {gate}] {bench} Hermite checkpoint vs rollout JSON",
          flush=True)
    if args.quick:
        print("    quick mode -- skipped (needs the full stream)",
              flush=True)
        report[f"gate_{gate}"] = {"pass": True, "skipped": "quick"}
        return True
    prod = _rollout_json(json_path)
    if prod is None:
        report[f"gate_{gate}"] = {"pass": True, "skipped": "no json"}
        return True
    cfg = prod["config"]
    lift_name = "hermite2" if bench == "M2" else "hermite"
    rows, ok = [], True
    for a_i, anc in enumerate(train_anchors(bench)):
        for mode in ("exact", "actor"):
            ref = prod["anchors"][a_i]["configs"].get(mode, {}) \
                .get(lift_name)
            if ref is None:
                continue
            suffix = "" if mode == "exact" else "_actor"
            path = f"{ckpt_dir}/ckpt_{lift_name}{suffix}.pt"
            lift, net, mdl_ck = load_net(path, dev)
            ctrl = chunk_controller(make_controller(lift, net, mdl_ck,
                                                    mode, dev),
                                    cfg["chunk"])
            env = BeliefRLEnv(mdl_ck, cfg["n_roll"], anchor=anc,
                              obs_mode="filter", n_steps=cfg["n_steps"],
                              u_every=cfg["u_every"],
                              n_particles=cfg["n_particles"], device=dev,
                              seeds=score_seeds(a_i))
            cost, info = run_episodes(env, controller=ctrl)
            J, se = _stats(cost)
            print(f"  {anc} [{mode}] J {J:.5f} (se {se:.4f})", flush=True)
            ok_id, rel = _identity(f"{json_path} {mode}/{lift_name}", J,
                                   ref["J"])
            ok &= ok_id
            rows.append({"anchor": repr(anc), "mode": mode, "J": J,
                         "J_prod": ref["J"], "rel_vs_prod": rel})
    report[f"gate_{gate}"] = {"pass": ok, "rows": rows}
    return ok


def gate_A(args, dev, report):
    return _gate_u0(args, dev, report, "B2", "A", args.b1_reference,
                    args.rollout_json)


def gate_F(args, dev, report):
    return _gate_u0(args, dev, report, "A2", "F", args.a1_reference,
                    args.rollout_a2_json)


def gate_I(args, dev, report):
    return _gate_u0(args, dev, report, "M2", "I", args.m1_reference,
                    args.rollout_m2_json)


def gate_B(args, dev, report):
    return _gate_ckpt(args, dev, report, "B2", "B", args.b2_ckpt_dir,
                      args.rollout_json)


def gate_G(args, dev, report):
    return _gate_ckpt(args, dev, report, "A2", "G", args.a2_ckpt_dir,
                      args.rollout_a2_json)


def gate_J(args, dev, report):
    return _gate_ckpt(args, dev, report, "M2", "J", args.m2_ckpt_dir,
                      args.rollout_m2_json)


def _gate_g(args, dev, report, bench, gate, ckpt_dir, ref_path):
    """G3/G2: u = 0 vs the analytic W_A (u = 0 is exactly G1); the
    Hermite checkpoint vs the FD V*."""
    from dhgm_fd_baseline import (AnalyticSolution, analytic_W,
                                  load_reference, reference_value)
    print(f"[check {gate}] {bench} vs analytic + FD reference", flush=True)
    mdl = Model(benchmark=bench)
    ana = AnalyticSolution(Model(benchmark="G1", sigma12=mdl.sigma12,
                                 gamma=mdl.gamma))
    have_ref = os.path.exists(ref_path)
    w_interp = load_reference(ref_path) if have_ref else None
    modes = ["exact"] if args.quick else ["exact", "actor"]
    rows, ok = [], True
    for a_i, (m0, v0) in enumerate(ANCHORS):
        seeds = score_seeds(a_i)
        n_env = 8192 if args.quick else 65_536
        env = BeliefRLEnv(mdl, n_env, anchor=(m0, v0), obs_mode="raw",
                          device=dev, seeds=seeds)
        cost, _ = run_episodes(env, controller=None)
        J0, se0 = _stats(cost)
        W_A = float(np.ravel(analytic_W(ana, m0, v0, Y0, 0.0))[0])
        print(f"  initial belief N({m0}, {v0}):", flush=True)
        ok_mc, ns = _mc_anchor("analytic W_A (u=0)", J0, se0, W_A)
        ok &= ok_mc
        row = {"anchor": [m0, v0], "J_u0": J0, "se_u0": se0, "W_A": W_A,
               "n_se_vs_WA": ns, "configs": {}}
        if not have_ref:
            print(f"    no FD reference {ref_path} -- checkpoint legs "
                  f"skipped", flush=True)
            rows.append(row)
            continue
        v_star = float(np.ravel(reference_value(
            w_interp, ana, 1.0, np.array([m0]), np.array([v0]),
            np.array([Y0]), np.array([0.0])))[0])
        row["V_star_fd"] = v_star
        for mode in modes:
            suffix = "" if mode == "exact" else "_actor"
            path = f"{ckpt_dir}/ckpt_hermite{suffix}.pt"
            if not os.path.exists(path):
                print(f"    no checkpoint {path} -- skipped", flush=True)
                continue
            lift, net, mdl_ck = load_net(path, dev)
            assert mdl_ck.benchmark == bench, (path, mdl_ck.benchmark)
            ctrl = chunk_controller(make_controller(lift, net, mdl, mode,
                                                    dev), args.gate_chunk)
            env = BeliefRLEnv(mdl, 512 if args.quick else 4096,
                              anchor=(m0, v0), obs_mode="filter",
                              device=dev, seeds=seeds)
            cost, info = run_episodes(env, controller=ctrl)
            J, se = _stats(cost)
            v_net = net_prior_value(lift, net, mdl,
                                    *gauss_prior_params(m0, v0), dev)
            gap = J - v_star
            ok_lo = gap > -4 * se            # statistical slack on the bound
            ok_hi = gap < 0.05 * abs(v_star)  # coarse relative sanity bound
            print(f"    [{mode}] J {J:.5f} (se {se:.3f})  V* {v_star:.5f}  "
                  f"gap {gap:+.4f} ({gap / abs(v_star) * 100:+.2f}%)  "
                  f"V_net {v_net:.5f}  track {info['track_ratio']:.2f}  "
                  f"{'PASS' if ok_lo and ok_hi else '** FAIL **'}",
                  flush=True)
            ok &= ok_lo and ok_hi
            row["configs"][mode] = {
                "J": J, "se": se, "gap_vs_fd": gap,
                "gap_pct": gap / abs(v_star) * 100, "V_net": v_net,
                "track_ratio": info["track_ratio"]}
        rows.append(row)
    report[f"gate_{gate}"] = {"pass": ok, "rows": rows}
    return ok


def gate_C(args, dev, report):
    return _gate_g(args, dev, report, "G3", "C", args.g3_ckpt_dir,
                   args.g3_reference)


def gate_H(args, dev, report):
    return _gate_g(args, dev, report, "G2", "H", args.g2_ckpt_dir,
                   args.g2_reference)


def gate_D(args, dev, report):
    """Determinism, stream separation, box clamp, previous-action
    observation and Hermite observation features."""
    from dhgm_common import Hermite2Lifting, HermiteLifting
    print("[check D] determinism, streams, box, observations", flush=True)
    out = {}
    gen = torch.Generator(device="cpu").manual_seed(7)
    for bench in ("B2", "G2", "A2", "M2"):
        mdl = Model(benchmark=bench)
        lo, hi = mdl.u_bounds()
        q = mdl.n_ctrl()
        # actions spill over the box on purpose (the env clamps)
        acts = [torch.rand(64, q, generator=gen) * 2.4 - 1.2
                for _ in range(20)]

        def run(obs_mode, acts=acts, mdl=mdl):
            env = BeliefRLEnv(mdl, 64, anchor=train_anchors(bench)[1],
                              obs_mode=obs_mode, n_steps=100, u_every=5,
                              n_particles=64, device=dev, seeds=(1, 2, 3))
            env.reset()
            for k in range(env.n_blocks):
                _, _, done, info = env.step(acts[k].to(dev))
            return info["episode_cost"]

        c1, c2, c3 = run("belief"), run("belief"), run("raw")
        c4 = run("filter")
        out[f"{bench}_deterministic"] = bool(torch.equal(c1, c2))
        out[f"{bench}_physics_stream_shared"] = bool(
            torch.equal(c1, c3) and torch.equal(c1, c4))
        # box: the pre-clamped actions give the identical episode
        lo_t, hi_t = torch.as_tensor(lo), torch.as_tensor(hi)
        clamped = [a.clamp(lo_t, hi_t) for a in acts]
        c5 = run("belief", acts=clamped)
        out[f"{bench}_box_clamp"] = bool(torch.equal(c1, c5))
        # previous applied action in the raw observation
        env = BeliefRLEnv(mdl, 8, anchor=train_anchors(bench)[0],
                          obs_mode="raw", n_steps=20, u_every=5,
                          device=dev, seeds=(4, 5, 6))
        obs = env.reset()
        ok_prev = bool((obs[:, -q:] == 0).all())
        a = acts[0][:8].to(dev)
        obs, _, _, _ = env.step(a)
        ok_prev &= bool(torch.equal(obs[:, -q:],
                                    a.clamp(lo_t.to(dev), hi_t.to(dev))))
        ok_prev &= obs.shape[1] == env.obs_dim == 2 + 5 + q
        out[f"{bench}_prev_action_obs"] = ok_prev
    # u_nu below its box acts as u_nu = 0
    for bench in ("A2", "M2"):
        mdl = Model(benchmark=bench)
        k = mdl.unu_index()
        u = torch.full((16, mdl.n_ctrl()), 0.3, device=dev)
        u_neg = u.clone()
        u_neg[:, k] = -0.7
        u_zero = u.clone()
        u_zero[:, k] = 0.0
        cs = []
        for uu in (u_neg, u_zero):
            env = BeliefRLEnv(mdl, 16, anchor=train_anchors(bench)[0],
                              obs_mode="belief", n_steps=20, u_every=5,
                              n_particles=32, device=dev, seeds=(7, 8, 9))
            env.reset()
            for _ in range(env.n_blocks):
                _, _, _, info = env.step(uu)
            cs.append(info["episode_cost"])
        out[f"{bench}_unu_box"] = bool(torch.equal(cs[0], cs[1]))
    # Hermite observation features vs the lifting dictionaries
    lift1 = HermiteLifting(p=HERM_P, delta=HERM_DELTA)
    env = BeliefRLEnv(Model(benchmark="B2"), 32, anchor=ANCHORS[1],
                      obs_mode="belief", n_steps=20, u_every=5,
                      n_particles=256, device=dev, seeds=(1, 2, 3))
    env.reset()
    for _ in range(2):
        obs, _, _, _ = env.step(torch.zeros(32, 3, device=dev))
    r, x = env.cloud()
    pr = lift1.pairings_torch(r, x, torch.zeros_like(x), dev)
    ref1 = pr["c"] / pr["M0"][:, None]
    got1 = obs[:, 2:] / env._feat_scale
    err1 = float((got1 - ref1).abs().max())
    lift2 = Hermite2Lifting(deg=HERM2_DEG, delta=HERM_DELTA)
    mdl_m2 = Model(benchmark="M2")
    env = BeliefRLEnv(mdl_m2, 16, anchor=train_anchors("M2")[1],
                      obs_mode="belief", n_steps=20, u_every=5,
                      n_particles=128, device=dev, seeds=(1, 2, 3))
    env.reset()
    obs, _, _, _ = env.step(torch.zeros(16, 4, device=dev))
    r, x = env.cloud()
    rn, xn = r.cpu().numpy(), x.cpu().numpy()
    pr2 = lift2.pairings(rn, xn, np.zeros_like(xn), mdl=mdl_m2,
                         y=env.Y.cpu().numpy())
    ref2 = pr2["c"] / pr2["M0"][:, None]
    got2 = (obs[:, 2:] / env._feat_scale).cpu().numpy()
    err2 = float(np.abs(got2 - ref2).max())
    out["hermite_obs_max_abs_err"] = err1
    out["hermite2_obs_max_abs_err"] = err2
    out["obs_dims"] = {"belief_1d": 2 + HERM_P,
                       "belief_m2": 2 + lift2.p}
    out["hermite_obs_match"] = err1 < 1e-12 and err2 < 1e-12 \
        and got1.shape[1] == lift1.p == HERM_P \
        and got2.shape[1] == lift2.p == 210
    ok = all(v for k, v in out.items()
             if isinstance(v, bool))
    for k, v in out.items():
        if isinstance(v, bool):
            print(f"    {k}: {'PASS' if v else '** FAIL **'}", flush=True)
    print(f"    Hermite obs vs lifting: 1-d {err1:.1e}, tensor {err2:.1e}",
          flush=True)
    report["gate_D"] = {"pass": ok, **out}
    return ok


def gate_O(args, dev, report):
    """Full-information feedback (dhgm_fo_reference) deployed on the true
    state vs the belief-averaged E_{pi_0}[V_FO], per benchmark with a
    built reference.  J - E[V_FO] carries Euler, control-hold and FD
    policy error on top of MC noise, so the pass band is
    -6 se < gap < max(2% |V_FO|, 6 se)."""
    from dhgm_fo_reference import FO_BENCHMARKS, fo_anchor_value
    from dhgm_rollout_lib import fi_state_controller
    print("[check O] full-information legs vs E[V_FO]", flush=True)
    rows, ok, any_ref = [], True, False
    for bench in FO_BENCHMARKS:
        try:
            ctrl, ref = fi_state_controller(bench, dev, args.fo_dir)
        except FileNotFoundError:
            print(f"  {bench}: no full-information reference -- skipped",
                  flush=True)
            continue
        except AssertionError as exc:
            print(f"  {bench}: stale full-information reference "
                  f"({str(exc)[:120]}) -- skipped", flush=True)
            continue
        any_ref = True
        mdl = Model(benchmark=bench)
        for a_i, anc in enumerate(train_anchors(bench)):
            n_env = 8192 if args.quick else 65_536
            env = BeliefRLEnv(mdl, n_env, anchor=anc, obs_mode="raw",
                              device=dev, seeds=score_seeds(a_i))
            cost, _ = run_episodes(env, state_controller=ctrl)
            J, se = _stats(cost)
            vfo = fo_anchor_value(ref, mdl, anc)
            gap = J - vfo
            tol = max(0.02 * abs(vfo), 6 * se)
            ok_a = -6 * se < gap < tol
            ok &= ok_a
            print(f"  {bench} anchor {a_i}: J {J:.5f} (se {se:.4f})  "
                  f"E[V_FO] {vfo:.5f}  gap {gap:+.5f} "
                  f"({gap / abs(vfo) * 100:+.2f}%)  "
                  f"{'PASS' if ok_a else '** FAIL **'}", flush=True)
            rows.append({"benchmark": bench, "anchor": repr(anc),
                         "J": J, "se": se, "V_FO": vfo, "gap": gap,
                         "gap_pct": gap / abs(vfo) * 100})
    if not any_ref:
        print("  no full-information references found -- gate O is "
              "vacuous; build them with dhgm_fo_reference.py --build",
              flush=True)
    report["gate_O"] = {"pass": ok, "rows": rows, "any_ref": any_ref}
    return ok


def gate_E(args, dev, report):
    """SB3 adaptor smoke: box action spaces, random episodes, tiny
    learn() calls on B2 and A2 (u_nu in [0, 1])."""
    print("[check E] SB3 adaptor smoke test", flush=True)
    import stable_baselines3 as sb3
    import sb3_contrib
    print(f"    stable-baselines3 {sb3.__version__}, "
          f"sb3-contrib {sb3_contrib.__version__}", flush=True)
    for bench in ("B2", "A2"):
        mdl = Model(benchmark=bench)
        lo, hi = mdl.u_bounds()
        core = BeliefRLEnv(mdl, 4, anchor=train_anchors(bench)[0],
                           obs_mode="belief", n_steps=100, u_every=5,
                           n_particles=64, device=dev, seeds=(1, 2, 3))
        venv = make_sb3_env(core)
        assert np.array_equal(venv.action_space.low, lo.astype(np.float32))
        assert np.array_equal(venv.action_space.high, hi.astype(np.float32))
        obs = venv.reset()
        assert obs.shape == (4, core.obs_dim) and obs.dtype == np.float32
        for _ in range(core.n_blocks):
            obs, rew, dones, infos = venv.step(
                np.stack([venv.action_space.sample() for _ in range(4)]))
        assert dones.all() and "episode_cost" in infos[0]
        try:
            torch.set_default_dtype(torch.float32)
            sac = sb3.SAC("MlpPolicy", venv, learning_starts=64,
                          buffer_size=5000, batch_size=64, verbose=0,
                          device="cpu", seed=0)
            sac.learn(total_timesteps=400)
            a, _ = sac.predict(obs, deterministic=True)
            assert (a >= lo - 1e-6).all() and (a <= hi + 1e-6).all()
            core2 = BeliefRLEnv(mdl, 4, anchor=train_anchors(bench)[0],
                                obs_mode="raw", n_steps=100, u_every=5,
                                device=dev, seeds=(4, 5, 6))
            rppo = sb3_contrib.RecurrentPPO("MlpLstmPolicy",
                                            make_sb3_env(core2),
                                            n_steps=25, batch_size=50,
                                            verbose=0, device="cpu",
                                            seed=0)
            rppo.learn(total_timesteps=200)
        finally:
            torch.set_default_dtype(torch.float64)
        print(f"    {bench}: box action space, random episode, "
              f"SAC.learn + RecurrentPPO.learn: PASS", flush=True)
    report["gate_E"] = {"pass": True, "sb3": sb3.__version__,
                        "sb3_contrib": sb3_contrib.__version__}
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--quick", action="store_true",
                    help="smaller batteries, greedy mode only, no CRN "
                         "identity checks (they need the full stream)")
    ap.add_argument("--gates", default="A,B,C,D,F,G,H,I,J,O",
                    help="comma list among A,B,C,D,F,G,H,I,J,O (A/B = B2, "
                         "F/G = A2, I/J = M2, C = G3, H = G2, D = env "
                         "invariants, O = full-information legs)")
    ap.add_argument("--smoke-sb3", action="store_true",
                    help="also run gate E (SB3 adaptor smoke)")
    ap.add_argument("--gate-chunk", type=int, default=256,
                    help="controller chunk for the C/H 4096-episode "
                         "checkpoint legs (peak-VRAM knob; those legs "
                         "are MC-anchored, so the chunk shape is free)")
    ap.add_argument("--rollout-json", default="results_b2/rollout_b2.json")
    ap.add_argument("--rollout-a2-json",
                    default="results_a2/rollout_a2.json")
    ap.add_argument("--rollout-m2-json",
                    default="results_m2/rollout_m2.json")
    ap.add_argument("--b1-reference", default="results_b1/b1_reference.npz")
    ap.add_argument("--a1-reference", default="results_a1/a1_reference.npz")
    ap.add_argument("--m1-reference",
                    default="results_m1/m1_reference.npz")
    ap.add_argument("--b2-ckpt-dir", default="results_b2")
    ap.add_argument("--a2-ckpt-dir", default="results_a2")
    ap.add_argument("--m2-ckpt-dir", default="results_m2")
    ap.add_argument("--g3-ckpt-dir", default="results_g3")
    ap.add_argument("--g3-reference",
                    default="results_g3/fd_reference_G3.npz")
    ap.add_argument("--g2-ckpt-dir", default="results_g2")
    ap.add_argument("--g2-reference",
                    default="results_g2/fd_reference_G2.npz")
    ap.add_argument("--fo-dir", default="results_fo",
                    help="directory of the full-information references "
                         "(gate O; missing benchmarks are skipped)")
    ap.add_argument("--out", default="results_rl/env_gates.json")
    args = ap.parse_args()
    if not args.validate and not args.smoke_sb3:
        ap.error("nothing to do: pass --validate and/or --smoke-sb3")

    dev = torch.device(args.device) if args.device else torch.device("cpu")
    report = {"quick": args.quick, "device": str(dev),
              "model_kwargs": {"gamma": Model.gamma},
              "source_fingerprint": validation_source_fingerprint(),
              "versions": validation_versions()}
    gates = {"A": gate_A, "B": gate_B, "C": gate_C, "D": gate_D,
             "F": gate_F, "G": gate_G, "H": gate_H, "I": gate_I,
             "J": gate_J, "O": gate_O}
    ok = True
    if args.validate:
        for g in [s.strip().upper() for s in args.gates.split(",") if s]:
            ok &= gates[g](args, dev, report)
    if args.smoke_sb3:
        ok &= gate_E(args, dev, report)
    report["all_pass"] = ok

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"{'ALL CHECKS PASS' if ok else '** CHECK FAILURES **'}  "
          f"-> {args.out}", flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
