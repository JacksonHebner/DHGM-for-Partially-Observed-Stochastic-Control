r"""
Fully observed (state-feedback) reference solutions.

The fully observed problem -- the controller sees X_t itself, not only
the observation path -- gives a lower reference for the partially
observed value, since information can only help:

    E_{x ~ pi_0}[ V_FO(x, y_0, 0) ]  <=  V*(pi_0, y_0, 0)  <=  J(any
                                            partially observed policy).

Only the exact V_FO is a bound; the numerical solve and the deployed
oracle carry discretisation, interpolation and sampling error.  The
fully observed HJBs are low-dimensional PDEs (no belief):

  A2  1-d in x: Y enters neither the cost nor the X-dynamics.  u_nu only
      scales the observation noise, which buys nothing once X is
      observed, so u_nu* = 0 (the lower edge of its box [0, 1]).
  M2  2-d in (x_1, x_2); u_nu* = 0 as in A2.  Noise matrix
      diag(sigma1^2, sigma1^2 + s12(u_s)^2), no cross term.
  B2  2-d in (x, y): the y-cost phi(y) keeps u_obs live.  Drift
      b_amp mu_b tanh(mu_b x) (b_amp = 1/3).  Noise matrix
      [[sigma1^2 + s12^2, s12 sigma2], [s12 sigma2, sigma2^2]].
  G3  2-d in (x, y), linear-quadratic; only u_3 touches the diffusion.
  G2  2-d in (x, y); all five channels decouple pointwise (no Kalman
      gain couples (u_h1, u_s) here).

  HJB (discounted cost, terminal g_T):

      V_t + min_u H(z, DV, D^2V, u) - gamma V = 0,     V(T, .) = g_T,

  with H built from the drivers' dynamics (the test suite checks each
  channel argmin).  Drift channels are clipped scalar quadratics; the s12
  channel has possibly indefinite curvature kappa_u + g_s12^2 V_xx / 2 and
  is minimised by comparing the clamped stationary point against the box
  endpoints.  Every channel's box comes from Model.u_bounds()
  (fo_channel_box); the horizon is Model.T (5 on A2, 3 on B2 and M2, 1
  on G2/G3).

Solver: centered second-order stencils with one quadratic-extrapolation
ghost layer per edge, explicit Heun in backward time under a worst-case
(over the control box) CFL bound.  Grids keep the mesh Peclet number
|b| h / D below 2, so no upwinding.  The optimal feedback is stored on a
strided grid at n_keep + 1 time slices in float16 (the realized cost is
second-order insensitive to policy error) and deployed by FOPolicy.

Validation (--build writes fo_validation_<bench>.json next to the npz):
  * u = 0 consistency: E_pi[V^0_FO(., 0, 0)] at the closed-loop training
    and transfer beliefs must match the uncontrolled kernel references
    (results_{b1,a1,m1}/*_reference.npz, cost-regime stamped; the
    Lyapunov quadratic on G2/G3), since an uncontrolled value is linear
    in pi.  Build the kernels first.
  * G2/G3: the u = 0 field vs the closed-form Lyapunov quadratic (the
    stencils are exact on quadratics).
  * information bound V_FO <= V^0_FO pointwise.
  * self-convergence against a factor-2 coarsened solve, domain
    truncation against a 1.5x wider domain at equal mesh widths, and a
    5x denser set of stored time slices.
  * full-information simulation (fi_rollout, CRN, step 1/500, decisions
    every 5 steps: 1500 steps / 300 decisions on B2 and M2 at T = 3,
    2500 / 500 on A2 at T = 5): J_FI of the stored feedback, its gap to
    E[V_FO], and the paired cost change when the feedback comes from the
    coarsened, wider or denser-in-time solve.

Deployment API for the closed-loop FI leg: load_fo_feedback(bench,
device) -> FOFeedback, called as fb(X, Y, t) on GPU tensors (see the
FOFeedback docstring).  Stale references (other cost regime, moved Model
fields) are refused by load_fo; the G2/G3 references ignore the A/B/M
cost fields (G_IRRELEVANT_FIELDS).

Usage:
  python3 dhgm_fo_reference.py --build A2,B2,M2,G2,G3    # solve + validate
  python3 dhgm_fo_reference.py --build all --quick       # smoke test
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time

import numpy as np
import torch

from dhgm_common import (COST_REGIME, Model, bump_cost_derivs, carousel_g,
                         obs_cost_derivs)

torch.set_default_dtype(torch.float64)

FO_DIR = "results_fo"
FO_BENCHMARKS = ("A2", "B2", "M2", "G2", "G3")

# solved channel order; deployment pads the sensing control u_nu back in
# on A2/M2 at its fully observed optimum, the box point nearest 0 (u_nu
# only buys observation precision, worthless once X is seen, at price
# kappa_nu u_nu^2), i.e. u_nu = unu_lo = 0, the lower edge of [0, 1]
FO_CHANNELS = {"A2": ("u_p", "u_s"),
               "B2": ("u_p", "u_obs", "u_s"),
               "M2": ("u_r", "u_t", "u_s"),
               "G3": ("u_1", "u_2", "u_3"),
               "G2": ("u_th", "u_ka", "u_h1", "u_h2", "u_s")}
# index of each solved channel in the env/Model control vector
FO_ENV_INDEX = {"A2": (0, 1), "B2": (0, 1, 2), "M2": (0, 1, 2),
                "G3": (0, 1, 2), "G2": (0, 1, 2, 3, 4)}
# Model fields the G2/G3 fully observed solves do not read (A/B/M cost
# amplitudes, bistable/carousel dials, the sensing channel): the stored
# G references stay valid when only these move (e.g. cost regime 5)
G_IRRELEVANT_FIELDS = ("bump_G", "bump_asym", "bump_G_M", "bump_B",
                       "bump_w", "bump_wy", "mu_b", "b_amp", "mu_a", "x_star",
                       "nu_gain", "kappa_nu", "unu_lo", "unu_hi",
                       "nu_nodes", "nu_refine", "g3", "g4")


def fo_channel_box(mdl: Model):
    """(lo, hi) float lists of the solved channels (FO_CHANNELS order),
    read from Model.u_bounds()."""
    lo, hi = mdl.u_bounds()
    idx = FO_ENV_INDEX[mdl.benchmark]
    return [float(lo[i]) for i in idx], [float(hi[i]) for i in idx]


def fo_unu_value(mdl: Model) -> float:
    """Fully observed optimal sensing control: argmin of kappa_nu u^2 over
    [unu_lo, unu_hi] (= 0, the lower edge of the regime-5 box)."""
    return float(np.clip(0.0, mdl.unu_lo, mdl.unu_hi))


def fo_path(benchmark: str, out_dir: str = FO_DIR) -> str:
    return f"{out_dir}/fo_reference_{benchmark}.npz"


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

@dataclasses.dataclass
class FOConfig:
    """Domain [-a_max, a_max] x [-b_max, b_max] (no b axis on A2); odd
    node counts keep 0 on-grid (anchors sit at y_0 = 0).  Domains extend
    past the eval box |z| <= eval_r and keep the mesh Peclet number
    below 2 under worst-case control."""
    a_max: float
    n_a: int
    b_max: float = 0.0
    n_b: int = 1                  # 1 = one-dimensional state
    cfl: float = 0.30
    n_keep: int = 200             # stored policy time slices (+1)
    u_stride: int = 2             # spatial stride of the stored policy
    eval_r: float = 4.0           # half-width of the validation box


FO_CONFIGS = {
    "A2": FOConfig(a_max=6.0, n_a=801),
    "B2": FOConfig(a_max=7.0, n_a=281, b_max=7.0, n_b=281),
    "M2": FOConfig(a_max=6.0, n_a=241, b_max=6.0, n_b=241, eval_r=3.0),
    # G2's controlled drift reaches 24.5 at the corners; h ~ 0.04 keeps
    # Peclet 24.5 h / 0.5 under 2.  353 so the factor-2 coarsening is odd.
    "G2": FOConfig(a_max=7.0, n_a=353, b_max=7.0, n_b=353),
    "G3": FOConfig(a_max=7.0, n_a=353, b_max=7.0, n_b=353),
}


def coarsen(cfg: FOConfig, fac: int = 2) -> FOConfig:
    def n_of(n):
        c = (n - 1) // fac + 1
        return c if c % 2 == 1 else c + 1    # odd: keep 0 on-grid

    return dataclasses.replace(
        cfg, n_a=n_of(cfg.n_a),
        n_b=n_of(cfg.n_b) if cfg.n_b > 1 else 1,
        n_keep=max(cfg.n_keep // fac, 25))


# --------------------------------------------------------------------------
# Stencils (quadratic-extrapolation ghosts; centered interior)
# --------------------------------------------------------------------------

def _pad0(W):
    g_lo = 3 * W[:1] - 3 * W[1:2] + W[2:3]
    g_hi = 3 * W[-1:] - 3 * W[-2:-1] + W[-3:-2]
    return torch.cat([g_lo, W, g_hi], dim=0)


def _pad1(W):
    g_lo = 3 * W[:, :1] - 3 * W[:, 1:2] + W[:, 2:3]
    g_hi = 3 * W[:, -1:] - 3 * W[:, -2:-1] + W[:, -3:-2]
    return torch.cat([g_lo, W, g_hi], dim=1)


def derivs1(W, h):
    Wp = _pad0(W)
    return ((Wp[2:] - Wp[:-2]) / (2 * h),
            (Wp[2:] - 2 * W + Wp[:-2]) / h ** 2)


def derivs2(W, ha, hb):
    Wa = _pad0(W)
    w_a = (Wa[2:] - Wa[:-2]) / (2 * ha)
    w_aa = (Wa[2:] - 2 * W + Wa[:-2]) / ha ** 2
    Wb = _pad1(W)
    w_b = (Wb[:, 2:] - Wb[:, :-2]) / (2 * hb)
    w_bb = (Wb[:, 2:] - 2 * W + Wb[:, :-2]) / hb ** 2
    Wab = _pad1(Wa)
    w_ab = (Wab[2:, 2:] - Wab[2:, :-2]
            - Wab[:-2, 2:] + Wab[:-2, :-2]) / (4 * ha * hb)
    return w_a, w_b, w_aa, w_bb, w_ab


# --------------------------------------------------------------------------
# Pointwise channel minimisers
# --------------------------------------------------------------------------

def _lin_chan(kappa_u, coef, lo, hi):
    """argmin over [lo, hi] of kappa_u u^2 + coef u (kappa_u > 0): the
    clipped stationary point."""
    return (-coef / (2.0 * kappa_u)).clamp(lo, hi)


def _quad_chan(A, b, lo, hi):
    """argmin over [lo, hi] of A u^2 + b u with possibly nonpositive A
    (the s12 channel): best of the clamped stationary point and both
    endpoints."""
    Apos = torch.where(A > 0, A, torch.ones_like(A))
    cand = (-b / (2.0 * Apos)).clamp(lo, hi)

    def q(u):
        return (A * u + b) * u

    best_u = torch.full_like(A, lo)
    best_v = q(best_u)
    for u in (torch.full_like(A, hi), torch.where(A > 0, cand,
                                                  torch.full_like(A, lo))):
        v = q(u)
        m = v < best_v
        best_v = torch.where(m, v, best_v)
        best_u = torch.where(m, u, best_u)
    return best_u


# --------------------------------------------------------------------------
# Per-benchmark Hamiltonians (drift/cost fields precomputed on the grid)
# --------------------------------------------------------------------------

class _FOProblem:
    """min_u H assembly for one benchmark on a fixed grid.  rhs(V)
    returns (dV/dtau, policy or None), policy in FO_CHANNELS order."""

    def __init__(self, mdl: Model, cfg: FOConfig, dev, controls=True):
        self.mdl, self.cfg, self.dev = mdl, cfg, torch.device(dev)
        self.controls = controls
        self.a = torch.linspace(-cfg.a_max, cfg.a_max, cfg.n_a,
                                device=self.dev)
        self.ha = float(self.a[1] - self.a[0])
        if cfg.n_b > 1:
            self.b = torch.linspace(-cfg.b_max, cfg.b_max, cfg.n_b,
                                    device=self.dev)
            self.hb = float(self.b[1] - self.b[0])
            self.A = self.a[:, None].expand(cfg.n_a, cfg.n_b)
            self.B = self.b[None, :].expand(cfg.n_a, cfg.n_b)
        else:
            self.b, self.hb = None, None
        m = mdl
        bench = m.benchmark
        # per-channel control box (FO_CHANNELS order); u = 0 solve: {0}
        if controls:
            self.lo, self.hi = fo_channel_box(m)
        else:
            nch = len(FO_CHANNELS[bench])
            self.lo, self.hi = [0.0] * nch, [0.0] * nch
        if bench == "A2":
            self.b0 = m.drift_fn(self.a)
            self.f0 = bump_cost_derivs(m, self.a)[0]
            self.gT = self.f0.clone()
        elif bench == "B2":
            self.b0a = m.drift_fn(self.A)      # b_amp mu tanh(mu x)
            self.b0b = torch.tanh(m.h1 * self.A + m.h2 * self.B)
            self.f0 = (bump_cost_derivs(m, self.A)[0]
                       + obs_cost_derivs(m, self.B)[0])
            self.gT = self.f0.clone()
        elif bench == "M2":
            X = torch.stack([self.A, self.B], dim=-1)
            self.b0 = m.drift_fn(X)                      # (na, nb, 2)
            self.dr, self.dt_dir = m.carousel_push_dirs(X)
            self.f0 = carousel_g(m, X)
            self.gT = self.f0.clone()
        else:                                            # G2 / G3
            self.f0 = (m.qx * self.A ** 2 + 2 * m.qxy * self.A * self.B
                       + m.qy * self.B ** 2)
            self.gT = (m.qTx * self.A ** 2 + 2 * m.qTxy * self.A * self.B
                       + m.qTy * self.B ** 2)

    # -- CFL bound: worst-case coefficients over the control box --------
    def dt_stable(self):
        m, cfg = self.mdl, self.cfg
        # u_s is the last solved channel on every benchmark
        s_lo, s_hi = self.lo[-1], self.hi[-1]
        s12_max = max(abs(m.sigma12 + m.g_s12 * s_lo),
                      abs(m.sigma12 + m.g_s12 * s_hi))
        # largest |u| over the drift channels' boxes
        u1 = max(max(abs(a), abs(b)) for a, b in zip(self.lo[:-1],
                                                     self.hi[:-1]))
        bench = m.benchmark
        if bench == "A2":
            Da = 0.5 * (m.sigma1 ** 2 + s12_max ** 2)
            ba = 0.293 * m.mu_a + m.g_push * u1
            coef = 2 * Da / self.ha ** 2 + ba / self.ha + m.gamma
        elif bench == "B2":
            Da = 0.5 * (m.sigma1 ** 2 + s12_max ** 2)
            Db = 0.5 * m.sigma2 ** 2
            Dab = s12_max * m.sigma2
            ba = m.b_amp * m.mu_b + m.g_push * u1
            bb = 1.0 + m.g_obs * u1
            coef = (2 * Da / self.ha ** 2 + 2 * Db / self.hb ** 2
                    + Dab / (self.ha * self.hb)
                    + ba / self.ha + bb / self.hb + m.gamma)
        elif bench == "M2":
            Da = 0.5 * m.carousel_a11()
            Db = 0.5 * max(m.carousel_a22(s_lo), m.carousel_a22(s_hi))
            bmax = np.sqrt(2.0) + 2.0 * u1               # |b0| + pushes
            coef = (2 * Da / self.ha ** 2 + 2 * Db / self.hb ** 2
                    + bmax / self.ha + bmax / self.hb + m.gamma)
        else:                                            # G2 / G3
            Da = 0.5 * (m.sigma1 ** 2 + s12_max ** 2)
            Db = 0.5 * m.sigma2 ** 2
            Dab = s12_max * m.sigma2
            if bench == "G2":
                ba = ((abs(m.theta) + m.g_th * u1) * cfg.a_max
                      + (abs(m.kappa) + m.g_ka * u1) * cfg.b_max)
                bb = ((abs(m.h1) + m.g_h1 * u1) * cfg.a_max
                      + (abs(m.h2) + m.g_h2 * u1) * cfg.b_max)
            else:
                ba = (abs(m.theta) * cfg.a_max + abs(m.kappa) * cfg.b_max
                      + m.g_push * u1)
                bb = (abs(m.h1) * cfg.a_max + abs(m.h2) * cfg.b_max
                      + m.g_obs * u1)
            coef = (2 * Da / self.ha ** 2 + 2 * Db / self.hb ** 2
                    + Dab / (self.ha * self.hb)
                    + ba / self.ha + bb / self.hb + m.gamma)
        return self.cfg.cfl / coef

    # -- min_u H - gamma V ---------------------------------------------
    def rhs(self, V, want_u=False):
        m = self.mdl
        B = list(zip(self.lo, self.hi))   # per-channel (lo, hi)
        ku = m.kappa_u
        bench = m.benchmark
        if bench == "A2":
            Vx, Vxx = derivs1(V, self.ha)
            u_p = _lin_chan(ku, m.g_push * Vx, *B[0])
            u_s = _quad_chan(ku + 0.5 * m.g_s12 ** 2 * Vxx,
                             m.g_s12 * m.sigma12 * Vxx, *B[1])
            s12 = m.sigma12 + m.g_s12 * u_s
            H = ((self.b0 + m.g_push * u_p) * Vx
                 + 0.5 * (m.sigma1 ** 2 + s12 ** 2) * Vxx
                 + self.f0 + ku * (u_p ** 2 + u_s ** 2))
            us = (u_p, u_s)
        elif bench == "B2":
            Vx, Vy, Vxx, Vyy, Vxy = derivs2(V, self.ha, self.hb)
            u_p = _lin_chan(ku, m.g_push * Vx, *B[0])
            u_o = _lin_chan(ku, m.g_obs * Vy, *B[1])
            u_s = _quad_chan(ku + 0.5 * m.g_s12 ** 2 * Vxx,
                             m.g_s12 * (m.sigma12 * Vxx
                                        + m.sigma2 * Vxy), *B[2])
            s12 = m.sigma12 + m.g_s12 * u_s
            H = ((self.b0a + m.g_push * u_p) * Vx
                 + (self.b0b + m.g_obs * u_o) * Vy
                 + 0.5 * (m.sigma1 ** 2 + s12 ** 2) * Vxx
                 + s12 * m.sigma2 * Vxy + 0.5 * m.sigma2 ** 2 * Vyy
                 + self.f0 + ku * (u_p ** 2 + u_o ** 2 + u_s ** 2))
            us = (u_p, u_o, u_s)
        elif bench == "M2":
            V1, V2, V11, V22, _ = derivs2(V, self.ha, self.hb)
            dgr = self.dr[..., 0] * V1 + self.dr[..., 1] * V2
            dgt = self.dt_dir[..., 0] * V1 + self.dt_dir[..., 1] * V2
            u_r = _lin_chan(ku, dgr, *B[0])
            u_t = _lin_chan(ku, dgt, *B[1])
            u_s = _quad_chan(ku + 0.5 * m.g_s12 ** 2 * V22,
                             m.g_s12 * m.sigma12 * V22, *B[2])
            s12 = m.sigma12 + m.g_s12 * u_s
            H = (self.b0[..., 0] * V1 + self.b0[..., 1] * V2
                 + u_r * dgr + u_t * dgt
                 + 0.5 * m.sigma1 ** 2 * V11
                 + 0.5 * (m.sigma1 ** 2 + s12 ** 2) * V22
                 + self.f0 + ku * (u_r ** 2 + u_t ** 2 + u_s ** 2))
            us = (u_r, u_t, u_s)
        elif bench == "G3":
            Vx, Vy, Vxx, Vyy, Vxy = derivs2(V, self.ha, self.hb)
            u_1 = _lin_chan(ku, m.g_push * Vx, *B[0])
            u_2 = _lin_chan(ku, m.g_obs * Vy, *B[1])
            u_3 = _quad_chan(ku + 0.5 * m.g_s12 ** 2 * Vxx,
                             m.g_s12 * (m.sigma12 * Vxx
                                        + m.sigma2 * Vxy), *B[2])
            s12 = m.sigma12 + m.g_s12 * u_3
            H = ((m.theta * self.A + m.kappa * self.B
                  + m.g_push * u_1) * Vx
                 + (m.h1 * self.A + m.h2 * self.B + m.g_obs * u_2) * Vy
                 + 0.5 * (m.sigma1 ** 2 + s12 ** 2) * Vxx
                 + s12 * m.sigma2 * Vxy + 0.5 * m.sigma2 ** 2 * Vyy
                 + self.f0 + ku * (u_1 ** 2 + u_2 ** 2 + u_3 ** 2))
            us = (u_1, u_2, u_3)
        else:                                            # G2
            Vx, Vy, Vxx, Vyy, Vxy = derivs2(V, self.ha, self.hb)
            u_th = _lin_chan(ku, m.g_th * self.A * Vx, *B[0])
            u_ka = _lin_chan(ku, m.g_ka * self.B * Vx, *B[1])
            u_h1 = _lin_chan(ku, m.g_h1 * self.A * Vy, *B[2])
            u_h2 = _lin_chan(ku, m.g_h2 * self.B * Vy, *B[3])
            u_s = _quad_chan(ku + 0.5 * m.g_s12 ** 2 * Vxx,
                             m.g_s12 * (m.sigma12 * Vxx
                                        + m.sigma2 * Vxy), *B[4])
            s12 = m.sigma12 + m.g_s12 * u_s
            H = (((m.theta + m.g_th * u_th) * self.A
                  + (m.kappa + m.g_ka * u_ka) * self.B) * Vx
                 + ((m.h1 + m.g_h1 * u_h1) * self.A
                    + (m.h2 + m.g_h2 * u_h2) * self.B) * Vy
                 + 0.5 * (m.sigma1 ** 2 + s12 ** 2) * Vxx
                 + s12 * m.sigma2 * Vxy + 0.5 * m.sigma2 ** 2 * Vyy
                 + self.f0 + ku * (u_th ** 2 + u_ka ** 2 + u_h1 ** 2
                                   + u_h2 ** 2 + u_s ** 2))
            us = (u_th, u_ka, u_h1, u_h2, u_s)
        out = H - m.gamma * V
        if want_u:
            return out, torch.stack(us)
        return out, None


# --------------------------------------------------------------------------
# Backward-time Heun solve
# --------------------------------------------------------------------------

def solve_fo(mdl: Model, cfg: FOConfig, dev="cpu", controls=True,
             verbose=True):
    """Solve the fully observed HJB backward from T to 0.  Returns the
    t = 0 value (float64), policy slices (float16, strided grid,
    ascending t), grids and solver metadata."""
    prob = _FOProblem(mdl, cfg, dev, controls=controls)
    dt_s = prob.dt_stable()
    n_sub = max(int(np.ceil(mdl.T / cfg.n_keep / dt_s)), 1)
    dt = mdl.T / (cfg.n_keep * n_sub)
    st = cfg.u_stride
    t0 = time.time()
    V = prob.gT.clone()
    pol = []                       # policy at t = T - k*(T/n_keep)
    for k in range(cfg.n_keep + 1):
        _, u = prob.rhs(V, want_u=True)
        pol.append((u[:, ::st] if u.ndim == 2 else u[:, ::st, ::st])
                   .to(torch.float16).cpu())
        if k == cfg.n_keep:
            break
        for _ in range(n_sub):
            k1, _ = prob.rhs(V)
            Vp = V + dt * k1
            k2, _ = prob.rhs(Vp)
            V = V + 0.5 * dt * (k1 + k2)
    wall = time.time() - t0
    pol = torch.stack(pol[::-1]).numpy()
    ts = np.linspace(0.0, mdl.T, cfg.n_keep + 1)
    out = {"benchmark": mdl.benchmark, "controls": controls,
           "V0": V.cpu().numpy(),
           "axis_a": prob.a.cpu().numpy(),
           "axis_b": None if prob.b is None else prob.b.cpu().numpy(),
           "policy": pol, "ts": ts,
           "axis_a_s": prob.a[::st].cpu().numpy(),
           "axis_b_s": (None if prob.b is None
                        else prob.b[::st].cpu().numpy()),
           "dt": dt, "n_steps": cfg.n_keep * n_sub, "wall_s": wall}
    if verbose:
        print(f"  [{mdl.benchmark}{'' if controls else ' u=0'}] "
              f"grid {cfg.n_a}x{cfg.n_b}  dt {dt:.2e} "
              f"({out['n_steps']} steps)  wall {wall:.0f}s", flush=True)
    return out


# --------------------------------------------------------------------------
# Anchor integration  E_{pi_0}[V(., y_0, 0)]
# --------------------------------------------------------------------------

# component sd of the balanced two-mode A2/M2 anchors (= dhgm_rollout_lib
# .MIX_SD); kept local so this module does not import the rollout stack
FO_MIX_SD = 0.25


def _gauss_w(x, m, v):
    w = np.exp(-(x - m) ** 2 / (2.0 * v)) / np.sqrt(2.0 * np.pi * v)
    return w / w.sum()


def anchor_weights_1d(x, mdl: Model, kind, m0, v0):
    """Normalised grid weights of the X_0 anchor law (as in
    _sample_init): N(m0, v0), or the balanced two-well mixture with
    component sd MIX_SD."""
    if kind == "gauss":
        return _gauss_w(x, m0, v0)
    w = 0.5 * (_gauss_w(x, -mdl.x_star, FO_MIX_SD ** 2)
               + _gauss_w(x, mdl.x_star, FO_MIX_SD ** 2))
    return w / w.sum()


def fo_anchor_value(ref, mdl: Model, anchor):
    """E_{x ~ pi_0}[V_FO(x, y_0=0, 0)] from the stored t = 0 slice;
    `anchor` is (m0, v0) for B2/G2/G3, ("gauss"/"mix", m0, v0) for
    A2/M2."""
    V0, xa = ref["V0"], ref["axis_a"]
    bench = ref["benchmark"]
    if bench == "A2":
        kind, m0, v0 = anchor
        return float((anchor_weights_1d(xa, mdl, kind, m0, v0)
                      * V0).sum())
    if bench == "M2":
        MIX_SD = FO_MIX_SD
        xb = ref["axis_b"]
        kind, m0, v0 = anchor
        if kind == "gauss":
            w = (_gauss_w(xa, m0[0], v0[0])[:, None]
                 * _gauss_w(xb, m0[1], v0[1])[None, :])
        else:                      # balanced two-branch mixture
            w = 0.5 * sum(_gauss_w(xa, 0.0, MIX_SD ** 2)[:, None]
                          * _gauss_w(xb, s * mdl.x_star,
                                     MIX_SD ** 2)[None, :]
                          for s in (-1.0, 1.0))
        return float((w / w.sum() * V0).sum())
    m0, v0 = anchor
    xb = ref["axis_b"]
    iy0 = int(np.argmin(np.abs(xb)))
    assert abs(xb[iy0]) < 1e-12, "y = 0 must be on-grid"
    return float((_gauss_w(xa, m0, v0) * V0[:, iy0]).sum())


# --------------------------------------------------------------------------
# G-benchmark closed form: uncontrolled fully observed Lyapunov value
# --------------------------------------------------------------------------

def fo_lyapunov_g(mdl: Model, n_rk=4000):
    """u = 0 fully observed value of the linear benchmarks,
    V(z, t) = z' P(t) z + c(t), z = (x, y):
        -P' = A' P + P A - gamma P + Q,   P(T) = Q_T,
        -c' = tr(S P) - gamma c,          c(T) = 0,
    A = [[theta, kappa], [h1, h2]], S = [[sigma1^2 + sigma12^2,
    sigma12 sigma2], [sigma12 sigma2, sigma2^2]].  RK4; returns
    (P(0), c(0), V(x, y) at t = 0)."""
    m = mdl
    A = np.array([[m.theta, m.kappa], [m.h1, m.h2]])
    S = np.array([[m.sigma1 ** 2 + m.sigma12 ** 2,
                   m.sigma12 * m.sigma2],
                  [m.sigma12 * m.sigma2, m.sigma2 ** 2]])
    Q = np.array([[m.qx, m.qxy], [m.qxy, m.qy]])
    QT = np.array([[m.qTx, m.qTxy], [m.qTxy, m.qTy]])

    def f(Pc):
        P, c = Pc
        return (A.T @ P + P @ A - m.gamma * P + Q,
                np.trace(S @ P) - m.gamma * c)

    P, c = QT.copy(), 0.0
    h = m.T / n_rk
    for _ in range(n_rk):          # integrate tau = T - t upward
        k1 = f((P, c))
        k2 = f((P + 0.5 * h * k1[0], c + 0.5 * h * k1[1]))
        k3 = f((P + 0.5 * h * k2[0], c + 0.5 * h * k2[1]))
        k4 = f((P + h * k3[0], c + h * k3[1]))
        P = P + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        c = c + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])

    def V0(x, y):
        return (P[0, 0] * x ** 2 + 2 * P[0, 1] * x * y
                + P[1, 1] * y ** 2 + c)

    return P, c, V0


# --------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------

def save_fo(ref, ref_u0, mdl: Model, cfg: FOConfig, validation, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    lo, hi = mdl.u_bounds()
    meta = {"model": dataclasses.asdict(mdl),
            "config": dataclasses.asdict(cfg),
            "channels": FO_CHANNELS[mdl.benchmark],
            "env_index": FO_ENV_INDEX[mdl.benchmark],
            "u_bounds": [lo.tolist(), hi.tolist()],
            "cost_regime": COST_REGIME, "T": mdl.T,
            "dt": ref["dt"], "n_steps": ref["n_steps"],
            "wall_s": ref["wall_s"]}
    arrs = {"V0": ref["V0"], "Vunc0": ref_u0["V0"],
            "axis_a": ref["axis_a"], "axis_a_s": ref["axis_a_s"],
            "policy": ref["policy"], "ts": ref["ts"],
            "meta": np.frombuffer(json.dumps(meta).encode(),
                                  dtype=np.uint8)}
    if ref["axis_b"] is not None:
        arrs["axis_b"] = ref["axis_b"]
        arrs["axis_b_s"] = ref["axis_b_s"]
    np.savez_compressed(path, **arrs)
    vpath = os.path.splitext(path)[0].replace("fo_reference_",
                                              "fo_validation_") + ".json"
    with open(vpath, "w") as fh:
        json.dump(validation, fh, indent=2)
    print(f"  written {path} (+ {vpath})", flush=True)


def fo_skip_fields(benchmark: str):
    """Model fields a stored fully observed reference of `benchmark` is
    NOT checked on: G2/G3 skip G_IRRELEVANT_FIELDS (their solves do not
    read the A/B/M costs or the sensing channel); A2/M2 skip the fields
    of dhgm_b1_reference.FAMILY_KERNEL_FIELDS their family does not read
    (b_amp, the B drift amplitude, whose default moved 1 -> 1/3 in
    October 2026); B2 is checked on every field."""
    if benchmark in ("G2", "G3"):
        return G_IRRELEVANT_FIELDS
    from dhgm_b1_reference import FAMILY_KERNEL_FIELDS
    return tuple(k for k, fams in FAMILY_KERNEL_FIELDS.items()
                 if benchmark[0] not in fams)


def fo_stale_fields(benchmark: str, meta_model: dict, mdl: Model = None):
    """Model fields on which a stored reference disagrees with the current
    Model(benchmark), except fo_skip_fields(benchmark).  So the G
    references of earlier cost regimes and the A2/M2 references built
    before the B drift amplitude moved stay valid, while every other
    field (T, costs, box, ...) is compared."""
    mdl = mdl or Model(benchmark=benchmark)
    skip = fo_skip_fields(benchmark)
    legacy = {"b_amp": 1.0}      # fields newer than some stored solves
    return [k for k, v in dataclasses.asdict(mdl).items()
            if k not in skip and meta_model.get(k, legacy.get(k)) != v]


def load_fo(benchmark: str, dev="cpu", out_dir: str = FO_DIR):
    """Load a stored reference, asserting that every Model field it
    depends on matches the current Model(benchmark) (fo_stale_fields) and,
    on A2/B2/M2, that it carries the current cost regime: a stale feedback
    must fail loudly."""
    path = fo_path(benchmark, out_dir)
    z = np.load(path)
    meta = json.loads(bytes(z["meta"]).decode())
    bad = fo_stale_fields(benchmark, meta["model"])
    assert not bad, (path, "stale fully observed reference: model "
                     "fields moved since the solve: " + ", ".join(bad))
    if benchmark not in ("G2", "G3"):
        assert meta.get("cost_regime") == COST_REGIME, \
            (path, f"stale fully observed reference: cost regime "
                   f"{meta.get('cost_regime')} != {COST_REGIME}")
    ref = {"benchmark": benchmark, "V0": z["V0"], "Vunc0": z["Vunc0"],
           "axis_a": z["axis_a"], "axis_a_s": z["axis_a_s"],
           "axis_b": z["axis_b"] if "axis_b" in z else None,
           "axis_b_s": z["axis_b_s"] if "axis_b_s" in z else None,
           "policy": z["policy"], "ts": z["ts"], "meta": meta}
    ref["pol"] = FOPolicy(ref, dev)
    return ref


# --------------------------------------------------------------------------
# Deployment: the stored feedback as a state controller
# --------------------------------------------------------------------------

class FOPolicy:
    """Bilinear-in-space, linear-in-time interpolation of the stored
    feedback (solved channels, FO_CHANNELS order).  Out-of-domain queries
    are clamped and counted in .oob.  t is a scalar or a per-query
    tensor."""

    def __init__(self, ref, dev="cpu"):
        self.dev = torch.device(dev)
        self.p = torch.as_tensor(np.ascontiguousarray(ref["policy"]),
                                 device=self.dev).to(torch.float64)
        self.a = torch.as_tensor(ref["axis_a_s"], device=self.dev)
        self.b = (None if ref["axis_b_s"] is None else
                  torch.as_tensor(ref["axis_b_s"], device=self.dev))
        self.ts = ref["ts"]
        self.dt_slice = float(self.ts[1] - self.ts[0])
        self.oob = 0

    def _frac(self, axis, q):
        n = axis.shape[0]
        h = float(axis[1] - axis[0])
        f = (q - float(axis[0])) / h
        oob = int((f < 0).sum() + (f > n - 1).sum())
        self.oob += oob
        f = f.clamp(0.0, float(n - 1))
        i = f.floor().long().clamp(max=n - 2)
        return i, f - i

    def __call__(self, qa, qb, t):
        """Policy at states (qa[, qb]) and time t: (n, n_ch)."""
        nt = self.p.shape[0]
        ia, wa = self._frac(self.a, qa)
        if self.b is not None:
            ib, wb = self._frac(self.b, qb)
        if torch.is_tensor(t) and t.numel() > 1:
            ft = (t.to(self.p.dtype) / self.dt_slice).clamp(0.0, nt - 1.0)
            it = ft.floor().long().clamp(max=nt - 2)
            wt = (ft - it)[:, None]
            if self.b is None:
                def g(k, i):
                    return self.p[k, :, i]            # (n, ch)
                v0 = g(it, ia) * (1 - wa)[:, None] + g(it, ia + 1) \
                    * wa[:, None]
                v1 = g(it + 1, ia) * (1 - wa)[:, None] + g(it + 1, ia + 1) \
                    * wa[:, None]
                return v0 * (1 - wt) + v1 * wt

            def bil(k):
                return (self.p[k, :, ia, ib] * ((1 - wa) * (1 - wb))[:, None]
                        + self.p[k, :, ia, ib + 1] * ((1 - wa) * wb)[:, None]
                        + self.p[k, :, ia + 1, ib] * (wa * (1 - wb))[:, None]
                        + self.p[k, :, ia + 1, ib + 1] * (wa * wb)[:, None])
            return bil(it) * (1 - wt) + bil(it + 1) * wt
        t = float(t)
        ft = min(max(t / self.dt_slice, 0.0), nt - 1.0)
        it = min(int(ft), nt - 2)
        wt = ft - it
        if self.b is None:
            P = self.p[it:it + 2]                        # (2, ch, na)
            v = (P[:, :, ia] * (1 - wa) + P[:, :, ia + 1] * wa)
            out = v[0] * (1 - wt) + v[1] * wt
            return out.transpose(0, 1)                   # (n, ch)
        P = self.p[it:it + 2]                            # (2, ch, na, nb)
        v00 = P[:, :, ia, ib]
        v01 = P[:, :, ia, ib + 1]
        v10 = P[:, :, ia + 1, ib]
        v11 = P[:, :, ia + 1, ib + 1]
        v = (v00 * (1 - wa) * (1 - wb) + v01 * (1 - wa) * wb
             + v10 * wa * (1 - wb) + v11 * wa * wb)
        out = v[0] * (1 - wt) + v[1] * wt
        return out.transpose(0, 1)


class FOFeedback:
    r"""Full-information optimal feedback u_FI(x, y, t) for deployment on
    the true state of simulated episodes (the closed-loop FI leg).

        fb = load_fo_feedback("B2", device="cuda:0")
        u = fb(X, Y, t)         # (n, n_ctrl) float64 on the device

    Arguments (torch tensors on `device`, float64 or float32):
      X : (n,) true signal for A2, B2, G2, G3; (n, 2) for M2.
      Y : (n,) observation (read by B2, G2, G3; ignored, may be None, on
          A2 and M2, whose fully observed problem is y-free).
      t : forward time in [0, mdl.T] (T = 5 on A2, 3 on B2/M2, 1 on
          G2/G3), a Python float (all episodes at one time) or an (n,)
          tensor.
    Returns u in the env/Model control order (A2: u_p, u_s, u_nu; B2:
    u_p, u_obs, u_s; M2: u_r, u_t, u_s, u_nu; G2: u_th, u_ka, u_h1, u_h2,
    u_s; G3: u_1, u_2, u_3), clamped to Model.u_bounds(), with the sensing
    control at its fully observed optimum u_nu = 0 (lower edge of
    [0, 1]).  Interpolation: bilinear in space on the stored policy grid
    (stride u_stride of the solve grid), linear in time between the
    n_keep + 1 stored slices (spacing T/n_keep).  States outside the
    solve domain are clamped to its edge and tallied in .oob.
    value0(X, Y) gives the stored V_FO(x, y, 0) (bilinear; diagnostics),
    anchor_value(r, m, v) the belief average E_{x~pi}[V_FO(x, 0, 0)]."""

    def __init__(self, benchmark: str, device="cuda:0", out_dir=FO_DIR,
                 ref=None):
        self.benchmark = benchmark
        self.mdl = Model(benchmark=benchmark)
        self.dev = torch.device(device)
        self.ref = ref if ref is not None else load_fo(benchmark,
                                                       self.dev, out_dir)
        if "pol" not in self.ref:
            self.ref["pol"] = FOPolicy(self.ref, self.dev)
        self.pol = self.ref["pol"]
        lo, hi = self.mdl.u_bounds()
        self.lo = torch.as_tensor(lo, device=self.dev)
        self.hi = torch.as_tensor(hi, device=self.dev)
        self.n_ctrl = self.mdl.n_ctrl()
        self.idx = FO_ENV_INDEX[benchmark]
        self.unu_idx = self.mdl.unu_index()
        self.T = self.mdl.T

    @property
    def oob(self):
        return self.pol.oob

    def __call__(self, X, Y, t):
        if self.benchmark == "M2":
            us = self.pol(X[:, 0], X[:, 1], t)
        elif self.benchmark == "A2":
            us = self.pol(X, None, t)
        else:
            us = self.pol(X, Y, t)
        n = us.shape[0]
        u = torch.empty(n, self.n_ctrl, dtype=torch.float64,
                        device=us.device)
        for c, i in enumerate(self.idx):
            u[:, i] = us[:, c]
        if self.unu_idx is not None:
            u[:, self.unu_idx] = fo_unu_value(self.mdl)
        return torch.minimum(torch.maximum(u, self.lo), self.hi)

    def value0(self, X, Y=None):
        V0 = torch.as_tensor(self.ref["V0"], device=self.dev)
        a = torch.as_tensor(self.ref["axis_a"], device=self.dev)
        P = FOPolicy({"policy": torch.stack([V0, V0])[:, None],
                      "axis_a_s": a,
                      "axis_b_s": (None if self.ref["axis_b"] is None else
                                   torch.as_tensor(self.ref["axis_b"],
                                                   device=self.dev)),
                      "ts": np.array([0.0, 1.0])}, self.dev)
        if self.benchmark == "M2":
            return P(X[:, 0], X[:, 1], 0.0)[:, 0]
        return P(X, None if self.benchmark == "A2" else Y, 0.0)[:, 0]

    def anchor_value(self, r, m, v):
        return fo_belief_value(self.ref, r, m, v)


def load_fo_feedback(benchmark: str, device="cuda:0",
                     out_dir: str = FO_DIR) -> FOFeedback:
    """The stored full-information feedback of `benchmark` as an
    FOFeedback (see its docstring); refuses stale references."""
    return FOFeedback(benchmark, device, out_dir)


def fo_belief_value(ref, r, m, v):
    """E_{x ~ pi}[V_FO(x, y = 0, t = 0)] for a Gaussian mixture pi
    (r (K,), m/v (K,) on the 1-d benchmarks, (K, 2) on M2, variances) by
    normalised grid weights on the stored t = 0 slice."""
    V0, xa, xb = ref["V0"], ref["axis_a"], ref["axis_b"]
    bench = ref["benchmark"]
    r = np.asarray(r, float)
    m = np.asarray(m, float)
    v = np.asarray(v, float)
    if bench == "A2":
        w = sum(rk * _gauss_w(xa, mk, vk) for rk, mk, vk in zip(r, m, v))
        return float((w / w.sum() * V0).sum())
    if bench == "M2":
        w = sum(rk * _gauss_w(xa, mk[0], vk[0])[:, None]
                * _gauss_w(xb, mk[1], vk[1])[None, :]
                for rk, mk, vk in zip(r, m, v))
        return float((w / w.sum() * V0).sum())
    iy0 = int(np.argmin(np.abs(xb)))
    assert abs(xb[iy0]) < 1e-12, "y = 0 must be on-grid"
    w = sum(rk * _gauss_w(xa, mk, vk) for rk, mk, vk in zip(r, m, v))
    return float((w / w.sum() * V0[:, iy0]).sum())


# --------------------------------------------------------------------------
# Initial beliefs and a reference full-information simulator
# --------------------------------------------------------------------------

# Closed-loop training beliefs and transfer beliefs, as
# (name, r, m, v) mixtures at y_0 = 0 (variances).
FO_BELIEFS = {
    "B2": [("N(0,0.5)", [1.0], [0.0], [0.5]),
           ("N(1.5,0.25)", [1.0], [1.5], [0.25])],
    "A2": [("N(0,0.25)", [1.0], [0.0], [0.25]),
           ("0.5N(-1,0.0625)+0.5N(1,0.0625)", [0.5, 0.5], [-1.0, 1.0],
            [0.0625, 0.0625])],
    "M2": [("N(0,I)", [1.0], [[0.0, 0.0]], [[1.0, 1.0]]),
           ("0.5N((0,1),0.0625I)+0.5N((0,-1),0.0625I)", [0.5, 0.5],
            [[0.0, 1.0], [0.0, -1.0]], [[0.0625, 0.0625]] * 2)],
}
FO_BELIEFS["G2"] = FO_BELIEFS["G3"] = FO_BELIEFS["B2"]
FO_TRANSFER = {
    "B2": [("N(-1.5,0.25)", [1.0], [-1.5], [0.25])],
    "A2": [("N(-1,0.0625)", [1.0], [-1.0], [0.0625])],
    "M2": [("N((0,1),0.0625I)", [1.0], [[0.0, 1.0]], [[0.0625, 0.0625]]),
           ("N((0,-1),0.0625I)", [1.0], [[0.0, -1.0]],
            [[0.0625, 0.0625]])],
}
FO_TRANSFER["G2"] = FO_TRANSFER["G3"] = FO_TRANSFER["B2"]


def fi_n_steps(mdl: Model) -> int:
    """Euler steps of a closed-loop episode: step 1/500 at every horizon
    (2500 on A2 at T = 5, 1500 on B2/M2 at T = 3, 500 on G2/G3);
    decisions every 5 steps (500 / 300 / 100)."""
    return int(round(500 * mdl.T))


def _sample_belief(r, m, v, n, gen, dev, dim):
    """X_0 ~ sum_k r_k N(m_k, diag v_k): normal draw first, then the
    component uniform (one generator)."""
    z = torch.randn(n, dim, generator=gen, device=dev)
    u = torch.rand(n, generator=gen, device=dev)
    cdf = torch.cumsum(torch.tensor(r, device=dev), 0)
    k = torch.searchsorted(cdf / cdf[-1], u.contiguous()).clamp(
        max=len(r) - 1)
    mt = torch.tensor(m, device=dev).reshape(len(r), -1)[k]
    sd = torch.tensor(v, device=dev).reshape(len(r), -1).sqrt()[k]
    X = mt + sd * z
    return X[:, 0] if dim == 1 else X


def fi_rollout(mdl: Model, controller, belief, n_ep, seed, dev,
               n_steps=None, u_every=5):
    """Discounted cost of a state-feedback controller(X, Y, t) on the true
    (X, Y) diffusion of mdl (Euler--Maruyama, step T/n_steps, decisions
    held for u_every steps, Y_0 = 0, left-point running cost f(X, Y, u),
    terminal g), on a common-random-number stream fixed by `seed`: two
    controllers run with the same seed share X_0 and every increment.
    `belief` = (name, r, m, v).  A validation simulator; the paper's J_FI
    comes from the closed-loop driver's common 50,000-episode stream.
    Returns per-episode costs (numpy)."""
    n_steps = n_steps or fi_n_steps(mdl)
    dt = mdl.T / n_steps
    sq = float(np.sqrt(dt))
    bench = mdl.benchmark
    dim = 2 if bench == "M2" else 1
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))
    _, r, m, v = belief
    X = _sample_belief(r, m, v, n_ep, gen, dev, dim)
    Y = torch.zeros(n_ep, device=dev)
    ku = mdl.kappa_u
    cost = torch.zeros(n_ep, device=dev)

    def g_state(X, Y):
        if bench == "A2":
            return bump_cost_derivs(mdl, X)[0]
        if bench == "B2":
            return bump_cost_derivs(mdl, X)[0] + obs_cost_derivs(mdl, Y)[0]
        if bench == "M2":
            return carousel_g(mdl, X)
        return (mdl.qx * X ** 2 + 2 * mdl.qxy * X * Y + mdl.qy * Y ** 2)

    def g_term(X, Y):
        if bench in ("G2", "G3"):
            return (mdl.qTx * X ** 2 + 2 * mdl.qTxy * X * Y
                    + mdl.qTy * Y ** 2)
        return g_state(X, Y)

    u = None
    for k in range(n_steps):
        t = k * dt
        if k % u_every == 0:
            u = controller(X, Y, t)
        if bench in ("A2", "M2"):
            k_nu = mdl.unu_index()
            uc = ku * (u ** 2).sum(1) - ku * u[:, k_nu] ** 2 \
                + mdl.kappa_nu * u[:, k_nu] ** 2
        else:
            uc = ku * (u ** 2).sum(1)
        cost = cost + float(np.exp(-mdl.gamma * t)) * dt * (
            g_state(X, Y) + uc)
        dB = sq * torch.randn((n_ep, dim) if dim == 2 else (n_ep,),
                              generator=gen, device=dev)
        dW = sq * torch.randn(n_ep, generator=gen, device=dev)
        if bench == "A2":
            s12 = mdl.sigma12 + mdl.g_s12 * u[:, 1]
            X = X + (mdl.drift_fn(X) + mdl.g_push * u[:, 0]) * dt \
                + mdl.sigma1 * dB + s12 * dW
        elif bench == "M2":
            dr, dtn = mdl.carousel_push_dirs(X)
            b = mdl.drift_fn(X) + u[:, 0:1] * dr + u[:, 1:2] * dtn
            s12 = mdl.sigma12 + mdl.g_s12 * u[:, 2]
            Xn = X + b * dt + mdl.sigma1 * dB
            Xn[:, 1] = Xn[:, 1] + s12 * dW
            X = Xn
        elif bench == "B2":
            s12 = mdl.sigma12 + mdl.g_s12 * u[:, 2]
            Xn = X + (mdl.drift_fn(X) + mdl.g_push * u[:, 0]) * dt \
                + mdl.sigma1 * dB + s12 * dW
            Y = Y + (torch.tanh(mdl.h1 * X + mdl.h2 * Y)
                     + mdl.g_obs * u[:, 1]) * dt + mdl.sigma2 * dW
            X = Xn
        elif bench == "G3":
            s12 = mdl.sigma12 + mdl.g_s12 * u[:, 2]
            Xn = X + (mdl.theta * X + mdl.kappa * Y
                      + mdl.g_push * u[:, 0]) * dt \
                + mdl.sigma1 * dB + s12 * dW
            Y = Y + (mdl.h1 * X + mdl.h2 * Y + mdl.g_obs * u[:, 1]) * dt \
                + mdl.sigma2 * dW
            X = Xn
        else:                                            # G2
            s12 = mdl.sigma12 + mdl.g_s12 * u[:, 4]
            Xn = X + ((mdl.theta + mdl.g_th * u[:, 0]) * X
                      + (mdl.kappa + mdl.g_ka * u[:, 1]) * Y) * dt \
                + mdl.sigma1 * dB + s12 * dW
            Y = Y + ((mdl.h1 + mdl.g_h1 * u[:, 2]) * X
                     + (mdl.h2 + mdl.g_h2 * u[:, 3]) * Y) * dt \
                + mdl.sigma2 * dW
            X = Xn
    cost = cost + float(np.exp(-mdl.gamma * mdl.T)) * g_term(X, Y)
    return cost.cpu().numpy()


def _paired(c, c_ref):
    d = c - c_ref
    return {"diff": float(d.mean()),
            "se": float(d.std(ddof=1) / np.sqrt(len(d)))}


# --------------------------------------------------------------------------
# Build + validation
# --------------------------------------------------------------------------

# uncontrolled kernel references (cost-regime stamped) for the u = 0
# consistency check: E_pi[V^0_FO(., 0, 0)] = kernel value at (pi, 0, 0)
KERNEL_REF = {"A2": "results_a1/a1_reference.npz",
              "B2": "results_b1/b1_reference.npz",
              "M2": "results_m1/m1_reference.npz"}
# the rollout JSONs once held the anchor V* of G2/G3 (FD reference)
ROLLOUT_JSON = {"G2": "results_g2/rollout_g2.json",
                "G3": "results_g3/rollout_g3.json"}


def kernel_belief_value(benchmark, belief, mdl=None):
    """Uncontrolled kernel value at (belief, y = 0, t = 0); None if the
    kernel payload is absent."""
    path = KERNEL_REF[benchmark]
    if not os.path.exists(path):
        return None
    _, r, m, v = belief
    if benchmark == "M2":
        from dhgm_m1_reference import load_m1, reference_value_m1
        it = load_m1(path, mdl, mmap=True)
        return float(reference_value_m1(it, np.array([r]), np.array([m]),
                                        np.array([v]), np.zeros(1),
                                        np.zeros(1))[0])
    from dhgm_b1_reference import load_b1, reference_value_b1
    it = load_b1(path, mdl)
    return float(reference_value_b1(it, np.array([r]), np.array([m]),
                                    np.array([v]), np.zeros(1),
                                    np.zeros(1))[0])


def _eval_mask(ref, r):
    xa = ref["axis_a"]
    if ref["axis_b"] is None:
        return np.abs(xa) <= r
    xb = ref["axis_b"]
    return (np.abs(xa)[:, None] <= r) & (np.abs(xb)[None, :] <= r)


def _widen(cfg: FOConfig, fac: float = 1.5) -> FOConfig:
    """Same mesh widths on a domain fac times wider (odd node counts)."""
    def n_of(n, half, new_half):
        h = 2 * half / (n - 1)
        k = int(round(2 * new_half / h))
        return k + 1 if k % 2 == 0 else k + 2
    na = n_of(cfg.n_a, cfg.a_max, fac * cfg.a_max)
    ha = 2 * cfg.a_max / (cfg.n_a - 1)
    kw = {"n_a": na, "a_max": ha * (na - 1) / 2}
    if cfg.n_b > 1:
        nb = n_of(cfg.n_b, cfg.b_max, fac * cfg.b_max)
        hb = 2 * cfg.b_max / (cfg.n_b - 1)
        kw.update(n_b=nb, b_max=hb * (nb - 1) / 2)
    return dataclasses.replace(cfg, **kw)


def _box_diff(ref_a, ref_b, r):
    """max |V0_a - V0_b| on the box |z| <= r, both on their own grids
    (ref_b's grid contains ref_a's nodes in the box)."""
    xa_a, xa_b = ref_a["axis_a"], ref_b["axis_a"]
    ia = np.abs(xa_a) <= r
    ja = np.array([int(np.argmin(np.abs(xa_b - q))) for q in xa_a[ia]])
    assert np.abs(xa_b[ja] - xa_a[ia]).max() < 1e-9
    if ref_a["axis_b"] is None:
        return float(np.abs(ref_a["V0"][ia] - ref_b["V0"][ja]).max())
    xb_a, xb_b = ref_a["axis_b"], ref_b["axis_b"]
    ib = np.abs(xb_a) <= r
    jb = np.array([int(np.argmin(np.abs(xb_b - q))) for q in xb_a[ib]])
    assert np.abs(xb_b[jb] - xb_a[ib]).max() < 1e-9
    return float(np.abs(ref_a["V0"][np.ix_(ia, ib)]
                        - ref_b["V0"][np.ix_(ja, jb)]).max())


def build_benchmark(benchmark, dev, quick=False, out_dir=FO_DIR,
                    n_fi=50_000, sim_dev=None):
    """Solve, validate and save one fully observed reference.

    Validation (fo_validation_<bench>.json): the information bound
    V_FO <= V^0_FO on the eval box; the u = 0 field against the
    uncontrolled kernel reference at every training/transfer belief
    (B1/A1/M1 kernels; the G Lyapunov quadratic); self-convergence under
    factor-2 coarsening; domain truncation against a 1.5x wider domain at
    equal mesh widths; and, by CRN full-information simulation (fi_rollout,
    n_fi episodes, step T/round(500 T), decisions every 5 steps), the
    realized cost J_FI of the stored feedback, its gap to E[V_FO], and the
    paired cost changes when the feedback comes from the coarsened, the
    wider and a 5x denser-in-time solve."""
    mdl = Model(benchmark=benchmark)
    cfg = FO_CONFIGS[benchmark]
    if quick:
        cfg = coarsen(cfg, 4)
        n_fi = min(n_fi, 8192)
    sim_dev = sim_dev or dev
    print(f"[fo {benchmark}] solving (device {dev}, T {mdl.T:g})",
          flush=True)
    ref = solve_fo(mdl, cfg, dev)
    ref["benchmark"] = benchmark
    ref_u0 = solve_fo(mdl, cfg, dev, controls=False)
    ref_u0["benchmark"] = benchmark
    lo, hi = mdl.u_bounds()
    val = {"benchmark": benchmark, "quick": quick,
           "cost_regime": COST_REGIME, "T": mdl.T,
           "u_bounds": [lo.tolist(), hi.tolist()],
           "config": dataclasses.asdict(cfg), "beliefs": []}

    # information bound: u = 0 is admissible, so V_FO <= V^0_FO
    mask = _eval_mask(ref, cfg.eval_r)
    viol = float((ref["V0"] - ref_u0["V0"])[mask].max())
    val["info_bound_max_violation"] = viol
    ok = viol < 1e-8
    print(f"  info bound V_FO <= V_u0 on eval box: max viol {viol:.2e}  "
          f"{'PASS' if ok else '** FAIL **'}", flush=True)

    # G: the u = 0 field is quadratic, so stencils and ghosts are exact
    # and only the time stepping differs
    if benchmark in ("G2", "G3"):
        P_, c_, Vq = fo_lyapunov_g(mdl)
        xa, xb = ref["axis_a"], ref["axis_b"]
        err = float(np.abs(ref_u0["V0"] - Vq(xa[:, None], xb[None, :]))
                    [mask].max())
        val["lyapunov_max_abs_err"] = err
        ok_l = err < (1e-4 if quick else 1e-6)
        ok &= ok_l
        print(f"  u=0 field vs Lyapunov quadratic: max abs {err:.2e}  "
              f"{'PASS' if ok_l else '** FAIL **'}", flush=True)
        vstar = None
        if os.path.exists(ROLLOUT_JSON[benchmark]):
            try:
                prod = json.load(open(ROLLOUT_JSON[benchmark]))
                vstar = [a["V_star_fd"] for a in prod["anchors"]]
            except (KeyError, TypeError, ValueError):
                vstar = None

    # u = 0 consistency at the training and transfer beliefs
    beliefs = ([("train", b) for b in FO_BELIEFS[benchmark]]
               + [("transfer", b) for b in FO_TRANSFER[benchmark]])
    for i, (kind, bel) in enumerate(beliefs):
        name, r, m, v = bel
        vu0 = fo_belief_value(ref_u0, r, m, v)
        vfo = fo_belief_value(ref, r, m, v)
        row = {"belief": name, "kind": kind, "V_FO": vfo, "V_u0_fo": vu0}
        if benchmark in ("G2", "G3"):
            # E_{N(m, v)}[P00 x^2 + c] at y = 0 (single Gaussians)
            kern = float(P_[0, 0] * (m[0] ** 2 + v[0]) + c_)
            label = "Lyapunov"
        else:
            kern = kernel_belief_value(benchmark, bel, mdl)
            label = "kernel"
        if kern is not None:
            row["V_kernel"] = kern
            row["u0_rel_err"] = abs(vu0 - kern) / abs(kern)
            ok_k = row["u0_rel_err"] < (5e-2 if quick else 1e-3)
            ok &= ok_k
            print(f"  {name}: E[V_u0_fo] {vu0:.6f} vs {label} {kern:.6f} "
                  f"(rel {row['u0_rel_err']:.1e})  E[V_FO] {vfo:.6f}  "
                  f"{'PASS' if ok_k else '** FAIL **'}", flush=True)
        else:
            print(f"  {name}: E[V_u0_fo] {vu0:.6f} (no {label} reference "
                  f"-- check skipped)  E[V_FO] {vfo:.6f}", flush=True)
        if benchmark in ("G2", "G3") and kind == "train" and vstar:
            row["V_star_fd"] = vstar[i]
            ok_b = vfo <= vstar[i] + 1e-3
            ok &= ok_b
            print(f"    fully observed bound E[V_FO] {vfo:.5f} <= V* "
                  f"{vstar[i]:.5f}  {'PASS' if ok_b else '** FAIL **'}",
                  flush=True)
        val["beliefs"].append(row)

    if not quick:
        # self-convergence (factor-2 coarsening) and domain truncation
        ref_c = solve_fo(mdl, coarsen(cfg), dev)
        ref_c["benchmark"] = benchmark
        cfg_w = _widen(cfg)
        ref_w = solve_fo(mdl, cfg_w, dev)
        ref_w["benchmark"] = benchmark
        cfg_t = dataclasses.replace(cfg, n_keep=5 * cfg.n_keep)
        ref_t = solve_fo(mdl, cfg_t, dev)
        ref_t["benchmark"] = benchmark
        V_f = ref["V0"][tuple(slice(None, None, 2)
                              for _ in range(ref["V0"].ndim))]
        mask_c = _eval_mask(ref_c, cfg.eval_r)
        sc = {"coarse_config": dataclasses.asdict(coarsen(cfg)),
              "wide_config": dataclasses.asdict(cfg_w),
              "dense_time_config": dataclasses.asdict(cfg_t),
              "coarse_eval_box_max_abs": float(
                  np.abs(V_f - ref_c["V0"])[mask_c].max()),
              "wide_eval_box_max_abs": _box_diff(ref, ref_w, cfg.eval_r),
              "dense_time_eval_box_max_abs": float(
                  np.abs(ref["V0"] - ref_t["V0"])[mask].max()),
              "E_abs_V_eval_box": float(np.abs(ref["V0"][mask]).mean()),
              "beliefs": {}}
        for name, r, m, v in [b for _, b in beliefs]:
            vf = fo_belief_value(ref, r, m, v)
            sc["beliefs"][name] = {
                "coarse_minus_prod": fo_belief_value(ref_c, r, m, v) - vf,
                "wide_minus_prod": fo_belief_value(ref_w, r, m, v) - vf,
                "dense_time_minus_prod":
                    fo_belief_value(ref_t, r, m, v) - vf}
        val["convergence"] = sc
        # summary: anchor = training belief
        val["self_convergence"] = {
            "anchor_abs_diff": [abs(sc["beliefs"][b[0]]["coarse_minus_prod"])
                                for b in FO_BELIEFS[benchmark]],
            "eval_box_max_abs": sc["coarse_eval_box_max_abs"]}
        print(f"  V0 eval box max|d|: coarse {sc['coarse_eval_box_max_abs']:.1e}"
              f"  wide {sc['wide_eval_box_max_abs']:.1e}  dense-time "
              f"{sc['dense_time_eval_box_max_abs']:.1e}  (E|V| "
              f"{sc['E_abs_V_eval_box']:.3f})", flush=True)

    # full-information simulation (CRN): J_FI, gap to E[V_FO], and the
    # cost sensitivity to the feedback's grid, domain and time slices
    pols = {"prod": ref}
    if not quick:
        pols.update(coarse=ref_c, wide=ref_w, dense_time=ref_t)
    sim = {"n_ep": n_fi, "n_steps": fi_n_steps(mdl), "u_every": 5,
           "device": str(sim_dev), "beliefs": {}}
    for i, (kind, bel) in enumerate(beliefs):
        seed = 777_000 + 101 * i
        costs = {}
        for pn, rr in pols.items():
            fb = FOFeedback(benchmark, sim_dev, ref=dict(rr))
            costs[pn] = fi_rollout(mdl, fb, bel, n_fi, seed, sim_dev)
            if pn == "prod":
                oob = fb.oob
        c0 = costs["prod"]
        vfo = fo_belief_value(ref, *bel[1:])
        row = {"J_FI": float(c0.mean()),
               "se": float(c0.std(ddof=1) / np.sqrt(n_fi)),
               "E_V_FO": vfo, "J_minus_EVFO": float(c0.mean() - vfo),
               "policy_oob_queries": int(oob)}
        for pn in pols:
            if pn != "prod":
                row[f"{pn}_minus_prod"] = _paired(costs[pn], c0)
        sim["beliefs"][bel[0]] = row
        extra = "  ".join(f"{pn} {row[f'{pn}_minus_prod']['diff']:+.1e}"
                          f"+-{row[f'{pn}_minus_prod']['se']:.0e}"
                          for pn in pols if pn != "prod")
        print(f"  FI sim {bel[0]}: J {row['J_FI']:.5f} (se "
              f"{row['se']:.5f})  E[V_FO] {vfo:.5f}  gap "
              f"{row['J_minus_EVFO']:+.5f}  {extra}", flush=True)
    val["fi_simulation"] = sim

    # "anchors" = the training-belief rows
    val["anchors"] = [r for r in val["beliefs"] if r["kind"] == "train"]
    val["pass"] = bool(ok)
    save_fo(ref, ref_u0, mdl, cfg, val, fo_path(benchmark, out_dir))
    return ok


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default=None,
                    help="comma list of benchmarks (or 'all') to solve")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--sim-device", default=None,
                    help="device of the validation FI simulations "
                         "(default --device)")
    ap.add_argument("--n-fi", type=int, default=50_000,
                    help="episodes per validation FI simulation")
    ap.add_argument("--out-dir", default=FO_DIR)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    dev = torch.device(args.device)
    ok = True
    if args.build:
        names = (list(FO_BENCHMARKS) if args.build == "all"
                 else [s for s in args.build.split(",") if s])
        for b in names:
            ok &= build_benchmark(
                b, dev, quick=args.quick, out_dir=args.out_dir,
                n_fi=args.n_fi,
                sim_dev=torch.device(args.sim_device or args.device))
        print(f"[fo build] {'ALL PASS' if ok else '** FAILURES **'}",
              flush=True)
    if not args.build:
        print("nothing to do: pass --build")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
