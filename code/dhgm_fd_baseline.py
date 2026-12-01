r"""
Reduced (conditionally Gaussian) finite-difference references for G2, G3.

    python3 dhgm_fd_baseline.py --benchmark G2 [--quick] [--device cuda:0]

writes results_<g2|g3>/fd_reference_<B>.npz (the correction w below) and
fd_validation.json (G1 anchor, zero-control check, self-convergence, crop
coverage, Monte-Carlo anchors); --benchmark G3 also writes
fd_reference_G3_u3frozen.npz.  Consumers load it via load_reference(),
reference_value() and RefControl.

G2 moves five coefficients by controls u in [-1, 1]^5 (all gains 1; drift
convention +theta*X, theta = -1):

    theta(u) = theta + u_th,     kappa(u)   = kappa   + u_ka,
    h1(u)    = h1    + u_h1,     h2(u)      = h2      + u_h2,
    sigma12(u) = sigma12 + u_s,  cost f += kappa_u |u|^2.

The coefficients stay affine in x for every fixed u, so the cone of
unnormalised Gaussian beliefs c N(m, v) is invariant under the controlled
Zakai flow and the belief-space problem reduces exactly to (m, v, y) + time
(test_gaussian_closure pins these dynamics to the solver's pairings):

    dc = c h(u) dO,          h(u) := (h1(u) m + h2(u) y) / sigma2,
    dm = [(theta(u) m + kappa(u) y) - h(u) G] dt + G dO,
    dv = [2 theta(u) v + sigma1^2 + sigma12(u)^2 - G^2] dt,
    dy = sigma2 dO,
    G(v, u) := (h1(u) v + sigma12(u) sigma2) / sigma2   (the gain).

By homogeneity V(c N(m, v), y, t) = c W(m, v, y, t), and W solves a
3D+time reduced HJB whose inner minimisation splits at every node into
three scalar quadratics (u_th, u_ka, u_h2) and an exact 2-d box QP over
the coupled pair (u_h1, u_s).

G3 is the same linear model under three additive shifts u in [-1, 1]^3
(B2's channel structure with the linear observation):

    b1(u) = theta x + kappa y + u_1,
    b2(u) = h1 x + h2 y + u_2       (h(u) = (h1 x + h2 y + u_2)/sigma2),
    sigma12(u) = sigma12 + u_3,     cost f += kappa_u |u|^2.

The reduced dynamics gain u_1 (in dm) and u_2 (in dy), and
G(v, u) = (h1 v + (sigma12 + u_3) sigma2)/sigma2 (test_gaussian_closure_g3).
All three channels are scalar clipped quadratics (u_3's curvature
kappa_u + (1/2) T_mm may be indefinite).  Only u_3 enters the v-flow, so
the dual effect is confined to it; G3 also solves the restricted problem
with u_3 = 0.

The solver evolves the correction w = W - W_A, where W_A is the analytic
zero-control (G1) kernel, quadratic in (m, y) and linear in v.  The
Hamiltonian uses the total derivatives (FD of w plus exact W_A
derivatives) and the rhs subtracts the exact dW_A/dtau.

Boundary note: with h1 or sigma12 controlled the v-advection need not be
inflow at the v-edges.  G2's top edge is outflow for part of the box
(bv_edge_hi_max > 0), where dv_upwind falls back to first-order interior
stencils; G3 stays inflow.  The v-margin (v_hi = 6 vs the eval band
v <= 4) and the self-convergence and MC checks bound the effect.
Controls are selected with the centered v-derivative and the Hamiltonian
evaluated with the upwind one, so the QP is exact for the centered
surrogate only.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time

import numpy as np
import torch

from dhgm_common import Model, AnalyticSolution, evaluation_scfg

torch.set_default_dtype(torch.float64)


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

@dataclasses.dataclass
class FDConfig:
    # Built for the K = 1 evaluation measure (evaluation_scfg(benchmark,
    # K_max=1): m in [-2, 2], v = sd^2 in [0.04, 4], y ~ N(0, 2.5^2)); the
    # stored crop (m in [-4, 4], v in [0.04, 6], |y| <= 11.02) also
    # contains every point of the K = 1 training stream of the supervised
    # floors (G collocation means U[-2, 2], the evaluation range; the
    # solved domain reaches |m| = m_max = 7).  A check with means
    # U[-3, 3] found the factor-2 self-convergence change on |m| <= 3 the
    # same as on |m| <= 2.
    m_max: float = 7.0            # m in [-m_max, m_max]
    y_max: float = 12.0           # y in [-y_max, y_max]
    v_lo: float = 0.04            # v-range; contains the eval range [0.04, 4]
    v_hi: float = 6.0             # margin above the eval band
    n_v: int = 150
    n_m: int = 225                # h_m = 0.0625, h_v = 0.04, h_y = 0.07
    n_y: int = 345
    cfl: float = 0.30
    n_keep: int = 200             # ~ number of stored time slices
    crop_m: float = 4.0           # stored m half-width (eval box + margin)
    # Stored y half-width (snaps to |y| <= 11.023).  The scoring streams
    # draw y ~ N(0, 2.5^2) unclipped, so the crop must cover the realized
    # draws (the K = 1 stream, seed 1234, n = 16384, reaches |y| = 10.86),
    # while staying ~1.0 inside the artificial w_yyy = 0 far-field layer
    # at y = +-y_max.  WInterp tallies any query outside the crop.
    crop_y: float = 11.0
    u_stride: int = 2             # spatial stride of the stored policy field
    device: str = "cuda:0"


def coarsen(cfg: FDConfig, fac: int = 2) -> FDConfig:
    """Grid steps multiplied by `fac`.  The v-axis need not nest (n_v =
    150); the self-convergence check compares both solves at probes."""
    return dataclasses.replace(
        cfg, n_m=(cfg.n_m - 1) // fac + 1, n_v=(cfg.n_v - 1) // fac + 1,
        n_y=(cfg.n_y - 1) // fac + 1)


def shrink_domain(cfg: FDConfig, margin: float = 1.0) -> FDConfig:
    """Same grid spacing on a domain smaller by `margin` in m and y."""
    hm = 2 * cfg.m_max / (cfg.n_m - 1)
    hy = 2 * cfg.y_max / (cfg.n_y - 1)
    return dataclasses.replace(
        cfg, m_max=cfg.m_max - margin, y_max=cfg.y_max - margin,
        n_m=int(round(2 * (cfg.m_max - margin) / hm)) + 1,
        n_y=int(round(2 * (cfg.y_max - margin) / hy)) + 1)


# --------------------------------------------------------------------------
# Derivative stencils
# --------------------------------------------------------------------------

def _pad_m(W):
    """One quadratic-extrapolation ghost layer at each m-edge (exact on
    quadratics; the artificial far-field condition is w_mmm = 0)."""
    g_lo = 3 * W[:1] - 3 * W[1:2] + W[2:3]
    g_hi = 3 * W[-1:] - 3 * W[-2:-1] + W[-3:-2]
    return torch.cat([g_lo, W, g_hi], dim=0)


def _pad_y(W):
    g_lo = 3 * W[..., :1] - 3 * W[..., 1:2] + W[..., 2:3]
    g_hi = 3 * W[..., -1:] - 3 * W[..., -2:-1] + W[..., -3:-2]
    return torch.cat([g_lo, W, g_hi], dim=-1)


def derivs_my(W, hm, hy):
    """Centered first/second/cross derivatives in m and y."""
    Wm = _pad_m(W)
    w_m = (Wm[2:] - Wm[:-2]) / (2 * hm)
    w_mm = (Wm[2:] - 2 * W + Wm[:-2]) / hm ** 2
    Wy = _pad_y(W)
    w_y = (Wy[..., 2:] - Wy[..., :-2]) / (2 * hy)
    w_yy = (Wy[..., 2:] - 2 * W + Wy[..., :-2]) / hy ** 2
    Wmy = _pad_y(Wm)
    w_my = (Wmy[2:, :, 2:] - Wmy[2:, :, :-2]
            - Wmy[:-2, :, 2:] + Wmy[:-2, :, :-2]) / (4 * hm * hy)
    return w_m, w_mm, w_y, w_yy, w_my


def dv_centered(W, hv):
    """Centered v-derivative, second-order one-sided at the v-edges."""
    c = (W[:, 2:] - W[:, :-2]) / (2 * hv)
    lo = (-3 * W[:, :1] + 4 * W[:, 1:2] - W[:, 2:3]) / (2 * hv)
    hi = (3 * W[:, -1:] - 4 * W[:, -2:-1] + W[:, -3:-2]) / (2 * hv)
    return torch.cat([lo, c, hi], dim=1)


def dv_upwind(W, hv):
    """Second-order one-sided (forward, backward) v-derivatives, first-
    order at the last reachable node.  The first-order edge rows are
    selected only at an outflow edge (G2's top edge; see the module
    docstring's boundary note)."""
    n = W.shape[1]
    f = torch.empty_like(W)
    b = torch.empty_like(W)
    f[:, :n - 2] = (-3 * W[:, :n - 2] + 4 * W[:, 1:n - 1] - W[:, 2:n]) / (2 * hv)
    f[:, n - 2:] = (W[:, n - 1:] - W[:, n - 2:n - 1]) / hv
    b[:, 2:] = (3 * W[:, 2:] - 4 * W[:, 1:n - 1] + W[:, :n - 2]) / (2 * hv)
    b[:, :2] = (W[:, 1:2] - W[:, 0:1]) / hv
    return f, b


def _qp2_box_argmin(Aaa, Aab, Abb, ba, bb, lo, hi):
    """Exact elementwise argmin over [lo, hi]^2 of the (possibly
    indefinite) quadratic Aaa ua^2 + 2 Aab ua ub + Abb ub^2 + ba ua
    + bb ub: dhgm_common.min_box_quadratic's d = 2 candidate enumeration
    unrolled on the broadcast grid fields with a running minimum.
    Stationary points are clamped into the box rather than discarded: a
    clamped point is feasible and the candidate at the true argmin is
    already in the box, so the minimum is unchanged.  Returns (ua*, ub*)."""
    def q(ua, ub):
        return (Aaa * ua + 2 * Aab * ub + ba) * ua + (Abb * ub + bb) * ub

    # corners (unconditional)
    bv = q(lo, lo)
    bua = torch.full_like(bv, lo)
    bub = torch.full_like(bv, lo)
    for ca, cb in ((lo, hi), (hi, lo), (hi, hi)):
        v = q(ca, cb)
        m = v < bv
        bv = torch.where(m, v, bv)
        bua = torch.where(m, ca, bua)
        bub = torch.where(m, cb, bub)
    # edge stationary points (guarded division; clamped, so harmless)
    daa = 2 * torch.where(Aaa == 0, torch.ones_like(Aaa), Aaa)
    dbb = 2 * torch.where(Abb == 0, torch.ones_like(Abb), Abb)
    for e in (lo, hi):
        ube = (-(bb + 2 * Aab * e) / dbb).clamp(lo, hi)
        v = q(e, ube)
        m = v < bv
        bv = torch.where(m, v, bv)
        bua = torch.where(m, e, bua)
        bub = torch.where(m, ube, bub)
        uae = (-(ba + 2 * Aab * e) / daa).clamp(lo, hi)
        v = q(uae, e)
        m = v < bv
        bv = torch.where(m, v, bv)
        bua = torch.where(m, uae, bua)
        bub = torch.where(m, e, bub)
    # interior stationary point
    det = Aaa * Abb - Aab ** 2
    dd = 2 * torch.where(det == 0, torch.ones_like(det), det)
    uai = ((Aab * bb - Abb * ba) / dd).clamp(lo, hi)
    ubi = ((Aab * ba - Aaa * bb) / dd).clamp(lo, hi)
    v = q(uai, ubi)
    m = v < bv
    bua = torch.where(m, uai, bua)
    bub = torch.where(m, ubi, bub)
    return bua, bub


# --------------------------------------------------------------------------
# Interpolation of the stored solution
# --------------------------------------------------------------------------

OOB_POLICIES = ("clamp", "nan", "raise")


class WInterp:
    """Trilinear-in-space, three-point-Lagrange-in-tau interpolation of the
    stored slices on the cropped grid (linear in tau is too coarse for the
    curved G1 anchor).  Numpy queries (m, v, y, t), tau = T - t.

    Queries outside the stored crop are answered by flat extrapolation off
    the last stored node, and that error is charged to whatever is graded
    against the reference.  `oob` sets the policy: "clamp" (default)
    extrapolates, "nan" returns NaN there, "raise" raises.  Every call
    tallies per-axis query/violation counts and the worst signed
    excursion in `self.oob` (see oob_report); the first violation
    warns."""

    def __init__(self, m, v, y, taus, slices, T, oob: str = "clamp"):
        assert oob in OOB_POLICIES, oob
        self.m, self.v, self.y = (np.asarray(a) for a in (m, v, y))
        self.taus = np.asarray(taus)
        self.W = np.asarray(slices)            # (n_tau, n_m, n_v, n_y)
        self.T = float(T)
        self.oob_policy = oob
        # axis -> [n_queries, n_outside, worst signed excursion]
        self.oob = {a: [0, 0, -np.inf] for a in ("m", "v", "y", "tau")}
        self._oob_warned = False

    def reset_oob(self):
        """Clear the out-of-crop tally and the once-only warning (for
        callers that report a tally per leg)."""
        self.oob = {a: [0, 0, -np.inf] for a in ("m", "v", "y", "tau")}
        self._oob_warned = False

    def _note(self, axis, q, grid):
        """Tally queries of `axis` against its stored range and return the
        violation mask.  Excursion > 0 is distance outside, < 0 the unused
        margin."""
        rec = self.oob[axis]
        exc = np.maximum(grid[0] - q, q - grid[-1])
        bad = exc > 0.0
        rec[0] += q.size
        rec[1] += int(bad.sum())
        rec[2] = max(rec[2], float(exc.max())) if q.size else rec[2]
        return bad

    def _react(self, bad):
        """Raise, or warn once, on out-of-crop queries."""
        if self._oob_warned and self.oob_policy != "raise":
            return
        det = ", ".join(f"{a} {r[1]}/{r[0]} outside by up to {r[2]:+.4g}"
                        for a, r in self.oob.items() if r[1])
        msg = (f"WInterp: {int(bad.sum())} of {bad.size} queries fall "
               f"outside the stored crop ({det}); these are answered by "
               f"FLAT extrapolation off the last stored node and their "
               f"error belongs to the reference, not to whatever is "
               f"graded against it")
        if self.oob_policy == "raise":
            raise ValueError(msg)
        if not self._oob_warned:
            self._oob_warned = True
            print("  ** " + msg + " **", flush=True)

    def _frac(self, grid, q):
        f = (q - grid[0]) / (grid[1] - grid[0])
        f = np.clip(f, 0.0, len(grid) - 1 - 1e-12)
        i = f.astype(np.int64)
        return i, f - i

    def __call__(self, mq, vq, yq, tq):
        mq, vq, yq, tq = np.broadcast_arrays(
            *(np.asarray(a, dtype=float) for a in (mq, vq, yq, tq)))
        shp = mq.shape
        mq, vq, yq, tq = (a.ravel() for a in (mq, vq, yq, tq))
        tau_raw = self.T - tq
        bad = (self._note("m", mq, self.m) | self._note("v", vq, self.v)
               | self._note("y", yq, self.y)
               | self._note("tau", tau_raw, self.taus))
        if bad.any():
            self._react(bad)
        tau = np.clip(tau_raw, self.taus[0], self.taus[-1])
        nt = len(self.taus)
        jf = np.interp(tau, self.taus, np.arange(nt))
        # three-point Lagrange stencil centered as well as possible
        j = np.clip(np.rint(jf).astype(np.int64), 1, nt - 2)
        t0, t1, t2 = self.taus[j - 1], self.taus[j], self.taus[j + 1]
        wj = ((tau - t1) * (tau - t2) / ((t0 - t1) * (t0 - t2)),
              (tau - t0) * (tau - t2) / ((t1 - t0) * (t1 - t2)),
              (tau - t0) * (tau - t1) / ((t2 - t0) * (t2 - t1)))
        im, fm = self._frac(self.m, mq)
        iv, fv = self._frac(self.v, vq)
        iy, fy = self._frac(self.y, yq)
        out = 0.0
        for dj, wt in zip((-1, 0, 1), wj):
            for dm in (0, 1):
                for dv in (0, 1):
                    for dy in (0, 1):
                        wgt = wt * (fm if dm else 1 - fm) \
                            * (fv if dv else 1 - fv) * (fy if dy else 1 - fy)
                        out = out + wgt * self.W[j + dj, im + dm,
                                                 iv + dv, iy + dy]
        if self.oob_policy == "nan" and bad.any():
            out = np.where(bad, np.nan, out)
        return out.reshape(shp)


def oob_report(*interps) -> dict:
    """Aggregate the out-of-crop tallies of WInterps (a RefControl carries
    five) into a JSON-serialisable record.  Nonzero `n_outside` means a
    metric scored through the reference includes flat-extrapolated values;
    `max_excursion` < 0 is the unused margin."""
    tot = {}
    for it in interps:
        for k, (n, b, e) in it.oob.items():
            r = tot.setdefault(k, [0, 0, -np.inf])
            r[0] += n
            r[1] += b
            r[2] = max(r[2], e)
    return {k: {"n_queries": n, "n_outside": b,
                "frac_outside": (b / n if n else 0.0),
                "max_excursion": (float(e) if np.isfinite(e) else None)}
            for k, (n, b, e) in tot.items()}


def analytic_W(ana: AnalyticSolution, m, v, y, t):
    """W_A(m, v, y, t): the analytic value at the unit-mass Gaussian
    N(m, v), via AnalyticSolution.value with (M0, M1, M2) = (1, m, m^2+v)."""
    m, v, y, t = np.broadcast_arrays(*(np.asarray(a, dtype=float)
                                       for a in (m, v, y, t)))
    return np.asarray(ana.value(np.ones_like(m), m, m ** 2 + v, y, t))


def reference_value(interp: WInterp, ana: AnalyticSolution, c, m, v, y, t):
    """V(c N(m, v), y, t) = c [W_A + w]: the reduced reference (G2/G3)."""
    return np.asarray(c) * (analytic_W(ana, m, v, y, t) + interp(m, v, y, t))


# --------------------------------------------------------------------------
# The solver
# --------------------------------------------------------------------------

class ReducedFD:
    def __init__(self, mdl: Model, cfg: FDConfig, freeze_u3: bool = False):
        assert mdl.benchmark in ("G1", "G2", "G3")
        assert not (freeze_u3 and mdl.benchmark != "G3")
        self.mdl, self.cfg = mdl, cfg
        self.freeze_u3 = freeze_u3
        self.dev = torch.device(cfg.device) if cfg.device else torch.device("cpu")
        # W_A: zero-control kernel of the same model
        self.ana = AnalyticSolution(dataclasses.replace(mdl, benchmark="G1"))
        d = self.dev
        self.m = torch.linspace(-cfg.m_max, cfg.m_max, cfg.n_m, device=d)
        self.v = torch.linspace(cfg.v_lo, cfg.v_hi, cfg.n_v, device=d)
        self.y = torch.linspace(-cfg.y_max, cfg.y_max, cfg.n_y, device=d)
        self.hm = float((self.m[1] - self.m[0]).item())
        self.hv = float((self.v[1] - self.v[0]).item())
        self.hy = float((self.y[1] - self.y[0]).item())
        M = self.m[:, None, None]
        V = self.v[None, :, None]
        Y = self.y[None, None, :]
        self.M, self.V, self.Y = M, V, Y

        md = mdl
        self.gamma = md.gamma
        # gain at u = 0
        self.G0 = (md.h1 * V + md.sigma12 * md.sigma2) / md.sigma2
        # drift convention +theta*m, +2 theta*v (theta = -1: stable)
        self.bm = md.theta * M + md.kappa * Y
        self.bv0 = 2 * md.theta * V + md.a_tot() - self.G0 ** 2
        self.by0 = md.h1 * M + md.h2 * Y          # innovation drift, u=0
        self.fbar0 = md.qx * (M ** 2 + V) + 2 * md.qxy * M * Y \
            + md.qy * Y ** 2
        self.gbar = md.qTx * (M ** 2 + V) + 2 * md.qTxy * M * Y \
            + md.qTy * Y ** 2

        # Worst v-edge advection velocities over the control box, recorded
        # as diagnostics (see the boundary note); G1 must be inflow.
        is_f = md.benchmark == "G2"
        is_g3 = md.benchmark == "G3"
        ug = np.linspace(md.u_lo, md.u_hi, 21) if (is_f or is_g3) \
            else np.array([0.0])

        def bv_of(vv, u_th, u_h1, u_s):
            # u_th, u_h1 are live in G2 only; u_s in G2 and G3
            th = md.theta + (md.g_th * u_th if is_f else 0.0)
            h1u = md.h1 + (md.g_h1 * u_h1 if is_f else 0.0)
            s12 = md.sigma12 + md.g_s12 * u_s
            return 2 * th * vv + md.sigma1 ** 2 + s12 ** 2 \
                - ((h1u * vv + s12 * md.sigma2) / md.sigma2) ** 2

        usg = np.array([0.0]) if (is_g3 and freeze_u3) else ug
        self.bv_edge_lo_min = min(bv_of(cfg.v_lo, a, b_, c_)
                                  for a in ug for b_ in ug for c_ in usg)
        self.bv_edge_hi_max = max(bv_of(cfg.v_hi, a, b_, c_)
                                  for a in ug for b_ in ug for c_ in usg)
        if not (is_f or is_g3):
            assert self.bv_edge_lo_min > 0 > self.bv_edge_hi_max, (
                "v-advection not inflow at the edges",
                self.bv_edge_lo_min, self.bv_edge_hi_max)

        # conservative CFL bound from the worst-case (box-corner) fields
        um = max(abs(md.u_lo), abs(md.u_hi)) if (is_f or is_g3) else 0.0
        us = 0.0 if (is_g3 and freeze_u3) else um    # correlation channel
        h1_hi = md.h1 + (um if is_f else 0.0)
        s12_hi = md.sigma12 + us
        Gmax = (h1_hi * cfg.v_hi + s12_hi * md.sigma2) / md.sigma2
        bv_max = max(abs(bv_of(vv, a, b_, c_))
                     for vv in (cfg.v_lo, cfg.v_hi)
                     for a in (-um, um) for b_ in (-um, um)
                     for c_ in (-us, us)) if (is_f or is_g3) else max(
                         abs(bv_of(vv, 0, 0, 0))
                         for vv in (cfg.v_lo, cfg.v_hi))
        # G3's additive drift controls
        push_m = md.g_push * um if is_g3 else 0.0
        push_y = md.g_obs * um if is_g3 else 0.0
        um_f = um if is_f else 0.0               # G2's coefficient controls
        bound = (2 * (0.5 * Gmax ** 2 / self.hm ** 2
                      + 0.5 * md.sigma2 ** 2 / self.hy ** 2)
                 + 2 * md.sigma2 * Gmax / (self.hm * self.hy)
                 + ((abs(md.theta) + um_f) * cfg.m_max
                    + (abs(md.kappa) + um_f) * cfg.y_max + push_m) / self.hm
                 + bv_max / self.hv
                 + (h1_hi * cfg.m_max
                    + (abs(md.h2) + um_f) * cfg.y_max
                    + push_y) / self.hy)
        self.n_steps = int(np.ceil(md.T * bound / cfg.cfl))
        self.dt = md.T / self.n_steps
        self.keep_every = max(1, self.n_steps // cfg.n_keep)

        # P(tau) on the step grid
        self.taus = np.linspace(0.0, md.T, self.n_steps + 1)
        P11, P12, P22, r = self.ana.P_r(self.taus)
        self.P11 = torch.as_tensor(P11, device=d)
        self.P12 = torch.as_tensor(P12, device=d)
        self.P22 = torch.as_tensor(P22, device=d)
        self.r_of = torch.as_tensor(r, device=d)
        dP11, dP12, dP22, dr = self.ana.P_r_dot(self.taus)
        self.dP11 = torch.as_tensor(dP11, device=d)
        self.dP12 = torch.as_tensor(dP12, device=d)
        self.dP22 = torch.as_tensor(dP22, device=d)
        self.dr = torch.as_tensor(dr, device=d)

        # stored crop, capped at the solved half-domain (shrink_domain
        # can be narrower than crop_y)
        cm = (cfg.n_m - 1) // 2
        cy = (cfg.n_y - 1) // 2
        ic = min(int(round(cfg.crop_m / self.hm)), cm)
        jc = min(int(round(cfg.crop_y / self.hy)), cy)
        self.sl_m = slice(cm - ic, cm + ic + 1)
        self.sl_y = slice(cy - jc, cy + jc + 1)

    # -------------------------------------------------- RHS evaluations

    def _rhs_A(self, W):
        md = self.mdl
        w_m, w_mm, w_y, w_yy, w_my = derivs_my(W, self.hm, self.hy)
        wf, wb = dv_upwind(W, self.hv)
        w_v = torch.where(self.bv0 >= 0, wf, wb)
        return (self.bm * w_m + self.bv0 * w_v + self.by0 * w_y
                + 0.5 * self.G0 ** 2 * w_mm + md.sigma2 * self.G0 * w_my
                + 0.5 * md.sigma2 ** 2 * w_yy + self.fbar0 - self.gamma * W)

    def _rhs_F(self, w, k):
        r"""G2 rhs for the correction w at step k: Hamiltonian from the total
        derivatives (FD of w + exact W_A), minimised exactly per node
        (scalar u_th, u_ka, u_h2; box QP over (u_h1, u_s)), minus the exact
        dW_A/dtau.  Returns (rhs, u) with u the (5, ...) control field."""
        md = self.mdl
        M, V, Y = self.M, self.V, self.Y
        G0 = self.G0
        ku = md.kappa_u
        w_m, w_mm, w_y, w_yy, w_my = derivs_my(w, self.hm, self.hy)
        wf, wb = dv_upwind(w, self.hv)
        w_v_c = dv_centered(w, self.hv)
        # exact W_A derivatives (quadratic in (m, y), linear in v)
        P11, P12, P22 = self.P11[k], self.P12[k], self.P22[k]
        Tm = w_m + 2 * P11 * M + 2 * P12 * Y
        Tv = w_v_c + P11
        Ty = w_y + 2 * P12 * M + 2 * P22 * Y
        Tmm = w_mm + 2 * P11
        Tmy = w_my + 2 * P12
        Tyy = w_yy + 2 * P22
        # ---- scalar channels (theta, kappa, h2): strictly convex, so the
        # box argmin is the clamped stationary point ----
        u_th = (md.g_th * (M * Tm + 2 * V * Tv) / (-2 * ku)).clamp(
            md.u_lo, md.u_hi)
        u_ka = (md.g_ka * Y * Tm / (-2 * ku)).clamp(md.u_lo, md.u_hi)
        u_h2 = (md.g_h2 * Y * Ty / (-2 * ku)).clamp(
            md.u_lo, md.u_hi)
        # ---- coupled (h1, sigma12) noise pair: exact box-constrained QP ----
        g2, g4 = md.g_h1 / md.sigma2, md.g_s12
        A_hh = ku + g2 ** 2 * V ** 2 * (0.5 * Tmm - Tv)
        A_ss = ku + g4 ** 2 * 0.5 * Tmm
        A_hs = g2 * g4 * 0.5 * V * (Tmm - 2 * Tv)
        b_h = g2 * (V * (G0 * (Tmm - 2 * Tv) + md.sigma2 * Tmy)
                    + md.sigma2 * M * Ty)
        b_s = g4 * (G0 * Tmm - 2 * md.h1 * V * Tv / md.sigma2
                    + md.sigma2 * Tmy)
        u_h1, u_s = _qp2_box_argmin(A_hh, A_hs, A_ss, b_h, b_s,
                                    md.u_lo, md.u_hi)
        # ---- Hamiltonian at the resolved control (upwinded v-advection) --
        th_u = md.theta + md.g_th * u_th
        ka_u = md.kappa + md.g_ka * u_ka
        h1_u = md.h1 + md.g_h1 * u_h1
        h2_u = md.h2 + md.g_h2 * u_h2
        s12_u = md.sigma12 + md.g_s12 * u_s
        G_u = (h1_u * V + s12_u * md.sigma2) / md.sigma2
        bm_u = th_u * M + ka_u * Y
        bv_u = 2 * th_u * V + md.sigma1 ** 2 + s12_u ** 2 - G_u ** 2
        by_u = h1_u * M + h2_u * Y
        w_v = torch.where(bv_u >= 0, wf, wb)
        Tv_up = w_v + P11
        WA = P11 * (M ** 2 + V) + 2 * P12 * M * Y + P22 * Y ** 2 \
            + self.r_of[k]
        H = (bm_u * Tm + bv_u * Tv_up + by_u * Ty
             + 0.5 * G_u ** 2 * Tmm + md.sigma2 * G_u * Tmy
             + 0.5 * md.sigma2 ** 2 * Tyy + self.fbar0
             + ku * (u_th ** 2 + u_ka ** 2 + u_h1 ** 2 + u_h2 ** 2
                     + u_s ** 2)
             - self.gamma * (w + WA))
        dWA = self.dP11[k] * (M ** 2 + V) + 2 * self.dP12[k] * M * Y \
            + self.dP22[k] * Y ** 2 + self.dr[k]
        rhs = H - dWA
        return rhs, torch.stack([u_th, u_ka, u_h1, u_h2, u_s])

    def _rhs_G3(self, w, k):
        r"""G3 rhs, assembled as in _rhs_F: u_1, u_2 are strictly convex
        scalar quadratics; u_3 has the possibly indefinite curvature
        kappa_u + (g_s12^2/2) T_mm (interior point vs endpoints), or is 0
        with freeze_u3.  Returns (rhs, u) with u the (3, ...) field."""
        md = self.mdl
        M, V, Y = self.M, self.V, self.Y
        G0 = self.G0
        ku = md.kappa_u
        w_m, w_mm, w_y, w_yy, w_my = derivs_my(w, self.hm, self.hy)
        wf, wb = dv_upwind(w, self.hv)
        w_v_c = dv_centered(w, self.hv)
        # exact W_A derivatives (quadratic in (m, y), linear in v)
        P11, P12, P22 = self.P11[k], self.P12[k], self.P22[k]
        Tm = w_m + 2 * P11 * M + 2 * P12 * Y
        Tv = w_v_c + P11
        Ty = w_y + 2 * P12 * M + 2 * P22 * Y
        Tmm = w_mm + 2 * P11
        Tmy = w_my + 2 * P12
        Tyy = w_yy + 2 * P22
        # ---- additive drift controls: strictly convex quadratics ----
        u1 = (md.g_push * Tm / (-2 * ku)).clamp(md.u_lo, md.u_hi)
        u2 = (md.g_obs * Ty / (-2 * ku)).clamp(md.u_lo, md.u_hi)
        # ---- correlation channel a3 u^2 + b3 u, a3 possibly indefinite:
        # interior stationary point (where a3 > 0) vs the endpoints ----
        g4 = md.g_s12
        a3 = ku + g4 ** 2 * 0.5 * Tmm
        b3 = g4 * (G0 * Tmm - 2 * md.h1 * V * Tv / md.sigma2
                   + md.sigma2 * Tmy)
        if self.freeze_u3:
            u3 = torch.zeros_like(b3)
        else:
            u3 = torch.where(a3 > 1e-12,
                             (-b3 / (2 * a3.clamp_min(1e-12))).clamp(
                                 md.u_lo, md.u_hi),
                             torch.full_like(b3, md.u_lo))
            q3v = (a3 * u3 + b3) * u3
            for e in (md.u_lo, md.u_hi):
                ve = (a3 * e + b3) * e
                sel = ve < q3v
                q3v = torch.where(sel, ve, q3v)
                u3 = torch.where(sel, torch.full_like(u3, e), u3)
        # ---- Hamiltonian at the resolved control (upwinded v-advection) --
        s12_u = md.sigma12 + g4 * u3
        G_u = (md.h1 * V + s12_u * md.sigma2) / md.sigma2
        bm_u = md.theta * M + md.kappa * Y + md.g_push * u1
        bv_u = 2 * md.theta * V + md.sigma1 ** 2 + s12_u ** 2 - G_u ** 2
        by_u = md.h1 * M + md.h2 * Y + md.g_obs * u2
        w_v = torch.where(bv_u >= 0, wf, wb)
        Tv_up = w_v + P11
        WA = P11 * (M ** 2 + V) + 2 * P12 * M * Y + P22 * Y ** 2 \
            + self.r_of[k]
        H = (bm_u * Tm + bv_u * Tv_up + by_u * Ty
             + 0.5 * G_u ** 2 * Tmm + md.sigma2 * G_u * Tmy
             + 0.5 * md.sigma2 ** 2 * Tyy + self.fbar0
             + ku * (u1 ** 2 + u2 ** 2 + u3 ** 2)
             - self.gamma * (w + WA))
        dWA = self.dP11[k] * (M ** 2 + V) + 2 * self.dP12[k] * M * Y \
            + self.dP22[k] * Y ** 2 + self.dr[k]
        rhs = H - dWA
        return rhs, torch.stack([u1, u2, u3])

    # -------------------------------------------------- the solve loop

    def solve(self, keep_policy: bool = False, verbose: bool = True):
        """Heun sweep forward in tau = T - t.  Returns (WInterp of the
        evolved field on the cropped box, PolicyStore or None); the field
        is W on G1 and the correction w on G2/G3."""
        md = self.mdl
        is_corr = md.benchmark in ("G2", "G3")      # solve for w = W - W_A
        rhs_corr = self._rhs_F if md.benchmark == "G2" else self._rhs_G3
        W = torch.zeros_like(self.gbar) if is_corr else self.gbar.clone()
        slices = [self._crop_np(W)]
        kept_taus = [0.0]
        u_slices, u_taus = [], []
        t0 = time.time()
        for k in range(self.n_steps):
            if is_corr:
                F1, u1 = rhs_corr(W, k)
                if keep_policy and k % self.keep_every == 0:
                    u_slices.append(self._strided(u1))
                    u_taus.append(self.taus[k])
                W1 = W + self.dt * F1
                F2, _ = rhs_corr(W1, k + 1)
            else:
                F1 = self._rhs_A(W)
                W1 = W + self.dt * F1
                F2 = self._rhs_A(W1)
            W = W + 0.5 * self.dt * (F1 + F2)
            if (k + 1) % self.keep_every == 0 or k + 1 == self.n_steps:
                slices.append(self._crop_np(W))
                kept_taus.append(self.taus[k + 1])
            if verbose and (k + 1) % max(1, self.n_steps // 10) == 0:
                print(f"  [fd {md.benchmark}] step {k + 1}/{self.n_steps}  "
                      f"max|field| {W.abs().max().item():.4f}  "
                      f"[{time.time() - t0:.0f}s]", flush=True)
        interp = WInterp(self.m[self.sl_m].cpu().numpy(),
                         self.v.cpu().numpy(),
                         self.y[self.sl_y].cpu().numpy(),
                         kept_taus, np.stack(slices), md.T)
        pol = PolicyStore(self, u_slices, u_taus) if keep_policy else None
        self.final_field = W
        return interp, pol

    def _crop_np(self, W):
        return W[self.sl_m, :, self.sl_y].detach().cpu().numpy().astype(np.float32)

    def anchor_error(self) -> float:
        """G1 only: max over the grid of |final field - W_A| at tau = T,
        with no interpolation.  The stencils are exact on quadratics, so
        this isolates assembly/time-stepping error."""
        assert self.mdl.benchmark == "G1"
        P11, P12, P22, r = (float(np.ravel(x)[0])
                            for x in self.ana.P_r(self.mdl.T))
        W_exact = P11 * (self.M ** 2 + self.V) + 2 * P12 * self.M * self.Y \
            + P22 * self.Y ** 2 + r
        return float((self.final_field - W_exact).abs().max().item())

    def _strided(self, u):
        s = self.cfg.u_stride
        return u[:, ::s, :, ::s].detach().to(torch.float32)   # (n_ctrl, m', v, y')


class PolicyStore:
    """The FD feedback on a strided grid at the kept times, on the solver's
    device: nearest-in-time, trilinear-in-space lookup, zero control
    outside the stored box.  Policy interpolation error enters the value
    only at second order."""

    def __init__(self, fd: ReducedFD, u_slices, u_taus):
        self.mdl, self.ana = fd.mdl, fd.ana
        s = fd.cfg.u_stride
        self.m = fd.m[::s].contiguous()
        self.v = fd.v.contiguous()
        self.y = fd.y[::s].contiguous()
        self.U = torch.stack(u_slices)       # (n_tau, n_ctrl, nm, nv, ny)
        self.taus = torch.as_tensor(np.asarray(u_taus), device=fd.dev)

    def _lin_idx(self, grid, q):
        h = grid[1] - grid[0]
        f = ((q - grid[0]) / h).clamp(0.0, len(grid) - 1 - 1e-9)
        i = f.floor().long()
        return i, f - i

    def __call__(self, mq, vq, yq, tau):
        """Feedback u (n_ctrl, n) at the query points."""
        j = int(torch.argmin((self.taus - tau).abs()).item())
        Uj = self.U[j]                               # (n_ctrl, nm, nv, ny)
        im, fm = self._lin_idx(self.m, mq)
        iv, fv = self._lin_idx(self.v, vq)
        iy, fy = self._lin_idx(self.y, yq)
        u = torch.zeros(Uj.shape[0], mq.shape[0], device=mq.device,
                        dtype=mq.dtype)
        for dm in (0, 1):
            for dv in (0, 1):
                for dy in (0, 1):
                    wgt = ((fm if dm else 1 - fm)
                           * (fv if dv else 1 - fv)
                           * (fy if dy else 1 - fy))
                    u = u + wgt[None, :] * Uj[
                        :, (im + dm).clamp(max=len(self.m) - 1),
                        (iv + dv).clamp(max=len(self.v) - 1),
                        (iy + dy).clamp(max=len(self.y) - 1)]
        out = (mq.abs() > self.m[-1]) | (yq.abs() > self.y[-1]) \
            | (vq < self.v[0]) | (vq > self.v[-1])
        if bool(out.any()):
            u = torch.where(out[None, :], torch.zeros_like(u), u)
        return u


# --------------------------------------------------------------------------
# Monte Carlo on the reduced innovation dynamics
# --------------------------------------------------------------------------

def mc_value(mdl: Model, ana: AnalyticSolution, policy, z0, n_paths: int,
             n_steps: int, seed: int, device: str = "cuda:0",
             control_variate: bool = True):
    """Value of the feedback `policy` (None = zero control) from
    z0 = (m0, v0, y0) at t = 0, by Euler simulation of the reduced G2/G3
    dynamics

        dm = (theta(u) m + kappa(u) y [+ u_1]) dt + G(v, u) dI,
        dv = b_v(v, u) dt,
        dy = (h1(u) m + h2(u) y [+ u_2]) dt + sigma2 dI,

    accumulating the discounted int (fbar + kappa_u |u|^2) dt + gbar(T).
    Antithetic pairs; with control_variate a u = 0 twin runs on the same
    noise and J_cv = W_A(z0) + mean(cost_u - cost_0)."""
    assert mdl.benchmark in ("G2", "G3")
    md = mdl
    gam = md.gamma
    dev = torch.device(device) if device else torch.device("cpu")
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    n_paths -= n_paths % 2                          # antithetic pairs
    half = n_paths // 2
    dt = md.T / n_steps
    sq = float(np.sqrt(dt))
    m0, v0, y0 = (float(z) for z in z0)

    m = torch.full((n_paths,), m0, device=dev)
    v = torch.full((n_paths,), v0, device=dev)
    y = torch.full((n_paths,), y0, device=dev)
    cost = torch.zeros(n_paths, device=dev)
    if control_variate:
        m_, v_, y_ = m.clone(), v.clone(), y.clone()
        cost0 = torch.zeros(n_paths, device=dev)

    for i in range(n_steps):
        tau_i = md.T - i * dt
        disc = float(np.exp(-gam * i * dt))
        Z = torch.empty(n_paths, device=dev)
        Z[:half].normal_(generator=g)
        Z[half:] = -Z[:half]
        dI = sq * Z
        u = (torch.zeros(md.n_ctrl(), n_paths, device=dev) if policy is None
             else policy(m, v, y, torch.as_tensor(tau_i, device=dev)))
        if md.benchmark == "G2":
            th = md.theta + md.g_th * u[0]
            ka = md.kappa + md.g_ka * u[1]
            h1 = md.h1 + md.g_h1 * u[2]
            h2 = md.h2 + md.g_h2 * u[3]
            s12 = md.sigma12 + md.g_s12 * u[4]
            push_m = push_y = 0.0
        else:                                        # G3: additive shifts
            th, ka, h1, h2 = md.theta, md.kappa, md.h1, md.h2
            s12 = md.sigma12 + md.g_s12 * u[2]
            push_m = md.g_push * u[0]
            push_y = md.g_obs * u[1]
        G = (h1 * v + s12 * md.sigma2) / md.sigma2
        cost = cost + disc * dt * (
            md.qx * (m ** 2 + v) + 2 * md.qxy * m * y + md.qy * y ** 2
            + md.kappa_u * (u ** 2).sum(dim=0))
        m, v, y = (m + (th * m + ka * y + push_m) * dt + G * dI,
                   v + (2 * th * v + md.sigma1 ** 2 + s12 ** 2
                        - G ** 2) * dt,
                   y + (h1 * m + h2 * y + push_y) * dt
                   + md.sigma2 * dI)
        if control_variate:
            G_ = (md.h1 * v_ + md.sigma12 * md.sigma2) / md.sigma2
            cost0 = cost0 + disc * dt * (md.qx * (m_ ** 2 + v_)
                                         + 2 * md.qxy * m_ * y_
                                         + md.qy * y_ ** 2)
            m_, v_, y_ = (m_ + (md.theta * m_ + md.kappa * y_) * dt + G_ * dI,
                          v_ + (2 * md.theta * v_ + md.a_tot() - G_ ** 2) * dt,
                          y_ + (md.h1 * m_ + md.h2 * y_) * dt
                          + md.sigma2 * dI)

    disc_T = float(np.exp(-gam * md.T))
    cost = cost + disc_T * (md.qTx * (m ** 2 + v) + 2 * md.qTxy * m * y
                            + md.qTy * y ** 2)

    def _se(samples):
        pair_means = 0.5 * (samples[:half] + samples[half:])
        return float(pair_means.std().item() / np.sqrt(half))

    out = {"J_raw": float(cost.mean().item()), "J_raw_se": _se(cost)}
    if control_variate:
        cost0 = cost0 + disc_T * (md.qTx * (m_ ** 2 + v_)
                                  + 2 * md.qTxy * m_ * y_
                                  + md.qTy * y_ ** 2)
        WA = float(np.ravel(analytic_W(ana, m0, v0, y0, 0.0))[0])
        diff = cost - cost0
        out.update(J_cv=WA + float(diff.mean().item()),
                   J_cv_se=_se(diff),
                   J0_raw=float(cost0.mean().item()),
                   J0_raw_se=_se(cost0),
                   W_A_analytic=WA)
    return out


# --------------------------------------------------------------------------
# Probe sets and Monte Carlo initial conditions
# --------------------------------------------------------------------------

def eval_box(benchmark: str = "G2") -> dict:
    """Self-convergence probe box of the G2/G3 FD validation, derived from
    the benchmark's K = 1 evaluation measure
    evaluation_scfg(benchmark, K_max=1): its m and v ranges, y to 3 sd.
    The stored references were validated on the same box (m in [-2, 2];
    fd_validation.json); a change of EVAL_MEAN_HALFWIDTH moves this box
    with the measure for any new validation.  The stored crop itself
    (m in [-4, 4], v in [0.04, 6], y in [-11.02, 11.02]) is fixed by the
    solve."""
    s = evaluation_scfg(benchmark, K_max=1)
    return {"m": (s.mean_lo, s.mean_hi), "v": (s.sd_lo ** 2, s.sd_hi ** 2),
            "y": (-3.0 * s.y_sd, 3.0 * s.y_sd)}


# the G2/G3 measures coincide (default family); the box of a validation
# run at import time
EVAL_BOX = eval_box("G2")


def probe_set(n: int, T: float, seed: int = 7):
    rng = np.random.default_rng(seed)
    # y clipped to EVAL_BOX so the probe box is fixed across crops; the
    # outer band is covered by crop_probe_set
    y = np.clip(rng.normal(0.0, 2.5, n), *EVAL_BOX["y"])
    return (rng.uniform(*EVAL_BOX["m"], n), rng.uniform(*EVAL_BOX["v"], n),
            y, rng.uniform(0.0, T, n))


def crop_probe_set(n: int, T: float, y_lo: float, y_hi: float,
                   seed: int = 8):
    """Probe set with y uniform over the whole stored crop [y_lo, y_hi]
    (m, v, t as in probe_set).  It covers the outer band nearest the
    w_yyy = 0 far-field layer, where discretisation and truncation errors
    peak; reported alongside, not instead of, the probe_set numbers."""
    rng = np.random.default_rng(seed)
    return (rng.uniform(*EVAL_BOX["m"], n), rng.uniform(*EVAL_BOX["v"], n),
            rng.uniform(y_lo, y_hi, n), rng.uniform(0.0, T, n))


def crop_coverage(interp: WInterp, T: float, n: int = 16384,
                  seed: int = 1234, benchmark: str = "G2") -> dict:
    """Coverage of the scoring stream by the stored crop.  dhgm_compare.py
    and the G2/G3 supervised floors score on the unclipped K = 1 stream
    (sample_mixtures, evaluation_scfg(benchmark, K_max=1), seed 1234);
    n_outside > 0 on an axis means that many points are scored against
    flat-extrapolated reference values.  `max_excursion` < 0 is unused
    margin.  (The floors' K = 1 fit stream, collocation_scfg(benchmark,
    K_max=1), seed 0, reaches |m| <= 2, inside crop_m = 4.)"""
    from dhgm_common import sample_mixtures
    rng = np.random.default_rng(seed)
    r, m, v, y, t = sample_mixtures(rng, n,
                                    evaluation_scfg(benchmark, K_max=1), T)
    out = {"stream": f"sample_mixtures(K_max=1, seed={seed}, n={n})"}
    for name, q, g in (("m", m[:, 0], interp.m), ("v", v[:, 0], interp.v),
                       ("y", y, interp.y)):
        exc = np.maximum(g[0] - q, q - g[-1])
        out[name] = {"stored_range": [float(g[0]), float(g[-1])],
                     "n_outside": int((exc > 0).sum()),
                     "frac_outside": float((exc > 0).mean()),
                     "max_excursion": float(exc.max())}
    return out


MC_ANCHORS = [(0.0, 0.50, 0.0), (1.0, 0.25, -1.0), (-1.5, 1.00, 1.5),
              (0.5, 0.80, 0.5), (2.0, 2.50, 3.0), (-1.0, 3.50, -4.0),
              (-0.5, 0.10, -0.5)]


# --------------------------------------------------------------------------
# Main: solve, validate, save
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", choices=["G2", "G3"], default="G2")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--quick", action="store_true",
                    help="coarse smoke run of the validation suite")
    ap.add_argument("--out-prefix", default="",
                    help="output prefix (default results_g2/fd or "
                         "results_g3/fd by benchmark)")
    ap.add_argument("--mc-paths", type=int, default=4_000_000)
    args = ap.parse_args()
    bench = args.benchmark
    prefix = args.out_prefix or ("results_g2/fd" if bench == "G2"
                                 else "results_g3/fd")

    import os
    os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
    cfg = FDConfig(device=args.device)
    if args.quick:
        cfg = dataclasses.replace(cfg, n_m=81, n_v=41, n_y=81, n_keep=50)
    mdl_f = Model(benchmark=bench)
    ana = AnalyticSolution(Model(benchmark="G1", gamma=mdl_f.gamma))
    pm, pv, py, pt = probe_set(4096, mdl_f.T)
    report = {"benchmark": bench, "config": dataclasses.asdict(cfg),
              "model_kwargs": {"gamma": mdl_f.gamma}}

    # ---- 1. G1 consistency check (quadratic-exact stencils)
    cfg_a = cfg if args.quick else coarsen(cfg, 2)
    fd_a = ReducedFD(Model(benchmark="G1"), cfg_a)
    print(f"[benchmark-G1 check] grid {cfg_a.n_m}x{cfg_a.n_v}x{cfg_a.n_y}, "
          f"{fd_a.n_steps} steps", flush=True)
    interp_a, _ = fd_a.solve(verbose=False)
    err_a = interp_a(pm, pv, py, pt) - analytic_W(ana, pm, pv, py, pt)
    # the store roundtrip interpolates the full quadratic W_A, an
    # overstatement for G2/G3, which interpolate only the small w
    report["anchor_A"] = {
        "final_field_max_err": fd_a.anchor_error(),
        "store_roundtrip_max_err": float(np.abs(err_a).max()),
        "store_roundtrip_mean_err": float(np.abs(err_a).mean()),
        "n_steps": fd_a.n_steps}
    print(f"[benchmark-G1 check] final-field max|err| "
          f"{report['anchor_A']['final_field_max_err']:.3e}  "
          f"(store roundtrip of full W_A: "
          f"{report['anchor_A']['store_roundtrip_max_err']:.3e})", flush=True)

    # ---- 1b. zero-control check: with kappa_u = 1e9 the correction must
    # stay ~0 (checks the exact-W_A assembly of the controlled rhs)
    fd_z = ReducedFD(Model(benchmark=bench, kappa_u=1e9), coarsen(cfg, 2))
    zi, _ = fd_z.solve(verbose=False)
    report["zero_control_anchor"] = {
        "max_abs_w": float(fd_z.final_field.abs().max().item()),
        "bv_edge_lo_min": fd_z.bv_edge_lo_min,
        "bv_edge_hi_max": fd_z.bv_edge_hi_max}
    print(f"[zero-control check] max|w| {report['zero_control_anchor']['max_abs_w']:.3e}  "
          f"(v-edge advection range: lo_min "
          f"{fd_z.bv_edge_lo_min:.2f}, hi_max {fd_z.bv_edge_hi_max:.2f})",
          flush=True)

    # ---- 2. full solve (+ policy for the MC check)
    fd_c = ReducedFD(mdl_f, cfg)
    print(f"[{bench}] grid {cfg.n_m}x{cfg.n_v}x{cfg.n_y}, {fd_c.n_steps} "
          f"steps, dt {fd_c.dt:.2e}", flush=True)
    w_interp, pol = fd_c.solve(keep_policy=True)
    w_prod = w_interp(pm, pv, py, pt)
    key_s = f"{bench}_solve"
    report[key_s] = {
        "n_steps": fd_c.n_steps,
        "w_min_grid": float(fd_c.final_field.min().item()),
        "w_max_grid": float(fd_c.final_field.max().item()),
        "w_mean_probes": float(w_prod.mean()),
        "w_min_probes": float(w_prod.min())}
    print(f"[{bench}] w on grid in [{report[key_s]['w_min_grid']:.4f}, "
          f"{report[key_s]['w_max_grid']:.2e}], probe mean "
          f"{report[key_s]['w_mean_probes']:.5f}", flush=True)

    # ---- 2b. (G3 only) restricted solve with u_3 = 0; the gap to the full
    # solve is the information contribution.  A subset of controls, so
    # w_frozen >= w_full up to discretisation.  dhgm_compare.py recomputes
    # the share on the K = 1 stream.
    wz_interp = None
    if bench == "G3":
        fd_z3 = ReducedFD(mdl_f, cfg, freeze_u3=True)
        print(f"[G3 u3=0] grid {cfg.n_m}x{cfg.n_v}x{cfg.n_y}, "
              f"{fd_z3.n_steps} steps", flush=True)
        wz_interp, _ = fd_z3.solve(verbose=False)
        wz_prod = wz_interp(pm, pv, py, pt)
        undercut = float((wz_prod - w_prod).min())
        share = float(1.0 - wz_prod.mean() / w_prod.mean())
        report["G3_u3_frozen"] = {
            "n_steps": fd_z3.n_steps,
            "w_min_grid": float(fd_z3.final_field.min().item()),
            "w_mean_probes": float(wz_prod.mean()),
            "dominance_min_probes": undercut,     # must be >~ -grid error
            "dual_effect_share_probes": share}
        print(f"[G3 u3=0] probe mean w {wz_prod.mean():.5f} (full "
              f"{w_prod.mean():.5f}), u3 share of the correction "
              f"{100 * share:.2f}%, dominance min {undercut:+.2e}",
              flush=True)

    # ---- 3. self-convergence: half grid and shrunken domain
    fd_c2 = ReducedFD(mdl_f, coarsen(cfg, 2))
    w2_interp, _ = fd_c2.solve(verbose=False)
    dw_grid = w2_interp(pm, pv, py, pt) - w_prod
    fd_c3 = ReducedFD(mdl_f, shrink_domain(cfg, 1.0))
    w3_interp, _ = fd_c3.solve(verbose=False)
    dw_dom = w3_interp(pm, pv, py, pt) - w_prod
    key_c = f"{bench}_convergence"
    report[key_c] = {
        "grid_half_max_abs_dw": float(np.abs(dw_grid).max()),
        "grid_half_mean_abs_dw": float(np.abs(dw_grid).mean()),
        "domain_shrink_max_abs_dw": float(np.abs(dw_dom).max()),
        "domain_shrink_mean_abs_dw": float(np.abs(dw_dom).mean())}
    print(f"[{bench} convergence] half-grid max|dw| "
          f"{report[key_c]['grid_half_max_abs_dw']:.2e}, "
          f"domain-shrink max|dw| "
          f"{report[key_c]['domain_shrink_max_abs_dw']:.2e}",
          flush=True)

    # ---- 3a. the same comparisons over the whole stored y-crop
    cpm, cpv, cpy, cpt = crop_probe_set(len(pm), mdl_f.T,
                                        float(w_interp.y[0]),
                                        float(w_interp.y[-1]))
    wc_prod = w_interp(cpm, cpv, cpy, cpt)
    # A comparison solve may store a narrower crop (the shrunken domain
    # always does); probes beyond it are flat-extrapolated, so their count
    # is recorded alongside.
    dwc_grid = w2_interp(cpm, cpv, cpy, cpt) - wc_prod
    dwc_dom = w3_interp(cpm, cpv, cpy, cpt) - wc_prod

    def _n_ext(it):
        return int(((cpy < it.y[0]) | (cpy > it.y[-1])).sum())

    report[key_c].update({
        "cropwide_probe_y_range": [float(w_interp.y[0]),
                                   float(w_interp.y[-1])],
        "cropwide_n_probes": int(len(cpm)),
        "cropwide_grid_half_max_abs_dw": float(np.abs(dwc_grid).max()),
        "cropwide_grid_half_mean_abs_dw": float(np.abs(dwc_grid).mean()),
        "cropwide_grid_half_n_extrapolated": _n_ext(w2_interp),
        "cropwide_domain_shrink_max_abs_dw": float(np.abs(dwc_dom).max()),
        "cropwide_domain_shrink_mean_abs_dw": float(np.abs(dwc_dom).mean()),
        "cropwide_domain_shrink_n_extrapolated": _n_ext(w3_interp)})
    print(f"[{bench} convergence, crop-wide |y| <= "
          f"{max(abs(float(w_interp.y[0])), float(w_interp.y[-1])):.4f}] "
          f"half-grid max|dw| "
          f"{report[key_c]['cropwide_grid_half_max_abs_dw']:.2e} "
          f"({report[key_c]['cropwide_grid_half_n_extrapolated']} probes "
          f"past its crop), domain-shrink max|dw| "
          f"{report[key_c]['cropwide_domain_shrink_max_abs_dw']:.2e} "
          f"({report[key_c]['cropwide_domain_shrink_n_extrapolated']} "
          f"past its crop), of {len(cpm)}", flush=True)

    # ---- 3b. does the stored crop cover the scoring stream?
    cov = report["crop_coverage"] = crop_coverage(w_interp, mdl_f.T,
                                                  benchmark=bench)
    n_out = sum(cov[a]["n_outside"] for a in ("m", "v", "y"))
    print(f"[{bench} crop] scoring stream outside the stored crop: "
          + ", ".join(f"{a} {cov[a]['n_outside']} "
                      f"(excursion {cov[a]['max_excursion']:+.3f})"
                      for a in ("m", "v", "y"))
          + ("  ** those points are scored against FLAT-EXTRAPOLATED "
             "reference values: widen crop_m/crop_y **" if n_out else ""),
          flush=True)

    # ---- 4. Monte Carlo validation checks
    n_mc = 200_000 if args.quick else args.mc_paths
    steps_pair = ((500, "mc_h"), (2000, "mc_h4")) if args.quick \
        else ((2000, "mc_h"), (8000, "mc_h4"))
    mc_rows = []
    for (m0, v0, y0) in MC_ANCHORS:
        row = {"anchor": [m0, v0, y0]}
        for ns, key in steps_pair:
            row[key] = mc_value(mdl_f, ana, pol, (m0, v0, y0), n_mc, ns,
                                seed=1000 + ns, device=args.device)
        # first-order weak error: Richardson on the CV estimates
        row["J_extrap"] = (4 * row["mc_h4"]["J_cv"] - row["mc_h"]["J_cv"]) / 3
        # independent seeds: se adds in quadrature
        row["J_extrap_se"] = float(np.hypot(4 * row["mc_h4"]["J_cv_se"],
                                            row["mc_h"]["J_cv_se"]) / 3)
        row["W_fd"] = float(np.ravel(
            analytic_W(ana, m0, v0, y0, 0.0))[0]
            + w_interp(np.array([m0]), np.array([v0]),
                       np.array([y0]), np.array([0.0]))[0])
        row["mc_minus_fd"] = row["J_extrap"] - row["W_fd"]
        # diagnostic, not a gate: the MC runs the interpolated FD policy,
        # so J_mc upper-bounds the value; only a significant J_mc < W_fd is
        # flagged
        row["mc_n_sigma"] = float(row["mc_minus_fd"] / row["J_extrap_se"])
        mc_rows.append(row)
        flag = "" if abs(row["mc_n_sigma"]) < 4 or row["mc_minus_fd"] > 0 \
            else "  ** FD BELOW MC-POLICY VALUE: INVESTIGATE **"
        print(f"[MC] z0=({m0:+.2f},{v0:.3f},{y0:+.2f})  "
              f"J_mc {row['J_extrap']:+.6f} (se {row['J_extrap_se']:.1e})  "
              f"W_fd {row['W_fd']:+.6f}  diff {row['mc_minus_fd']:+.2e} "
              f"({row['mc_n_sigma']:+.1f} se){flag}  "
              f"[u=0 check: J0 {row['mc_h4']['J0_raw']:+.6f} "
              f"(se {row['mc_h4']['J0_raw_se']:.1e}) "
              f"vs W_A {row['mc_h4']['W_A_analytic']:+.6f}]", flush=True)
    report["mc"] = mc_rows

    # ---- 5. persist
    np.savez_compressed(f"{prefix}_reference_{bench}.npz",
             m=w_interp.m, v=w_interp.v, y=w_interp.y, taus=w_interp.taus,
             w=w_interp.W, T=mdl_f.T,
             config=json.dumps(dataclasses.asdict(cfg)))
    saved = [f"{prefix}_reference_{bench}.npz"]
    if wz_interp is not None:
        np.savez_compressed(f"{prefix}_reference_G3_u3frozen.npz",
                 m=wz_interp.m, v=wz_interp.v, y=wz_interp.y,
                 taus=wz_interp.taus, w=wz_interp.W, T=mdl_f.T,
                 config=json.dumps(dataclasses.asdict(cfg)))
        saved.append(f"{prefix}_reference_G3_u3frozen.npz")
    with open(f"{prefix}_validation.json", "w") as fh:
        json.dump(report, fh, indent=2)
    saved.append(f"{prefix}_validation.json")
    print("saved " + ", ".join(saved), flush=True)


def load_reference(path: str, oob: str = "clamp"):
    """The stored correction w as a WInterp with out-of-crop policy `oob`."""
    z = np.load(path, allow_pickle=False)
    return WInterp(z["m"], z["v"], z["y"], z["taus"], z["w"], float(z["T"]),
                   oob=oob)


class RefControl:
    """Reference optimal control: the exact argmin of the reduced
    Hamiltonian (as in _rhs_F / _rhs_G3) from the analytic W_A derivatives
    plus central-difference derivative fields of the stored w, each
    interpolated like w itself.  Numpy queries (m, v, y, t) -> (n_ctrl, n)
    in dhgm_common.argmin_control's channel order (G2: u_th, u_ka, u_h1,
    u_h2, u_s; G3: u_1, u_2, u_3).  Out-of-crop queries follow WInterp's
    `oob` policy; read the tally with oob_report(*ref_ctrl.interp.values())."""

    def __init__(self, path: str, mdl: Model, ana: AnalyticSolution,
                 oob: str = "clamp"):
        assert mdl.benchmark in ("G2", "G3")
        self.mdl, self.ana = mdl, ana
        self.oob_policy = oob
        z = np.load(path, allow_pickle=False)
        m, v, y, taus = z["m"], z["v"], z["y"], z["taus"]
        W, T = z["w"], float(z["T"])              # float32 slices
        d = {"m": np.gradient(W, m, axis=1),
             "v": np.gradient(W, v, axis=2),
             "y": np.gradient(W, y, axis=3)}
        d["mm"] = np.gradient(d["m"], m, axis=1)
        d["my"] = np.gradient(d["m"], y, axis=3)
        self.interp = {k: WInterp(m, v, y, taus, g, T, oob=oob)
                       for k, g in d.items()}

    def __call__(self, mq, vq, yq, tq):
        md = self.mdl
        mq, vq, yq, tq = (np.asarray(a, dtype=float)
                          for a in (mq, vq, yq, tq))
        P11, P12, P22, _ = self.ana.P_r(md.T - tq)
        d = {k: it(mq, vq, yq, tq) for k, it in self.interp.items()}
        # Under oob="nan" the running-minimum branches (u_3 endpoint
        # sweep, _qp2_box_argmin) never select NaN and would return a box
        # endpoint, so the union of refusals is re-imposed on the output.
        refused = None
        if self.oob_policy == "nan":
            refused = np.logical_or.reduce([np.isnan(g)
                                            for g in d.values()])
        Tm = d["m"] + 2 * P11 * mq + 2 * P12 * yq
        Tv = d["v"] + P11
        Ty = d["y"] + 2 * P12 * mq + 2 * P22 * yq
        Tmm = d["mm"] + 2 * P11
        Tmy = d["my"] + 2 * P12
        ku = md.kappa_u
        G0 = (md.h1 * vq + md.sigma12 * md.sigma2) / md.sigma2
        g4 = md.g_s12
        b_s = g4 * (G0 * Tmm - 2 * md.h1 * vq * Tv / md.sigma2
                    + md.sigma2 * Tmy)
        if md.benchmark == "G2":
            u_th = np.clip(md.g_th * (mq * Tm + 2 * vq * Tv) / (-2 * ku),
                           md.u_lo, md.u_hi)
            u_ka = np.clip(md.g_ka * yq * Tm / (-2 * ku), md.u_lo, md.u_hi)
            u_h2 = np.clip(md.g_h2 * yq * Ty / (-2 * ku),
                           md.u_lo, md.u_hi)
            g2 = md.g_h1 / md.sigma2
            tt = torch.as_tensor
            u_h1, u_s = _qp2_box_argmin(
                tt(ku + g2 ** 2 * vq ** 2 * (0.5 * Tmm - Tv)),
                tt(g2 * g4 * 0.5 * vq * (Tmm - 2 * Tv)),
                tt(ku + g4 ** 2 * 0.5 * Tmm),
                tt(g2 * (vq * (G0 * (Tmm - 2 * Tv) + md.sigma2 * Tmy)
                         + md.sigma2 * mq * Ty)),
                tt(b_s), md.u_lo, md.u_hi)
            u = np.stack([u_th, u_ka, u_h1.numpy(), u_h2, u_s.numpy()])
            return u if refused is None else np.where(refused, np.nan, u)
        # G3: scalar clipped quadratics (u_3 possibly indefinite)
        u1 = np.clip(md.g_push * Tm / (-2 * ku), md.u_lo, md.u_hi)
        u2 = np.clip(md.g_obs * Ty / (-2 * ku), md.u_lo, md.u_hi)
        a3 = ku + g4 ** 2 * 0.5 * Tmm
        u3 = np.where(a3 > 1e-12,
                      np.clip(-b_s / (2 * np.maximum(a3, 1e-12)),
                              md.u_lo, md.u_hi),
                      md.u_lo)
        q3v = (a3 * u3 + b_s) * u3
        for e in (md.u_lo, md.u_hi):
            ve = (a3 * e + b_s) * e
            sel = ve < q3v
            q3v = np.where(sel, ve, q3v)
            u3 = np.where(sel, e, u3)
        u = np.stack([u1, u2, u3])
        return u if refused is None else np.where(refused, np.nan, u)


if __name__ == "__main__":
    main()
