r"""
Kernel (backward Kolmogorov) reference for benchmark M1.

M1 is the carousel benchmark (2-d signal): the stochastic Hopf oscillator

    dX = b1(X) dt + sigma1 dB + sigma12 e_2 dW,
    b1(x) = [tanh(1 - |x|^2) x + x_perp] / sqrt(1 + |x|^2),
    dY = tanh(h1 X_1 + h2 Y) dt + sigma2 dW,

(all structural magnitudes 1, h2 = -1; B a 2-d Brownian motion, W the
shared observation noise loading only e_2) with the bounded, nonnegative
ring-fold cost (keep in sync with carousel_g in dhgm_common)

    g(x) = bump_G_M (1 - exp(-|x - x_star e_1|^2 / 2 w^2)),   w = 1/2,
    f = g.

M1 is uncontrolled, so V(pi, y, t) = <a(T - t, ., y), pi> with the kernel
solving the 3-D+time backward Kolmogorov PDE

    d_tau a = L a - gamma a + g,     a(0, x, y) = g(x),
    L = b1(x) . grad_x + tanh(h1 x_1 + h2 y) d_y
        + (1/2)[a_11 d_11 + a_22 d_22 + sigma2^2 d_yy]
        + sigma12 sigma2 d_{x2 y},

whose quadratic-variation matrix C = [[1, 0, 0], [0, 2, 1], [0, 1, 1]]
(the generator carries C/2) is positive definite (asserted in M1FD), over
T = Model(benchmark="M1").T (3; cost regime 5, bump_G_M = 4).  The
solver is dhgm_b1_reference's generalised to three axes (the only cross
term is (x_2, y)): the shared KernelHeun march through fixed graded tau
nodes, and the stored kernel is the Richardson extrapolation
(4 a_{h/2} - a_h)/3 of the solves on the production grid h
(241^2 x 173 on [-12, 12]^3) and on h/2 (481^2 x 345), restricted to the
h nodes (dhgm_b1_reference.solve_kernel).  The payload carries the
cost-regime stamp; load_m1 refuses stale payloads.

Validation:
  1. Linear-drift swap: b1 -> -x, observation drift -> (x_1 - y), cost
     kept; the triple is then Gaussian and the kernel is closed form
     (m1_linear_closed_form).  Plain 2h, h and Richardson (2h, h)
     errors, on the full grid and on the box |x_i| <= 6, |y| <= 10.
  2. Three-grid convergence (2h, h, h/2, paired through the 2h-grid
     interpolant), the Richardson agreement, the interpolation leg, a
     tau-node subsampling leg and a domain-truncation leg (2h solve on a
     1.5x wider domain at equal mesh widths) on 16,384 mixtures (seed
     123) of the validation measure (dhgm_b1_reference.validation_scfg:
     the 2-d collocation measure; the stored kernel was validated on
     component means U[-4, 4]^2, sds U[0.2, 2] per axis,
     which contains the collocation measure, means U[-3, 3]^2
     (the default; --eval-mean-hi 4 reproduces the stored leg), and
     the evaluation measure, means U[-2, 2]^2).
  3. Physical-measure Monte Carlo from point anchors, the two closed-loop
     priors and the two transfer beliefs, reported in se units.
Also reported: a Heun step-consistency probe (plain h slices),
factorized-vs-direct and GPU-vs-numpy pairing agreement, the kernel
values at the closed-loop/transfer beliefs, and the geometry sanity check
(geometry_mc).

Usage:
    python3 dhgm_m1_reference.py --device cuda:0     # solve+validate+save
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time

import numpy as np
import torch

from dhgm_b1_reference import (KernelHeun, REFERENCE_SCHEME, _mc_row,
                               check_domain_coverage, check_kernel_stamp,
                               eval_scfg, kernel_stamp, scfg_record,
                               validation_scfg, widen_cfg)
from dhgm_common import COST_REGIME, Model, carousel_g, sample_mixtures2

torch.set_default_dtype(torch.float64)


def _pad3(W, dim):
    """One quadratic-extrapolation ghost layer at each edge of `dim`
    (dhgm_b1_reference._pad for any axis)."""
    n = W.shape[dim]
    sl = [slice(None)] * W.ndim

    def take(i, j):
        s = list(sl)
        s[dim] = slice(i, j if j != 0 else None)
        return W[tuple(s)]

    g_lo = 3 * take(0, 1) - 3 * take(1, 2) + take(2, 3)
    g_hi = 3 * take(n - 1, n) - 3 * take(n - 2, n - 1) + take(n - 3, n - 2)
    return torch.cat([g_lo, W, g_hi], dim=dim)


@dataclasses.dataclass
class M1Config:
    # x in [-12, 12]^2 = 4 + 4 sd past the extreme mean of the
    # means-U[-4, 4]^2 measure (sds <= 2; check_domain_coverage),
    # which contains the M collocation measure, means U[-3, 3]^2; y to
    # ~4.8 observation sd; h = 0.1 / 0.14 (the Richardson h/2 solve:
    # 481x481x345).  Domain study (T = 3, plain solves at h = 0.2 on
    # 8192 beliefs of the means-U[-4, 4]^2 measure, against [-18, 18]^2 x
    # [-16, 16]):
    # x_max 12 changes the pairing by 1e-12 mean / 9e-10 max relative,
    # y_max 16 changes nothing (< 1e-15) (the drift points inward far out
    # and the cost is flat there).
    x_max: float = 12.0
    y_max: float = 12.0
    n_x: int = 241
    n_y: int = 173
    cfl: float = 0.30
    # stored tau nodes (~40 MB float32 each): uniform T/n_keep (0.05 at
    # T = 3) with the initial layer [0, tau_fine] fine_factor times
    # denser (dhgm_b1_reference.kernel_tau_nodes): 91 slices at T = 3,
    # validated by the tau_subsample leg
    n_keep: int = 60
    tau_fine: float = 0.5
    fine_factor: int = 4
    # store the Richardson extrapolation of the h and h/2 solves
    richardson: bool = True
    device: str = "cuda:0"
    # validation leg 1: b1 -> -x, obs drift -> (x_1 - y), cost kept
    linear_model_anchor: bool = False


def _refine3(cfg, fac=2):
    return dataclasses.replace(cfg, richardson=False,
                               n_x=fac * (cfg.n_x - 1) + 1,
                               n_y=fac * (cfg.n_y - 1) + 1)


def _coarsen3(cfg, fac=2):
    assert (cfg.n_x - 1) % fac == 0 and (cfg.n_y - 1) % fac == 0
    return dataclasses.replace(cfg, richardson=False,
                               n_x=(cfg.n_x - 1) // fac + 1,
                               n_y=(cfg.n_y - 1) // fac + 1)


class M1FD(KernelHeun):
    """Explicit Heun solve of the 3-D+time kernel PDE on a tensor grid
    (B1FD's pattern plus the (x_2, y) cross term), marched through the
    fixed tau nodes of KernelHeun.  Coefficient fields constant along an
    axis are kept broadcast-shaped."""
    tag = "m1"

    def __init__(self, mdl: Model, cfg: M1Config):
        assert mdl.benchmark in ("M1", "M2")
        self.mdl, self.cfg = mdl, cfg
        md = mdl
        # full quadratic-variation matrix must be positive definite
        C = np.array([[md.carousel_a11(), 0.0, 0.0],
                      [0.0, md.carousel_a22(), md.sigma12 * md.sigma2],
                      [0.0, md.sigma12 * md.sigma2, md.sigma2 ** 2]])
        assert (np.linalg.eigvalsh(C) > 0).all(), C
        self.dev = torch.device(cfg.device) if cfg.device else \
            torch.device("cpu")
        d = self.dev
        self.x1 = torch.linspace(-cfg.x_max, cfg.x_max, cfg.n_x, device=d)
        self.x2 = torch.linspace(-cfg.x_max, cfg.x_max, cfg.n_x, device=d)
        self.y = torch.linspace(-cfg.y_max, cfg.y_max, cfg.n_y, device=d)
        self.h1 = float((self.x1[1] - self.x1[0]).item())
        self.h2 = float((self.x2[1] - self.x2[0]).item())
        self.hy = float((self.y[1] - self.y[0]).item())
        X1 = self.x1[:, None, None]
        X2 = self.x2[None, :, None]
        Y = self.y[None, None, :]
        Xg = torch.stack(torch.broadcast_tensors(
            self.x1[:, None], self.x2[None, :]), dim=-1)     # (nx, nx, 2)
        if cfg.linear_model_anchor:
            self.b1x1 = (-Xg[..., 0])[:, :, None]
            self.b1x2 = (-Xg[..., 1])[:, :, None]
            self.b2 = (X1 - Y) + 0.0 * X2
        else:
            b = md.drift_fn(Xg)                              # (nx, nx, 2)
            self.b1x1 = b[..., 0][:, :, None]
            self.b1x2 = b[..., 1][:, :, None]
            # observation drift sigma2 * h = tanh(h1 x1 + h2 y)
            self.b2 = md.sigma2 * md.observation_fn(X1, Y) + 0.0 * X2
        self.a11 = 0.5 * md.carousel_a11()
        self.a22 = 0.5 * md.carousel_a22()
        self.ayy = 0.5 * md.sigma2 ** 2
        self.a2y = md.sigma12 * md.sigma2
        # ring-fold cost bump_G_M (1 - e^{-|x - x_star e1|^2/2w^2}) on the
        # (x1, x2) plane, y-free (dhgm_common.carousel_g)
        g0 = carousel_g(md, Xg)
        self.fbar = g0[:, :, None]
        self.gbar = (g0[:, :, None] + 0.0 * Y).contiguous()
        # CFL from the worst-case fields
        b1m = float(self.b1x1.abs().max().item())
        b2m = float(self.b1x2.abs().max().item())
        bym = float(self.b2.abs().max().item())
        bound = (2 * (self.a11 / self.h1 ** 2 + self.a22 / self.h2 ** 2
                      + self.ayy / self.hy ** 2)
                 + 2 * abs(self.a2y) / (self.h2 * self.hy)
                 + b1m / self.h1 + b2m / self.h2 + bym / self.hy)
        self._setup_time(bound)

    def _rhs(self, a):
        A1 = _pad3(a, 0)
        a_1 = (A1[2:] - A1[:-2]) / (2 * self.h1)
        a_11 = (A1[2:] - 2 * a + A1[:-2]) / self.h1 ** 2
        del A1
        A2 = _pad3(a, 1)
        a_2 = (A2[:, 2:] - A2[:, :-2]) / (2 * self.h2)
        a_22 = (A2[:, 2:] - 2 * a + A2[:, :-2]) / self.h2 ** 2
        out = (self.b1x1 * a_1 + self.a11 * a_11 + self.b1x2 * a_2
               + self.a22 * a_22)
        del a_1, a_11, a_2, a_22
        Ay = _pad3(a, 2)
        out += (self.b2 * ((Ay[:, :, 2:] - Ay[:, :, :-2]) / (2 * self.hy))
                + self.ayy * ((Ay[:, :, 2:] - 2 * a + Ay[:, :, :-2])
                              / self.hy ** 2))
        del Ay
        A2y = _pad3(A2, 2)
        del A2
        out += self.a2y * ((A2y[:, 2:, 2:] - A2y[:, 2:, :-2]
                            - A2y[:, :-2, 2:] + A2y[:, :-2, :-2])
                           / (4 * self.h2 * self.hy))
        return out + self.fbar - self.mdl.gamma * a

    def _interp(self, slices, stride):
        return KInterp3(self.x1.cpu().numpy()[::stride],
                        self.x2.cpu().numpy()[::stride],
                        self.y.cpu().numpy()[::stride], self.tau_nodes,
                        slices, self.mdl.T)

    def anchor_error(self, box=None):
        """(max, mean) |error| of the linear-swap solve against
        m1_linear_closed_form at tau = T on the full grid, or on the box
        |x_i| <= box[0], |y| <= box[1]."""
        assert self.cfg.linear_model_anchor
        md = self.mdl
        x1 = self.x1.cpu().numpy()
        x2 = self.x2.cpu().numpy()
        y = self.y.cpu().numpy()
        ref = m1_linear_closed_form(md, md.T, x1, x2, y)
        err = np.abs(self.final.cpu().numpy() - ref)
        if box is not None:
            err = err[np.ix_(np.abs(x1) <= box[0], np.abs(x2) <= box[0],
                             np.abs(y) <= box[1])]
        return float(err.max()), float(err.mean())

    def step_consistency_probe(self, interp, n_probe: int = 4096,
                               seed: int = 11):
        """|(a_{k+1} - a_k)/dtau - rhs((a_k + a_{k+1})/2)| on random
        interior grid points at three stored taus: an internal check of
        the assembled operator (meaningful on a plain, not extrapolated,
        solve's slices)."""
        rng = np.random.default_rng(seed)
        A = interp.A
        js = [1, len(interp.taus) // 2, len(interp.taus) - 2]
        rows = []
        for j in js:
            a0 = torch.as_tensor(A[j - 1].astype(np.float64),
                                 device=self.dev)
            a1 = torch.as_tensor(A[j].astype(np.float64), device=self.dev)
            dtau = float(interp.taus[j] - interp.taus[j - 1])
            R = ((a1 - a0) / dtau - self._rhs(0.5 * (a0 + a1))).abs()
            ii = rng.integers(2, self.cfg.n_x - 2, n_probe)
            jj = rng.integers(2, self.cfg.n_x - 2, n_probe)
            kk = rng.integers(2, self.cfg.n_y - 2, n_probe)
            vals = R[ii, jj, kk].cpu().numpy()
            rows.append({"tau": float(interp.taus[j]),
                         "max": float(vals.max()),
                         "mean": float(vals.mean())})
        return rows


class KInterp3:
    """dhgm_b1_reference.KInterp in three space axes: a(tau, x1, x2, y)
    by 4-point Lagrange per space axis and quadratic Lagrange in tau.
    The 64 gathers are accumulated one at a time to bound the peak
    temporary."""

    def __init__(self, x1, x2, y, taus, slices, T):
        self.x1, self.x2 = np.asarray(x1), np.asarray(x2)
        self.y = np.asarray(y)
        self.taus = np.asarray(taus)
        self.A = np.asarray(slices)          # (n_tau, n_x, n_x, n_y)
        self.T = float(T)
        for g in (self.x1, self.x2, self.y):
            assert len(g) >= 4, "KInterp3 needs >= 4 nodes per space axis"
        assert len(self.taus) >= 3, "KInterp3 needs >= 3 tau slices"

    def _frac(self, grid, q):
        f = (q - grid[0]) / (grid[1] - grid[0])
        f = np.clip(f, 0.0, len(grid) - 1 - 1e-12)
        i = f.astype(np.int64)
        return i, f - i

    @staticmethod
    def _lag4(s):
        return (-(s - 1) * (s - 2) * (s - 3) / 6.0,
                s * (s - 2) * (s - 3) / 2.0,
                -s * (s - 1) * (s - 3) / 2.0,
                s * (s - 1) * (s - 2) / 6.0)

    def _stencil(self, grid, q):
        i, f = self._frac(grid, q)
        i0 = np.clip(i - 1, 0, len(grid) - 4)
        return i0, self._lag4((i - i0) + f)

    def _space(self, Aj, x1q, x2q, yq):
        """Space stencil on one tau slice Aj (n_x, n_x, n_y)."""
        i1, w1 = self._stencil(self.x1, x1q)
        i2, w2 = self._stencil(self.x2, x2q)
        iy, wy = self._stencil(self.y, yq)
        out = 0.0
        for d1 in range(4):
            for d2 in range(4):
                for dy in range(4):
                    out = out + (w1[d1] * w2[d2] * wy[dy]
                                 * Aj[i1 + d1, i2 + d2, iy + dy])
        return out

    def _space_j(self, j, x1q, x2q, yq):
        """As _space with the tau index riding in the gather."""
        i1, w1 = self._stencil(self.x1, x1q)
        i2, w2 = self._stencil(self.x2, x2q)
        iy, wy = self._stencil(self.y, yq)
        out = 0.0
        for d1 in range(4):
            for d2 in range(4):
                for dy in range(4):
                    out = out + (w1[d1] * w2[d2] * wy[dy]
                                 * self.A[j, i1 + d1, i2 + d2, iy + dy])
        return out

    def __call__(self, x1q, x2q, yq, tq):
        tau = np.clip(self.T - np.asarray(tq, dtype=float), 0.0, self.T)
        x1q = np.asarray(x1q, dtype=float)
        x2q = np.asarray(x2q, dtype=float)
        yq = np.asarray(yq, dtype=float)
        ts = self.taus
        j = np.clip(np.searchsorted(ts, tau) - 1, 0, len(ts) - 3)
        t0, t1, t2 = ts[j], ts[j + 1], ts[j + 2]
        L0 = (tau - t1) * (tau - t2) / ((t0 - t1) * (t0 - t2))
        L1 = (tau - t0) * (tau - t2) / ((t1 - t0) * (t1 - t2))
        L2 = (tau - t0) * (tau - t1) / ((t2 - t0) * (t2 - t1))
        return (L0 * self._space_j(j, x1q, x2q, yq)
                + L1 * self._space_j(j + 1, x1q, x2q, yq)
                + L2 * self._space_j(j + 2, x1q, x2q, yq))


def load_m1(path: str, mdl: Model = None, allow_stale: bool = False,
            mmap: bool = False) -> KInterp3:
    """The stored kernel as a KInterp3.  Refuses payloads of another cost
    regime (the regime-4, T = 1 kernel carries no stamp) unless
    allow_stale; with `mdl` (M1 or M2) also checks the kernel-relevant
    Model fields.  mmap=True memory-maps the (uncompressed) slices."""
    z = np.load(path, allow_pickle=False,
                mmap_mode="r" if mmap else None)
    check_kernel_stamp(z, path, mdl, allow_stale)
    return KInterp3(z["x1"], z["x2"], z["y"], z["taus"], z["a"],
                    float(z["T"]))


# ---------------------------------------------------------------------------
# Kernel-vs-mixture pairings.  The interpolant is a tensor product of
# per-axis cardinal functions, so each axis' dense trapezoid rule is
# collapsed onto the grid as L[g] = sum_q w_q ell_g(x_q) and the pairing
# is the bilinear form L1' A[tau_j, :, :, y-stencil] L2 -- exact for the
# interpolant, without Q^2 queries.  reference_value_m1_slow is the
# direct tensor-query check.
# ---------------------------------------------------------------------------

_TZ2_X = np.linspace(-9.0, 9.0, 301)
_TZ2_W = (_TZ2_X[1] - _TZ2_X[0]) * np.exp(-0.5 * _TZ2_X ** 2) \
    / np.sqrt(2.0 * np.pi)


def _axis_weights(interp_grid, m, sd, stencil_fn):
    """Grid weights L (n, K, g), L[g] = sum_q w_q ell_g(m + sd z_q)."""
    n, K = m.shape
    g = len(interp_grid)
    L = np.zeros((n, K, g))
    x = m[:, :, None] + sd[:, :, None] * _TZ2_X          # (n, K, Q)
    i0, w4 = stencil_fn(interp_grid, x)
    flat = L.reshape(n * K, g)
    rows = np.repeat(np.arange(n * K), x.shape[2])
    for d in range(4):
        np.add.at(flat, (rows, (i0 + d).reshape(-1)),
                  (w4[d] * _TZ2_W).reshape(-1))
    return L


def reference_value_m1(interp: KInterp3, r, m, v, y, t, chunk: int = 512):
    """V(pi, y, t) = <a(T - t, ., y), pi> for padded axis-aligned 2-d
    mixtures (r (n, K), m/v (n, K, 2)) by the factorized pairing; rows
    grouped by tau bin and chunked, contraction in float64."""
    r = np.asarray(r)
    m = np.asarray(m)
    v = np.asarray(v)
    y = np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=float)
    n, K = r.shape
    ts = interp.taus
    tau = np.clip(interp.T - t, 0.0, interp.T)
    j = np.clip(np.searchsorted(ts, tau) - 1, 0, len(ts) - 3)
    t0, t1, t2 = ts[j], ts[j + 1], ts[j + 2]
    Lt = np.stack([(tau - t1) * (tau - t2) / ((t0 - t1) * (t0 - t2)),
                   (tau - t0) * (tau - t2) / ((t1 - t0) * (t1 - t2)),
                   (tau - t0) * (tau - t1) / ((t2 - t0) * (t2 - t1))],
                  axis=0)                                    # (3, n)
    iy, wy = interp._stencil(interp.y, y)                    # (n,), 4x(n,)
    L1 = _axis_weights(interp.x1, m[:, :, 0], np.sqrt(v[:, :, 0]),
                       interp._stencil)
    L2 = _axis_weights(interp.x2, m[:, :, 1], np.sqrt(v[:, :, 1]),
                       interp._stencil)
    vals = np.zeros(n)
    for jj in np.unique(j):
        sel = np.where(j == jj)[0]
        for s0 in range(0, len(sel), chunk):
            rows = sel[s0:s0 + chunk]
            acc = np.zeros(len(rows))
            for dj in range(3):
                Aj = interp.A[jj + dj]                       # (g1, g2, gy)
                for dy in range(4):
                    G = Aj[:, :, iy[rows] + dy].astype(np.float64)
                    T_ = np.einsum("ghn,nkh->nkg", G, L2[rows])
                    contrib = np.einsum("nkg,nkg,nk->n", L1[rows], T_,
                                        r[rows])
                    acc += Lt[dj][rows] * wy[dy][rows] * contrib
            vals[rows] = acc
    return vals


# alias matching the 1-d reference_value_*_fast naming
reference_value_m1_fast = reference_value_m1


def _axis_weights_torch(x0, h, n_g, m, sd, dev):
    """Torch twin of _axis_weights (same 4-point stencil and 301-node
    rule): L (n, K, g) on `dev`."""
    z = torch.as_tensor(_TZ2_X, device=dev)
    w = torch.as_tensor(_TZ2_W, device=dev)
    x = m[:, :, None] + sd[:, :, None] * z                # (n, K, Q)
    f = ((x - x0) / h).clamp(0.0, n_g - 1 - 1e-12)
    i = f.floor().long()
    i0 = (i - 1).clamp(0, n_g - 4)
    s = (i - i0).double() + (f - i)
    lag = (-(s - 1) * (s - 2) * (s - 3) / 6.0, s * (s - 2) * (s - 3) / 2.0,
           -s * (s - 1) * (s - 3) / 2.0, s * (s - 1) * (s - 2) / 6.0)
    n, K, Q = x.shape
    L = torch.zeros(n * K, n_g, dtype=torch.float64, device=dev)
    for d in range(4):
        L.scatter_add_(1, (i0 + d).reshape(n * K, Q),
                       (lag[d] * w).reshape(n * K, Q))
    return L.reshape(n, K, n_g)


def reference_value_m1_torch(interp: KInterp3, r, m, v, y, t, device,
                             chunk: int = 1024):
    """reference_value_m1 on a torch device (same interpolant, rule and
    factorization; agrees to float-reordering precision).  The stored
    slices are moved to the device once per call (float32, ~3.7 GB at the
    production grid)."""
    dev = torch.device(device)
    r = np.asarray(r, float)
    m = np.asarray(m, float)
    v = np.asarray(v, float)
    y = np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=float)
    n, K = r.shape
    ts = interp.taus
    tau = np.clip(interp.T - t, 0.0, interp.T)
    j = np.clip(np.searchsorted(ts, tau) - 1, 0, len(ts) - 3)
    t0, t1, t2 = ts[j], ts[j + 1], ts[j + 2]
    Lt = np.stack([(tau - t1) * (tau - t2) / ((t0 - t1) * (t0 - t2)),
                   (tau - t0) * (tau - t2) / ((t1 - t0) * (t1 - t2)),
                   (tau - t0) * (tau - t1) / ((t2 - t0) * (t2 - t1))],
                  axis=0)
    iy, wy = interp._stencil(interp.y, y)
    A = torch.as_tensor(np.asarray(interp.A), device=dev)
    g1, g2 = len(interp.x1), len(interp.x2)
    out = np.zeros(n)
    for jj in np.unique(j):
        sel = np.where(j == jj)[0]
        for s0 in range(0, len(sel), chunk):
            rows = sel[s0:s0 + chunk]
            mt = torch.as_tensor(m[rows], device=dev)
            sd = torch.as_tensor(np.sqrt(v[rows]), device=dev)
            L1 = _axis_weights_torch(float(interp.x1[0]),
                                     float(interp.x1[1] - interp.x1[0]),
                                     g1, mt[:, :, 0], sd[:, :, 0], dev)
            L2 = _axis_weights_torch(float(interp.x2[0]),
                                     float(interp.x2[1] - interp.x2[0]),
                                     g2, mt[:, :, 1], sd[:, :, 1], dev)
            rt = torch.as_tensor(r[rows], device=dev)
            acc = torch.zeros(len(rows), dtype=torch.float64, device=dev)
            iyr = torch.as_tensor(iy[rows], device=dev)
            for dj in range(3):
                Aj = A[jj + dj]
                lt = torch.as_tensor(Lt[dj][rows], device=dev)
                for dy in range(4):
                    G = Aj[:, :, iyr + dy].double()           # (g1, g2, n)
                    T_ = torch.einsum("ghn,nkh->nkg", G, L2)
                    c = torch.einsum("nkg,nkg,nk->n", L1, T_, rt)
                    acc += lt * torch.as_tensor(wy[dy][rows],
                                                device=dev) * c
            out[rows] = acc.cpu().numpy()
    return out


def reference_value_m1_slow(interp: KInterp3, r, m, v, y, t):
    """Direct tensor quadrature (Q^2 queries per component): the check of
    reference_value_m1's factorization; small n only."""
    r = np.asarray(r)
    m = np.asarray(m)
    v = np.asarray(v)
    n, K = r.shape
    vals = np.zeros(n)
    for i in range(n):
        for k in range(K):
            if r[i, k] == 0.0:
                continue
            x1 = m[i, k, 0] + np.sqrt(v[i, k, 0]) * _TZ2_X
            x2 = m[i, k, 1] + np.sqrt(v[i, k, 1]) * _TZ2_X
            X1 = np.broadcast_to(x1[:, None], (301, 301))
            X2 = np.broadcast_to(x2[None, :], (301, 301))
            a = interp(X1.ravel(), X2.ravel(),
                       np.full(301 * 301, y[i]),
                       np.full(301 * 301, t[i])).reshape(301, 301)
            vals[i] += r[i, k] * np.einsum("a,b,ab->", _TZ2_W, _TZ2_W, a)
    return vals


# ---------------------------------------------------------------------------
# Validation legs
# ---------------------------------------------------------------------------

def _bump_gauss_pair2(mdl: Model, mx, Vxx):
    """<g, N(mx, Vxx)> for the ring-fold cost (keep in sync with
    carousel_g in dhgm_common), mean mx (..., 2), covariance Vxx
    (..., 2, 2):
        bump_G_M (1
          - w^2 det(V + w^2 I)^{-1/2} exp(-(m - c)'(V + w^2 I)^{-1}(m - c)/2)),
    c = (x_star, 0)."""
    w2 = mdl.bump_w ** 2
    d0 = mx[..., 0] - mdl.x_star
    d1 = mx[..., 1]
    a = Vxx[..., 0, 0] + w2
    b = Vxx[..., 0, 1]
    c = Vxx[..., 1, 1] + w2
    det = a * c - b * b
    quad = (c * d0 ** 2 - 2 * b * d0 * d1 + a * d1 ** 2) / det
    return mdl.bump_G_M * (1.0 - w2 / np.sqrt(det) * np.exp(-0.5 * quad))


def m1_linear_closed_form(mdl: Model, tau_max, x1, x2, y):
    """Closed form of the linear-swap kernel on the tensor grid at
    tau = tau_max:

        z = (x1, x2, y),   dz = M z dt + noise,
        M = [[-1, 0, 0], [0, -1, 0], [1, 0, -1]],
        S = C = [[1, 0, 0], [0, 2, 1], [0, 1, 1]]   (full quadratic
        variation: the generator uses C/2, the Lyapunov ODE uses C),

        m(s) = expm(M s) z,   Sigma' = M Sigma + Sigma M' + S,
        a_lin(tau, z) = int_0^tau e^{-gamma s}
                            Phi2(m_x(s), Sigma_xx(s)) ds
                        + e^{-gamma tau} Phi2(m_x(tau), Sigma_xx(tau)),

    Phi2 = _bump_gauss_pair2 (x-block only).  One stacked ODE solve for
    (expm(M s), Sigma(s)); composite Simpson in s at spacing <= 1e-3."""
    from scipy.integrate import solve_ivp

    M = np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, -1.0]])
    S = np.array([[mdl.carousel_a11(), 0.0, 0.0],
                  [0.0, mdl.carousel_a22(), mdl.sigma12 * mdl.sigma2],
                  [0.0, mdl.sigma12 * mdl.sigma2, mdl.sigma2 ** 2]])

    def rhs(_s, p):
        E = p[:9].reshape(3, 3)
        Sig = p[9:].reshape(3, 3)
        return np.concatenate([(M @ E).ravel(),
                               (M @ Sig + Sig @ M.T + S).ravel()])

    p0 = np.concatenate([np.eye(3).ravel(), np.zeros(9)])
    sol = solve_ivp(rhs, (0.0, tau_max), p0, dense_output=True,
                    rtol=1e-12, atol=1e-14, max_step=tau_max / 50)
    assert sol.success

    X1 = x1[:, None, None]
    X2 = x2[None, :, None]
    Yg = y[None, None, :]

    def phi_at(s):
        p = sol.sol(s)
        E = p[:9].reshape(3, 3)
        Sig = p[9:].reshape(3, 3)
        mx = np.stack(np.broadcast_arrays(
            E[0, 0] * X1 + E[0, 1] * X2 + E[0, 2] * Yg,
            E[1, 0] * X1 + E[1, 1] * X2 + E[1, 2] * Yg), axis=-1)
        Vxx = Sig[:2, :2]
        return _bump_gauss_pair2(mdl, mx,
                                 np.broadcast_to(Vxx, mx.shape[:-1] + (2, 2)))

    n_s = max(2, 2 * int(np.ceil(tau_max / 2e-3)))
    ss = np.linspace(0.0, tau_max, n_s + 1)
    integ = 0.0
    for i, s in enumerate(ss):
        wgt = 1.0 if i in (0, n_s) else (4.0 if i % 2 == 1 else 2.0)
        integ = integ + wgt * np.exp(-mdl.gamma * s) \
            * phi_at(s)
    integ = integ * (ss[1] - ss[0]) / 3.0
    return integ + np.exp(-mdl.gamma * tau_max) * phi_at(tau_max)


# MC anchors: kernel points (x1, x2, y0) and the two rollout priors
# (isotropic Gaussian, balanced two-branch mixture)
_MC_POINTS = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, -1.0, 0.5))
_MC_MIXTURES = (
    ("N((0,0), I)", (1.0,), ((0.0, 0.0),), ((1.0, 1.0),)),
    ("0.5 N((0,+1), 0.25^2 I) + 0.5 N((0,-1), 0.25^2 I)",
     (0.5, 0.5), ((0.0, 1.0), (0.0, -1.0)),
     ((0.0625, 0.0625), (0.0625, 0.0625))),
    # transfer beliefs of M2
    ("N((0,+1), 0.0625 I) [transfer]", (1.0,), ((0.0, 1.0),),
     ((0.0625, 0.0625),)),
    ("N((0,-1), 0.0625 I) [transfer]", (1.0,), ((0.0, -1.0),),
     ((0.0625, 0.0625),)),
)


def _mc_cost(mdl: Model, X0, y0, n_steps, gen, dev):
    """Per-path discounted cost of the carousel triple by Euler--Maruyama
    with shared dW from starts X0 (n_paths, 2); running cost at the left
    endpoint; the cost is dhgm_common.carousel_g."""
    n_paths = X0.shape[0]
    dt = mdl.T / n_steps
    sq = np.sqrt(dt)
    X = X0.clone()
    Y = torch.full((n_paths,), float(y0), device=dev)
    cost = torch.zeros(n_paths, device=dev)

    def g_of(Xc):
        return carousel_g(mdl, Xc)

    for k in range(n_steps):
        disc = float(np.exp(-mdl.gamma * k * dt))
        cost = cost + disc * dt * g_of(X)
        dB = sq * torch.randn(n_paths, 2, generator=gen, device=dev)
        dW = sq * torch.randn(n_paths, generator=gen, device=dev)
        drift = mdl.drift_fn(X)
        Xn = X.clone()
        Xn[:, 0] = X[:, 0] + drift[:, 0] * dt + mdl.sigma1 * dB[:, 0]
        Xn[:, 1] = X[:, 1] + drift[:, 1] * dt + mdl.sigma1 * dB[:, 1] \
            + mdl.sigma12 * dW
        Y = Y + torch.tanh(mdl.h1 * X[:, 0] + mdl.h2 * Y) * dt \
            + mdl.sigma2 * dW
        X = Xn
    cost = cost + float(np.exp(-mdl.gamma * mdl.T)) * g_of(X)
    return cost


def mc_check(mdl: Model, interp: KInterp3, dev, n_paths=400_000,
             n_steps=None):
    """Physical-measure MC vs the kernel via _mc_row (never asserted):
    point anchors read the kernel directly, mixture anchors pair through
    reference_value_m1.  n_steps defaults to round(2000 T)."""
    if n_steps is None:
        n_steps = int(round(2000 * mdl.T))
    gen = torch.Generator(device=dev)
    gen.manual_seed(1234)
    rows = []
    for (x1_0, x2_0, y0) in _MC_POINTS:
        X0 = torch.stack(
            [torch.full((n_paths,), float(x1_0), device=dev),
             torch.full((n_paths,), float(x2_0), device=dev)], dim=1)
        cost = _mc_cost(mdl, X0, y0, n_steps, gen, dev)
        kern = float(interp(np.array([x1_0]), np.array([x2_0]),
                            np.array([y0]), np.array([0.0]))[0])
        rows.append(_mc_row("m1", f"point ({x1_0}, {x2_0}; y0={y0})",
                            cost, kern))
    for (name, rr, mm, vv) in _MC_MIXTURES:
        r_ = np.array([list(rr)])
        m_ = np.array([list(mm)])
        v_ = np.array([list(vv)])
        kern = reference_value_m1(interp, r_, m_, v_, np.zeros(1),
                                  np.zeros(1))[0]
        comp = torch.multinomial(torch.tensor(list(rr), device=dev),
                                 n_paths, replacement=True,
                                 generator=gen)
        mmt = torch.tensor(mm, device=dev)[comp]
        vvt = torch.tensor(vv, device=dev)[comp]
        X0 = mmt + vvt.sqrt() * torch.randn(n_paths, 2, generator=gen,
                                            device=dev)
        cost = _mc_cost(mdl, X0, 0.0, n_steps, gen, dev)
        rows.append(_mc_row("m1", f"mixture {name}", cost, kern))
    return rows


def geometry_mc(mdl: Model, dev, n_paths=200_000, n_steps=None, seed=7):
    """Geometry sanity check: simulate the signal from both rollout
    anchors and report the ring radius mean/sd at T, branch bimodality of
    X_2 in the slab |x1| < 0.25, and fold-crossing counts.  n_steps
    defaults to round(2000 T)."""
    if n_steps is None:
        n_steps = int(round(2000 * mdl.T))
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    out = {}
    for name, X0 in (("a0", torch.randn(n_paths, 2, generator=gen,
                                        device=dev)),
                     ("a1", None)):
        if X0 is None:
            comp = (torch.rand(n_paths, generator=gen, device=dev)
                    < 0.5)
            sign = 1.0 - 2.0 * comp.double()
            X0 = torch.stack([torch.zeros(n_paths, device=dev),
                              sign], dim=1) \
                + 0.25 * torch.randn(n_paths, 2, generator=gen,
                                     device=dev)
        dt = mdl.T / n_steps
        sq = np.sqrt(dt)
        X = X0.clone()
        crossings = torch.zeros(n_paths, device=dev)
        prev_sign = torch.sign(X[:, 1])
        for k in range(n_steps):
            dB = sq * torch.randn(n_paths, 2, generator=gen, device=dev)
            dW = sq * torch.randn(n_paths, generator=gen, device=dev)
            drift = mdl.drift_fn(X)
            X = X + drift * dt + mdl.sigma1 * dB
            X[:, 1] = X[:, 1] + mdl.sigma12 * dW
            snow = torch.sign(X[:, 1])
            near_fold = X[:, 0].abs() > 0.5
            crossings = crossings + ((snow != prev_sign)
                                     & near_fold).double()
            prev_sign = snow
        rad = X.norm(dim=1)
        # slab mass within 0.5 of either branch vs near the center
        slab = X[:, 0].abs() < 0.25
        x2s = X[slab, 1]
        out[name] = {
            "radial_mean_T": float(rad.mean().item()),
            "radial_sd_T": float(rad.std().item()),
            "slab_frac_near_branches":
                float(((x2s.abs() - 1.0).abs() < 0.5).double()
                      .mean().item()),
            "slab_frac_center": float((x2s.abs() < 0.35).double()
                                      .mean().item()),
            "fold_crossings_per_path": float(crossings.mean().item()),
        }
        print(f"  [m1 geom {name}] radius {out[name]['radial_mean_T']:.3f}"
              f" +- {out[name]['radial_sd_T']:.3f}; branch-slab mass "
              f"{out[name]['slab_frac_near_branches']:.3f} vs center "
              f"{out[name]['slab_frac_center']:.3f}; fold crossings "
              f"{out[name]['fold_crossings_per_path']:.2f}")
    return out


def _stats(dv, vref):
    sc = float(np.abs(vref).mean())
    a = np.abs(dv)
    return {"mean_rel": float(a.mean() / sc),
            "q95_rel": float(np.quantile(a, 0.95) / sc),
            "max_rel": float(a.max() / sc),
            "max_pointwise_rel": float(
                (a / np.maximum(np.abs(vref), 1e-300)).max())}


def save_m1(path, interp, mdl, cfg, info):
    from dhgm_b1_reference import atomic_savez
    atomic_savez(path, x1=interp.x1, x2=interp.x2, y=interp.y,
                 taus=interp.taus, a=interp.A.astype(np.float32), T=mdl.T,
                 gamma=mdl.gamma, **kernel_stamp(mdl, cfg, info))


def main():
    from dhgm_b1_reference import solve_kernel
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--quick", action="store_true",
                    help="coarse grid (121x121x87), n_keep 25, small MC")
    ap.add_argument("--n-keep", type=int, default=None,
                    help="uniform tau spacing T/n_keep (default "
                         "M1Config.n_keep)")
    ap.add_argument("--n-val", type=int, default=16384)
    ap.add_argument("--skip-mc", action="store_true")
    ap.add_argument("--skip-anchor", action="store_true")
    ap.add_argument("--out-prefix", default="results_m1/m1")
    ap.add_argument("--eval-mean-hi", type=float, default=None,
                    help="override the validation measure's mean range "
                         "(default: the collocation measure "
                         "dhgm_common.collocation_scfg, which contains the "
                         "evaluation measure)")
    args = ap.parse_args()

    t_all = time.time()
    mdl = Model(benchmark="M1")
    cfg = M1Config(device=args.device)
    if args.quick:
        cfg = dataclasses.replace(cfg, n_x=121, n_y=87, n_keep=25)
    if args.n_keep is not None:
        cfg = dataclasses.replace(cfg, n_keep=args.n_keep)
    scfg = validation_scfg("M1", args.eval_mean_hi)
    check_domain_coverage(cfg.x_max, scfg, "m1 config", "M1")
    report = {"config": dataclasses.asdict(cfg), "cost_regime": COST_REGIME,
              "scheme": REFERENCE_SCHEME,
              "model": dataclasses.asdict(mdl),
              "validation_measure": scfg_record(scfg),
              "scoring_measure": scfg_record(eval_scfg("M1"))}
    dev = torch.device(args.device) if args.device else torch.device("cpu")
    box = (6.0, 10.0)

    # ---- leg 1: linear-drift swap vs the 3-d closed form, at the grid
    # pair (2h, h) (Richardson on the 2h nodes): the (h, h/2) pair would
    # add an hour of h/2 solve for a check whose error is ~16x smaller
    if not args.skip_anchor:
        print("[m1] linear-swap anchor solves (2h, h) ...", flush=True)
        cfg_a = dataclasses.replace(_coarsen3(cfg), linear_model_anchor=True,
                                    richardson=True)
        _, info_a = solve_kernel(M1FD, mdl, cfg_a, verbose=False,
                                 store_dtype=np.float32)
        fd_a = M1FD(mdl, dataclasses.replace(cfg_a, richardson=False))
        x1 = fd_a.x1.cpu().numpy()
        y = fd_a.y.cpu().numpy()
        del fd_a
        ex = m1_linear_closed_form(mdl, mdl.T, x1, x1, y)
        sel = np.ix_(np.abs(x1) <= box[0], np.abs(x1) <= box[0],
                     np.abs(y) <= box[1])
        R_T = (4.0 * info_a["_A_h2"][-1].astype(np.float64)
               - info_a["_A_h"][-1]) / 3.0
        rows = {"grids": [f"{cfg_a.n_x}^2x{cfg_a.n_y}",
                          f"{cfg.n_x}^2x{cfg.n_y}"]}
        for nm, F in (("plain_2h", info_a["_A_h"][-1]),
                      ("plain_h", info_a["_A_h2"][-1]),
                      ("richardson_2h_h", R_T)):
            err = np.abs(F.astype(np.float64) - ex)
            rows[nm] = {"max_abs_err": float(err.max()),
                        "mean_abs_err": float(err.mean()),
                        "box_max_abs_err": float(err[sel].max()),
                        "box_mean_abs_err": float(err[sel].mean())}
        rows["box"] = list(box)
        rows["box_E_abs_exact"] = float(np.abs(ex[sel]).mean())
        # summary keys: the Richardson (2h, h) full-grid errors
        rows["max_abs_err"] = rows["richardson_2h_h"]["max_abs_err"]
        rows["mean_abs_err"] = rows["richardson_2h_h"]["mean_abs_err"]
        report["anchor_linear_swap"] = rows
        print(f"  [m1 anchor] box max|err| plain 2h "
              f"{rows['plain_2h']['box_max_abs_err']:.2e}, h "
              f"{rows['plain_h']['box_max_abs_err']:.2e}, Richardson "
              f"(2h, h) {rows['richardson_2h_h']['box_max_abs_err']:.2e} "
              f"(box E|a| {rows['box_E_abs_exact']:.3f})", flush=True)
        del info_a, ex, R_T

    # ---- production solve: Richardson of h and h/2 ----
    print(f"[m1] production solves ({cfg.n_x}^2x{cfg.n_y} and "
          f"{2 * cfg.n_x - 1}^2x{2 * cfg.n_y - 1}) ...", flush=True)
    interp, info = solve_kernel(M1FD, mdl, cfg, verbose=True,
                                store_dtype=np.float32)
    A_h, A_h2 = info.pop("_A_h"), info.pop("_A_h2")
    report["solve"] = info
    report["n_steps"] = info["n_steps_h"]
    print(f"  [m1] steps h {info['n_steps_h']} ({info['wall_s_h']:.0f}s), "
          f"h/2 {info['n_steps_h2']} ({info['wall_s_h2']:.0f}s); "
          f"max|a_h - a_h/2| {info['max_abs_h_minus_h2']:.3e}", flush=True)
    path = args.out_prefix + "_reference.npz"
    save_m1(path, interp, mdl, cfg, info)        # early: guard against
    print(f"[m1] saved {path}", flush=True)      # a late validation crash

    # ---- step-consistency probe (plain h slices) ----
    fd = M1FD(mdl, dataclasses.replace(cfg, richardson=False))
    ih = KInterp3(interp.x1, interp.x2, interp.y, interp.taus, A_h,
                  mdl.T)
    report["step_consistency"] = fd.step_consistency_probe(ih)
    for row in report["step_consistency"]:
        print(f"  [m1 pde] tau {row['tau']:.3f}  max {row['max']:.3e}  "
              f"mean {row['mean']:.3e}")

    # ---- leg 2: three-grid convergence, tau and interpolation legs on
    # the validation stream (seed 123, collocation measure) ----
    rng = np.random.default_rng(123)
    r, m, v, y_, t_ = sample_mixtures2(rng, args.n_val, scfg, mdl.T)
    if dev.type == "cuda":
        def P(it, *a):
            return reference_value_m1_torch(it, *a, dev)
        k = min(256, args.n_val)
        report["pairing_gpu_vs_numpy_max"] = float(np.abs(
            P(interp, r[:k], m[:k], v[:k], y_[:k], t_[:k])
            - reference_value_m1(interp, r[:k], m[:k], v[:k], y_[:k],
                                 t_[:k])).max())
    else:
        P = reference_value_m1
    V_R = P(interp, r, m, v, y_, t_)
    print("[m1] 2h solve ...", flush=True)
    A_2h = M1FD(mdl, _coarsen3(cfg)).march(verbose=False,
                                           dtype=np.float32)
    taus = interp.taus
    s2 = (slice(None), slice(None, None, 2), slice(None, None, 2),
          slice(None, None, 2))

    def on2h(A):
        return KInterp3(interp.x1[::2], interp.x2[::2], interp.y[::2],
                        taus, A, mdl.T)

    V2 = {"2h": P(on2h(A_2h), r, m, v, y_, t_),
          "h": P(on2h(A_h[s2]), r, m, v, y_, t_),
          "h2": P(on2h(A_h2[s2]), r, m, v, y_, t_)}
    V_h = P(ih, r, m, v, y_, t_)
    d1 = np.abs(V2["2h"] - V2["h"]).mean()
    d2 = np.abs(V2["h"] - V2["h2"]).mean()
    R_cp = (4 * V2["h"] - V2["2h"]) / 3
    R_pf = (4 * V2["h2"] - V2["h"]) / 3
    conv = {"E_abs_V": float(np.abs(V_R).mean()),
            "observed_order": float(np.log2(d1 / d2)),
            "h_minus_h2": _stats(V2["h"] - V2["h2"], V_R),
            "h2_error_estimate": _stats((V2["h"] - V2["h2"]) / 3, V_R),
            "richardson_2h_h_minus_h_h2": _stats(R_cp - R_pf, V_R),
            "richardson_error_estimate": _stats((R_cp - R_pf) / 15, V_R),
            "interp_h_error_estimate": _stats((V_h - V2["h"]) / 15, V_R)}
    sub = KInterp3(interp.x1, interp.x2, interp.y, taus[::2],
                   interp.A[::2], mdl.T)
    dv_tau = P(sub, r, m, v, y_, t_) - V_R
    conv["tau_half_nodes"] = _stats(dv_tau, V_R)
    conv["tau_error_estimate"] = _stats(dv_tau / 7, V_R)
    # change of the Richardson reference under grid-pair halving,
    # absolute units
    conv["half_grid_mean_abs_dV"] = float(np.abs(R_cp - R_pf).mean())
    conv["half_grid_max_abs_dV"] = float(np.abs(R_cp - R_pf).max())
    conv["half_grid_note"] = ("|R(2h,h) - R(h,h/2)| on the validation "
                              "stream (collocation measure): change of the "
                              "Richardson reference under grid-pair halving")
    # domain truncation: 2h solve on a 1.5x wider domain, equal mesh widths
    cfg_w = widen_cfg(_coarsen3(cfg))
    fdw = M1FD(mdl, cfg_w)
    A_w = fdw.march(verbose=False, dtype=np.float32)
    V_w = P(KInterp3(fdw.x1.cpu().numpy(), fdw.x2.cpu().numpy(),
                     fdw.y.cpu().numpy(), taus, A_w, mdl.T),
            r, m, v, y_, t_)
    del fdw, A_w
    conv["domain_truncation"] = {
        "wide_config": dataclasses.asdict(cfg_w),
        "grid_2h_minus_wide_2h": _stats(V2["2h"] - V_w, V_R)}
    report["convergence"] = conv
    print(f"  [m1 truncation] x_max {cfg.x_max:g}, y_max {cfg.y_max:g} vs "
          f"{cfg_w.x_max:g}, {cfg_w.y_max:g} (2h): mean "
          f"{conv['domain_truncation']['grid_2h_minus_wide_2h']['mean_rel']:.1e}"
          f" max "
          f"{conv['domain_truncation']['grid_2h_minus_wide_2h']['max_rel']:.1e}",
          flush=True)
    print(f"  [m1 conv] order {conv['observed_order']:.3f}; h/2 err est "
          f"mean {conv['h2_error_estimate']['mean_rel']:.1e}; Richardson "
          f"err est mean {conv['richardson_error_estimate']['mean_rel']:.1e}"
          f" max {conv['richardson_error_estimate']['max_rel']:.1e}; tau "
          f"err est max {conv['tau_error_estimate']['max_rel']:.1e}; "
          f"interp err est max "
          f"{conv['interp_h_error_estimate']['max_rel']:.1e} (E|V| "
          f"{conv['E_abs_V']:.4f})", flush=True)
    del A_h, A_h2, A_2h, ih, sub

    # ---- factorized-vs-direct pairing agreement (16 rows) ----
    v_slow = reference_value_m1_slow(interp, r[:16], m[:16], v[:16],
                                     y_[:16], t_[:16])
    report["pairing_agreement_max"] = float(np.abs(v_slow - V_R[:16]).max())
    print(f"  [m1 pair] factorized vs direct max|d| "
          f"{report['pairing_agreement_max']:.3e}")

    # ---- closed-loop / transfer beliefs ----
    report["named_values"] = {
        name: float(P(interp, np.array([list(rr)]), np.array([list(mm)]),
                      np.array([list(vv)]), np.zeros(1), np.zeros(1))[0])
        for name, rr, mm, vv in _MC_MIXTURES}

    # ---- geometry sanity ----
    report["geometry_mc"] = geometry_mc(
        mdl, dev, n_paths=50_000 if args.quick else 200_000)

    # ---- leg 3: physical-measure MC ----
    if not args.skip_mc:
        np_ = 100_000 if args.quick else 400_000
        report["mc"] = mc_check(mdl, interp, dev, np_)

    report["wall_s_total"] = time.time() - t_all
    with open(args.out_prefix + "_validation.json", "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"[m1] saved {path} + validation json "
          f"({report['wall_s_total']:.0f}s)")


if __name__ == "__main__":
    main()
