r"""
Kernel (backward Kolmogorov) reference for benchmark B1.

B1 is uncontrolled, so the value is linear in the belief,

    V(pi, y, t) = <a(T - t, ., y), pi>,

where a(tau, x, y) is the discounted expected cost of the joint (X, Y)
diffusion started at (x, y):

    d_tau a = L a - gamma a + fbar,     a(0, x, y) = gbar(x, y),
    L = b1(x) d_x + tanh(h1 x + h2 y) d_y
        + (sigma1^2 + sigma12^2)/2 d_xx + sigma12 sigma2 d_xy
        + sigma2^2/2 d_yy,
    b1(x) = b_amp mu tanh(mu x)     (b_amp = 1/3, mu = 1),
    gbar(x, y) = fbar(x, y) = bump_B [x^2 + (1 - e^{-y^2/2 wy^2})],

the B cost of dhgm_common (bump_cost_derivs + obs_cost_derivs), over the
horizon T = Model(benchmark="B1").T (3; cost regime 5, bump_B = 1).  The
coefficients are C^infty_b; the quadratic x-cost is
covered by the theory for weight exponent > 2 + n/2.  No filter structure
is used, so this references the non-Gaussian (bimodal) Zakai flow
independently.  Mixture beliefs are paired per component, <a, pi> =
sum_i r_i E_{N(m_i, v_i)}[a(tau, X, y)], by dense quadrature against a
4-point-Lagrange interpolant of the stored kernel.

Scheme (shared with A1; M1 uses the same pattern in three axes):
centred second-order differences with one quadratic-extrapolation ghost
layer per edge, explicit Heun in tau under the worst-case CFL bound
(CFL 0.3).  The kernel is stored at fixed tau nodes (kernel_tau_nodes:
uniform T/n_keep, with the initial layer [0, tau_fine] stored fine_factor
times denser, where the cost's curvature decays fastest), each reached
exactly by an integer number of Heun substeps.  The stored kernel is the
Richardson extrapolation (4 a_{h/2} - a_h)/3 of the solves on the
production grid h and on its refinement h/2 (n -> 2n - 1 nodes, the
coarse nodes a subset), restricted to the production nodes
(solve_kernel).  The second-order expansion behind it is verified by the
three-grid check of the validation (observed order 2 between h, h/2 and
2h, Richardson values from (2h, h) and (h, h/2) agreeing).

Every payload carries a stamp (cost_regime, the Model fields, the
scheme); load_b1 refuses payloads whose cost regime differs from
dhgm_common.COST_REGIME (e.g. the regime-4, T = 1 kernels) and, given a
Model, payloads whose kernel-relevant fields differ from it.

Validation (shared pattern with A1):
  1. Linear-drift swap: both drifts replaced by the affine G1 model,
     keeping the cost; the pair is then Gaussian and each separable cost
     part pairs with its marginal in closed form.  Not stencil-exact: a
     small discretisation error is expected and reported, on the full
     grid and on the evaluation box |x| <= 8, |y| <= 10.
  2. Three-grid convergence (2h, h, h/2) and the Richardson agreement on
     16,384 mixtures (seed 123) of the validation measure
     validation_scfg(benchmark), the collocation measure (component means
     U[-4, 4] on B, U[-3, 3] on A and M, U[-2, 2] on G; sds U[0.2, 2];
     the stored A1 kernel was validated on means U[-4, 4], which
     contains its current measure), which
     contains the evaluation measure the nets are scored on (eval_scfg,
     means U[-2, 2]) and is the measure the supervised floors are fitted
     on; plus tau-node subsampling, interpolation and domain-truncation
     (1.5x wider domain at equal mesh widths) legs.
  3. Physical-measure Monte Carlo from point anchors and the closed-loop
     and transfer initial beliefs.

Usage:
    python3 dhgm_b1_reference.py --device cuda:0          # solve+validate+save
    python3 dhgm_b1_reference.py --device cuda:0 --revalidate   # validate
                                          # the stored kernel, keep it
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time

import numpy as np
import torch

from dhgm_common import (COST_REGIME, Model, bump_cost_derivs,
                         obs_cost_derivs)

torch.set_default_dtype(torch.float64)

# scheme tag written into every kernel payload (B1, A1, M1)
REFERENCE_SCHEME = "heun-cfl0.3+richardson(h,h/2)"

def _measure(helper, benchmark, mean_hi, overrides):
    import dhgm_common as dc
    fn = getattr(dc, helper, None)
    if fn is None:
        raise RuntimeError(
            f"dhgm_common.{helper}(benchmark) is missing: the collocation "
            "and evaluation measures are separate since October 2026 "
            "(evaluation means U[-2, 2]; collocation U[-4, 4] on B, "
            "U[-3, 3] on A/M, U[-2, 2] on G); refusing to fall back to a "
            "default")
    if mean_hi is not None:
        overrides.update(mean_lo=-float(mean_hi), mean_hi=float(mean_hi))
    return fn(benchmark, **overrides)


def eval_scfg(benchmark, mean_hi=None, **overrides):
    """The held-out EVALUATION measure of `benchmark` on which every
    scored accuracy is measured (dhgm_compare*.py):
    dhgm_common.evaluation_scfg(benchmark, **overrides), the collocation
    measure with the component means narrowed to U[-2, 2]
    (EVAL_MEAN_HALFWIDTH, every benchmark).  Fails loudly if the helper is
    missing.  mean_hi overrides the mean range."""
    return _measure("evaluation_scfg", benchmark, mean_hi, overrides)


def validation_scfg(benchmark, mean_hi=None, **overrides):
    """The measure a kernel reference is VALIDATED on (domain coverage,
    three-grid/Richardson agreement): the benchmark's collocation measure
    dhgm_common.collocation_scfg(benchmark, **overrides) (means U[-4, 4]
    on B, U[-3, 3] on A and M, U[-2, 2] on G).  It is the widest measure the reference is
    queried on (the supervised floors are fitted on it) and contains the
    evaluation measure eval_scfg(benchmark).  mean_hi overrides the mean
    range (recorded in the validation JSONs)."""
    return _measure("collocation_scfg", benchmark, mean_hi, overrides)


def scfg_record(scfg):
    """JSON-able record of a SamplerConfig."""
    return dataclasses.asdict(scfg)


# Coverage margin, in component sds past the measure's extreme mean, that a
# kernel's x-domain must have (check_domain_coverage; checked against the
# collocation measure by the validations and the floors, against the
# evaluation measure by the scoring scripts).  Studies on the
# means-U[-4, 4] measure (B's collocation measure; it contains every
# other family's; sds <= 2; max relative change of
# the pairing against a much wider domain): B's cost grows like x^2, so
# the edge clamp bites hard (x_max 12 = 4 + 4 sd: 3e-5; 14 = 4 + 5 sd:
# 2e-7; 16: 5e-10).  A's cost is bounded but its inward drift brings far
# starts back to the wells within T = 5 (x_max 12: 3e-7; 14: 1e-9).  M's
# kernel is flat far out (x_max 12 = 4 + 4 sd: 9e-10).
COVERAGE_NSD = {"B": 5.0, "A": 5.0, "default": 4.0}


def check_domain_coverage(x_max, scfg, path="kernel", benchmark="B1",
                          n_sd=None):
    """Refuse a kernel whose x-domain [-x_max, x_max] does not reach
    n_sd component sds past the measure's extreme mean (mean_hi + n_sd
    sd_hi; n_sd from COVERAGE_NSD by benchmark family): the pairing clamps
    quadrature nodes beyond the grid to its edge."""
    if n_sd is None:
        n_sd = COVERAGE_NSD.get(str(benchmark)[0], COVERAGE_NSD["default"])
    need = max(abs(scfg.mean_lo), abs(scfg.mean_hi)) + n_sd * scfg.sd_hi
    if float(x_max) + 1e-9 < need:
        raise ValueError(
            f"{path}: kernel x-domain [-{x_max:g}, {x_max:g}] does not cover "
            f"the belief measure (means up to {scfg.mean_hi:g}, sds up "
            f"to {scfg.sd_hi:g}: need x_max >= {need:g}); rebuild the "
            f"kernel on the wider domain")


# Model fields a kernel reference may depend on (B, A and M families; the
# union); the control-only fields (kappa_u, box, gains, sensing channel)
# are not read, so a B2/A2/M2 Model may be checked against its B1/A1/M1
# kernel.  A payload is checked on kernel_fields(benchmark), which drops
# the fields of FAMILY_KERNEL_FIELDS that its family does not read.
KERNEL_FIELDS = ("sigma1", "sigma12", "sigma2", "h1", "h2", "theta",
                 "kappa", "T", "gamma", "mu_b", "b_amp", "mu_a", "x_star",
                 "bump_G", "bump_asym", "bump_G_M", "bump_B", "bump_w",
                 "bump_wy")

# Fields of KERNEL_FIELDS read by some benchmark families only (first
# letter of the benchmark): payloads of the other families are not
# checked on them.  b_amp scales the B drift alone; its default moved
# 1 -> 1/3 in October 2026, which leaves the A1 and M1 kernels
# (and the A2/M2 fully observed solves) valid while every B payload is
# still checked on it.  Every other field is checked for every family.
FAMILY_KERNEL_FIELDS = {"b_amp": ("B",)}


def kernel_fields(benchmark):
    """The KERNEL_FIELDS a kernel payload of `benchmark` (a name; only
    its family letter matters) is checked on."""
    fam = str(benchmark)[0]
    return tuple(k for k in KERNEL_FIELDS
                 if fam in FAMILY_KERNEL_FIELDS.get(k, (fam,)))


# Model fields added after some payloads were built, with the value those
# payloads implicitly used (a payload without the key was built with it).
LEGACY_FIELD_DEFAULTS = {"b_amp": 1.0}


@dataclasses.dataclass
class B1Config:
    # The B collocation measure has component means U[-4, 4] (sds up to
    # 2), so x covers [-16, 16] = mean_hi + 6
    # sd_hi (check_domain_coverage needs 5 on B: x^2 cost; the evaluation
    # measure, means U[-2, 2], is inside it); y reaches ~4.8 observation
    # sd.  Domain study (T = 3, b_amp = 1/3; plain solves at h = 0.1 on
    # 16,384 beliefs of the collocation measure, against [-24, 24] x
    # [-16, 16]):
    # x_max 12 changes the pairing by 2e-7 mean / 3e-5 max relative, 14
    # by 9e-10 / 2e-7, 16 by 2e-12 / 5e-10, 20 by 1e-14; y_max 10 (at
    # x_max 16) by 1e-11 / 5e-8.  A1 uses the same domain (A1Config).
    x_max: float = 16.0
    y_max: float = 12.0
    n_x: int = 641                # h_x = 0.05 (h/2 solve: 1281)
    n_y: int = 345                # h_y = 0.07 (h/2 solve: 689)
    cfl: float = 0.30
    # stored tau nodes: uniform T/n_keep (0.025 at T = 3), the initial
    # layer [0, tau_fine] fine_factor times denser (kernel_tau_nodes):
    # 201 slices at T = 3 (B1), 281 at T = 5 (A1)
    n_keep: int = 120
    tau_fine: float = 0.5
    fine_factor: int = 5
    # store the Richardson extrapolation of the h and h/2 solves
    richardson: bool = True
    device: str = "cuda:0"
    # validation leg 1: both drifts affine (G1 model), cost kept
    linear_model_anchor: bool = False


def refine(cfg, fac: int = 2):
    """The config on the grid h/fac (n -> fac (n - 1) + 1 nodes per axis,
    so every production node is a refined node); tau nodes unchanged."""
    kw = {k: fac * (getattr(cfg, k) - 1) + 1
          for k in ("n_x", "n_y") if hasattr(cfg, k)}
    return dataclasses.replace(cfg, richardson=False, **kw)


def coarsen_cfg(cfg, fac: int = 2):
    """The config on the grid fac h (n -> (n - 1)/fac + 1)."""
    kw = {}
    for k in ("n_x", "n_y"):
        n = getattr(cfg, k)
        assert (n - 1) % fac == 0, (k, n, fac)
        kw[k] = (n - 1) // fac + 1
    return dataclasses.replace(cfg, richardson=False, **kw)


def widen_cfg(cfg, fac: float = 1.5):
    """The config on a domain ~fac times wider in every axis at the SAME
    mesh widths (domain-truncation leg; the half-widths are rounded to a
    whole number of cells).  Works for B1Config/A1Config (x, y) and
    M1Config (x shared by x_1, x_2; y)."""
    kw = {}
    for half, n in (("x_max", "n_x"), ("y_max", "n_y")):
        h = 2.0 * getattr(cfg, half) / (getattr(cfg, n) - 1)
        k = int(round(fac * getattr(cfg, half) / h))
        kw[half] = k * h
        kw[n] = 2 * k + 1
    return dataclasses.replace(cfg, richardson=False, **kw)


def kernel_tau_nodes(T, n_keep, tau_fine=0.0, fine_factor=1):
    """Stored tau nodes on [0, T]: spacing T/n_keep, refined by
    fine_factor on [0, tau_fine] (tau_fine rounded to a multiple of
    T/n_keep).  The interpolants (quadratic Lagrange on the bracketing
    nodes) accept non-uniform nodes."""
    d = T / n_keep
    k_f = int(round(tau_fine / d)) if fine_factor > 1 else 0
    k_f = min(max(k_f, 0), n_keep)
    t_f = k_f * d
    fine = np.linspace(0.0, t_f, k_f * fine_factor + 1)
    rest = np.linspace(t_f, T, n_keep - k_f + 1)
    return np.concatenate([fine, rest[1:]]) if k_f else rest


def _pad(W, dim):
    """One quadratic-extrapolation ghost layer at each edge of `dim`."""
    if dim == 0:
        g_lo = 3 * W[:1] - 3 * W[1:2] + W[2:3]
        g_hi = 3 * W[-1:] - 3 * W[-2:-1] + W[-3:-2]
        return torch.cat([g_lo, W, g_hi], dim=0)
    g_lo = 3 * W[:, :1] - 3 * W[:, 1:2] + W[:, 2:3]
    g_hi = 3 * W[:, -1:] - 3 * W[:, -2:-1] + W[:, -3:-2]
    return torch.cat([g_lo, W, g_hi], dim=1)


class KernelHeun:
    """Explicit Heun march of d_tau a = rhs(a) through fixed tau nodes
    (shared by the B1, A1 and M1 solvers).  Subclasses set self.mdl,
    self.cfg, self.gbar, self.dt_cfl and implement _rhs and _interp."""

    tag = "kernel"

    def _setup_time(self, bound):
        md, cfg = self.mdl, self.cfg
        self.dt_cfl = cfg.cfl / bound
        self.tau_nodes = kernel_tau_nodes(md.T, cfg.n_keep, cfg.tau_fine,
                                          cfg.fine_factor)
        self.n_sub = [max(1, int(np.ceil((b - a) / self.dt_cfl - 1e-9)))
                      for a, b in zip(self.tau_nodes[:-1],
                                      self.tau_nodes[1:])]
        self.n_steps = int(sum(self.n_sub))
        self.dt = float(md.T / self.n_steps)       # mean step (reporting)

    def march(self, stride: int = 1, verbose: bool = True,
              dtype=np.float64):
        """Solve; returns the stored slices (n_tau, ...) on the grid
        subsampled by `stride` along every space axis."""
        a = self.gbar.clone()
        sl = (slice(None, None, stride),) * a.ndim

        def keep(z):
            return z[sl].detach().cpu().numpy().astype(dtype)

        slices = [keep(a)]
        t0 = time.time()
        nk = len(self.n_sub)
        for k, (ta, tb) in enumerate(zip(self.tau_nodes[:-1],
                                         self.tau_nodes[1:])):
            dt = (tb - ta) / self.n_sub[k]
            for _ in range(self.n_sub[k]):
                F1 = self._rhs(a)
                F2 = self._rhs(a + dt * F1)
                a = a + 0.5 * dt * (F1 + F2)
            slices.append(keep(a))
            if verbose and (k + 1) % max(1, nk // 10) == 0:
                print(f"  [{self.tag}] tau {tb:.3f} ({k + 1}/{nk} nodes)  "
                      f"max|a| {a.abs().max().item():.3f}  "
                      f"[{time.time() - t0:.0f}s]", flush=True)
        self.final = a
        self.wall_s = time.time() - t0
        return np.stack(slices)

    def solve(self, verbose: bool = True):
        """Single-grid solve (no extrapolation) as an interpolant."""
        return self._interp(self.march(verbose=verbose).astype(np.float32),
                            1)


class B1FD(KernelHeun):
    tag = "b1"
    BENCHMARKS = ("B1", "G1")     # A1FD overrides with its own family

    def __init__(self, mdl: Model, cfg: B1Config):
        assert mdl.benchmark in self.BENCHMARKS, mdl.benchmark
        self.mdl, self.cfg = mdl, cfg
        self.dev = torch.device(cfg.device) if cfg.device \
            else torch.device("cpu")
        d = self.dev
        self.x = torch.linspace(-cfg.x_max, cfg.x_max, cfg.n_x, device=d)
        self.y = torch.linspace(-cfg.y_max, cfg.y_max, cfg.n_y, device=d)
        self.hx = float((self.x[1] - self.x[0]).item())
        self.hy = float((self.y[1] - self.y[0]).item())
        X = self.x[:, None]
        Y = self.y[None, :]
        md = mdl
        if cfg.linear_model_anchor:
            self.b1 = md.theta * X + md.kappa * Y
            self.b2 = md.h1 * X + md.h2 * Y
        else:
            self.b1, self.b2 = self._drifts(X, Y)
        self.axx = 0.5 * md.a_tot()
        self.axy = md.sigma12 * md.sigma2
        self.ayy = 0.5 * md.sigma2 ** 2
        self.fbar, self.gbar = self._costs(X, Y)
        # CFL from the worst-case fields
        b1m = float(self.b1.abs().max().item())
        b2m = float(self.b2.abs().max().item())
        bound = (2 * (self.axx / self.hx ** 2 + self.ayy / self.hy ** 2)
                 + 2 * abs(self.axy) / (self.hx * self.hy)
                 + b1m / self.hx + b2m / self.hy)
        self._setup_time(bound)

    def _drifts(self, X, Y):
        md = self.mdl
        return (md.drift_fn(X) + 0.0 * Y,
                torch.tanh(md.h1 * X + md.h2 * Y))

    def _costs(self, X, Y):
        """(fbar, gbar): cost bump_B x^2 + phi(y) from the dhgm_common
        primitives (f = g); _pad's quadratic ghost layers are exact on the
        unbounded x-part."""
        md = self.mdl
        gb = bump_cost_derivs(md, X)[0] + obs_cost_derivs(md, Y)[0]
        return gb, gb.clone()

    def _rhs(self, a):
        Ax = _pad(a, 0)
        a_x = (Ax[2:] - Ax[:-2]) / (2 * self.hx)
        a_xx = (Ax[2:] - 2 * a + Ax[:-2]) / self.hx ** 2
        Ay = _pad(a, 1)
        a_y = (Ay[:, 2:] - Ay[:, :-2]) / (2 * self.hy)
        a_yy = (Ay[:, 2:] - 2 * a + Ay[:, :-2]) / self.hy ** 2
        Axy = _pad(Ax, 1)
        a_xy = (Axy[2:, 2:] - Axy[2:, :-2] - Axy[:-2, 2:]
                + Axy[:-2, :-2]) / (4 * self.hx * self.hy)
        return (self.b1 * a_x + self.b2 * a_y + self.axx * a_xx
                + self.axy * a_xy + self.ayy * a_yy + self.fbar
                - self.mdl.gamma * a)

    def _interp(self, slices, stride):
        return KInterp(self.x.cpu().numpy()[::stride],
                       self.y.cpu().numpy()[::stride],
                       self.tau_nodes, slices, self.mdl.T)

    def anchor_error(self, box=None):
        """(max, mean) |error| of the linear-swap solve against
        b1_linear_closed_form at tau = T, on the full grid or on the box
        |x| <= box[0], |y| <= box[1]."""
        assert self.cfg.linear_model_anchor
        return _anchor_err(self.final.cpu().numpy(),
                           self.x.cpu().numpy(), self.y.cpu().numpy(),
                           lambda X, Y: b1_linear_closed_form(
                               self.mdl, [self.mdl.T], X, Y)[0], box)


def _anchor_err(final, x, y, exact_fn, box=None):
    X, Y = x[:, None], y[None, :]
    err = np.abs(final - exact_fn(X, Y))
    if box is not None:
        err = err[np.ix_(np.abs(x) <= box[0], np.abs(y) <= box[1])]
    return float(err.max()), float(err.mean())


def solve_kernel(fd_cls, mdl, cfg, verbose=True, store_dtype=np.float64):
    """Production kernel: with cfg.richardson, the extrapolation
    (4 a_{h/2} - a_h)/3 of the solves on cfg's grid h and on refine(cfg),
    at the same tau nodes, restricted to the h nodes; otherwise the plain
    solve.  Returns (interpolant with float32 slices, info dict); info
    also carries the plain slices "_A_h", "_A_h2" (store_dtype) for the
    validation.  Works for the 2-d (B1/A1) and 3-d (M1) solvers."""
    fd = fd_cls(mdl, dataclasses.replace(cfg, richardson=False))
    A_h = fd.march(verbose=verbose, dtype=store_dtype)
    info = {"scheme": REFERENCE_SCHEME if cfg.richardson else
            "heun-cfl0.3", "n_steps_h": fd.n_steps, "wall_s_h": fd.wall_s,
            "n_tau": len(fd.tau_nodes)}
    if not cfg.richardson:
        return fd._interp(A_h.astype(np.float32), 1), info
    del fd
    fd2 = fd_cls(mdl, refine(cfg))
    A_h2 = fd2.march(stride=2, verbose=verbose, dtype=store_dtype)
    fd = fd_cls(mdl, dataclasses.replace(cfg, richardson=False))
    assert np.array_equal(fd2.tau_nodes, fd.tau_nodes)
    info.update(n_steps_h2=fd2.n_steps, wall_s_h2=fd2.wall_s)
    del fd2
    if fd.dev.type == "cuda":
        torch.cuda.empty_cache()
    R = (4.0 * A_h2 - A_h) / 3.0
    scale = float(np.abs(R).max())
    d = np.array([float(np.abs(A_h2[k] - A_h[k]).max())
                  for k in range(len(R))])
    info.update(max_abs_h_minus_h2=float(d.max()),
                max_abs_h_minus_h2_rel=float(d.max() / scale))
    out = fd._interp(R.astype(np.float32), 1)
    # the plain grid solves, for the validation's three-grid check
    info["_A_h"], info["_A_h2"] = A_h, A_h2
    return out, info


def kernel_stamp(mdl, cfg, info):
    """npz entries identifying a kernel payload."""
    return {"cost_regime": COST_REGIME,
            "model": json.dumps(dataclasses.asdict(mdl)),
            "scheme": info.get("scheme", REFERENCE_SCHEME),
            "config": json.dumps(dataclasses.asdict(cfg))}


def check_kernel_stamp(z, path, mdl=None, allow_stale=False):
    """Refuse a kernel payload from another cost regime (the regime-4,
    T = 1 kernels carry no stamp) and, given `mdl`, one of another
    benchmark family or whose kernel_fields(mdl.benchmark) differ from
    mdl's (b_amp only on B payloads)."""
    if allow_stale:
        return
    if "cost_regime" not in z.files or int(z["cost_regime"]) != COST_REGIME:
        got = int(z["cost_regime"]) if "cost_regime" in z.files else None
        raise ValueError(
            f"{path}: stale kernel reference (cost_regime {got}, current "
            f"{COST_REGIME}); rebuild it with dhgm_b1_reference.py / "
            f"dhgm_a1_reference.py / dhgm_m1_reference.py")
    if mdl is not None:
        stored = json.loads(str(z["model"]))
        cur = dataclasses.asdict(mdl)
        assert stored["benchmark"][0] == mdl.benchmark[0], \
            (path, stored["benchmark"], mdl.benchmark)
        bad = [k for k in kernel_fields(mdl.benchmark)
               if not np.isclose(float(stored.get(k, LEGACY_FIELD_DEFAULTS
                                                  .get(k))),
                                 float(cur[k]), rtol=1e-12, atol=1e-12)]
        assert not bad, (path, "kernel reference built for other model "
                         "fields: " + ", ".join(
                             f"{k} {stored.get(k, LEGACY_FIELD_DEFAULTS.get(k))}"
                             f" != {cur[k]}" for k in bad))


def atomic_savez(path, **arrays):
    """np.savez to a temp file in the target directory, then os.replace:
    readers never see a partial payload."""
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, f".tmp_{os.getpid()}_{os.path.basename(path)}")
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, path)


def save_kernel(path, interp, mdl, cfg, info, **extra):
    """Write a 2-d kernel payload (x, y, taus, a float32) with its stamp
    (atomically)."""
    atomic_savez(path, x=interp.x, y=interp.y, taus=interp.taus,
                 a=interp.A.astype(np.float32), T=mdl.T, gamma=mdl.gamma,
                 **kernel_stamp(mdl, cfg, info), **extra)


class KInterp:
    """Kernel interpolant a(tau, x, y): 4-point Lagrange in (x, y),
    quadratic Lagrange in tau over the stored slices; vectorised numpy."""

    def __init__(self, x, y, taus, slices, T):
        self.x, self.y = np.asarray(x), np.asarray(y)
        self.taus = np.asarray(taus)
        self.A = np.asarray(slices)          # (n_tau, n_x, n_y)
        self.T = float(T)
        assert len(self.x) >= 4 and len(self.y) >= 4, \
            "KInterp needs at least 4 nodes per space axis"

    def _frac(self, grid, q):
        f = (q - grid[0]) / (grid[1] - grid[0])
        f = np.clip(f, 0.0, len(grid) - 1 - 1e-12)
        i = f.astype(np.int64)
        return i, f - i

    @staticmethod
    def _lag4(s):
        """Lagrange weights of nodes at local coordinates 0..3, at s."""
        return (-(s - 1) * (s - 2) * (s - 3) / 6.0,
                s * (s - 2) * (s - 3) / 2.0,
                -s * (s - 1) * (s - 3) / 2.0,
                s * (s - 1) * (s - 2) / 6.0)

    def _stencil(self, grid, q):
        """Base index and Lagrange weights of q's four-node block: centred
        [i-1, i+2] in the interior, slid inward near an edge, so the rule
        never reads out of bounds and never extrapolates."""
        i, f = self._frac(grid, q)
        i0 = np.clip(i - 1, 0, len(grid) - 4)
        return i0, self._lag4((i - i0) + f)

    def _space_at(self, A, xq, yq, j=None):
        """The single space stencil behind _space and _space_j:
        tensor-product 4-point Lagrange (cubic per axis).  Not bilinear:
        the kernel is smooth, and bilinear's O(h^2) error is one-signed
        on convex profiles, so it would bias every reference value the
        same way."""
        ix, wx = self._stencil(self.x, xq)
        iy, wy = self._stencil(self.y, yq)
        g = (lambda a, b: A[a, b]) if j is None \
            else (lambda a, b: A[j, a, b])
        # one gather at a time: a fancy-indexed (..., 4, 4) block would
        # be 16x the peak temporary at (n, K, 601) queries
        out = 0.0
        for dx in range(4):
            for dy in range(4):
                out = out + wx[dx] * wy[dy] * g(ix + dx, iy + dy)
        return out

    def _space(self, Aj, xq, yq):
        """Space stencil on ONE already-selected tau slice."""
        return self._space_at(Aj, xq, yq)

    def _space_j(self, j, xq, yq):
        """_space with a per-query tau slice index j."""
        return self._space_at(self.A, xq, yq, j)

    def __call__(self, xq, yq, tq):
        tau = np.clip(self.T - np.asarray(tq, dtype=float), 0.0, self.T)
        xq = np.asarray(xq, dtype=float)
        yq = np.asarray(yq, dtype=float)
        # quadratic Lagrange in tau on the bracketing stored nodes
        # (non-uniform node sets allowed)
        ts = self.taus
        j = np.clip(np.searchsorted(ts, tau) - 1, 0, len(ts) - 3)
        t0, t1, t2 = ts[j], ts[j + 1], ts[j + 2]
        L0 = (tau - t1) * (tau - t2) / ((t0 - t1) * (t0 - t2))
        L1 = (tau - t0) * (tau - t2) / ((t1 - t0) * (t1 - t2))
        L2 = (tau - t0) * (tau - t1) / ((t2 - t0) * (t2 - t1))
        # one space evaluation per Lagrange slice over all queries (no
        # per-bin masking)
        return (L0 * self._space_j(j, xq, yq)
                + L1 * self._space_j(j + 1, xq, yq)
                + L2 * self._space_j(j + 2, xq, yq))


# Standardised dense trapezoid pairing rule: the interpolated kernel is
# only C^0 across cells, so no quadrature is spectral against it and a
# low-order Gauss--Hermite rule leaves large outliers at wide components.
_TZ_X = np.linspace(-9.0, 9.0, 601)
_TZ_W = (_TZ_X[1] - _TZ_X[0]) * np.exp(-0.5 * _TZ_X ** 2) \
    / np.sqrt(2.0 * np.pi)


def reference_value_b1(interp: KInterp, r, m, v, y, t):
    """V(pi, y, t) = <a(T - t, ., y), pi> for padded mixtures (n, K), by
    per-component dense trapezoid pairing against the stored kernel."""
    n, K = r.shape
    vals = np.zeros(n)
    for q, wq in zip(_TZ_X, _TZ_W):
        xq = m + np.sqrt(v) * q                      # (n, K)
        a = interp(xq.ravel(), np.repeat(y, K), np.repeat(t, K))
        vals += wq * (r * a.reshape(n, K)).sum(axis=1)
    return vals


def reference_value_b1_fast(interp: KInterp, r, m, v, y, t):
    """reference_value_b1 vectorised per tau bin over all (point,
    component, node) queries; same interpolant and rule, agrees to
    float-reordering precision and is much faster at large n."""
    r = np.asarray(r)
    m = np.asarray(m)
    v = np.asarray(v)
    y = np.asarray(y, dtype=float)
    n, K = r.shape
    tau = np.clip(interp.T - np.asarray(t, dtype=float), 0.0, interp.T)
    ts = interp.taus
    j = np.clip(np.searchsorted(ts, tau) - 1, 0, len(ts) - 3)
    t0, t1, t2 = ts[j], ts[j + 1], ts[j + 2]
    L = ((tau - t1) * (tau - t2) / ((t0 - t1) * (t0 - t2)),
         (tau - t0) * (tau - t2) / ((t1 - t0) * (t1 - t2)),
         (tau - t0) * (tau - t1) / ((t2 - t0) * (t2 - t1)))
    X = m[:, :, None] + np.sqrt(v)[:, :, None] * _TZ_X[None, None, :]
    vals = np.empty(n)
    for jj in np.unique(j):
        sel = np.where(j == jj)[0]
        Xs = X[sel]                                   # (s, K, Q)
        Ys = np.broadcast_to(y[sel][:, None, None], Xs.shape)
        a = sum(L[dj][sel][:, None, None]
                * interp._space(interp.A[jj + dj], Xs, Ys)
                for dj in (0, 1, 2))
        vals[sel] = np.einsum("sk,skq,q->s", r[sel], a, _TZ_W)
    return vals


def load_b1(path: str, mdl: Model = None, allow_stale: bool = False) \
        -> KInterp:
    """The stored kernel as a KInterp (A1 shares the layout).  Refuses payloads of another cost regime unless allow_stale;
    with `mdl`, also checks the kernel-relevant Model fields
    (check_kernel_stamp)."""
    z = np.load(path, allow_pickle=False)
    check_kernel_stamp(z, path, mdl, allow_stale)
    return KInterp(z["x"], z["y"], z["taus"], z["a"], float(z["T"]))


# --------------------------------------------------------------------------
# Validation leg 1: linear-drift-swap closed form.
# --------------------------------------------------------------------------

def _linear_pair_dense(mdl, tmax):
    """Dense-output ODE solve of (expm(M s), Sigma(s)) for the affine G1
    pair (drift +theta x, theta = -1),

        M = [[theta, kappa], [h1, h2]],
        Sigma' = M Sigma + Sigma M^T + S,   Sigma(0) = 0,
        S = [[sigma1^2 + sigma12^2, sigma12 sigma2],
             [sigma12 sigma2,        sigma2^2     ]],

    packed as p = (E00, E01, E10, E11, Sxx, Sxy, Syy).  Shared by the B1
    and A1 closed forms."""
    from scipy.integrate import solve_ivp
    M = np.array([[mdl.theta, mdl.kappa],
                  [mdl.h1, mdl.h2]])
    S = np.array([[mdl.a_tot(), mdl.sigma12 * mdl.sigma2],
                  [mdl.sigma12 * mdl.sigma2, mdl.sigma2 ** 2]])

    def rhs(_s, p):
        E = p[:4].reshape(2, 2)
        Sg = np.array([[p[4], p[5]], [p[5], p[6]]])
        dE = M @ E
        dS = M @ Sg + Sg @ M.T + S
        return [dE[0, 0], dE[0, 1], dE[1, 0], dE[1, 1],
                dS[0, 0], dS[0, 1], dS[1, 1]]

    tmax = max(float(tmax), 1e-9)
    sol = solve_ivp(rhs, (0.0, tmax), [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                    dense_output=True, rtol=1e-12, atol=1e-14,
                    max_step=tmax / 50)
    assert sol.success
    return sol


def _b1_bump_gauss_pair(mdl, mx, Vxx, my, Vyy):
    """<g, N2> of B1's separable cost against a bivariate Gaussian (keep
    in sync with bump_cost_derivs + obs_cost_derivs in dhgm_common):
        bump_B (mx^2 + Vxx)
          + bump_B (1 - sqrt(wy^2/(wy^2+Vyy)) e^{-my^2/2(wy^2+Vyy)}).
    numpy arrays, broadcastable."""
    wy2 = mdl.bump_wy ** 2
    kB = float(mdl.bump_B)
    return (kB * (mx ** 2 + Vxx)
            + kB * (1.0 - np.sqrt(wy2 / (wy2 + Vyy))
                    * np.exp(-my ** 2 / (2.0 * (wy2 + Vyy)))))


def b1_linear_closed_form(mdl, taus, x, y):
    """Closed-form kernel of the linear-drift swap (Gaussian pair,
    _linear_pair_dense; cost pairing _b1_bump_gauss_pair):

        a_lin(tau, x, y) = int_0^tau e^{-gamma s} Phi(s) ds
                           + e^{-gamma tau} Phi(tau),
        Phi(s) = <g, N2(m(s), Sigma(s))>,  m(s) = expm(M s)(x, y)^T,

    the s-integral by composite Simpson at spacing <= 1e-3.  Returns
    shape (len(taus),) + broadcast(x, y)."""
    taus = np.atleast_1d(np.asarray(taus, dtype=float))
    sol = _linear_pair_dense(mdl, taus.max())
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    def phi(p):
        mx = p[0] * x + p[1] * y
        my = p[2] * x + p[3] * y
        return _b1_bump_gauss_pair(mdl, mx, p[4], my, p[6])

    out = []
    for tau in taus:
        n = max(2, 2 * int(np.ceil(tau / 2e-3)))       # even, spacing <= 1e-3
        s = np.linspace(0.0, tau, n + 1)
        p = sol.sol(s)                                  # (7, n + 1)
        wt = np.ones(n + 1)
        wt[1:-1:2] = 4.0
        wt[2:-1:2] = 2.0
        wt *= (tau / n) / 3.0
        run = 0.0
        for k in range(n + 1):
            run = run + wt[k] * np.exp(-mdl.gamma * s[k]) * phi(p[:, k])
        out.append(run + np.exp(-mdl.gamma * tau) * phi(p[:, -1]))
    return np.stack([np.asarray(o) for o in out])


# --------------------------------------------------------------------------
# Validation leg 3: physical-measure Monte Carlo, shared with A1 (all of
# it) and M1 (_mc_row).
# --------------------------------------------------------------------------

def _mc_cost(md, X0, y0, n_steps, gen, dev):
    """Per-path discounted cost of the physical pair (B1 or A1) by
    Euler--Maruyama with the shared noise dW:
        dX = b1(X) dt + sigma1 dB + sigma12 dW,
        dY = tanh(h1 X + h2 Y) dt + sigma2 dW."""
    dt = md.T / n_steps
    sq = float(np.sqrt(dt))
    X = X0
    Y = torch.full_like(X, y0)
    cost = torch.zeros_like(X)
    for k in range(n_steps):
        disc = float(np.exp(-md.gamma * k * dt))
        cost = cost + disc * dt * (
            bump_cost_derivs(md, X)[0] + obs_cost_derivs(md, Y)[0])
        dB = sq * torch.randn(X.shape[0], generator=gen, device=dev)
        dW = sq * torch.randn(X.shape[0], generator=gen, device=dev)
        Xn = X + md.drift_fn(X) * dt + md.sigma1 * dB + md.sigma12 * dW
        Y = Y + torch.tanh(md.h1 * X + md.h2 * Y) * dt + md.sigma2 * dW
        X = Xn
    return cost + float(np.exp(-md.gamma * md.T)) * (
        bump_cost_derivs(md, X)[0] + obs_cost_derivs(md, Y)[0])


def _mc_row(tag, name, cost, ref):
    """One MC-vs-kernel row: mean cost, se, kernel value and the signed
    difference in se units (printed and returned, never asserted)."""
    J = float(cost.mean().item())
    se = float(cost.std().item()) / float(np.sqrt(cost.numel()))
    ref = float(ref)
    d = J - ref
    print(f"[{tag} mc] {name}: J_mc {J:.5f} +- {se:.5f}  kernel {ref:.5f}  "
          f"diff {d:+.2e} ({d / se:+.2f} se)", flush=True)
    return {"start": name, "J_mc": J, "se": se, "kernel": ref,
            "diff": d, "diff_in_se": d / se}


def mc_check(md, interp: KInterp, dev, points, mixtures, n_paths=400_000,
             n_steps=None, seed=1234, tag="b1"):
    """Monte Carlo vs kernel from point anchors ((x0, y0), read from the
    kernel directly) and mixture priors ((name, r, m, v), paired through
    reference_value_b1); returns the _mc_row rows.  n_steps defaults to
    round(2000 T) (Euler step 5e-4 at every horizon)."""
    if n_steps is None:
        n_steps = int(round(2000 * md.T))
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    rows = []
    for x0, y0 in points:
        X0 = torch.full((n_paths,), x0, device=dev)
        c = _mc_cost(md, X0, y0, n_steps, gen, dev)
        ref = float(interp(np.array([x0]), np.array([y0]),
                           np.array([0.0]))[0])
        rows.append(_mc_row(tag, f"point ({x0:g},{y0:g})", c, ref))
    for name, r, m, v in mixtures:
        u = torch.rand(n_paths, generator=gen, device=dev)
        cdf = torch.cumsum(torch.tensor(r, device=dev), 0)
        comp = torch.searchsorted(cdf, u.contiguous()).clamp(max=len(r) - 1)
        X0 = torch.tensor(m, device=dev)[comp] \
            + torch.tensor(np.sqrt(v), device=dev)[comp] \
            * torch.randn(n_paths, generator=gen, device=dev)
        c = _mc_cost(md, X0, 0.0, n_steps, gen, dev)
        r_, m_, v_ = (np.array([q], dtype=float) for q in (r, m, v))
        ref = float(reference_value_b1(interp, r_, m_, v_,
                                       np.zeros(1), np.zeros(1))[0])
        rows.append(_mc_row(tag, name, c, ref))
    return rows


_MC_POINTS = ((0.0, 0.0), (1.0, 0.0), (-1.5, 0.5))
# closed-loop initial beliefs (B2: N(0, 0.5), N(1.5, 0.25)) and the
# transfer belief N(-1.5, 0.25), at y_0 = 0 (variances, not sds)
_MC_MIXTURES = (("N(0,0.5)", (1.0,), (0.0,), (0.5,)),
                ("N(1.5,0.25)", (1.0,), (1.5,), (0.25,)),
                ("N(-1.5,0.25) [transfer]", (1.0,), (-1.5,), (0.25,)))


# --------------------------------------------------------------------------
# Validation driver shared with A1
# --------------------------------------------------------------------------

def _stats(dv, vref):
    s = float(np.abs(vref).mean())
    a = np.abs(dv)
    return {"mean_rel": float(a.mean() / s),
            "q95_rel": float(np.quantile(a, 0.95) / s),
            "max_rel": float(a.max() / s),
            "max_pointwise_rel": float(
                (a / np.maximum(np.abs(vref), 1e-300)).max())}


def named_values(interp, mixtures, pair=None):
    """Kernel values at (y, t) = (0, 0) of the (name, r, m, v) beliefs."""
    pair = pair or reference_value_b1
    out = {}
    for name, r, m, v in mixtures:
        r_, m_, v_ = (np.array([q], dtype=float) for q in (r, m, v))
        out[name] = float(pair(interp, r_, m_, v_, np.zeros(1),
                               np.zeros(1))[0])
    return out


def _sha256(path, chunk=1 << 24):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _cfg_record(cfg):
    """Config dict without the device (compared across machines)."""
    d = dataclasses.asdict(cfg)
    d.pop("device", None)
    return d


def validate_and_save(fd_cls, mdl, cfg, closed_form, args, tag,
                      mc_points, mc_mixtures, extra_npz=None, scfg=None):
    """Solve, validate and persist a 2-d kernel reference (B1 or A1).

    Legs: (1) linear-drift swap against closed_form (plain h solve and
    Richardson, full grid and evaluation box); (2) three-grid convergence
    (2h, h, h/2, all paired through the 2h-grid interpolant, so the
    comparison is discretisation-only), the Richardson agreement and the
    interpolation and tau-node legs on 16,384 mixtures (seed 123) of the
    validation measure `scfg`, default validation_scfg(mdl.benchmark) (the
    collocation measure: means U[-4, 4] on B, U[-3, 3] on A -- the
    stored A1 validation is on U[-4, 4] --, which
    contains the evaluation
    measure eval_scfg(mdl.benchmark), means U[-2, 2], of the scored
    accuracies); (2b) domain truncation: the 2h solve on a 1.5x wider
    domain at equal mesh widths (widen_cfg) against the 2h solve, on the
    same stream; (3) physical-measure Monte Carlo.  Writes
    <out_prefix>_reference.npz and _validation.json.

    With args.revalidate the stored <out_prefix>_reference.npz is
    validated instead of replaced: its stamp (cost regime, kernel fields)
    and grid config must match, every solve is recomputed (the h and h/2
    solves feed the convergence legs and give the recomputed Richardson
    kernel, compared node by node with the stored one), the pairing legs,
    named values and Monte Carlo use the STORED kernel, and only
    _validation.json is written."""
    from dhgm_common import sample_mixtures
    scfg = scfg or validation_scfg(mdl.benchmark)
    check_domain_coverage(cfg.x_max, scfg, f"{tag} config", mdl.benchmark)
    t_all = time.time()
    box = (8.0, 10.0)
    report = {"config": dataclasses.asdict(cfg), "cost_regime": COST_REGIME,
              "scheme": REFERENCE_SCHEME,
              "model": dataclasses.asdict(mdl),
              "validation_measure": scfg_record(scfg),
              "scoring_measure": scfg_record(eval_scfg(mdl.benchmark))}
    path = args.out_prefix + "_reference.npz"
    revalidate = bool(getattr(args, "revalidate", False))
    stored = None
    if revalidate:
        stored = load_b1(path, mdl)                 # stamp + kernel fields
        z = np.load(path, allow_pickle=False)
        cfg_st = json.loads(str(z["config"]))
        cfg_st.pop("device", None)
        assert cfg_st == _cfg_record(cfg), \
            (path, "stored grid config differs from the current one",
             cfg_st, _cfg_record(cfg))
        check_domain_coverage(float(z["x"][-1]), scfg, path, mdl.benchmark)
        report["revalidated_payload"] = {
            "path": os.path.realpath(path), "sha256": _sha256(path),
            "model_stored": json.loads(str(z["model"]))}
        del z
        print(f"[{tag}] re-validating the stored {path}", flush=True)

    # ---- 1. linear-drift-swap closed-form check ----
    cfg_a = dataclasses.replace(cfg, linear_model_anchor=True)
    ia, info_a = solve_kernel(fd_cls, mdl, cfg_a, verbose=False)
    fd_tmp = fd_cls(mdl, cfg_a)
    x, y = fd_tmp.x.cpu().numpy(), fd_tmp.y.cpu().numpy()
    del fd_tmp
    ex = closed_form(mdl, [mdl.T], x[:, None], y[None, :])[0]
    R_T = (4.0 * info_a["_A_h2"][-1] - info_a["_A_h"][-1]) / 3.0
    rows = {}
    for nm, F in (("plain_h", info_a["_A_h"][-1]),
                  ("plain_h2", info_a["_A_h2"][-1]), ("richardson", R_T)):
        err = np.abs(F - ex)
        eb = err[np.ix_(np.abs(x) <= box[0], np.abs(y) <= box[1])]
        rows[nm] = {"max_abs_err": float(err.max()),
                    "mean_abs_err": float(err.mean()),
                    "box_max_abs_err": float(eb.max()),
                    "box_mean_abs_err": float(eb.mean())}
    rows["box"] = list(box)
    rows["box_E_abs_exact"] = float(np.abs(ex[np.ix_(
        np.abs(x) <= box[0], np.abs(y) <= box[1])]).mean())
    # summary keys: the stored scheme's (Richardson) full-grid errors
    rows["max_abs_err"] = rows["richardson"]["max_abs_err"]
    rows["mean_abs_err"] = rows["richardson"]["mean_abs_err"]
    report["anchor_linear_swap"] = rows
    print(f"[{tag} linear-swap] box max|err| plain h "
          f"{rows['plain_h']['box_max_abs_err']:.2e}, h/2 "
          f"{rows['plain_h2']['box_max_abs_err']:.2e}, Richardson "
          f"{rows['richardson']['box_max_abs_err']:.2e} "
          f"(box E|a| {rows['box_E_abs_exact']:.3f})", flush=True)
    del ia, info_a, R_T, ex

    # ---- 2. production solve (Richardson of h and h/2) ----
    print(f"[{tag}] grid {cfg.n_x}x{cfg.n_y} (+ h/2 "
          f"{refine(cfg).n_x}x{refine(cfg).n_y}), "
          f"{len(kernel_tau_nodes(mdl.T, cfg.n_keep, cfg.tau_fine, cfg.fine_factor))}"
          f" tau nodes", flush=True)
    interp, info = solve_kernel(fd_cls, mdl, cfg, verbose=args.verbose)
    A_h, A_h2 = info.pop("_A_h"), info.pop("_A_h2")
    report["solve"] = info
    print(f"[{tag}] steps h {info['n_steps_h']} ({info['wall_s_h']:.0f}s), "
          f"h/2 {info['n_steps_h2']} ({info['wall_s_h2']:.0f}s); "
          f"max|a_h - a_h/2| {info['max_abs_h_minus_h2']:.2e}", flush=True)
    if revalidate:
        assert (np.array_equal(stored.x, interp.x)
                and np.array_equal(stored.y, interp.y)
                and np.allclose(stored.taus, interp.taus, rtol=0,
                                atol=1e-12)), (path, "grid/tau nodes")
        d = np.abs(stored.A.astype(np.float64)
                   - interp.A.astype(np.float64))
        sc = float(np.abs(stored.A).max())
        report["stored_vs_recomputed"] = {
            "max_abs": float(d.max()), "max_abs_rel": float(d.max() / sc),
            "note": "stored float32 Richardson kernel vs the same "
                    "solve recomputed now (float32)"}
        print(f"[{tag}] stored vs recomputed kernel: max|d| "
              f"{d.max():.2e} ({d.max() / sc:.1e} of max|a|)", flush=True)
        del d
        interp = stored

    # ---- 3. three-grid convergence on the validation stream ----
    rng = np.random.default_rng(123)
    r, m, v, y_, t_ = sample_mixtures(rng, args.n_val, scfg, mdl.T)
    P = reference_value_b1_fast
    V_R = P(interp, r, m, v, y_, t_)
    fd2h = fd_cls(mdl, coarsen_cfg(cfg))
    A_2h = fd2h.march(verbose=False)
    taus = interp.taus
    x2h, y2h = interp.x[::2], interp.y[::2]

    def on2h(A):
        return KInterp(x2h, y2h, taus, A.astype(np.float32), mdl.T)

    V2 = {k: P(on2h(A), r, m, v, y_, t_) for k, A in
          (("2h", A_2h), ("h", A_h[:, ::2, ::2]), ("h2", A_h2[:, ::2, ::2]))}
    V_h = P(KInterp(interp.x, interp.y, taus, A_h.astype(np.float32),
                    mdl.T), r, m, v, y_, t_)
    d1 = np.abs(V2["2h"] - V2["h"]).mean()
    d2 = np.abs(V2["h"] - V2["h2"]).mean()
    R_cp = (4 * V2["h"] - V2["2h"]) / 3
    R_pf = (4 * V2["h2"] - V2["h"]) / 3
    conv = {"E_abs_V": float(np.abs(V_R).mean()),
            "observed_order": float(np.log2(d1 / d2)),
            "h_minus_h2": _stats(V2["h"] - V2["h2"], V_R),
            "h2_error_estimate": _stats((V2["h"] - V2["h2"]) / 3, V_R),
            "richardson_2h_h_minus_h_h2": _stats(R_cp - R_pf, V_R),
            # R_pf's own error ~ (R_cp - R_pf)/15 under the h^4 expansion
            "richardson_error_estimate": _stats((R_cp - R_pf) / 15, V_R),
            # interpolation: h vs 2h interpolant of the same h solve
            "interp_h_error_estimate": _stats((V_h - V2["h"]) / 15, V_R)}
    sub = KInterp(interp.x, interp.y, taus[::2], interp.A[::2], mdl.T)
    conv["tau_half_nodes"] = _stats(P(sub, r, m, v, y_, t_) - V_R, V_R)
    # cubic in the node spacing: the full node set's error ~ diff / 7
    conv["tau_error_estimate"] = _stats(
        (P(sub, r, m, v, y_, t_) - V_R) / 7, V_R)
    # the change of the (Richardson) reference when its grid pair is
    # halved, (2h, h) -> (h, h/2), in absolute units
    conv["half_grid_mean_abs_dV"] = float(np.abs(R_cp - R_pf).mean())
    conv["half_grid_max_abs_dV"] = float(np.abs(R_cp - R_pf).max())
    conv["half_grid_note"] = ("|R(2h,h) - R(h,h/2)| on the validation "
                              "stream (collocation measure): "
                              "change of the Richardson reference under "
                              "grid-pair halving")
    # domain truncation: the 2h solve on a 1.5x wider domain at equal
    # mesh widths, paired on the same stream (PDE edge treatment and the
    # pairing's edge clamp together)
    cfg_w = widen_cfg(coarsen_cfg(cfg))
    fdw = fd_cls(mdl, cfg_w)
    V_w = P(KInterp(fdw.x.cpu().numpy(), fdw.y.cpu().numpy(), taus,
                    fdw.march(verbose=False).astype(np.float32), mdl.T),
            r, m, v, y_, t_)
    del fdw
    conv["domain_truncation"] = {
        "wide_config": dataclasses.asdict(cfg_w),
        "grid_2h_minus_wide_2h": _stats(V2["2h"] - V_w, V_R)}
    report["convergence"] = conv
    print(f"[{tag} truncation] [-{cfg.x_max:g},{cfg.x_max:g}]x"
          f"[-{cfg.y_max:g},{cfg.y_max:g}] vs [-{cfg_w.x_max:g},"
          f"{cfg_w.x_max:g}]x[-{cfg_w.y_max:g},{cfg_w.y_max:g}] (2h): mean "
          f"{conv['domain_truncation']['grid_2h_minus_wide_2h']['mean_rel']:.1e}"
          f" max "
          f"{conv['domain_truncation']['grid_2h_minus_wide_2h']['max_rel']:.1e}",
          flush=True)
    print(f"[{tag} convergence] order {conv['observed_order']:.3f}; "
          f"h/2 err est mean {conv['h2_error_estimate']['mean_rel']:.1e}; "
          f"Richardson err est mean "
          f"{conv['richardson_error_estimate']['mean_rel']:.1e} max "
          f"{conv['richardson_error_estimate']['max_rel']:.1e}; tau err est "
          f"max {conv['tau_error_estimate']['max_rel']:.1e}; interp err "
          f"est max {conv['interp_h_error_estimate']['max_rel']:.1e} "
          f"(E|V| {conv['E_abs_V']:.4f})", flush=True)
    del A_h, A_h2, A_2h, fd2h

    # ---- 4. closed-loop / transfer beliefs and Monte Carlo ----
    report["named_values"] = named_values(interp, mc_mixtures)
    if not args.skip_mc:
        n_paths = 100_000 if args.quick else 400_000
        report["mc"] = mc_check(mdl, interp, interp_device(args),
                                mc_points, mc_mixtures, n_paths, tag=tag)

    # ---- 5. persist ----
    if not revalidate:
        save_kernel(path, interp, mdl, cfg, info, **(extra_npz or {}))
    report["wall_s_total"] = time.time() - t_all
    vpath = args.out_prefix + "_validation.json"
    with open(vpath + ".tmp", "w") as fh:
        json.dump(report, fh, indent=2)
    os.replace(vpath + ".tmp", vpath)
    print(f"{'re-validated' if revalidate else 'saved'} {path} and "
          f"validation json ({report['wall_s_total']:.0f}s)", flush=True)
    return report


def interp_device(args):
    return torch.device(args.device) if args.device else torch.device("cpu")


def kernel_argparser(default_prefix):
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--quick", action="store_true",
                    help="coarse grid (161x115), n_keep 50, small MC")
    ap.add_argument("--n-val", type=int, default=16384)
    ap.add_argument("--skip-mc", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out-prefix", default=default_prefix)
    ap.add_argument("--eval-mean-hi", type=float, default=None,
                    help="override the validation measure's mean range "
                         "U[-a, a] (default: the collocation measure "
                         "dhgm_common.collocation_scfg, which contains the "
                         "evaluation measure)")
    ap.add_argument("--revalidate", action="store_true",
                    help="validate the stored <out-prefix>_reference.npz "
                         "(stamp and grid must match; solves recomputed "
                         "and compared with it) and write only the "
                         "validation json")
    return ap


def main():
    args = kernel_argparser("results_b1/b1").parse_args()
    cfg = B1Config(device=args.device)
    if args.quick:
        cfg = dataclasses.replace(cfg, n_x=161, n_y=115, n_keep=50)
    os.makedirs(os.path.dirname(args.out_prefix) or ".", exist_ok=True)
    mdl = Model(benchmark="B1")
    validate_and_save(B1FD, mdl, cfg, b1_linear_closed_form, args, "b1",
                      _MC_POINTS, _MC_MIXTURES,
                      scfg=validation_scfg("B1", args.eval_mean_hi))


if __name__ == "__main__":
    main()
