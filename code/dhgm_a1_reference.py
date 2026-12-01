r"""
Kernel (backward Kolmogorov) reference for benchmark A1.

A1 is the bistable benchmark: B1's observation channel and noise with the
signal drift

    b1(x) = mu_a tanh(x) (1 - tanh(x)^2 / c),    c = tanh(x_star)^2,

(wells at +-x_star, unstable origin) and the bounded, nonnegative,
asymmetric well-occupancy cost (the left well is rewarded bump_asym-fold;
keep in sync with bump_cost_derivs in dhgm_common)

    g(x) = bump_G [(1 + bump_asym)
                   - bump_asym e^{-(x + x_star)^2/2w^2}
                   - e^{-(x - x_star)^2/2w^2}],     f = g.

A1 is uncontrolled, so V(pi, y, t) = <a(T - t, ., y), pi> with the kernel
solving B1's backward Kolmogorov PDE (see dhgm_b1_reference) with this
b1 and fbar = gbar = g, on B1's grid, stencils, tau nodes, Heun stepping
and Richardson extrapolation (h, h/2), over T = Model(benchmark="A1").T
(5; cost regime 5, bump_G = 1: g = 4 - 3 e^{..} - e^{..}).  A1 does not
read the B drift amplitude b_amp, so its kernel is not checked on it
(dhgm_b1_reference.kernel_fields).  The npz layout and stamp, loader and
mixture pairings are B1's.

Validation:
  1. Linear-drift swap: both drifts replaced by the affine G1 model,
     keeping the bump cost; the pair is then Gaussian and the kernel is
     closed form (a1_linear_closed_form).  Not stencil-exact: a small
     discretisation error is expected and reported.
  2. Three-grid convergence (2h, h, h/2), Richardson agreement, tau-node,
     interpolation and domain-truncation legs on 16,384 mixtures (seed
     123) of the validation measure (the collocation measure, means
     U[-3, 3]; the stored a1_validation.json was measured on means
     U[-4, 4], which contains it and the evaluation measure, means
     U[-2, 2]), as for B1
     (dhgm_b1_reference.validate_and_save).
  3. Physical-measure Monte Carlo from point anchors and the closed-loop
     (N(0, 0.25), 0.5 N(-1, 0.0625) + 0.5 N(1, 0.0625)) and transfer
     (N(-1, 0.0625)) initial beliefs, reported in se units.

Usage:
    python3 dhgm_a1_reference.py --device cuda:0    # solve+validate+save
    python3 dhgm_a1_reference.py --device cuda:0 --revalidate
                        # validate the stored results_a1/a1_reference.npz
                        # on the current collocation measure (U[-3, 3];
                        # the stored JSON is on U[-4, 4];
                        # --eval-mean-hi 4 reproduces it),
                        # writing only results_a1/a1_validation.json
    python3 dhgm_a1_reference.py --mu-a-sweep       # mu_a in {3,4,5}
"""
from __future__ import annotations

import dataclasses
import os

import numpy as np
import torch

from dhgm_b1_reference import (B1Config, B1FD, _MC_POINTS, _anchor_err,
                               _linear_pair_dense, kernel_argparser,
                               load_b1, reference_value_b1,
                               reference_value_b1_fast, save_kernel,
                               solve_kernel, validate_and_save,
                               validation_scfg)
from dhgm_common import Model, bump_cost_derivs, sample_mixtures

torch.set_default_dtype(torch.float64)

# A1 uses B1's npz layout; re-exported under A1 names.
load_a1 = load_b1
reference_value_a1 = reference_value_b1
reference_value_a1_fast = reference_value_b1_fast

# closed-loop initial beliefs of A2 and its transfer belief (variances)
_MC_MIXTURES = (("N(0,0.25)", (1.0,), (0.0,), (0.25,)),
                ("0.5 N(-1,0.0625)+0.5 N(1,0.0625)", (0.5, 0.5),
                 (-1.0, 1.0), (0.0625, 0.0625)),
                ("N(-1,0.0625) [transfer]", (1.0,), (-1.0,), (0.0625,)))


@dataclasses.dataclass
class A1Config(B1Config):
    """B1Config (same domain [-16, 16] x [-12, 12], h, tau spacing and
    Richardson scheme), with n_keep for A1's horizon T = 5 (tau spacing
    0.025, 281 slices), plus the mu_a override of the barrier sweep (None
    = the model's own).  Domain study on means U[-4, 4] (which contains
    A's U[-3, 3]; T = 5, plain solves at h = 0.1 against [-20, 20] x
    [-16, 16]): x_max 12 changed the pairing by 1e-9 mean / 3e-7 max
    relative, 14 by 3e-12 / 1e-9, 16 by 1e-14 / 2e-12; y_max 16 changes
    nothing (< 1e-15)."""
    x_max: float = 16.0
    n_x: int = 641                # h_x = 0.05 (h/2 solve: 1281)
    n_keep: int = 200
    mu_a: float = None


class A1FD(B1FD):
    """B1FD with A1's bistable drift and bump cost (source and terminal
    data); _rhs, the CFL rule, the tau nodes and the march are B1's."""
    tag = "a1"
    BENCHMARKS = ("A1", "A2")

    def __init__(self, mdl: Model, cfg: A1Config):
        if getattr(cfg, "mu_a", None) is not None:
            mdl = dataclasses.replace(mdl, mu_a=cfg.mu_a)
        super().__init__(mdl, cfg)

    def _drifts(self, X, Y):
        md = self.mdl
        return (md.drift_fn(X) + 0.0 * Y,
                torch.tanh(md.h1 * X + md.h2 * Y))

    def _costs(self, X, Y):
        g0 = bump_cost_derivs(self.mdl, X)[0] + 0.0 * Y
        return g0, g0.clone()

    def anchor_error(self, box=None):
        """(max, mean) |error| of the linear-swap solve against
        a1_linear_closed_form at tau = T (full grid or box)."""
        assert self.cfg.linear_model_anchor
        return _anchor_err(self.final.cpu().numpy(),
                           self.x.cpu().numpy(), self.y.cpu().numpy(),
                           lambda X, Y: a1_linear_closed_form(
                               self.mdl, [self.mdl.T], X, Y)[0], box)


def _bump_gauss_pair(mdl, m, V):
    """Phi(m, V) = <g, N(m, V)> for the A1 cost (keep in sync with
    bump_cost_derivs in dhgm_common):
    bump_G (1 + bump_asym)
    - sum_{(a, G)} G sqrt(w^2/(w^2 + V)) exp(-(m - a)^2 / 2(w^2 + V))
    over the wells (x_star, bump_G) and (-x_star, bump_asym bump_G).
    numpy arrays, broadcastable."""
    w2 = mdl.bump_w ** 2
    out = mdl.bump_G * (1.0 + mdl.bump_asym)    # ambient level
    for a, G in ((mdl.x_star, mdl.bump_G),
                 (-mdl.x_star, mdl.bump_asym * mdl.bump_G)):
        out = out - G * np.sqrt(w2 / (w2 + V)) \
            * np.exp(-(m - a) ** 2 / (2.0 * (w2 + V)))
    return out


def a1_linear_closed_form(mdl, taus, x, y):
    """Closed-form kernel of the linear-drift swap.  The pair started at
    (x, y) is Gaussian with mean expm(M s)(x, y)^T and covariance
    Sigma(s) (_linear_pair_dense), so with Phi = _bump_gauss_pair

        a_lin(tau, x, y) = int_0^tau e^{-gamma s}
                               Phi(m_x(s), Sigma_xx(s)) ds
                           + e^{-gamma tau} Phi(m_x(tau), Sigma_xx(tau)),

    the s-integral by composite Simpson at spacing <= 1e-3.  Returns
    shape (len(taus),) + broadcast(x, y)."""
    taus = np.atleast_1d(np.asarray(taus, dtype=float))
    sol = _linear_pair_dense(mdl, taus.max())
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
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
            mx = p[0, k] * x + p[1, k] * y
            run = run + wt[k] * np.exp(-mdl.gamma * s[k]) \
                * _bump_gauss_pair(mdl, mx, p[4, k])
        mxT = p[0, -1] * x + p[1, -1] * y
        out.append(run + np.exp(-mdl.gamma * tau)
                   * _bump_gauss_pair(mdl, mxT, p[4, -1]))
    return np.stack([np.asarray(o) for o in out])


# Validation leg 3 (Monte Carlo) is dhgm_b1_reference.mc_check unchanged.


def mu_a_sweep(cfg: A1Config, out_prefix: str):
    """Kernel-only solves at mu_a in {3, 4, 5} (plain grid solve, no
    extrapolation).  Prints the well/origin kernel values at tau = T and
    0.5, the contrast (a(tau,0,0) - mean well value) / |mean well value|
    (near zero: the kernel has mixed to near-constant in x), and E|V| on a
    shared 4096-mixture probe set."""
    outdir = os.path.dirname(out_prefix) or "."
    mdl = Model(benchmark="A1")
    rng = np.random.default_rng(7)
    r, m, v, y, t = sample_mixtures(rng, 4096, validation_scfg("A1"), mdl.T)
    for mu in (3.0, 4.0, 5.0):
        c = dataclasses.replace(cfg, mu_a=mu, richardson=False)
        fd = A1FD(mdl, c)
        md = fd.mdl
        print(f"[mu_a sweep] mu_a {mu:g}: grid {cfg.n_x}x{cfg.n_y}, "
              f"{fd.n_steps} steps", flush=True)
        interp, info = solve_kernel(A1FD, mdl, c, verbose=False)
        save_kernel(os.path.join(outdir, f"mu_a_sweep_mu{mu:g}.npz"),
                    interp, md, c, info, mu_a=md.mu_a)
        for tau in (md.T, 0.5):
            pts = interp(np.array([-md.x_star, 0.0, md.x_star]),
                         np.zeros(3), np.full(3, md.T - tau))
            # a fully mixed kernel is x-constant, so contrast -> 0 even
            # though the two well readings differ (asymmetric cost)
            wells = 0.5 * (pts[0] + pts[2])
            contrast = (pts[1] - wells) / (abs(wells) + 1e-12)
            print(f"[mu_a sweep] mu_a {mu:g} tau {tau:g}: "
                  f"a(-x*,0) {pts[0]:.5f}  a(0,0) {pts[1]:.5f}  "
                  f"a(+x*,0) {pts[2]:.5f}  contrast {contrast:.4f}",
                  flush=True)
        vals = reference_value_b1_fast(interp, r, m, v, y, t)
        print(f"[mu_a sweep] mu_a {mu:g}: E|V| {np.abs(vals).mean():.4f}",
              flush=True)


def main():
    ap = kernel_argparser("results_a1/a1")
    ap.add_argument("--mu-a", type=float, default=None)
    ap.add_argument("--mu-a-sweep", action="store_true",
                    help="kernel-only solves over the barrier dial "
                         "mu_a in {3, 4, 5} on the quick grid")
    args = ap.parse_args()
    cfg = A1Config(device=args.device, mu_a=args.mu_a)
    if args.quick or args.mu_a_sweep:
        cfg = dataclasses.replace(cfg, n_x=161, n_y=115, n_keep=50)
    os.makedirs(os.path.dirname(args.out_prefix) or ".", exist_ok=True)
    if args.mu_a_sweep:
        mu_a_sweep(cfg, args.out_prefix)
        return
    mdl = Model(benchmark="A1")
    if args.mu_a is not None:
        mdl = dataclasses.replace(mdl, mu_a=args.mu_a)
    validate_and_save(A1FD, mdl, cfg, a1_linear_closed_form, args, "a1",
                      _MC_POINTS, _MC_MIXTURES,
                      extra_npz={"mu_a": mdl.mu_a},
                      scfg=validation_scfg("A1", args.eval_mean_hi))


if __name__ == "__main__":
    main()
