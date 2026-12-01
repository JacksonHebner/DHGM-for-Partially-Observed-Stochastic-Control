r"""
Deep Hilbert--Galerkin method (DHGM) for partially observed control.

Solves the belief-space HJB equation

    -dV/dt = inf_u { <G(y,u)* pi, D_pi V>
                     + 1/2 sum_k <D^2 V Sigma_k(u), Sigma_k(u)>
                     + <f(.,y,u), pi> }
             - gamma V,
    V(pi,y,T) = <g(.,y), pi>,

of the separated (Zakai) formulation of a partially observed diffusion
with correlated signal/observation noise,

    dX = b1(X,Y) dt + sigma1(X,Y) dB + sigma12(X,Y) dW      (signal,   R^n)
    dY = b2(X,Y,u) dt + sigma2(Y,u) dW                      (observation, R^m)

with B, W independent Brownian motions and h := sigma2^{-1} b2 the
whitened observation function.  The Zakai equation is

    d pi = G(Y)* pi dt + B(Y,u)* pi dO,     O = int sigma2^{-1} dY,
    G(y) phi   = <b1, grad phi> + 1/2 Tr[a D^2 phi],
    B(y,u) phi = h phi + sigma12' grad phi,
    a = sigma1 sigma1' + sigma12 sigma12'.

Training uses only pointwise evaluations of the model coefficients and
costs, quadrature against sampled belief densities, autodiff of the value
network and Monte Carlo collocation points (pi, y, t): no Kalman formulas,
closures or finite-dimensional filter families.  Reference solutions are
computed separately and used for validation only.

Value ansatz (homogeneous cylindrical head):

    V^theta(pi, y, t) = <g(.,y), pi>
                        + (T - t) * c0 * MLP(c_1/c0, ..., c_p/c0, y, t),
    c_j(pi) = \int psi_j(x) pi(x) dx,    c0 = <1, pi>  (total mass).

It enforces the terminal condition and the positive homogeneity
V(a pi) = a V(pi) of the value (the paper's Prop. 2.3) exactly; the mass
factor keeps the unbounded Zakai mass martingale out of the network input.

Liftings (LIFTINGS): the 1-d linear dictionaries "hermite", "mixture",
"fourier", "cdf" and "gaussmom"; the nonlinear charts "wquant", "hell",
"entropic"; the 2-d tensor dictionaries "hermite2", "mixture2", "cdf2" of
the M benchmarks.  Each is documented at its class.

Benchmarks (Model.benchmark, specified in detail at Model; scalar
observation, correlated noise):
  G1: linear-Gaussian, no control; analytic value (AnalyticSolution).
  G2: G1 with 5 controls moving (theta, kappa, h1, h2, sigma12);
      conditionally Gaussian FD reference (dhgm_fd_baseline.py).
  G3: G1 with 3 additive controls (signal drift, observation drift,
      sigma12); FD reference as for G2.
  B1: outward tanh drift, tanh observation, cost x^2 + y-bump; no
      control; kernel reference (dhgm_b1_reference.py).
  B2: B1 with 3 controls (signal drift, observation drift, sigma12).
  A1: bistable bounded drift, asymmetric well costs; no control; kernel
      reference (dhgm_a1_reference.py).
  A2: A1 with 3 controls (signal drift, sigma12, sigma2 sensing).
  M1: 2-d carousel (noisy Hopf oscillator) observed through X_1; no
      control; kernel reference (dhgm_m1_reference.py).
  M2: M1 with 4 controls (radial push, rotation, sigma12, sigma2).
  Q : G1 with a quartic terminal cost (dhgm_tests.py's gaussmom checks;
      not in the paper).
Horizons T = 5 (A), T = 3 (B, M) and T = 1 (G, Q) (HORIZON); every
control lies in [-1, 1] except the A2/M2 sensing control u_nu in [0, 1]
(Model.u_bounds()).
Controlled benchmarks train with inner = "exact" (pointwise exact
minimisation of the learned Hamiltonian; "greedy" in the paper) or
inner = "actor-dsgnar" (an ActorNet regressed on that minimiser with
DSGNAR; "actor-critic").
"""

from __future__ import annotations

import dataclasses
import functools
import json
import math
import time

import numpy as np
import torch

torch.set_default_dtype(torch.float64)

# Version stamp of the A/B/M cost definitions, written into every A/B/M
# compare/rollout report.  code/paper/make_tables.py pins its own copy
# (keep in sync) and rejects artifacts with a different stamp.  Regime 5 =
# the nonnegative costs documented at Model, scaled by 1/5 relative to
# regime 4 (bump_G 5 -> 1, B amplitude 5 -> 1, bump_G_M 20 -> 4), with
# the sensing control u_nu in [0, 1].  The stamp versions the cost
# functionals only, not the horizon (HORIZON; recorded as T in every
# record and checkpoint) nor the B drift amplitude b_amp: G and A
# artifacts stay valid across the change of T on B/M (3) and of
# b_amp on B (1/3).
COST_REGIME = 5


# --------------------------------------------------------------------------
# Model specification
# --------------------------------------------------------------------------

# Default horizon T per benchmark family (first letter of the name).  The
# Euler step (1/500) and the decision interval (1/100) have fixed lengths,
# so an episode has 500 T steps and 100 T decisions.
HORIZON = {"G": 1.0, "Q": 1.0, "A": 5.0, "B": 3.0, "M": 3.0}


@dataclasses.dataclass
class Model:
    # Linear family (G1/G2/G3/Q):
    #   dX = (theta X + kappa Y) dt + sigma1 dB + sigma12 dW,
    #   dY = (h1 X + h2 Y) dt + sigma2 dW,   h = (h1 X + h2 Y)/sigma2,
    # theta = -1 being mean reversion.  The A/B/M families replace the
    # drifts (see the benchmark switch) and observe tanh(h1 X + h2 Y).
    theta: float = -1.0
    kappa: float = 0.5
    sigma1: float = 1.0
    sigma12: float = 0.5          # correlation channel (shared noise W)
    sigma2: float = 1.0
    h1: float = 0.5
    h2: float = -1.0
    # Linear-family costs (ignored by A/B/M):
    #   f = qx x^2 + 2 qxy x y + qy y^2 (+ control cost),
    #   g = qTx x^2 + 2 qTxy x y + qTy y^2.
    qx: float = 1.0
    qxy: float = 0.25
    qy: float = 0.5
    qTx: float = 1.0
    qTxy: float = 0.25
    qTy: float = 0.5
    # Horizon.  None selects the benchmark family's default HORIZON in
    # __post_init__ (G/Q: 1, A: 5, B: 3, M: 3).  An explicit value
    # overrides it.
    T: float = None
    # Discount rate (lambda in the paper): costs are discounted from the
    # evaluation time, J(t) = E[int_t^T e^{-gamma(s-t)} f ds
    # + e^{-gamma(T-t)} g], so the HJB carries -gamma V and V(T) = <g, pi>.
    gamma: float = 0.1
    # Benchmark switch.  Controls lie in [u_lo, u_hi] and cost
    # kappa_u |u|^2, except the A2/M2 sensing channel u_nu, which lies in
    # [unu_lo, unu_hi] = [0, 1] and costs kappa_nu u_nu^2 (u_bounds()
    # gives the per-control box of every benchmark).
    #   "G1": the linear model, no control; analytic reference.
    #   "G2": five controls u = (u_th, u_ka, u_h1, u_h2, u_s) moving
    #        theta, kappa, h1, h2, sigma12 linearly (gains g_th, g_ka,
    #        g_h1, g_h2, g_s12).  u_th, u_ka enter only the drift loading
    #        alpha (independent scalar quadratics); u_h1, u_h2, u_s enter
    #        the noise loading beta jointly -> exact 3-d box-constrained
    #        QP (u_s also enters alpha through a_tot).  Coefficients stay
    #        affine in x: conditionally Gaussian FD reference.
    #   "G3": three additive shifts u = (u_1, u_2, u_3):
    #            b1 += g_push u_1,   b2 += g_obs u_2,   sigma12 += g_s12 u_3.
    #        u_1 is a scalar quadratic; (u_2, u_3) -> exact 2-d box QP.
    #        FD reference as for G2; only u_3 moves the filter covariance,
    #        so the dual effect is confined to it.
    #   "B1": no control,
    #            dX = b_amp mu_b tanh(mu_b X) dt + sigma1 dB + sigma12 dW,
    #            dY = tanh(h1 X + h2 Y) dt + sigma2 dW,
    #        with non-Gaussian (bimodal) beliefs, and nonnegative costs
    #            f = g = bump_B [x^2 + (1 - e^{-y^2/2 wy^2})],   wy = bump_wy
    #        (bump_B = 1: the regime-4 cost 5 x^2 + 5(1 - ...) scaled by 1/5)
    #        (x-part: bump_cost_derivs; y-part: obs_cost_derivs).  The
    #        quadratic x-cost needs the paper's L^2 weight exponent
    #        > 2 + n/2.  V = <a, pi> with a from the 2-d+time backward
    #        Kolmogorov PDE (dhgm_b1_reference.py).
    #   "B2": B1 with three controls u = (u_p, u_obs, u_s):
    #            b1 += g_push u_p,   b2 += g_obs u_obs,   sigma12 += g_s12 u_s.
    #        u_p is a scalar quadratic; (u_obs, u_s) -> exact 2-d box QP.
    #        u_obs is informationally null (a known shift) but steers Y,
    #        which B's y-dependent cost prices.  No exact reference.
    #   "A1": bistable, no control,
    #            dX = mu_a tanh(X) (1 - tanh(X)^2 / c) dt
    #                 + sigma1 dB + sigma12 dW,     c = tanh(x_star)^2,
    #            dY = tanh(h1 X + h2 Y) dt + sigma2 dW,
    #        wells at +-x_star.  Bounded, nonnegative, x-only costs
    #            f = g = bump_G [(1 + bump_asym)
    #                            - bump_asym e^{-(x+x_star)^2/2 w^2}
    #                            - e^{-(x-x_star)^2/2 w^2}]
    #        (bump_G = 1: g = 4 - 3 e^{..} - e^{..}, between 0 and 4)
    #        (the left well is rewarded bump_asym times more, breaking the
    #        x -> -x symmetry).  Kernel reference as for B1
    #        (dhgm_a1_reference.py).
    #   "A2": A1 with three controls u = (u_p, u_s, u_nu):
    #            b1 += g_push u_p,   sigma12 += g_s12 u_s,
    #            sigma2(u_nu) = sigma2 (1 - nu_gain u_nu),
    #        cost kappa_u (u_p^2 + u_s^2) + kappa_nu u_nu^2.  u_nu is a
    #        pure sensing channel (h_u = tanh(h1 X + h2 Y)/sigma2(u_nu)).
    #        There is no u_obs: with x-only costs and a y-free drift an
    #        additive observation shift is informationally null (the
    #        controller can subtract its own shift from Y).  u_p, and u_s
    #        at fixed u_nu, are scalar clipped quadratics; u_nu is found by
    #        the nested grid + golden-section search (_unu_grid_golden).
    #   "M1": carousel: 2-d signal, scalar observation of X_1, no control.
    #        With x_perp = (-x_2, x_1):
    #            dX = b1(X) dt + sigma1 dB + sigma12 e_2 dW,
    #            b1(x) = [tanh(1 - |x|^2) x + x_perp] / sqrt(1 + |x|^2),
    #            dY = tanh(h1 X_1 + h2 Y) dt + sigma2 dW,
    #        B 2-d; W loads only the hidden coordinate x_2.  A noisy Hopf
    #        oscillator (invariant ring |x| = 1, counterclockwise
    #        rotation); both ring branches x_2 = +-1 give the same
    #        observation drift, so beliefs stay bimodal on curved
    #        supports.  Nonnegative x-only cost at the ring fold,
    #            f = g = bump_G_M (1 - exp(-|x - x_star e_1|^2 / 2 w^2)),
    #        whose bump factorises per axis.  __post_init__ pins the
    #        structural constants.  Kernel reference: 3-d+time backward
    #        Kolmogorov PDE (dhgm_m1_reference.py).
    #   "M2": M1 with four controls u = (u_r, u_t, u_s, u_nu) (this order
    #        everywhere):
    #            b1 += [u_r x + u_t x_perp] / sqrt(1 + |x|^2),
    #            sigma12(u_s) = (sigma12 + g_s12 u_s) e_2,
    #            sigma2(u_nu) = sigma2 (1 - nu_gain u_nu)     (as in A2),
    #        cost kappa_u (u_r^2 + u_t^2 + u_s^2) + kappa_nu u_nu^2.
    #        u_t = -1 cancels the rotation exactly.  No u_obs (A2's
    #        reason): u_r, u_t, and u_s at fixed u_nu are scalar clipped
    #        quadratics; u_nu uses A2's nested search.
    #   "Q": see g3/g4 below.
    benchmark: str = "G1"
    # control box and gains (all gains 1 by default)
    kappa_u: float = 1.0
    u_lo: float = -1.0
    u_hi: float = 1.0
    g_th: float = 1.0
    g_ka: float = 1.0
    g_h1: float = 1.0
    g_h2: float = 1.0
    g_s12: float = 1.0
    g_push: float = 1.0
    g_obs: float = 1.0            # B2/G3 observation-drift shift gain
    # outward-drift scale (B1/B2)
    mu_b: float = 1.0
    # amplitude of the B drift, b_amp mu_b tanh(mu_b x) (B1/B2): it scales
    # the outward speed (at most b_amp mu_b) without moving the pole scale
    # mu_b of the tanh
    b_amp: float = 1.0 / 3.0
    # A1/A2 barrier dial: the peak drift between the origin and a well,
    # 0.293 mu_a, exceeds the unit push bound, so the control can tilt
    # but not erase the wells
    mu_a: float = 4.0
    x_star: float = 1.0           # well locations +-x_star; c = tanh(x_star)^2
    bump_G: float = 1.0           # A1/A2 well depth: ambient level
                                  # bump_G (1 + bump_asym), wells
                                  # bump_asym*bump_G and bump_G deep;
                                  # not read by the B or M costs
    bump_asym: float = 3.0        # LEFT-well amplitude multiplier (A1/A2)
    bump_G_M: float = 4.0         # M1/M2 ring-fold cost amplitude
    bump_B: float = 1.0           # B1/B2 cost amplitude: x-part
                                  # bump_B x^2, y-part bump_B (1 - e^..)
    bump_w: float = 0.35          # bump width w (density-locality dial)
    bump_wy: float = 1.0          # width of B's y-bump (wider than bump_w:
                                  # y diffuses at unit rate)
    # A2/M2 sensing channel sigma2(u_nu) = sigma2 (1 - nu_gain u_nu),
    # priced by kappa_nu u_nu^2, with u_nu in [unu_lo, unu_hi]: the
    # controller can only pay for less observation noise,
    # sigma2(u_nu) in [sigma2 (1 - nu_gain), sigma2] = [1/2, 1]
    nu_gain: float = 0.5
    kappa_nu: float = 0.25
    unu_lo: float = 0.0
    unu_hi: float = 1.0
    # nested u_nu search: nu_nodes grid points on [unu_lo, unu_hi] (one
    # stacked evaluation), then nu_refine golden-section steps on the
    # bracketing interval (final bracket ~1e-6 at the defaults)
    nu_nodes: int = 33
    nu_refine: int = 24
    # Benchmark Q (not in the paper): G1 without control and with terminal
    # cost g + g3 x^3 + g4 x^4, so the value depends on the belief's M3,
    # M4 and not only on (M0, M1, M2).  Reference:
    # dhgm_tests.PolyAnalyticSolution.  The running cost stays quadratic.
    g3: float = 0.0
    g4: float = 0.0

    def __post_init__(self):
        if self.benchmark not in {"G1", "G2", "B1", "B2", "G3", "Q",
                                  "A1", "A2", "M1", "M2"}:
            raise ValueError(f"unknown benchmark {self.benchmark!r}")
        if self.T is None:
            self.T = HORIZON[self.benchmark[0]]
        self.T = float(self.T)
        if self.benchmark in ("M1", "M2"):
            # The carousel's structural constants define the benchmark
            # and are pinned here; the remaining dials (kappa_u,
            # kappa_nu, nu_gain, bump_G_M, x_star, gamma, T) stay free.
            self.sigma1 = 1.0
            self.sigma12 = 1.0
            self.sigma2 = 1.0
            self.h1 = 1.0
            self.h2 = -1.0
            self.bump_w = 0.5

    def a_tot(self, u=0.0) -> float:
        """2a(u) = sigma1^2 + sigma12(u)^2, the signal quadratic-variation
        rate (twice the Ito diffusion coefficient a), with u = u_s the
        correlation control of G2, B2, G3, A2 (ignored elsewhere).  The
        generator uses a_tot()/2; the Lyapunov matrix S uses a_tot()."""
        ctrl = self.benchmark in ("G2", "B2", "G3", "A2")
        s12 = self.sigma12 + (self.g_s12 * u if ctrl else 0.0)
        return self.sigma1 ** 2 + s12 ** 2

    def sigma2_u(self, unu=0.0):
        """Observation volatility s(u_nu) = sigma2 (1 - nu_gain u_nu) of A2
        and M2 (sigma2 elsewhere); for u_nu in [unu_lo, unu_hi] = [0, 1] it
        lies in [sigma2 (1 - nu_gain), sigma2]."""
        if self.benchmark in ("A2", "M2"):
            return self.sigma2 * (1.0 - self.nu_gain * unu)
        return self.sigma2

    def unu_index(self):
        """Index of the sensing control u_nu in the control vector (A2: 2,
        M2: 3), None for benchmarks without one."""
        return {"A2": 2, "M2": 3}.get(self.benchmark)

    def u_bounds(self):
        """Per-control box (lo, hi), float64 arrays of length n_ctrl():
        [u_lo, u_hi] for every control except u_nu, which lies in
        [unu_lo, unu_hi].  Every minimisation, clamp, action space and
        reference solver reads the box from here."""
        q = self.n_ctrl()
        lo = np.full(q, float(self.u_lo))
        hi = np.full(q, float(self.u_hi))
        k = self.unu_index()
        if k is not None:
            lo[k], hi[k] = float(self.unu_lo), float(self.unu_hi)
        return lo, hi

    def ctrl_box(self, i):
        """(lo, hi) of control channel i as python floats (u_bounds())."""
        lo, hi = self.u_bounds()
        return float(lo[i]), float(hi[i])

    def has_control(self) -> bool:
        return self.benchmark in ("G2", "B2", "G3", "A2", "M2")

    def n_ctrl(self) -> int:
        return {"G2": 5, "B2": 3, "G3": 3, "A2": 3,
                "M2": 4}.get(self.benchmark, 0)

    def is_carousel(self) -> bool:
        """True for the 2-d-signal carousel benchmarks M1/M2 (tensor
        pairing keys, carousel_moments cost quadratures)."""
        return self.benchmark in ("M1", "M2")

    def carousel_a11(self) -> float:
        """a_11 = sigma1^2 of the M quadratic-variation matrix (W loads
        only e_2); same 2a convention as a_tot()."""
        return self.sigma1 ** 2

    def carousel_a22(self, u_s=0.0):
        """a_22(u_s) = sigma1^2 + (sigma12 + g_s12 u_s)^2 of the M
        quadratic-variation matrix (u_s controlled in M2 only); >= sigma1^2
        for every control.  Same 2a convention as a_tot()."""
        ctrl = self.benchmark == "M2"
        s12 = self.sigma12 + (self.g_s12 * u_s if ctrl else 0.0)
        return self.sigma1 ** 2 + s12 ** 2

    def carousel_push_dirs(self, x):
        """M2 drift-control directions (dir_r, dir_t) =
        (x, x_perp) / sqrt(1 + |x|^2) at x (..., 2), numpy or torch."""
        s = (x ** 2).sum(-1, keepdims=True) if not torch.is_tensor(x) \
            else (x ** 2).sum(-1, keepdim=True)
        q = 1.0 / (1.0 + s) ** 0.5
        if torch.is_tensor(x):
            perp = torch.stack([-x[..., 1], x[..., 0]], dim=-1)
        else:
            perp = np.stack([-x[..., 1], x[..., 0]], axis=-1)
        return q * x, q * perp

    def is_bimodal(self) -> bool:
        """True for the 1-d bounded-drift benchmarks B1/B2 and A1/A2;
        gates the quadrature drift/observation pairings AF/OB/OM0."""
        return self.benchmark in ("B1", "B2", "A1", "A2")

    def is_bistable(self) -> bool:
        """True for the bistable well benchmarks A1/A2."""
        return self.benchmark in ("A1", "A2")

    def has_bump_costs(self) -> bool:
        """True for A1/A2, B1/B2, M1/M2, whose costs go through the bump
        pairings (<f, pi> = <g, pi> = GB0 + phi(y) M0 with phi =
        obs_cost_derivs, nonzero for B only).  The x-quadrature keys come
        from bump_moments (A/B) or carousel_moments (M; GB2 -> GB2X/GB2Y,
        GB1 -> GDR/GDT), so callers test is_carousel() first.  The q/qT
        weights apply only to the linear family."""
        return self.benchmark in ("A1", "A2", "B1", "B2", "M1", "M2")

    def bistable_c(self) -> float:
        """The bistable drift's saturation constant c = tanh(x_star)^2."""
        return float(np.tanh(self.x_star)) ** 2

    def drift_fn(self, x):
        """Signal drift b1 at u = 0 (numpy or torch): theta*x for the
        linear family (the kappa*y part is added where it enters), the
        B, A and M drifts documented at the benchmark switch (x of shape
        (..., 2) for M)."""
        if self.is_carousel():
            if torch.is_tensor(x):
                s = (x ** 2).sum(-1, keepdim=True)
                f = torch.tanh(1.0 - s)
                perp = torch.stack([-x[..., 1], x[..., 0]], dim=-1)
            else:
                s = (x ** 2).sum(-1, keepdims=True)
                f = np.tanh(1.0 - s)
                perp = np.stack([-x[..., 1], x[..., 0]], axis=-1)
            return (f * x + perp) / (1.0 + s) ** 0.5
        if self.is_bistable():
            c = self.bistable_c()
            th = torch.tanh(x) if torch.is_tensor(x) else np.tanh(x)
            return self.mu_a * th * (1.0 - th ** 2 / c)
        if self.is_bimodal():
            if torch.is_tensor(x):
                return self.b_amp * self.mu_b * torch.tanh(self.mu_b * x)
            return self.b_amp * self.mu_b * np.tanh(self.mu_b * x)
        return self.theta * x

    def drift_pair(self, x):
        """(b1(x), b1'(x)) for the bounded-drift benchmarks, numpy or
        torch.  For M (x (..., 2)) the second element is the Jacobian
        (..., 2, 2):
            J = -q^3 (f x + x_perp) x' + q [f I + R - 2(1-f^2) x x'],
        q = (1+|x|^2)^{-1/2}, f = tanh(1-|x|^2), R = [[0,-1],[1,0]]."""
        if self.is_carousel():
            tt = torch.is_tensor(x)
            if tt:
                s = (x ** 2).sum(-1, keepdim=True)
                f = torch.tanh(1.0 - s)
                perp = torch.stack([-x[..., 1], x[..., 0]], dim=-1)
            else:
                s = (x ** 2).sum(-1, keepdims=True)
                f = np.tanh(1.0 - s)
                perp = np.stack([-x[..., 1], x[..., 0]], axis=-1)
            q = 1.0 / (1.0 + s) ** 0.5
            b = q * (f * x + perp)
            outer = (lambda a, c: a[..., :, None] * c[..., None, :])
            eye_r = [[f[..., 0], -(0.0 * f[..., 0] + 1.0)],
                     [0.0 * f[..., 0] + 1.0, f[..., 0]]]
            if tt:
                fIR = torch.stack([torch.stack(row, dim=-1)
                                   for row in eye_r], dim=-2)
            else:
                fIR = np.stack([np.stack(row, axis=-1)
                                for row in eye_r], axis=-2)
            J = (-(q ** 3)[..., None] * outer(f * x + perp, x)
                 + q[..., None] * (fIR - 2.0 * (1.0 - f ** 2)[..., None]
                                   * outer(x, x)))
            return b, J
        if self.is_bistable():
            c = self.bistable_c()
            th = torch.tanh(x) if torch.is_tensor(x) else np.tanh(x)
            f = self.mu_a * th * (1.0 - th ** 2 / c)
            fp = self.mu_a * (1.0 - th ** 2) * (1.0 - 3.0 * th ** 2 / c)
            return f, fp
        if self.is_bimodal():
            th = (torch.tanh(self.mu_b * x) if torch.is_tensor(x)
                  else np.tanh(self.mu_b * x))
            return (self.b_amp * self.mu_b * th,
                    self.b_amp * self.mu_b ** 2 * (1.0 - th ** 2))
        raise ValueError("drift_pair is for the bounded-drift benchmarks")

    def drift_strip_mu(self) -> float:
        """Pole scale of the bounded drift in x (mu_b for B, 1 for A);
        sets the trapezoid spacing of _tanh_gauss_nodes."""
        return 1.0 if self.is_bistable() else self.mu_b

    def observation_fn(self, x, y):
        """Whitened observation h = b2/sigma2 at u = 0 (numpy or torch):
        tanh(h1 x + h2 y)/sigma2 for A/B/M, (h1 x + h2 y)/sigma2 for the
        linear family.  For M pass x = x_1.  Control dependence (shifts,
        A2/M2's 1/s(u_nu)) is applied by the callers."""
        z = self.h1 * x + self.h2 * y
        if self.is_bimodal() or self.is_carousel():
            if torch.is_tensor(z):
                return torch.tanh(z) / self.sigma2
            return np.tanh(z) / self.sigma2
        return z / self.sigma2

    def has_analytic(self) -> bool:
        return self.benchmark == "G1"


# --------------------------------------------------------------------------
# Analytic G1 value (validation only, never used by the solver)
#
# V*(pi,y,t) = P11(tau) M2 + 2 P12(tau) M1 y + (P22(tau) y^2 + r(tau)) M0,
# tau = T - t, M_k = \int x^k pi(x) dx, with
#   P' = M^T P + P M + Q - gamma P,   P(0) = Q_T,
#   r' = tr(S P) - gamma r,           r(0) = 0,
#   M = [[theta, kappa], [h1, h2]],
#   S = [[sigma1^2 + sigma12^2, sigma12 sigma2],
#        [sigma12 sigma2,        sigma2^2     ]]   (correlated noise).
# For G2/G3 this zero-control value is the base of the FD reference
# (dhgm_fd_baseline.py) and of the dual-effect margin E[V_A - V]/E|V_A|.
# --------------------------------------------------------------------------

class AnalyticSolution:
    def __init__(self, mdl: Model):
        from scipy.integrate import solve_ivp

        if not mdl.has_analytic():
            raise ValueError("no analytic solution for benchmark %s" % mdl.benchmark)
        self.mdl = mdl
        M = np.array([[mdl.theta, mdl.kappa],
                      [mdl.h1, mdl.h2]])
        Q = np.array([[mdl.qx, mdl.qxy], [mdl.qxy, mdl.qy]])
        S = np.array([[mdl.a_tot(), mdl.sigma12 * mdl.sigma2],
                      [mdl.sigma12 * mdl.sigma2, mdl.sigma2 ** 2]])
        self.M, self.Q, self.S = M, Q, S
        g = mdl.gamma

        def rhs(_tau, p):
            P = np.array([[p[0], p[1]], [p[1], p[2]]])
            dP = M.T @ P + P @ M + Q - g * P
            dr = np.trace(S @ P) - g * p[3]
            return [dP[0, 0], dP[0, 1], dP[1, 1], dr]

        p0 = [mdl.qTx, mdl.qTxy, mdl.qTy, 0.0]
        sol = solve_ivp(rhs, (0.0, mdl.T), p0, dense_output=True,
                        rtol=1e-12, atol=1e-14, max_step=mdl.T / 50)
        assert sol.success
        self._sol = sol

    def P_r(self, tau):
        """P11, P12, P22, r at tau (vectorised)."""
        tau = np.atleast_1d(np.asarray(tau, dtype=float))
        vals = self._sol.sol(np.clip(tau, 0.0, self.mdl.T))
        return vals[0], vals[1], vals[2], vals[3]

    def P_r_dot(self, tau):
        """Time derivatives (P11', P12', P22', r') at tau, via the ODE rhs
        (with the discount reaction term -gamma*P, -gamma*r)."""
        P11, P12, P22, r = self.P_r(tau)
        m, Q, S, g = self.M, self.Q, self.S, self.mdl.gamma
        dP11 = 2 * (m[0, 0] * P11 + m[1, 0] * P12) + Q[0, 0] - g * P11
        dP12 = (m[0, 0] * P12 + m[1, 0] * P22
                + P11 * m[0, 1] + P12 * m[1, 1]) + Q[0, 1] - g * P12
        dP22 = 2 * (m[0, 1] * P12 + m[1, 1] * P22) + Q[1, 1] - g * P22
        dr = S[0, 0] * P11 + 2 * S[0, 1] * P12 + S[1, 1] * P22 - g * r
        return dP11, dP12, dP22, dr

    def value(self, M0, M1, M2, y, t):
        P11, P12, P22, r = self.P_r(self.mdl.T - np.asarray(t, dtype=float))
        return P11 * M2 + 2 * P12 * M1 * y + (P22 * y ** 2 + r) * M0

    def matrix_exponential_check(self, tau: float) -> float:
        """Independent check of the ODE solution against expm(B tau) p(0)."""
        from scipy.linalg import expm
        mdl = self.mdl
        th, ka, s2, h1, h2 = mdl.theta, mdl.kappa, mdl.sigma2, mdl.h1, mdl.h2
        g = mdl.gamma
        B = np.array([
            [2 * th - g, 2 * h1, 0, 0, mdl.qx],
            [ka, th + h2 - g, h1, 0, mdl.qxy],
            [0, 2 * ka, 2 * h2 - g, 0, mdl.qy],
            [mdl.a_tot(), 2 * mdl.sigma12 * s2, s2 ** 2, -g, 0],
            [0, 0, 0, 0, 0]])
        p0 = np.array([mdl.qTx, mdl.qTxy, mdl.qTy, 0.0, 1.0])
        p_exp = expm(B * tau) @ p0
        p_ode = np.array([v.item() for v in self.P_r(tau)])
        return float(np.max(np.abs(p_exp[:4] - p_ode)))


# --------------------------------------------------------------------------
# Belief sampling: random unnormalised Gaussian mixtures (the collocation
# and evaluation measures; the solver sees beliefs only through the lifting).
# --------------------------------------------------------------------------

# Half-width h of the collocation (training) measure's component means,
# U[-h, h] (every coordinate on M), per benchmark family (first letter of
# the name): 4 on B, whose unstable drift carries beliefs far from where
# they start; 3 on A and M; 2 on G (and the retired Q), equal to the
# evaluation range.  October 2026 ablations: on G2, training on U[-3, 3]
# biased the second derivatives of the greedy critics at the beliefs the
# controlled flow visits (closed-loop gap 0.25-0.56% of V_ref, against
# ~0.03% on U[-2, 2]); on A2 the Hermite greedy policy trained on U[-4, 4]
# at p = 40 closed ~5 points less of the no-control-to-full-information gap
# than on U[-3, 3]; M1 errors quintupled at U[-4, 4].  It is the ONLY place
# the training mean range is set: every training consumer obtains its
# measure from collocation_scfg(benchmark).
COLLOC_MEAN_HALFWIDTH = {"G": 2.0, "Q": 2.0, "M": 3.0, "A": 3.0, "B": 4.0}

# Half-width of the EVALUATION measure's component means, U[-2, 2], the
# same for every benchmark: every held-out accuracy number (evaluate(),
# run_experiment's record, the supervised floors' held-out stream, the
# open-loop scoring of dhgm_compare*.py) is
# measured on evaluation_scfg(benchmark), the benchmark's collocation
# measure with the means narrowed to U[-2, 2].  It contains the
# closed-loop initial beliefs.  On A, B and M it stays away from the edge
# of the trained region, where the residual constrains the network least;
# on G (and Q) it EQUALS the training range since 2026-10-20,
# because the wider G training range biased the greedy critics' second
# derivatives at the beliefs the closed loop visits (see
# COLLOC_MEAN_HALFWIDTH).
EVAL_MEAN_HALFWIDTH = 2.0

# Quadrature grids (Gauss--Legendre on [-L, L], n_grid nodes) of the
# grid-based liftings, ONE table for every benchmark, sized for the
# widest collocation measure (B since 2026-10-20: means
# U[-4, 4], sds U[0.2, 2], so belief mass reaches |x| ~ 12 and a
# component at 4 with sd 2 still has 1e-9 of its mass beyond 16), which
# contains the means-U[-3, 3] measure of A and M and the means-U[-2, 2]
# measure of G.  The entries equal the class defaults
# (test_lift_defaults); lifting_for() applies them,
# checkpoints carry the grid in lift_kwargs_resolved and load_net checks
# it against this table (check_lift_grid).  Measured on 4096 beliefs of
# the means-U[-4, 4] measure plus single components (sd 2 and 0.2 at
# |m| <= 4), against
# exact moments and much finer/wider equispaced-trapezoid references
# (L = 28-30, spacing <= 0.005): mass/M1/M2 errors <= 2e-13 relative and
# every pairing/chart key <= 5e-13 relative (hermite, hermite2), <= 2e-12
# (hell, entropic), <= 7e-12 (wquant; <= 4e-11 in its A/B observation
# keys) -- the residual is roundoff of the float64 Gauss--Legendre weights
# (~1e-13) amplified by oscillating kernels (eta_39; the order-39
# Legendre windows of wquant).  The former
# grids lost mass on this measure: hermite on [-16, 16] 1e-9, hermite2 on
# [-16, 16]^2 5e-9 in M2, the charts on [-16, 16] ~1e-9.  The spacing
# 2L/n_grid is 0.0133 (hermite), 0.01 (charts) and 0.04 (hermite2 per
# axis).
COLLOC_LIFT_GRID = {
    "hermite": {"L": 20.0, "n_grid": 3000},
    "wquant": {"L": 20.0, "n_grid": 4000},
    "hell": {"L": 20.0, "n_grid": 4000},
    "entropic": {"L": 20.0, "n_grid": 4000},
    "hermite2": {"L": 20.0, "n_grid": 1000},
}


@dataclasses.dataclass
class SamplerConfig:
    # A belief measure (collocation or evaluation): K ~ U{1..K_max}
    # components with means U[mean_lo, mean_hi], sds U[sd_lo, sd_hi], raw
    # weights U(0.3, 1) rescaled to a total mass U[mass_lo, mass_hi];
    # y ~ N(0, y_sd^2), t ~ U[0, T].  K_max = 1 gives the single-Gaussian
    # slice on which the G2/G3 FD references are exact.  The total mass is
    # 1: the value is homogeneous of degree one, so a random mass would
    # only reweight the squared residuals by c_0^2 and cut the effective
    # sample size.  The homogeneity ablation's non-homogeneous head is the
    # one network that trains on a mass range (mass_lo = 0.25,
    # mass_hi = 4).  The mean range defaults to the widest training range
    # of COLLOC_MEAN_HALFWIDTH; obtain a benchmark's training measure from
    # collocation_scfg(benchmark) and its evaluation measure from
    # evaluation_scfg(benchmark).
    K_max: int = 10
    mass_lo: float = 1.0
    mass_hi: float = 1.0
    mean_lo: float = -max(COLLOC_MEAN_HALFWIDTH.values())
    mean_hi: float = max(COLLOC_MEAN_HALFWIDTH.values())
    sd_lo: float = 0.2
    sd_hi: float = 2.0
    y_sd: float = 2.5


def collocation_scfg(benchmark, **overrides) -> SamplerConfig:
    """The collocation (TRAINING) measure of `benchmark` (a name or a
    Model): the default SamplerConfig with component means U[-h, h], h =
    COLLOC_MEAN_HALFWIDTH of the benchmark's family (B: 4; A, M: 3;
    G, Q: 2),
    plus field overrides
    (e.g. K_max=1 for the G2/G3 single-Gaussian slice, a mass range for
    the non-homogeneous head).
    Training draws every belief from it (collocation, standardisation
    presample, actor-critic draws, the supervised floors' fit); held-out
    accuracy is measured on evaluation_scfg(benchmark) (narrower on A, B
    and M; the same mean range on G)."""
    b = getattr(benchmark, "benchmark", benchmark)
    h = float(COLLOC_MEAN_HALFWIDTH[b[0]])
    kw = dict(mean_lo=-h, mean_hi=h)
    kw.update(overrides)
    return dataclasses.replace(SamplerConfig(), **kw)


def evaluation_scfg(benchmark, **overrides) -> SamplerConfig:
    """The EVALUATION measure of `benchmark` (a name or a Model): its
    collocation measure collocation_scfg(benchmark) with the component
    means narrowed to U[-EVAL_MEAN_HALFWIDTH, EVAL_MEAN_HALFWIDTH] =
    U[-2, 2] (the same for every benchmark); unit mass, sds, K_max, y and
    t are the collocation measure's.  Field overrides apply last (e.g.
    K_max=1 for the G2/G3 single-Gaussian stream).  Every held-out
    accuracy number is measured on it (seed 123 for the K <= 10 stream,
    1234 for the K = 1 stream; training uses seed 0)."""
    h = float(EVAL_MEAN_HALFWIDTH)
    kw = dict(mean_lo=-h, mean_hi=h)
    kw.update(overrides)
    return collocation_scfg(benchmark, **kw)


# The evaluation measure (K <= 10, means U[-2, 2], every benchmark), kept
# for callers that pass an explicit measure.
EVAL_SCFG = evaluation_scfg("G1")
# A non-homogeneous head (TrainConfig(homogeneous=False), G1) trains on a
# mass range: without
# the c_0 factor the network must learn the mass direction.  Its held-out
# evaluation is on the unit-mass evaluation_scfg("G1") like every cell.
NONHOMOG_SCFG = collocation_scfg("G1", mass_lo=0.25, mass_hi=4.0)


def sample_mixtures(rng: np.random.Generator, n: int, cfg: SamplerConfig, T: float):
    """Returns mixture params padded to K_max (zero-mass padding), y, t."""
    K = rng.integers(1, cfg.K_max + 1, size=n)
    r = rng.uniform(0.3, 1.0, size=(n, cfg.K_max))
    mask = np.arange(cfg.K_max)[None, :] < K[:, None]
    r = r * mask
    mass = rng.uniform(cfg.mass_lo, cfg.mass_hi, size=n)
    r = r * (mass / r.sum(axis=1))[:, None]
    m = rng.uniform(cfg.mean_lo, cfg.mean_hi, size=(n, cfg.K_max)) * mask
    sd = rng.uniform(cfg.sd_lo, cfg.sd_hi, size=(n, cfg.K_max))
    v = (sd ** 2) * mask + (1.0 - mask)         # dummy var 1 on padding
    y = rng.normal(0.0, cfg.y_sd, size=n)
    t = rng.uniform(0.0, T, size=n)
    return r, m, v, y, t


def sample_mixtures2(rng: np.random.Generator, n: int, cfg: SamplerConfig,
                     T: float):
    """2-d twin of sample_mixtures for the carousel benchmarks:
    axis-aligned Gaussian components with m, v of shape (n, K_max, 2),
    each axis drawn as in the 1-d sampler (same draw order)."""
    K = rng.integers(1, cfg.K_max + 1, size=n)
    r = rng.uniform(0.3, 1.0, size=(n, cfg.K_max))
    mask = np.arange(cfg.K_max)[None, :] < K[:, None]
    r = r * mask
    mass = rng.uniform(cfg.mass_lo, cfg.mass_hi, size=n)
    r = r * (mass / r.sum(axis=1))[:, None]
    m = rng.uniform(cfg.mean_lo, cfg.mean_hi,
                    size=(n, cfg.K_max, 2)) * mask[:, :, None]
    sd = rng.uniform(cfg.sd_lo, cfg.sd_hi, size=(n, cfg.K_max, 2))
    v = (sd ** 2) * mask[:, :, None] + (1.0 - mask[:, :, None])
    y = rng.normal(0.0, cfg.y_sd, size=n)
    t = rng.uniform(0.0, T, size=n)
    return r, m, v, y, t


def sample_beliefs(mdl, rng: np.random.Generator, n: int,
                   cfg: SamplerConfig):
    """sample_mixtures2 for the carousel benchmarks, sample_mixtures
    otherwise."""
    if mdl.is_carousel():
        return sample_mixtures2(rng, n, cfg, mdl.T)
    return sample_mixtures(rng, n, cfg, mdl.T)


# --------------------------------------------------------------------------
# Linear liftings.  pairings(r, m, v, mdl, y) turns a batch of mixture
# beliefs into the pairing data of the residual (1-d keys):
#   c   (n,p) : c_j   = int psi_j   pi
#   B1  (n,p) : B1_j  = int x psi_j pi
#   A1  (n,p) : A1_j  = int x psi_j'  pi
#   A2  (n,p) : A2_j  = int psi_j'  pi
#   A3  (n,p) : A3_j  = int psi_j'' pi
#   M0, M1, M2 (n,)   : moments of pi
# plus, for the bounded-drift benchmarks, AF_j = int b1 psi_j' pi,
# OB_j = int h psi_j pi and OM0 = int h pi.  The 2-d keys are listed at
# _ProductGH2Lifting.  v = 0 marks an atomic batch (the particle clouds of
# the closed-loop rollouts), paired exactly at the atoms.
# --------------------------------------------------------------------------

def _gh_rule(v, xi, om):
    """The Gauss--Hermite rule (xi, om), or the single exact node for an
    atomic batch (v = 0)."""
    if not v.any():
        return np.array([0.0]), np.array([np.sqrt(np.pi)])
    return xi, om


def _trap_rule(v, build):
    """The standardised trapezoid rule `build()`, or the single exact
    node for an atomic batch (v = 0)."""
    if not v.any():
        return np.array([0.0]), np.array([1.0])
    return build()


class _TorchPairingMixin:
    """Torch twin (`pairings_torch`) of the numpy `pairings` quadratures,
    checked for agreement in dhgm_tests.py.  Mixture parameters still
    come from the numpy sampler, so the collocation stream does not
    depend on the device."""

    def _tt(self, name: str, device):
        """Per-device cache of a numpy attribute as a torch tensor."""
        cache = self.__dict__.setdefault("_torch_cache", {})
        key = (name, str(device))
        if key not in cache:
            cache[key] = torch.as_tensor(getattr(self, name), device=device)
        return cache[key]


class HermiteLifting(_TorchPairingMixin):
    """Raw-density lifting: scaled Hermite functions
    psi_j(x) = delta^{-1/2} eta_{j-1}(x/delta) (orthonormal in L^2(R));
    beliefs are evaluated on a global Gauss--Legendre grid on [-L, L]."""

    name = "hermite"

    def __init__(self, p: int = 40, delta: float = 1.0,
                 L: float = 20.0, n_grid: int = 3000):
        # delta = 1: the unit basis scale, shared by every 1-d benchmark
        # (and by the tensor map hermite2).  p = 40: eta_39 oscillates
        # out to |x| ~ sqrt(2p) ~ 9, so the frame resolves the tails of
        # the widest (B) collocation measure, means U[-4, 4] (p = 20
        # reached ~6).
        # L = 20, n_grid = 3000 (COLLOC_LIFT_GRID; spacing
        # 2L/n = 0.0133, >= 34 nodes per wavelength of eta_39) keep the
        # mass at 1e-13 on that measure and resolve its narrowest
        # components (sd 0.2).
        self.p, self.delta = p, delta
        x, w = np.polynomial.legendre.leggauss(n_grid)
        self.xgrid = L * x
        self.wgrid = L * w
        # Hermite functions eta_0..eta_{p+1} and derivatives on the grid
        xs = self.xgrid / delta
        H = np.zeros((p + 2, n_grid))
        H[0] = np.pi ** (-0.25) * np.exp(-xs ** 2 / 2.0)
        if p + 2 > 1:
            H[1] = np.sqrt(2.0) * xs * H[0]
        for k in range(2, p + 2):
            H[k] = xs * np.sqrt(2.0 / k) * H[k - 1] - np.sqrt((k - 1) / k) * H[k - 2]
        Hp = np.zeros((p + 1, n_grid))     # eta_k'
        for k in range(p + 1):
            lower = np.sqrt(k / 2.0) * H[k - 1] if k >= 1 else 0.0
            Hp[k] = lower - np.sqrt((k + 1) / 2.0) * H[k + 1]
        Hpp = np.zeros((p, n_grid))        # eta_k''
        for k in range(p):
            lower = np.sqrt(k / 2.0) * Hp[k - 1] if k >= 1 else 0.0
            Hpp[k] = lower - np.sqrt((k + 1) / 2.0) * Hp[k + 1]
        self.Psi = H[:p] / np.sqrt(delta)
        self.dPsi = Hp[:p] / delta ** 1.5
        self.ddPsi = Hpp[:p] / delta ** 2.5

    def density_on_grid(self, r, m, v):
        """Mixture densities on the grid (n, g); the pairings see only these
        values."""
        x = self.xgrid[None, None, :]
        comp = np.exp(-(x - m[:, :, None]) ** 2 / (2 * v[:, :, None]))
        comp = comp / np.sqrt(2 * np.pi * v[:, :, None])
        return np.einsum("nk,nkg->ng", r, comp)

    def _basis(self, x):
        """Basis (psi, dpsi, ddpsi) at arbitrary points, each (..., p), for
        the atomic pairings."""
        xs = x / self.delta
        H = [np.pi ** (-0.25) * np.exp(-xs ** 2 / 2.0)]
        for k in range(1, self.p + 2):
            Hk = xs * np.sqrt(2.0 / k) * H[-1]
            if k >= 2:
                Hk = Hk - np.sqrt((k - 1) / k) * H[-2]
            H.append(Hk)
        Hp = [(np.sqrt(k / 2.0) * H[k - 1] if k else 0.0)
              - np.sqrt((k + 1) / 2.0) * H[k + 1]
              for k in range(self.p + 1)]
        Hpp = [(np.sqrt(k / 2.0) * Hp[k - 1] if k else 0.0)
               - np.sqrt((k + 1) / 2.0) * Hp[k + 1]
               for k in range(self.p)]
        return (np.stack(H[:self.p], axis=-1) / np.sqrt(self.delta),
                np.stack(Hp[:self.p], axis=-1) / self.delta ** 1.5,
                np.stack(Hpp, axis=-1) / self.delta ** 2.5)

    def _basis_torch(self, x):
        """Torch twin of _basis (same recurrence)."""
        xs = x / self.delta
        H = [np.pi ** (-0.25) * torch.exp(-xs ** 2 / 2.0)]
        for k in range(1, self.p + 2):
            Hk = xs * np.sqrt(2.0 / k) * H[-1]
            if k >= 2:
                Hk = Hk - np.sqrt((k - 1) / k) * H[-2]
            H.append(Hk)
        Hp = [(np.sqrt(k / 2.0) * H[k - 1] if k else 0.0)
              - np.sqrt((k + 1) / 2.0) * H[k + 1]
              for k in range(self.p + 1)]
        Hpp = [(np.sqrt(k / 2.0) * Hp[k - 1] if k else 0.0)
               - np.sqrt((k + 1) / 2.0) * Hp[k + 1]
               for k in range(self.p)]
        return (torch.stack(H[:self.p], dim=-1) / np.sqrt(self.delta),
                torch.stack(Hp[:self.p], dim=-1) / self.delta ** 1.5,
                torch.stack(Hpp, dim=-1) / self.delta ** 2.5)

    def pairings(self, r, m, v, mdl=None, y=None):
        if not v.any():
            # atomic measure sum_i r_i delta_{m_i}: exact sums at the atoms
            psi, dpsi, ddpsi = self._basis(m)
            out = dict(c=np.einsum("nk,nkp->np", r, psi),
                       B1=np.einsum("nk,nk,nkp->np", r, m, psi),
                       A1=np.einsum("nk,nk,nkp->np", r, m, dpsi),
                       A2=np.einsum("nk,nkp->np", r, dpsi),
                       A3=np.einsum("nk,nkp->np", r, ddpsi),
                       M0=r.sum(axis=1), M1=(r * m).sum(axis=1),
                       M2=(r * m ** 2).sum(axis=1))
            if mdl is not None and mdl.is_bimodal():
                out["AF"] = np.einsum("nk,nk,nkp->np", r,
                                      mdl.drift_fn(m), dpsi)
                if y is None:
                    raise ValueError("B1/B2 observation pairings require y")
                h = mdl.observation_fn(m, np.asarray(y)[:, None])
                out.update(OB=np.einsum("nk,nk,nkp->np", r, h, psi),
                           OM0=(r * h).sum(axis=1))
            return out
        pi = self.density_on_grid(r, m, v)              # (n, g)
        wpi = pi * self.wgrid[None, :]                  # quadrature row
        x = self.xgrid
        c = wpi @ self.Psi.T
        B1 = wpi @ (x[None, :] * self.Psi).T
        A1 = wpi @ (x[None, :] * self.dPsi).T
        A2 = wpi @ self.dPsi.T
        A3 = wpi @ self.ddPsi.T
        M0 = wpi.sum(axis=1)
        M1 = wpi @ x
        M2 = wpi @ (x ** 2)
        out = dict(c=c, B1=B1, A1=A1, A2=A2, A3=A3, M0=M0, M1=M1, M2=M2)
        if mdl is not None and mdl.is_bimodal():
            # AF_j = <b1 psi_j', pi>
            out["AF"] = wpi @ (mdl.drift_fn(x)[None, :] * self.dPsi).T
            if y is None:
                raise ValueError("B1/B2 observation pairings require y")
            h = mdl.observation_fn(x[None, :], np.asarray(y)[:, None])
            wh = wpi * h
            out.update(OB=wh @ self.Psi.T, OM0=wh.sum(axis=1))
        return out

    def pairings_torch(self, r, m, v, device, mdl=None, y=None):
        rt = torch.as_tensor(r, device=device)
        mt = torch.as_tensor(m, device=device)
        vt = torch.as_tensor(v, device=device)
        if not bool(vt.any()):
            psi, dpsi, ddpsi = self._basis_torch(mt)
            out = dict(c=torch.einsum("nk,nkp->np", rt, psi),
                       B1=torch.einsum("nk,nk,nkp->np", rt, mt, psi),
                       A1=torch.einsum("nk,nk,nkp->np", rt, mt, dpsi),
                       A2=torch.einsum("nk,nkp->np", rt, dpsi),
                       A3=torch.einsum("nk,nkp->np", rt, ddpsi),
                       M0=rt.sum(dim=1), M1=(rt * mt).sum(dim=1),
                       M2=(rt * mt ** 2).sum(dim=1))
            if mdl is not None and mdl.is_bimodal():
                out["AF"] = torch.einsum("nk,nk,nkp->np", rt,
                                         mdl.drift_fn(mt), dpsi)
                if y is None:
                    raise ValueError("B1/B2 observation pairings require y")
                yt = torch.as_tensor(y, device=device)
                h = mdl.observation_fn(mt, yt[:, None])
                out.update(OB=torch.einsum("nk,nk,nkp->np", rt, h, psi),
                           OM0=(rt * h).sum(dim=1))
            return out
        xg = self._tt("xgrid", device)
        comp = torch.exp(-(xg[None, None, :] - mt[:, :, None]) ** 2
                         / (2 * vt[:, :, None]))
        comp = comp / torch.sqrt(2 * np.pi * vt[:, :, None])
        pi = torch.einsum("nk,nkg->ng", rt, comp)
        wpi = pi * self._tt("wgrid", device)[None, :]
        x = xg
        Psi, dPsi, ddPsi = (self._tt(n, device)
                            for n in ("Psi", "dPsi", "ddPsi"))
        c = wpi @ Psi.T
        B1 = wpi @ (x[None, :] * Psi).T
        A1 = wpi @ (x[None, :] * dPsi).T
        A2 = wpi @ dPsi.T
        A3 = wpi @ ddPsi.T
        M0 = wpi.sum(dim=1)
        M1 = wpi @ x
        M2 = wpi @ (x ** 2)
        out = dict(c=c, B1=B1, A1=A1, A2=A2, A3=A3, M0=M0, M1=M1, M2=M2)
        if mdl is not None and mdl.is_bimodal():
            out["AF"] = wpi @ (mdl.drift_fn(x)[None, :] * dPsi).T
            if y is None:
                raise ValueError("B1/B2 observation pairings require y")
            yt = torch.as_tensor(y, device=device)
            h = mdl.observation_fn(x[None, :], yt[:, None])
            wh = wpi * h
            out.update(OB=wh @ Psi.T, OM0=wh.sum(dim=1))
        return out



class _GaussHermiteLifting(_TorchPairingMixin):
    """Liftings whose pairings are per-component Gauss--Hermite
    quadratures.  Subclasses set self.p, self.xi, self.om and implement
    _psi(x) -> (psi, dpsi, ddpsi), each (..., p), and its torch twin
    _psi_torch.  Nodes come from scipy's roots_hermite: numpy's hermgauss
    overflows to NaN beyond a few hundred nodes.

    With large node counts the (n, K, q, p) intermediates reach tens of
    GB, so gh_chunk accumulates the node sum over slices.

    The node counts are set by the bounded-drift pairing
    AF = <pi, b1 psi'> of the is_bimodal() benchmarks: the tanh poles at
    Im x = pi/(2 mu) limit Gauss--Hermite to geometric convergence, far
    slower than for the frame itself.  Each subclass's default (2400
    nodes) reaches float64 roundoff on every pairing at sd = 2
    (SamplerConfig.sd_hi): against 4800 nodes and against closed forms,
    errors are <= 5e-14 of the kernel's sup norm on the means-U[-4, 4]
    measure (B's training measure, which contains every other one).
    Relative to a wide belief's own (exponentially small) high-frequency
    or curvature pairings the error is larger (A3 of fourier 1.5e-11,
    mixture 2.8e-12) and GROWS with the node count: it is the ~1e-13
    roundoff of scipy's Gauss--Hermite weights, not truncation."""

    gh_chunk = None

    def _gh_slices(self, q):
        step = self.gh_chunk or q
        return [(q0, min(q0 + step, q)) for q0 in range(0, q, step)]

    def pairings(self, r, m, v, mdl=None, y=None):
        xi, om = _gh_rule(v, self.xi, self.om)
        acc = None
        yb = None if y is None else np.asarray(y)[:, None, None]
        for q0, q1 in self._gh_slices(len(xi)):
            # nodes per component: x = m + sqrt(2 v) xi   (n, K, q)
            x = m[:, :, None] \
                + np.sqrt(2.0 * v)[:, :, None] * xi[None, None, q0:q1]
            wts = (r[:, :, None] * om[None, None, q0:q1]) \
                / np.sqrt(np.pi)
            psi, dpsi, ddpsi = self._psi(x)       # (n, K, q, p)
            out = dict(c=np.einsum("nkq,nkqp->np", wts, psi),
                       B1=np.einsum("nkq,nkq,nkqp->np", wts, x, psi),
                       A1=np.einsum("nkq,nkq,nkqp->np", wts, x, dpsi),
                       A2=np.einsum("nkq,nkqp->np", wts, dpsi),
                       A3=np.einsum("nkq,nkqp->np", wts, ddpsi),
                       M0=wts.sum(axis=(1, 2)),
                       M1=np.einsum("nkq,nkq->n", wts, x),
                       M2=np.einsum("nkq,nkq->n", wts, x ** 2))
            if mdl is not None and mdl.is_bimodal():
                out["AF"] = np.einsum("nkq,nkq,nkqp->np", wts,
                                      mdl.drift_fn(x), dpsi)
                if y is None:
                    raise ValueError("B1/B2 observation pairings require y")
                h = mdl.observation_fn(x, yb)
                wh = wts * h
                out.update(OB=np.einsum("nkq,nkqp->np", wh, psi),
                           OM0=wh.sum(axis=(1, 2)))
            acc = out if acc is None \
                else {k: acc[k] + out[k] for k in acc}
        return acc

    def pairings_torch(self, r, m, v, device, mdl=None, y=None):
        rt = torch.as_tensor(r, device=device)
        mt = torch.as_tensor(m, device=device)
        vt = torch.as_tensor(v, device=device)
        if not v.any():
            xi, om = (torch.as_tensor(a, device=device)
                      for a in _gh_rule(v, self.xi, self.om))
        else:
            xi, om = self._tt("xi", device), self._tt("om", device)
        yt = None if y is None else torch.as_tensor(y, device=device)
        acc = None
        for q0, q1 in self._gh_slices(len(xi)):
            x = mt[:, :, None] \
                + torch.sqrt(2.0 * vt)[:, :, None] * xi[None, None, q0:q1]
            wts = (rt[:, :, None] * om[None, None, q0:q1]) / np.sqrt(np.pi)
            psi, dpsi, ddpsi = self._psi_torch(x, device)
            out = dict(c=torch.einsum("nkq,nkqp->np", wts, psi),
                       B1=torch.einsum("nkq,nkq,nkqp->np", wts, x, psi),
                       A1=torch.einsum("nkq,nkq,nkqp->np", wts, x, dpsi),
                       A2=torch.einsum("nkq,nkqp->np", wts, dpsi),
                       A3=torch.einsum("nkq,nkqp->np", wts, ddpsi),
                       M0=wts.sum(dim=(1, 2)),
                       M1=torch.einsum("nkq,nkq->n", wts, x),
                       M2=torch.einsum("nkq,nkq->n", wts, x ** 2))
            if mdl is not None and mdl.is_bimodal():
                out["AF"] = torch.einsum("nkq,nkq,nkqp->np", wts,
                                         mdl.drift_fn(x), dpsi)
                if y is None:
                    raise ValueError("B1/B2 observation pairings require y")
                h = mdl.observation_fn(x, yt[:, None, None])
                wh = wts * h
                out.update(OB=torch.einsum("nkq,nkqp->np", wh, psi),
                           OM0=wh.sum(dim=(1, 2)))
            acc = out if acc is None \
                else {k: acc[k] + out[k] for k in acc}
        return acc


class MixtureLifting(_GaussHermiteLifting):
    """Gaussian-RBF lifting: psi_j(x) = exp(-(x - a_j)^2 / 2 s^2) on p
    fixed centers in [a_lo, a_hi].  Mixture parameters are never fed to
    the network and no closed parameter dynamics are used."""

    name = "mixture"
    gh_chunk = 128

    def __init__(self, p: int = 40, a_lo: float = -10.0, a_hi: float = 10.0,
                 s: float = 0.5, n_gh: int = 2400):
        from scipy.special import roots_hermite
        # 40 centers on [-10, 10] (spacing 20/39 = 0.51, the former 0.53
        # of 20 centers on [-5, 5]) span the tails of the means-U[-4, 4]
        # measure (mass out to |x| ~ 10-12); s = 0.5, about one center
        # spacing; the smoothed CDF uses the same width on the same
        # centers
        self.p = p
        self.centers = np.linspace(a_lo, a_hi, p)
        self.s = s
        self.xi, self.om = roots_hermite(n_gh)

    def _psi(self, x):
        d = x[..., None] - self.centers          # (..., p)
        s2 = self.s ** 2
        psi = np.exp(-d ** 2 / (2 * s2))
        dpsi = -(d / s2) * psi
        ddpsi = (d ** 2 / s2 ** 2 - 1.0 / s2) * psi
        return psi, dpsi, ddpsi

    def _psi_torch(self, x, device):
        d = x[..., None] - self._tt("centers", device)
        s2 = self.s ** 2
        psi = torch.exp(-d ** 2 / (2 * s2))
        dpsi = -(d / s2) * psi
        ddpsi = (d ** 2 / s2 ** 2 - 1.0 / s2) * psi
        return psi, dpsi, ddpsi


class FourierLifting(_GaussHermiteLifting):
    """Fourier (characteristic-function) lifting: psi pairs
    cos(omega_j x), sin(omega_j x) at fixed frequencies omega_j > 0 (the
    constant is the mass channel); the homogeneous head normalises the CF
    by its value at omega = 0.

    Frequencies omega_j = j pi/10, j = 1..20 (p = 40): the spacing pi/10
    makes the frame 20-periodic, so beliefs supported on [-10, 10] (the
    tails of the means-U[-4, 4] measure) are not aliased (the former 10
    frequencies on [0.5, 9], spacing 0.94, aliased at period 6.7), and
    omega_max = 2 pi resolves features of size pi/omega_max = 0.5, the
    RBF/CDF center spacing and width.

    n_gh = 2400 (the common 1-d node count): the integrands oscillate at
    omega sqrt(2 v) up to ~18 on the sampler, and in AF this compounds
    with the tanh poles.  The strip rule of _tanh_gauss_nodes is no
    alternative: it does not resolve the oscillation of psi'."""

    name = "fourier"
    gh_chunk = 128

    def __init__(self, n_freq: int = 20, w_lo: float = 0.1 * math.pi,
                 w_hi: float = 2.0 * math.pi, n_gh: int = 2400):
        from scipy.special import roots_hermite
        self.omegas = np.linspace(w_lo, w_hi, n_freq)
        self.p = 2 * n_freq
        self.xi, self.om = roots_hermite(n_gh)

    def _psi(self, x):
        wx = x[..., None] * self.omegas          # (..., n_freq)
        cw, sw = np.cos(wx), np.sin(wx)
        w, w2 = self.omegas, self.omegas ** 2
        psi = np.concatenate([cw, sw], axis=-1)
        dpsi = np.concatenate([-w * sw, w * cw], axis=-1)
        ddpsi = np.concatenate([-w2 * cw, -w2 * sw], axis=-1)
        return psi, dpsi, ddpsi

    def _psi_torch(self, x, device):
        w = self._tt("omegas", device)
        wx = x[..., None] * w
        cw, sw = torch.cos(wx), torch.sin(wx)
        w2 = w ** 2
        psi = torch.cat([cw, sw], dim=-1)
        dpsi = torch.cat([-w * sw, w * cw], dim=-1)
        ddpsi = torch.cat([-w2 * cw, -w2 * sw], dim=-1)
        return psi, dpsi, ddpsi


class CDFLifting(_GaussHermiteLifting):
    """Smoothed-CDF lifting: psi_j(x) = Phi((x - a_j)/s), Phi the standard
    normal CDF, a linear surrogate of the quantile features.  With
    z = (x - a_j)/s: psi' = phi(z)/s, psi'' = -z phi(z)/s^2."""

    name = "cdf"
    gh_chunk = 128

    def __init__(self, p: int = 40, a_lo: float = -10.0, a_hi: float = 10.0,
                 s: float = 0.5, n_gh: int = 2400):
        from scipy.special import roots_hermite
        # same centers (40 on [-10, 10]) and width as the Gaussian-RBF
        # frame
        self.p = p
        self.centers = np.linspace(a_lo, a_hi, p)
        self.s = s
        self.xi, self.om = roots_hermite(n_gh)

    def _psi(self, x):
        from scipy.special import ndtr
        z = (x[..., None] - self.centers) / self.s   # (..., p)
        phi = np.exp(-z ** 2 / 2.0) / np.sqrt(2.0 * np.pi)
        psi = ndtr(z)
        dpsi = phi / self.s
        ddpsi = -z * phi / self.s ** 2
        return psi, dpsi, ddpsi

    def _psi_torch(self, x, device):
        z = (x[..., None] - self._tt("centers", device)) / self.s
        phi = torch.exp(-z ** 2 / 2.0) / np.sqrt(2.0 * np.pi)
        psi = torch.special.ndtr(z)
        dpsi = phi / self.s
        ddpsi = -z * phi / self.s ** 2
        return psi, dpsi, ddpsi


@functools.lru_cache(maxsize=64)
def _carousel_dense_nodes(sd_max: float, h_cap: float = 0.12):
    """Standardised equispaced-trapezoid rule (z_k, w_k) for the dense
    carousel drift pairings AF/DR/DT, E[F(m + sd Z)] ~ sum w_k F(m + sd z_k)
    per axis, tensored over the two axes.  The integrands are
    strip-analytic (singularities of tanh(1 - |x|^2)/sqrt(1 + |x|^2) at
    distance ~0.7-1 off the real axis), where per-axis Gauss--Hermite
    stays far from float64 even at 800 nodes but the trapezoid rule
    converges geometrically in the physical spacing h sd.  The spacing
    h sd <= h_cap = 0.12 reaches the float64 floor at every width;
    h <= 0.3 bounds the count for narrow components; the +-9.5 sd
    truncation is negligible.
    Cached on (sd_max, h_cap): treat (z, w) as read-only."""
    h = min(0.3, h_cap / max(sd_max, 1e-12))
    K = int(np.ceil(9.5 / h))
    z = h * np.arange(-K, K + 1)
    w = h * np.exp(-0.5 * z ** 2) / np.sqrt(2.0 * np.pi)
    return z, w


class _ProductGH2Lifting(_TorchPairingMixin):
    r"""Tensor (2-d) liftings of the carousel benchmarks (mixture2, cdf2):
    product features

        psi_{ij}(x) = phi_i(x_1) phi_j(x_2),   i, j = 1..n_axis,

    of one per-axis family phi (subclasses implement _psi1d /
    _psi1d_torch -> (phi, phi', phi''), each (..., n_axis)), flattened
    axis-1-major (index i * n_axis + j; the RL belief observation uses
    the same order).  Components are axis-aligned Gaussians, so the
    separable keys c, A2Y = <d_2 psi, pi>, A3X/A3Y = <d_11/d_22 psi, pi>,
    OB/OM0 (h depends on x_1 only), M0, M1, M2 factorise into per-axis
    Gauss--Hermite quadratures.  The drift keys

        AF = <b1 . grad psi, pi>,   DR/DT = <dir_{r,t} . grad psi, pi>
        (DR/DT for M2 only)

    are not separable and run on the tensored trapezoid rule of
    _carousel_dense_nodes, chunked over rows so the (rows, K, q_d, q_d)
    intermediates stay under dense_cap entries.

    Key shapes: c/A2Y/A3X/A3Y/OB/AF/DR/DT (n, p) with p = n_axis^2;
    OM0/M0/M2 (n,); M1 (n, 2) = <x, pi> per axis."""

    gh_chunk = 128          # separable-path node slice (per axis)
    dense_cap = 24_000_000  # dense-path cap on rows*K*q_d^2 entries (192 MB)

    def _gh_slices(self, q, step):
        step = step or q
        return [(q0, min(q0 + step, q)) for q0 in range(0, q, step)]

    def _axis_reduce(self, m, v, xi, om, y=None, mdl=None):
        """Per-axis, per-component reductions U*[n, K, n_axis] and the
        scalar-weight moments (u0 scalar, u1/u2 (n, K)) of ONE axis;
        with y/mdl given (axis 1) also the h-weighted Uh/uh0."""
        n, K = m.shape
        pa = self.n_axis
        U0 = np.zeros((n, K, pa))
        U1 = np.zeros((n, K, pa))
        U2 = np.zeros((n, K, pa))
        Uh = np.zeros((n, K, pa)) if y is not None else None
        u0 = 0.0
        u1 = np.zeros((n, K))
        u2 = np.zeros((n, K))
        uh0 = np.zeros((n, K)) if y is not None else None
        yb = None if y is None else np.asarray(y)[:, None, None]
        for q0, q1 in self._gh_slices(len(xi), self.gh_chunk):
            x = m[:, :, None] + np.sqrt(2.0 * v)[:, :, None] * xi[q0:q1]
            w = om[q0:q1] / np.sqrt(np.pi)
            psi, dpsi, ddpsi = self._psi1d(x)
            U0 += np.einsum("q,nkqp->nkp", w, psi)
            U1 += np.einsum("q,nkqp->nkp", w, dpsi)
            U2 += np.einsum("q,nkqp->nkp", w, ddpsi)
            u0 += float(w.sum())
            u1 += np.einsum("q,nkq->nk", w, x)
            u2 += np.einsum("q,nkq->nk", w, x ** 2)
            if y is not None:
                h = mdl.observation_fn(x, yb)
                Uh += np.einsum("nkq,nkqp->nkp", w * h, psi)
                uh0 += np.einsum("nkq->nk", w * h)
        return U0, U1, U2, u0, u1, u2, Uh, uh0

    def _dense_rows(self, K, qa, qb):
        """Row-chunk size keeping the (rows, K, q_a, q_b) dense-path
        intermediates under dense_cap entries."""
        return max(1, int(self.dense_cap // max(K * qa * qb, 1)))

    def pairings(self, r, m, v, mdl=None, y=None):
        if mdl is None or not mdl.is_carousel():
            raise ValueError("the tensor liftings serve the carousel "
                             "benchmarks M1/M2 only (pass mdl)")
        if y is None:
            raise ValueError("carousel observation pairings require y")
        n, K = r.shape
        pa = self.n_axis
        m1, m2 = m[:, :, 0], m[:, :, 1]
        v1, v2 = v[:, :, 0], v[:, :, 1]
        xi, om = _gh_rule(v, self.xi, self.om)
        U0, U1, U2, s0, u1, u2, Uh, uh0 = self._axis_reduce(
            m1, v1, xi, om, y=y, mdl=mdl)
        V0, V1, V2, t0, w1, w2, _, _ = self._axis_reduce(
            m2, v2, xi, om)

        def comb(A, B):
            return np.einsum("nk,nkp,nkq->npq", r, A, B).reshape(n, pa * pa)

        out = dict(c=comb(U0, V0), A2Y=comb(U0, V1),
                   A3X=comb(U2, V0), A3Y=comb(U0, V2),
                   OB=comb(Uh, V0),
                   OM0=(r * uh0 * t0).sum(axis=1),
                   M0=(r * (s0 * t0)).sum(axis=1),
                   M1=np.stack([(r * (u1 * t0)).sum(axis=1),
                                (r * (s0 * w1)).sum(axis=1)], axis=1),
                   M2=(r * (u2 * t0 + s0 * w2)).sum(axis=1))

        # ---- dense tensor path: AF (+ DR/DT under control) ----
        ctrl = mdl.benchmark == "M2"
        if not v.any():
            zs, wq = np.array([0.0]), np.array([1.0])
        else:
            zs, wq = _carousel_dense_nodes(float(np.sqrt(v.max())),
                                           self.dense_h)
        qd = len(zs)
        AF = np.zeros((n, pa, pa))
        DR = np.zeros((n, pa, pa)) if ctrl else None
        DT = np.zeros((n, pa, pa)) if ctrl else None
        step = self._dense_rows(K, qd, qd)
        for i0 in range(0, n, step):
            i1 = min(i0 + step, n)
            x1 = m1[i0:i1, :, None] + np.sqrt(v1)[i0:i1, :, None] * zs
            x2 = m2[i0:i1, :, None] + np.sqrt(v2)[i0:i1, :, None] * zs
            P0, P1, _ = self._psi1d(x1)                  # (nr, K, qd, pa)
            Q0, Q1, _ = self._psi1d(x2)
            X = np.stack(np.broadcast_arrays(
                x1[:, :, :, None], x2[:, :, None, :]), axis=-1)
            w2d = r[i0:i1, :, None, None] * wq[:, None] * wq[None, :]
            b = mdl.drift_fn(X)

            def dense(F1, F2):
                # two-step contraction (a first, then b): the fused
                # three-operand einsum would loop naively in numpy
                T = np.einsum("nkab,nkap->nkbp", w2d * F1, P1)
                out1 = np.einsum("nkbp,nkbq->npq", T, Q0)
                T = np.einsum("nkab,nkbq->nkaq", w2d * F2, Q1)
                return out1 + np.einsum("nkaq,nkap->npq", T, P0)

            AF[i0:i1] = dense(b[..., 0], b[..., 1])
            if ctrl:
                dr, dt = mdl.carousel_push_dirs(X)
                DR[i0:i1] = dense(dr[..., 0], dr[..., 1])
                DT[i0:i1] = dense(dt[..., 0], dt[..., 1])
        out["AF"] = AF.reshape(n, pa * pa)
        if ctrl:
            out["DR"] = DR.reshape(n, pa * pa)
            out["DT"] = DT.reshape(n, pa * pa)
        return out

    # ---- torch twins (same formulas; per-device caches via _tt) ----

    def _axis_reduce_torch(self, m, v, device, xi, om, y=None, mdl=None):
        n, K = m.shape
        pa = self.n_axis
        z = torch.zeros((n, K, pa), device=device)
        U0, U1, U2 = z, z.clone(), z.clone()
        Uh = z.clone() if y is not None else None
        u0 = 0.0
        u1 = torch.zeros((n, K), device=device)
        u2 = torch.zeros((n, K), device=device)
        uh0 = torch.zeros((n, K), device=device) if y is not None else None
        yb = None if y is None else y[:, None, None]
        for q0, q1 in self._gh_slices(len(xi), self.gh_chunk):
            x = m[:, :, None] + torch.sqrt(2.0 * v)[:, :, None] * xi[q0:q1]
            w = om[q0:q1] / np.sqrt(np.pi)
            psi, dpsi, ddpsi = self._psi1d_torch(x, device)
            U0 = U0 + torch.einsum("q,nkqp->nkp", w, psi)
            U1 = U1 + torch.einsum("q,nkqp->nkp", w, dpsi)
            U2 = U2 + torch.einsum("q,nkqp->nkp", w, ddpsi)
            u0 = u0 + float(w.sum().item())
            u1 = u1 + torch.einsum("q,nkq->nk", w, x)
            u2 = u2 + torch.einsum("q,nkq->nk", w, x ** 2)
            if y is not None:
                h = mdl.observation_fn(x, yb)
                Uh = Uh + torch.einsum("nkq,nkqp->nkp", w * h, psi)
                uh0 = uh0 + (w * h).sum(dim=2)
        return U0, U1, U2, u0, u1, u2, Uh, uh0

    def pairings_torch(self, r, m, v, device, mdl=None, y=None):
        if mdl is None or not mdl.is_carousel():
            raise ValueError("the tensor liftings serve the carousel "
                             "benchmarks M1/M2 only (pass mdl)")
        if y is None:
            raise ValueError("carousel observation pairings require y")
        rt = torch.as_tensor(r, device=device)
        mt = torch.as_tensor(m, device=device)
        vt = torch.as_tensor(v, device=device)
        yt = torch.as_tensor(y, device=device)
        n, K = rt.shape
        pa = self.n_axis
        m1, m2 = mt[:, :, 0], mt[:, :, 1]
        v1, v2 = vt[:, :, 0], vt[:, :, 1]
        if not v.any():
            xi, om = (torch.as_tensor(a, device=device)
                      for a in _gh_rule(v, self.xi, self.om))
        else:
            xi, om = self._tt("xi", device), self._tt("om", device)
        U0, U1, U2, s0, u1, u2, Uh, uh0 = self._axis_reduce_torch(
            m1, v1, device, xi, om, y=yt, mdl=mdl)
        V0, V1, V2, t0, w1, w2, _, _ = self._axis_reduce_torch(
            m2, v2, device, xi, om)

        def comb(A, B):
            return torch.einsum("nk,nkp,nkq->npq", rt, A, B).reshape(
                n, pa * pa)

        out = dict(c=comb(U0, V0), A2Y=comb(U0, V1),
                   A3X=comb(U2, V0), A3Y=comb(U0, V2),
                   OB=comb(Uh, V0),
                   OM0=(rt * uh0 * t0).sum(dim=1),
                   M0=(rt * (s0 * t0)).sum(dim=1),
                   M1=torch.stack([(rt * (u1 * t0)).sum(dim=1),
                                   (rt * (s0 * w1)).sum(dim=1)], dim=1),
                   M2=(rt * (u2 * t0 + s0 * w2)).sum(dim=1))

        ctrl = mdl.benchmark == "M2"
        if not v.any():
            zsn, wqn = np.array([0.0]), np.array([1.0])
        else:
            zsn, wqn = _carousel_dense_nodes(float(vt.max().item()) ** 0.5,
                                             self.dense_h)
        zs = torch.as_tensor(zsn, device=device)
        wq = torch.as_tensor(wqn, device=device)
        qd = len(zsn)
        AF = torch.zeros((n, pa, pa), device=device)
        DR = torch.zeros((n, pa, pa), device=device) if ctrl else None
        DT = torch.zeros((n, pa, pa), device=device) if ctrl else None
        step = self._dense_rows(K, qd, qd)
        for i0 in range(0, n, step):
            i1 = min(i0 + step, n)
            x1 = m1[i0:i1, :, None] + torch.sqrt(v1)[i0:i1, :, None] * zs
            x2 = m2[i0:i1, :, None] + torch.sqrt(v2)[i0:i1, :, None] * zs
            P0, P1, _ = self._psi1d_torch(x1, device)
            Q0, Q1, _ = self._psi1d_torch(x2, device)
            X = torch.stack(torch.broadcast_tensors(
                x1[:, :, :, None], x2[:, :, None, :]), dim=-1)
            w2d = rt[i0:i1, :, None, None] * wq[:, None] * wq[None, :]
            b = mdl.drift_fn(X)

            def dense(F1, F2):
                # same two-step association as the numpy path
                T = torch.einsum("nkab,nkap->nkbp", w2d * F1, P1)
                out1 = torch.einsum("nkbp,nkbq->npq", T, Q0)
                T = torch.einsum("nkab,nkbq->nkaq", w2d * F2, Q1)
                return out1 + torch.einsum("nkaq,nkap->npq", T, P0)

            AF[i0:i1] = dense(b[..., 0], b[..., 1])
            if ctrl:
                dr, dt = mdl.carousel_push_dirs(X)
                DR[i0:i1] = dense(dr[..., 0], dr[..., 1])
                DT[i0:i1] = dense(dt[..., 0], dt[..., 1])
        out["AF"] = AF.reshape(n, pa * pa)
        if ctrl:
            out["DR"] = DR.reshape(n, pa * pa)
            out["DT"] = DT.reshape(n, pa * pa)
        return out


class Mixture2Lifting(_ProductGH2Lifting):
    """Tensor Gaussian-RBF frame for the carousel benchmarks (2-d form of
    MixtureLifting): 14 x 14 centers on [-5, 5]^2 (p = 196), width
    s = 1 (1.3 center spacings of 10/13; cdf2 uses the same width).
    Every component mean of the means-U[-4, 4]^2 measure (a former M
    collocation measure; M trains on U[-3, 3]^2, inside it)
    lies inside the centers' hull with a margin of one width; the mass
    beyond [-6, 6] per axis is 1.0% on average (q99 5.7%) on it, against
    0.34% on the U[-3, 3]^2 measure, so the window is kept.
    dense_h is the h_cap of _carousel_dense_nodes."""

    name = "mixture2"

    def __init__(self, n_axis: int = 14, a_lo: float = -5.0,
                 a_hi: float = 5.0, s: float = 1.0, n_gh: int = 800,
                 dense_h: float = 0.12):
        from scipy.special import roots_hermite
        self.n_axis = n_axis
        self.p = n_axis * n_axis
        self.centers = np.linspace(a_lo, a_hi, n_axis)
        self.s = s
        self.xi, self.om = roots_hermite(n_gh)
        self.dense_h = dense_h

    def _psi1d(self, x):
        d = x[..., None] - self.centers          # (..., n_axis)
        s2 = self.s ** 2
        psi = np.exp(-d ** 2 / (2 * s2))
        dpsi = -(d / s2) * psi
        ddpsi = (d ** 2 / s2 ** 2 - 1.0 / s2) * psi
        return psi, dpsi, ddpsi

    def _psi1d_torch(self, x, device):
        d = x[..., None] - self._tt("centers", device)
        s2 = self.s ** 2
        psi = torch.exp(-d ** 2 / (2 * s2))
        dpsi = -(d / s2) * psi
        ddpsi = (d ** 2 / s2 ** 2 - 1.0 / s2) * psi
        return psi, dpsi, ddpsi


class CDF2Lifting(_ProductGH2Lifting):
    """Product smoothed-CDF features for the carousel benchmarks,
    psi_{ij}(x) = Phi((x_1 - a_i)/s) Phi((x_2 - a_j)/s), a smoothed
    bivariate CDF.  Same centers and width (s = 1) as mixture2."""

    name = "cdf2"

    def __init__(self, n_axis: int = 14, a_lo: float = -5.0,
                 a_hi: float = 5.0, s: float = 1.0, n_gh: int = 800,
                 dense_h: float = 0.12):
        from scipy.special import roots_hermite
        self.n_axis = n_axis
        self.p = n_axis * n_axis
        self.centers = np.linspace(a_lo, a_hi, n_axis)
        self.s = s
        self.xi, self.om = roots_hermite(n_gh)
        self.dense_h = dense_h

    def _psi1d(self, x):
        from scipy.special import ndtr
        z = (x[..., None] - self.centers) / self.s
        phi = np.exp(-z ** 2 / 2.0) / np.sqrt(2.0 * np.pi)
        psi = ndtr(z)
        dpsi = phi / self.s
        ddpsi = -z * phi / self.s ** 2
        return psi, dpsi, ddpsi

    def _psi1d_torch(self, x, device):
        z = (x[..., None] - self._tt("centers", device)) / self.s
        phi = torch.exp(-z ** 2 / 2.0) / np.sqrt(2.0 * np.pi)
        psi = torch.special.ndtr(z)
        dpsi = phi / self.s
        ddpsi = -z * phi / self.s ** 2
        return psi, dpsi, ddpsi


class Hermite2Lifting(_TorchPairingMixin):
    """Raw-density tensor Hermite lifting for the carousel benchmarks,
    with total-degree truncation

        psi_{(d1,d2)}(x) = delta^{-1} eta_{d1}(x_1/delta)
                           eta_{d2}(x_2/delta),   d1 + d2 <= deg

    (deg = 19 -> p = 210), feature order d1-major, d2 ascending
    (checkpoints depend on it).  Beliefs are evaluated per component and
    axis on a tensor Gauss--Legendre grid on [-L, L]^2: L = 20, 1000
    nodes per axis (COLLOC_LIFT_GRID; spacing 0.04) keep mass
    and M2 at 2e-13 on the means-U[-4, 4]^2 measure, which contains M's
    U[-3, 3]^2 collocation measure ([-16, 16]^2 lost 5e-9 of M2).
    Separable keys contract per axis; the drift keys AF/DR/DT build the
    joint density on the grid in row chunks capped by dense_cap."""

    name = "hermite2"
    dense_cap = 24_000_000    # cap on rows * g1 * g2 entries (192 MB)

    def __init__(self, deg: int = 19, delta: float = 1.0, L: float = 20.0,
                 n_grid: int = 1000):
        self.deg = deg
        self.n_axis = deg + 1
        pairs = [(d1, d2) for d1 in range(deg + 1)
                 for d2 in range(deg + 1 - d1)]
        self.pairs = np.array(pairs)                     # (p, 2)
        self.p = len(pairs)
        self.delta = delta
        x, w = np.polynomial.legendre.leggauss(n_grid)
        self.xgrid = L * x
        self.wgrid = L * w
        D = deg + 1
        xs = self.xgrid / delta
        H = np.zeros((D + 2, n_grid))
        H[0] = np.pi ** (-0.25) * np.exp(-xs ** 2 / 2.0)
        H[1] = np.sqrt(2.0) * xs * H[0]
        for k in range(2, D + 2):
            H[k] = xs * np.sqrt(2.0 / k) * H[k - 1] \
                - np.sqrt((k - 1) / k) * H[k - 2]
        Hp = np.zeros((D + 1, n_grid))
        for k in range(D + 1):
            lower = np.sqrt(k / 2.0) * H[k - 1] if k >= 1 else 0.0
            Hp[k] = lower - np.sqrt((k + 1) / 2.0) * H[k + 1]
        Hpp = np.zeros((D, n_grid))
        for k in range(D):
            lower = np.sqrt(k / 2.0) * Hp[k - 1] if k >= 1 else 0.0
            Hpp[k] = lower - np.sqrt((k + 1) / 2.0) * Hp[k + 1]
        # per-axis basis rows (D, g), delta^{-1/2} normalisation per axis
        self.Psi = H[:D] / np.sqrt(delta)
        self.dPsi = Hp[:D] / delta ** 1.5
        self.ddPsi = Hpp[:D] / delta ** 2.5
        # gather from the flattened (D, D) block to the p features
        self.flat_idx = self.pairs[:, 0] * D + self.pairs[:, 1]

    def _rows(self):
        """Row-chunk size keeping the (rows, g1, g2) joint-density chunk
        under dense_cap entries."""
        return max(1, int(self.dense_cap // len(self.xgrid) ** 2))

    def _dens_rows(self, m, v):
        """Per-component per-axis density rows (n, K, g) for one axis."""
        x = self.xgrid[None, None, :]
        N = np.exp(-(x - m[:, :, None]) ** 2 / (2 * v[:, :, None]))
        return N / np.sqrt(2 * np.pi * v[:, :, None])

    def _select(self, T):
        """(n, D, D) tensor block -> (n, p) flattened total-degree."""
        n = T.shape[0]
        return T.reshape(n, -1)[:, self.flat_idx]

    def _basis1d(self, x):
        """Per-axis basis (psi, dpsi, ddpsi) at arbitrary points, each
        (..., D), for the atomic pairings."""
        D = self.n_axis
        xs = x / self.delta
        H = [np.pi ** (-0.25) * np.exp(-xs ** 2 / 2.0)]
        for k in range(1, D + 2):
            Hk = xs * np.sqrt(2.0 / k) * H[-1]
            if k >= 2:
                Hk = Hk - np.sqrt((k - 1) / k) * H[-2]
            H.append(Hk)
        Hp = [(np.sqrt(k / 2.0) * H[k - 1] if k else 0.0)
              - np.sqrt((k + 1) / 2.0) * H[k + 1] for k in range(D + 1)]
        Hpp = [(np.sqrt(k / 2.0) * Hp[k - 1] if k else 0.0)
               - np.sqrt((k + 1) / 2.0) * Hp[k + 1] for k in range(D)]
        return (np.stack(H[:D], axis=-1) / np.sqrt(self.delta),
                np.stack(Hp[:D], axis=-1) / self.delta ** 1.5,
                np.stack(Hpp, axis=-1) / self.delta ** 2.5)

    def _basis1d_torch(self, x):
        """Torch twin of _basis1d (same recurrence)."""
        D = self.n_axis
        xs = x / self.delta
        H = [np.pi ** (-0.25) * torch.exp(-xs ** 2 / 2.0)]
        for k in range(1, D + 2):
            Hk = xs * np.sqrt(2.0 / k) * H[-1]
            if k >= 2:
                Hk = Hk - np.sqrt((k - 1) / k) * H[-2]
            H.append(Hk)
        Hp = [(np.sqrt(k / 2.0) * H[k - 1] if k else 0.0)
              - np.sqrt((k + 1) / 2.0) * H[k + 1] for k in range(D + 1)]
        Hpp = [(np.sqrt(k / 2.0) * Hp[k - 1] if k else 0.0)
               - np.sqrt((k + 1) / 2.0) * Hp[k + 1] for k in range(D)]
        return (torch.stack(H[:D], dim=-1) / np.sqrt(self.delta),
                torch.stack(Hp[:D], dim=-1) / self.delta ** 1.5,
                torch.stack(Hpp, dim=-1) / self.delta ** 2.5)

    def pairings(self, r, m, v, mdl=None, y=None):
        if mdl is None or not mdl.is_carousel():
            raise ValueError("hermite2 serves the carousel benchmarks "
                             "M1/M2 only (pass mdl)")
        if y is None:
            raise ValueError("carousel observation pairings require y")
        if not v.any():
            # atomic measure: exact sums at the atoms
            x1, x2 = m[:, :, 0], m[:, :, 1]
            U0, U1, U2 = self._basis1d(x1)
            V0, V1, V2 = self._basis1d(x2)

            def comb(w, A, B):
                return self._select(np.einsum("nk,nkd,nke->nde", w, A, B))

            h = mdl.observation_fn(x1, np.asarray(y)[:, None])
            out = dict(c=comb(r, U0, V0), A2Y=comb(r, U0, V1),
                       A3X=comb(r, U2, V0), A3Y=comb(r, U0, V2),
                       OB=comb(r * h, U0, V0), OM0=(r * h).sum(axis=1),
                       M0=r.sum(axis=1),
                       M1=np.stack([(r * x1).sum(axis=1),
                                    (r * x2).sum(axis=1)], axis=1),
                       M2=(r * (x1 ** 2 + x2 ** 2)).sum(axis=1))
            b = mdl.drift_fn(m)
            fields = [(b, "AF")]
            if mdl.benchmark == "M2":
                dr, dt = mdl.carousel_push_dirs(m)
                fields += [(dr, "DR"), (dt, "DT")]
            for F, nm in fields:
                out[nm] = comb(r * F[..., 0], U1, V0) \
                    + comb(r * F[..., 1], U0, V1)
            return out
        n, K = r.shape
        wg = self.wgrid
        N1 = self._dens_rows(m[:, :, 0], v[:, :, 0])     # (n, K, g)
        N2 = self._dens_rows(m[:, :, 1], v[:, :, 1])
        W1 = N1 * wg
        W2 = N2 * wg
        B0, B1, B2 = self.Psi.T, self.dPsi.T, self.ddPsi.T   # (g, D)
        U0 = W1 @ B0
        U2 = W1 @ B2
        V0 = W2 @ B0
        V1 = W2 @ B1
        V2 = W2 @ B2
        H = mdl.observation_fn(self.xgrid[None, :], np.asarray(y)[:, None])
        Uh = np.einsum("nkg,ng,gd->nkd", W1, H, B0)

        def comb(A, B):
            return self._select(np.einsum("nk,nkd,nke->nde", r, A, B))

        u0 = W1.sum(axis=2)
        t0 = W2.sum(axis=2)
        u1 = W1 @ self.xgrid
        w1 = W2 @ self.xgrid
        u2 = W1 @ self.xgrid ** 2
        w2 = W2 @ self.xgrid ** 2
        out = dict(c=comb(U0, V0), A2Y=comb(U0, V1),
                   A3X=comb(U2, V0), A3Y=comb(U0, V2),
                   OB=self._select(np.einsum("nk,nkd,nke->nde",
                                             r, Uh, V0)),
                   OM0=np.einsum("nk,nk,nk->n", r,
                                 np.einsum("nkg,ng->nk", W1, H), t0),
                   M0=(r * u0 * t0).sum(axis=1),
                   M1=np.stack([(r * u1 * t0).sum(axis=1),
                                (r * u0 * w1).sum(axis=1)], axis=1),
                   M2=(r * (u2 * t0 + u0 * w2)).sum(axis=1))

        # ---- dense drift keys via the joint density, row-chunked ----
        ctrl = mdl.benchmark == "M2"
        X = np.stack(np.meshgrid(self.xgrid, self.xgrid,
                                 indexing="ij"), axis=-1)   # (g, g, 2)
        b = mdl.drift_fn(X)
        fields = [(b[..., 0], b[..., 1], "AF")]
        if ctrl:
            dr, dt = mdl.carousel_push_dirs(X)
            fields += [(dr[..., 0], dr[..., 1], "DR"),
                       (dt[..., 0], dt[..., 1], "DT")]
        acc = {nm: np.zeros((n, self.n_axis, self.n_axis))
               for _, _, nm in fields}
        step = self._rows()
        for i0 in range(0, n, step):
            i1 = min(i0 + step, n)
            Pi = np.einsum("nk,nkg,nkh->ngh", r[i0:i1],
                           W1[i0:i1], W2[i0:i1])
            for F1, F2, nm in fields:
                acc[nm][i0:i1] += \
                    np.einsum("ngh,gd,he->nde", Pi * F1, B1, B0) \
                    + np.einsum("ngh,gd,he->nde", Pi * F2, B0, B1)
        out["AF"] = self._select(acc["AF"])
        if ctrl:
            out["DR"] = self._select(acc["DR"])
            out["DT"] = self._select(acc["DT"])
        return out

    def pairings_torch(self, r, m, v, device, mdl=None, y=None):
        if mdl is None or not mdl.is_carousel():
            raise ValueError("hermite2 serves the carousel benchmarks "
                             "M1/M2 only (pass mdl)")
        if y is None:
            raise ValueError("carousel observation pairings require y")
        rt = torch.as_tensor(r, device=device)
        mt = torch.as_tensor(m, device=device)
        vt = torch.as_tensor(v, device=device)
        yt = torch.as_tensor(y, device=device)
        n, K = rt.shape
        xg = self._tt("xgrid", device)
        wg = self._tt("wgrid", device)
        flat = self._tt("flat_idx", device)
        if not bool(vt.any()):
            x1, x2 = mt[:, :, 0], mt[:, :, 1]
            U0, U1, U2 = self._basis1d_torch(x1)
            V0, V1, V2 = self._basis1d_torch(x2)

            def comb(w, A, B):
                T = torch.einsum("nk,nkd,nke->nde", w, A, B)
                return T.reshape(T.shape[0], -1)[:, flat]

            h = mdl.observation_fn(x1, yt[:, None])
            out = dict(c=comb(rt, U0, V0), A2Y=comb(rt, U0, V1),
                       A3X=comb(rt, U2, V0), A3Y=comb(rt, U0, V2),
                       OB=comb(rt * h, U0, V0), OM0=(rt * h).sum(dim=1),
                       M0=rt.sum(dim=1),
                       M1=torch.stack([(rt * x1).sum(dim=1),
                                       (rt * x2).sum(dim=1)], dim=1),
                       M2=(rt * (x1 ** 2 + x2 ** 2)).sum(dim=1))
            b = mdl.drift_fn(mt)
            fields = [(b, "AF")]
            if mdl.benchmark == "M2":
                dr, dt = mdl.carousel_push_dirs(mt)
                fields += [(dr, "DR"), (dt, "DT")]
            for F, nm in fields:
                out[nm] = comb(rt * F[..., 0], U1, V0) \
                    + comb(rt * F[..., 1], U0, V1)
            return out

        def dens(mm, vv):
            N = torch.exp(-(xg[None, None, :] - mm[:, :, None]) ** 2
                          / (2 * vv[:, :, None]))
            return N / torch.sqrt(2 * np.pi * vv[:, :, None])

        W1 = dens(mt[:, :, 0], vt[:, :, 0]) * wg
        W2 = dens(mt[:, :, 1], vt[:, :, 1]) * wg
        B0, B1, B2 = (self._tt(nm, device).T
                      for nm in ("Psi", "dPsi", "ddPsi"))
        U0, U2 = W1 @ B0, W1 @ B2
        V0, V1, V2 = W2 @ B0, W2 @ B1, W2 @ B2
        H = mdl.observation_fn(xg[None, :], yt[:, None])
        Uh = torch.einsum("nkg,ng,gd->nkd", W1, H, B0)

        def sel(T):
            return T.reshape(T.shape[0], -1)[:, flat]

        def comb(A, B):
            return sel(torch.einsum("nk,nkd,nke->nde", rt, A, B))

        u0, t0 = W1.sum(dim=2), W2.sum(dim=2)
        u1, w1 = W1 @ xg, W2 @ xg
        u2, w2 = W1 @ xg ** 2, W2 @ xg ** 2
        out = dict(c=comb(U0, V0), A2Y=comb(U0, V1),
                   A3X=comb(U2, V0), A3Y=comb(U0, V2),
                   OB=sel(torch.einsum("nk,nkd,nke->nde", rt, Uh, V0)),
                   OM0=torch.einsum("nk,nk,nk->n", rt,
                                    torch.einsum("nkg,ng->nk", W1, H),
                                    t0),
                   M0=(rt * u0 * t0).sum(dim=1),
                   M1=torch.stack([(rt * u1 * t0).sum(dim=1),
                                   (rt * u0 * w1).sum(dim=1)], dim=1),
                   M2=(rt * (u2 * t0 + u0 * w2)).sum(dim=1))

        ctrl = mdl.benchmark == "M2"
        X = torch.stack(torch.meshgrid(xg, xg, indexing="ij"), dim=-1)
        b = mdl.drift_fn(X)
        fields = [(b[..., 0], b[..., 1], "AF")]
        if ctrl:
            dr, dt = mdl.carousel_push_dirs(X)
            fields += [(dr[..., 0], dr[..., 1], "DR"),
                       (dt[..., 0], dt[..., 1], "DT")]
        acc = {nm: torch.zeros((n, self.n_axis, self.n_axis),
                               device=device) for _, _, nm in fields}
        step = self._rows()
        for i0 in range(0, n, step):
            i1 = min(i0 + step, n)
            Pi = torch.einsum("nk,nkg,nkh->ngh", rt[i0:i1],
                              W1[i0:i1], W2[i0:i1])
            for F1, F2, nm in fields:
                acc[nm][i0:i1] += \
                    torch.einsum("ngh,gd,he->nde", Pi * F1, B1, B0) \
                    + torch.einsum("ngh,gd,he->nde", Pi * F2, B0, B1)
        out["AF"] = sel(acc["AF"])
        if ctrl:
            out["DR"] = sel(acc["DR"])
            out["DT"] = sel(acc["DT"])
        return out


class MomentLifting:
    r"""Raw-moment dictionary psi_j(x) = x^j, j = 1..p (not in LIFTINGS:
    the pre-October-2026 gaussmom pairing base, kept for the tests and,
    with _RawMomentStandardMap, as the legacy gaussmom reference).  The
    generator pairings are exact Gaussian-mixture moments, no closure:

        c_j  = M_j,              B1_j = M_{j+1},
        A1_j = j M_j,            A2_j = j M_{j-1},
        A3_j = j(j-1) M_{j-2}.

    The kernels are unbounded, so they need the paper's weighted state
    space."""

    name = "moment"

    def __init__(self, p: int = 20):
        if p < 1:
            raise ValueError("moment dictionary needs p >= 1")
        self.p = p

    def _moments(self, r, m, v):
        """Exact M_0,...,M_{p+1} of a padded Gaussian mixture."""
        mom = [np.ones_like(m), m]
        for k in range(2, self.p + 2):
            mom.append(m * mom[k - 1] + (k - 1) * v * mom[k - 2])
        return np.einsum("nk,nkj->nj", r, np.stack(mom, axis=-1))

    def _drift_moments(self, r, m, v, mdl):
        """<x^k b_1(x),pi>, k=0,...,p-1, for the bimodal benchmarks."""
        zs, ws = _trap_rule(v, lambda: _tanh_gauss_nodes(
            mdl.drift_strip_mu(), float(np.sqrt(v.max()))))
        x = m[:, :, None] + np.sqrt(v)[:, :, None] * zs[None, None, :]
        wf = ws[None, None, :] * mdl.drift_fn(x)
        pows = np.stack([x ** k for k in range(self.p)], axis=-1)
        return np.einsum("nk,nkq,nkqj->nj", r, wf, pows)

    def pairings(self, r, m, v, mdl=None, y=None):
        M = self._moments(r, m, v)
        j = np.arange(1, self.p + 1, dtype=M.dtype)[None, :]
        Mjm2 = np.concatenate([np.zeros_like(M[:, :1]), M], axis=1)[:, :self.p]
        out = dict(c=M[:, 1:self.p + 1],
                   B1=M[:, 2:self.p + 2],
                   A1=j * M[:, 1:self.p + 1],
                   A2=j * M[:, :self.p],
                   A3=j * (j - 1.0) * Mjm2,
                   M0=M[:, 0], M1=M[:, 1], M2=M[:, 2])
        if mdl is not None and mdl.is_bimodal():
            out["AF"] = j * self._drift_moments(r, m, v, mdl)
            if y is None:
                raise ValueError("B1/B2 observation pairings require y")
            zs, ws = _trap_rule(v, lambda: _tanh_gauss_nodes(
                max(abs(mdl.h1), 1e-12), float(np.sqrt(v.max()))))
            x = m[:, :, None] + np.sqrt(v)[:, :, None] * zs[None, None, :]
            h = mdl.observation_fn(x, np.asarray(y)[:, None, None])
            wh = ws[None, None, :] * h
            pows = np.stack([x ** k for k in range(self.p + 1)], axis=-1)
            OM = np.einsum("nk,nkq,nkqj->nj", r, wh, pows)
            out.update(OB=OM[:, 1:self.p + 1], OM0=OM[:, 0])
        return out

    def pairings_torch(self, r, m, v, device, mdl=None, y=None):
        rt = torch.as_tensor(r, device=device)
        mt = torch.as_tensor(m, device=device)
        vt = torch.as_tensor(v, device=device)
        mom = [torch.ones_like(mt), mt]
        for k in range(2, self.p + 2):
            mom.append(mt * mom[k - 1] + (k - 1) * vt * mom[k - 2])
        M = torch.einsum("nk,nkj->nj", rt, torch.stack(mom, dim=-1))
        j = torch.arange(1, self.p + 1, device=device, dtype=M.dtype)[None, :]
        Mjm2 = torch.cat([torch.zeros_like(M[:, :1]), M], dim=1)[:, :self.p]
        out = dict(c=M[:, 1:self.p + 1],
                   B1=M[:, 2:self.p + 2],
                   A1=j * M[:, 1:self.p + 1],
                   A2=j * M[:, :self.p],
                   A3=j * (j - 1.0) * Mjm2,
                   M0=M[:, 0], M1=M[:, 1], M2=M[:, 2])
        if mdl is not None and mdl.is_bimodal():
            zs, ws = _trap_rule(v, lambda: _tanh_gauss_nodes(
                mdl.drift_strip_mu(), float(np.sqrt(v.max()))))
            z = torch.as_tensor(zs, device=device)[None, None, :]
            wq = torch.as_tensor(ws, device=device)[None, None, :]
            x = mt[:, :, None] + torch.sqrt(vt)[:, :, None] * z
            wf = wq * mdl.drift_fn(x)
            pows = torch.stack([x ** k for k in range(self.p)], dim=-1)
            MF = torch.einsum("nk,nkq,nkqj->nj", rt, wf, pows)
            out["AF"] = j * MF
            if y is None:
                raise ValueError("B1/B2 observation pairings require y")
            zs, ws = _trap_rule(v, lambda: _tanh_gauss_nodes(
                max(abs(mdl.h1), 1e-12), float(np.sqrt(v.max()))))
            z = torch.as_tensor(zs, device=device)[None, None, :]
            wq = torch.as_tensor(ws, device=device)[None, None, :]
            xh = mt[:, :, None] + torch.sqrt(vt)[:, :, None] * z
            yt = torch.as_tensor(y, device=device)
            wh = wq * mdl.observation_fn(xh, yt[:, None, None])
            hpows = torch.stack([xh ** k for k in range(self.p + 1)], dim=-1)
            OM = torch.einsum("nk,nkq,nkqj->nj", rt, wh, hpows)
            out.update(OB=OM[:, 1:self.p + 1], OM0=OM[:, 0])
        return out


# --------------------------------------------------------------------------
# NONLINEAR BELIEF CHARTS: wquant, hell, entropic.
#
# Unlike the linear dictionaries above (D^2 c = 0), these are nonlinear
# maps x(pi), so the residual needs per coordinate
#   aG = Dx[G(y)* pi],  b0 = Dx[B(y,0)* pi],  g00 = D^2x[B*pi, B*pi]
# plus the control-direction loadings and curvature pairs listed at the
# HJB residual section.  For affine coefficients
#   G(y)* pi = -theta (z pi)' - kappa y pi' + (a/2) pi'',  a = a_tot(),
#   B(y,0)* pi = zeta0 = (h1 z + h2 y) pi / sigma2 - sigma12 pi'.
# The mass c0 = <1, pi> stays linear.  Each chart is a smooth function of
# finitely many pairings of pi with fixed bounded kernels (mollified
# evaluations on a fixed grid; the paper's Appendix B).
# --------------------------------------------------------------------------


def _legendre_windows_np(tau, p):
    """Shifted-Legendre windows (orthonormal on L^2(0,1)) and derivatives:
        om_j(tau)  = sqrt(2j+1) P_j(2 tau - 1),          j = 0..p-1,
        om_j'(tau) = 2 sqrt(2j+1) P_j'(2 tau - 1),
    via (k+1) P_{k+1} = (2k+1) u P_k - k P_{k-1} and
    P'_{k+1} = P'_{k-1} + (2k+1) P_k.  tau (...,) -> two (..., p) arrays."""
    u = 2.0 * tau - 1.0
    om = np.empty(tau.shape + (p,))
    omp = np.empty(tau.shape + (p,))
    Pkm1 = np.ones_like(u)
    dPkm1 = np.zeros_like(u)
    om[..., 0], omp[..., 0] = 1.0, 0.0
    if p > 1:
        Pk, dPk = u, np.ones_like(u)
        om[..., 1] = np.sqrt(3.0) * Pk
        omp[..., 1] = 2.0 * np.sqrt(3.0) * dPk
        for k in range(1, p - 1):
            Pkp1 = ((2 * k + 1) * u * Pk - k * Pkm1) / (k + 1)
            dPkp1 = dPkm1 + (2 * k + 1) * Pk
            Pkm1, Pk, dPkm1, dPk = Pk, Pkp1, dPk, dPkp1
            sq = np.sqrt(2.0 * (k + 1) + 1.0)
            om[..., k + 1] = sq * Pk
            omp[..., k + 1] = 2.0 * sq * dPk
    return om, omp


def _legendre_windows_torch(tau, p):
    """Torch twin of _legendre_windows_np (same recurrences)."""
    u = 2.0 * tau - 1.0
    oms, omps = [torch.ones_like(u)], [torch.zeros_like(u)]
    if p > 1:
        Pkm1, dPkm1 = torch.ones_like(u), torch.zeros_like(u)
        Pk, dPk = u, torch.ones_like(u)
        oms.append(np.sqrt(3.0) * Pk)
        omps.append(2.0 * np.sqrt(3.0) * dPk)
        for k in range(1, p - 1):
            Pkp1 = ((2 * k + 1) * u * Pk - k * Pkm1) / (k + 1)
            dPkp1 = dPkm1 + (2 * k + 1) * Pk
            Pkm1, Pk, dPkm1, dPk = Pk, Pkp1, dPk, dPkp1
            sq = np.sqrt(2.0 * (k + 1) + 1.0)
            oms.append(sq * Pk)
            omps.append(2.0 * sq * dPk)
    return torch.stack(oms, dim=-1), torch.stack(omps, dim=-1)


def _mollified_drift_np(xgrid, r, m, v, width, mdl):
    """Mollified drift fields (f pi)^nu and d_x (f pi)^nu on the grid for
    the bounded A/B drift f = b1 (mdl.drift_pair), by the Gaussian product
    rule and 24-node Gauss--Hermite quadrature.  With nu = width,
    s_i^2 = v_i + nu^2, d_ig = (x_g - m_i)/s_i, pos_ig = N(x_g; m_i, s_i^2),
    tau_i^2 = nu^2 v_i / s_i^2 and mtil_ig = (nu^2 m_i + v_i x_g)/s_i^2,

        (f pi)^nu(x_g)     = sum_i r_i pos_ig E_ig[f],
        d_x (f pi)^nu(x_g) = sum_i r_i pos_ig ( -(d_ig/s_i) E_ig[f]
                                              + (v_i/s_i^2) E_ig[f'] ),

    E_ig the expectation under N(mtil_ig, tau_i^2).  The GH sum is
    accumulated node by node ((n, K, g) memory)."""
    x = xgrid[None, None, :]
    s2 = v + width ** 2
    s = np.sqrt(s2)
    d = (x - m[:, :, None]) / s[:, :, None]
    pos = np.exp(-d ** 2 / 2.0) / (np.sqrt(2.0 * np.pi) * s[:, :, None])
    mtil = (width ** 2 * m[:, :, None] + v[:, :, None] * x) / s2[:, :, None]
    tau = (width * np.sqrt(v) / s)[:, :, None]
    if not v.any():
        # atomic batch (v = 0): exact evaluation at the atoms
        Ef, Efp = mdl.drift_pair(m[:, :, None])
    else:
        Ef = np.zeros_like(mtil)
        Efp = np.zeros_like(mtil)
        wq = _GH_WEIGHTS / np.sqrt(2.0 * np.pi)
        for zq, ww in zip(_GH_NODES, wq):
            xq = mtil + tau * zq
            f, fp = mdl.drift_pair(xq)
            Ef += ww * f
            Efp += ww * fp
    FP = np.einsum("nk,nkg->ng", r, pos * Ef)
    dFP = np.einsum("nk,nkg->ng", r,
                    pos * (-(d / s[:, :, None]) * Ef
                           + (v / s2)[:, :, None] * Efp))
    return FP, dFP


def _mollified_drift_torch(xgrid, r, m, v, width, mdl, device):
    """Torch twin of _mollified_drift_np (same GH accumulation)."""
    x = xgrid[None, None, :]
    s2 = v + width ** 2
    s = torch.sqrt(s2)
    d = (x - m[:, :, None]) / s[:, :, None]
    pos = torch.exp(-d ** 2 / 2.0) / (np.sqrt(2.0 * np.pi) * s[:, :, None])
    mtil = (width ** 2 * m[:, :, None] + v[:, :, None] * x) / s2[:, :, None]
    tau = (width * torch.sqrt(v) / s)[:, :, None]
    if not bool(v.any()):
        # atomic batch (v = 0): exact evaluation at the atoms
        Ef, Efp = mdl.drift_pair(m[:, :, None])
    else:
        Ef = torch.zeros_like(mtil)
        Efp = torch.zeros_like(mtil)
        wq = _GH_WEIGHTS / np.sqrt(2.0 * np.pi)
        for zq, ww in zip(_GH_NODES, wq):
            xq = mtil + tau * float(zq)
            f, fp = mdl.drift_pair(xq)
            Ef = Ef + float(ww) * f
            Efp = Efp + float(ww) * fp
    FP = torch.einsum("nk,nkg->ng", r, pos * Ef)
    dFP = torch.einsum("nk,nkg->ng", r,
                       pos * (-(d / s[:, :, None]) * Ef
                              + (v / s2)[:, :, None] * Efp))
    return FP, dFP


def _mollified_observation_np(xgrid, r, m, v, width, y, mdl):
    """Mollified fields (h pi)^width and d_x (h pi)^width for the bounded
    A/B observation h = tanh(h1 x + h2 y)/sigma2 (quadrature as in
    _mollified_drift_np)."""
    x = xgrid[None, None, :]
    s2 = v + width ** 2
    s = np.sqrt(s2)
    d = (x - m[:, :, None]) / s[:, :, None]
    pos = np.exp(-d ** 2 / 2.0) / (np.sqrt(2.0 * np.pi) * s[:, :, None])
    mtil = (width ** 2 * m[:, :, None] + v[:, :, None] * x) / s2[:, :, None]
    tau = (width * np.sqrt(v) / s)[:, :, None]
    yc = np.asarray(y)[:, None, None]
    if not v.any():
        # atomic batch (v = 0): exact evaluation at the atoms
        th = np.tanh(mdl.h1 * m[:, :, None] + mdl.h2 * yc)
        Eh = th / mdl.sigma2
        Ehp = mdl.h1 * (1.0 - th ** 2) / mdl.sigma2
    else:
        Eh = np.zeros_like(mtil)
        Ehp = np.zeros_like(mtil)
        wq = _GH_WEIGHTS / np.sqrt(2.0 * np.pi)
        for zq, ww in zip(_GH_NODES, wq):
            xq = mtil + tau * zq
            th = np.tanh(mdl.h1 * xq + mdl.h2 * yc)
            Eh += ww * th / mdl.sigma2
            Ehp += ww * mdl.h1 * (1.0 - th ** 2) / mdl.sigma2
    HP = np.einsum("nk,nkg->ng", r, pos * Eh)
    dHP = np.einsum("nk,nkg->ng", r,
                    pos * (-(d / s[:, :, None]) * Eh
                           + (v / s2)[:, :, None] * Ehp))
    return HP, dHP


def _mollified_observation_torch(xgrid, r, m, v, width, y, mdl, device):
    """Torch twin of _mollified_observation_np."""
    x = xgrid[None, None, :]
    s2 = v + width ** 2
    s = torch.sqrt(s2)
    d = (x - m[:, :, None]) / s[:, :, None]
    pos = torch.exp(-d ** 2 / 2.0) / (np.sqrt(2.0 * np.pi) * s[:, :, None])
    mtil = (width ** 2 * m[:, :, None] + v[:, :, None] * x) / s2[:, :, None]
    tau = (width * torch.sqrt(v) / s)[:, :, None]
    yc = y[:, None, None]
    if not bool(v.any()):
        # atomic batch (v = 0): exact evaluation at the atoms
        th = torch.tanh(mdl.h1 * m[:, :, None] + mdl.h2 * yc)
        Eh = th / mdl.sigma2
        Ehp = mdl.h1 * (1.0 - th ** 2) / mdl.sigma2
    else:
        Eh = torch.zeros_like(mtil)
        Ehp = torch.zeros_like(mtil)
        wq = _GH_WEIGHTS / np.sqrt(2.0 * np.pi)
        for zq, ww in zip(_GH_NODES, wq):
            xq = mtil + tau * float(zq)
            th = torch.tanh(mdl.h1 * xq + mdl.h2 * yc)
            Eh = Eh + float(ww) * th / mdl.sigma2
            Ehp = Ehp + float(ww) * mdl.h1 * (1.0 - th ** 2) / mdl.sigma2
    HP = torch.einsum("nk,nkg->ng", r, pos * Eh)
    dHP = torch.einsum("nk,nkg->ng", r,
                       pos * (-(d / s[:, :, None]) * Eh
                              + (v / s2)[:, :, None] * Ehp))
    return HP, dHP


@functools.lru_cache(maxsize=8)
def _gl_cumulative_matrix(L: float, n: int):
    """Spectral cumulative-integration matrix C on the n-node
    Gauss--Legendre grid x_k = L t_k of [-L, L] (np.polynomial.legendre.
    leggauss): (C f)_k ~ int_{-L}^{x_k} f for f sampled at the nodes.  f is
    expanded in Legendre polynomials by the discrete Legendre transform
    a_m = (m + 1/2) sum_j w_j P_m(t_j) f_j (exact for degree < n), and
    int_{-1}^{t} P_m = (P_{m+1} - P_{m-1})(t)/(2m + 1) (m >= 1; t + 1 for
    m = 0).  Accurate to ~5e-14 on Gaussians of sd >= 0.2 at the wquant
    grid (n = 4000 on [-20, 20]), where the former cumulative Simpson rule
    was O(h^4) (~1e-7 in b0).  Built once per (L, n) in ~2 s; 8 n^2 bytes
    (128 MB at n = 4000).  Cached: treat as read-only."""
    t, w = np.polynomial.legendre.leggauss(n)
    P = np.empty((n + 1, n))
    P[0] = 1.0
    P[1] = t
    for k in range(1, n):
        P[k + 1] = ((2 * k + 1) * t * P[k] - k * P[k - 1]) / (k + 1)
    Q = np.empty((n, n))
    Q[0] = t + 1.0
    Q[1:] = (P[2:n + 1] - P[:n - 1]) / (2.0 * np.arange(1, n) + 1.0)[:, None]
    A = (np.arange(n) + 0.5)[:, None] * P[:n] * w[None, :]
    return L * (Q.T @ A)


class WindowedQuantileLifting(_TorchPairingMixin):
    r"""L-moment (windowed-quantile) chart: shifted-Legendre coefficients of
    the quantile function Q^eps of pibar^eps, pibar = pi/c0,

        x_j(pi) = \int_0^1 om_j(tau) Q^eps(tau) dtau,   j = 0..p-1

    (a projection of the isometry W_2(R) -> L^2(0,1)).  Substituting
    tau = Fbar(x) avoids root-finding and density denominators:

        x_j      = \int x om_j(Fbar(x)) pibar^eps(x) dx,
        Dx_j[ch] = -(1/c0) \int om_j(Fbar(x)) S_ch(x) dx,
        D2x_j[ph,ch] = -(1/c0^2) \int om_j'(Fbar(x)) S_ph(x) S_ch(x) dx
                       - (<1,ph> Dx_j[ch] + <1,ch> Dx_j[ph]) / c0,
        S_ch(x)  = <K_x, ch> - Fbar(x) <1, ch>,   K_x(z) = Phi((x-z)/eps),

    all on one fixed Gauss--Legendre grid; x_j(a pi) = x_j(pi), so
    head = "invariant".  Per mixture component (s_i^2 = v_i + eps^2,
    d_i = (x - m_i)/s_i):
        F   = <K_x, pi>      = sum_i r_i Phi(d_i)
        P0  = pi^eps(x)      = sum_i r_i phi(d_i)/s_i
        dP0 = (pi^eps)'(x)   = sum_i -r_i d_i phi(d_i)/s_i^2
        P1  = (z pi)^eps(x)  = sum_i r_i mt_i(x) phi(d_i)/s_i,
                               mt_i = (v_i x + eps^2 m_i)/s_i^2
        T1  = <K_x, z pi>    = sum_i r_i [m_i Phi(d_i) - (v_i/s_i) phi(d_i)]
    and, by parts, <K_x, pi'> = P0, <K_x, pi''> = dP0, <K_x, (z pi)'> = P1.
    Moments by the same quadrature: M0 = int P0, M1 = int x P0,
    M2 = int x^2 P0 - eps^2 M0 (exact mollifier correction).  For the
    bounded observation (A/B) <K_x, h pi> = int_{-L}^x (h pi)^eps is the
    spectral cumulative integral _gl_cumulative_matrix on the same grid.

    Defaults: p = 40 windows (the outermost sign change of the
    order-39 window sits at tail probability ~1e-3, against 3.4e-3 at
    p = 20, so the quantile tails are resolved further out), eps = 0.2,
    L = 20, n_grid = 4000 (COLLOC_LIFT_GRID; spacing 0.01).  On
    the means-U[-4, 4] measure every chart key agrees with an L = 28,
    spacing-0.005 trapezoid reference (FFT cumulative integral) to
    <= 7e-12 relative on G2 and <= 4e-11 on A2/B2 (the observation keys
    b0/g00/g0H1: 1.3e-11 absolute in b0, against ~1e-7 relative with the
    former cumulative Simpson rule) -- roundoff of the Gauss--Legendre
    weights amplified by the windows (|om_39| <= 8.9, |om_39'| <= 1.4e4)."""

    name = "wquant"
    kind = "chart"
    head = "invariant"
    shared_feature_scale = True

    def __init__(self, p: int = 40, eps: float = 0.2,
                 L: float = 20.0, n_grid: int = 4000, chunk: int = 2048):
        self.p, self.eps, self.chunk = p, eps, chunk
        self.L, self.n_grid = float(L), int(n_grid)
        x, w = np.polynomial.legendre.leggauss(n_grid)
        self.xgrid = L * x
        self.wgrid = L * w

    @property
    def khmat(self):
        """The grid's cumulative-integration matrix (built on first use:
        only the bounded-observation benchmarks A/B need it)."""
        return _gl_cumulative_matrix(self.L, self.n_grid)

    # ---- per-sample mollified grid fields (numpy) ----
    def _fields(self, r, m, v):
        from scipy.special import ndtr
        x = self.xgrid[None, None, :]
        s2 = v + self.eps ** 2                       # (n, K)
        s = np.sqrt(s2)
        d = (x - m[:, :, None]) / s[:, :, None]
        pdf = np.exp(-d ** 2 / 2.0) / np.sqrt(2.0 * np.pi)
        cdf = ndtr(d)
        pos = pdf / s[:, :, None]                    # N(x; m_i, s_i^2)
        mt = (v[:, :, None] * x + (self.eps ** 2) * m[:, :, None]) / s2[:, :, None]
        F = np.einsum("nk,nkg->ng", r, cdf)
        P0 = np.einsum("nk,nkg->ng", r, pos)
        dP0 = np.einsum("nk,nkg->ng", r, -d * pos / s[:, :, None])
        P1 = np.einsum("nk,nkg->ng", r, mt * pos)
        T1 = np.einsum("nk,nkg->ng", r, m[:, :, None] * cdf
                       - (v / s)[:, :, None] * pdf)
        return F, P0, dP0, P1, T1

    def _moments(self, P0):
        W, xg = self.wgrid, self.xgrid
        M0 = P0 @ W
        M1 = P0 @ (W * xg)
        M2 = P0 @ (W * xg ** 2) - self.eps ** 2 * M0
        return M0, M1, M2

    # ---- coordinates and directional derivatives (shared assembly) ----
    def _coords(self, F, P0, c0):
        om, _ = _legendre_windows_np(F / c0[:, None], self.p)
        wx = (self.wgrid * self.xgrid)[None, :] * P0 / c0[:, None]
        return np.einsum("ng,ngp->np", wx, om), om

    def _dcoord(self, om, S, c0):
        """Dx_j[ch] from the bracket field S_ch (n,g)."""
        return -np.einsum("ng,ngp->np", self.wgrid[None, :] * S, om) / c0[:, None]

    def _d2coord(self, omp, S1, S2, mu1, mu2, D1, D2, c0):
        """D2x_j[ph,ch] from bracket fields S, masses mu = <1,.> and the
        first derivatives D = Dx[.] (Euler/normalisation terms)."""
        G = np.einsum("ng,ngp->np", self.wgrid[None, :] * S1 * S2, omp)
        return -G / c0[:, None] ** 2 \
            - (mu1[:, None] * D2 + mu2[:, None] * D1) / c0[:, None]

    def coords(self, r, m, v):
        F, P0, _, _, _ = self._fields(r, m, v)
        c0 = self._moments(P0)[0]
        return self._coords(F, P0, c0)[0]

    def dcoords(self, r, m, v, rd, md, vd):
        """Dx[chi] for a (possibly signed) mixture direction chi (tests)."""
        F, P0, _, _, _ = self._fields(r, m, v)
        c0 = self._moments(P0)[0]
        _, om = self._coords(F, P0, c0)
        Fd, P0d, _, _, _ = self._fields(rd, md, vd)
        mud = self._moments(P0d)[0]
        S = Fd - (F / c0[:, None]) * mud[:, None]
        return self._dcoord(om, S, c0)

    def d2coords(self, r, m, v, r1, m1, v1, r2, m2, v2):
        """D2x[ph, ch] for two mixture directions (tests)."""
        F, P0, _, _, _ = self._fields(r, m, v)
        c0 = self._moments(P0)[0]
        Fbar = F / c0[:, None]
        om, omp = _legendre_windows_np(Fbar, self.p)
        F1, P01, _, _, _ = self._fields(r1, m1, v1)
        F2, P02, _, _, _ = self._fields(r2, m2, v2)
        mu1, mu2 = self._moments(P01)[0], self._moments(P02)[0]
        S1 = F1 - Fbar * mu1[:, None]
        S2 = F2 - Fbar * mu2[:, None]
        D1 = self._dcoord(om, S1, c0)
        D2 = self._dcoord(om, S2, c0)
        return self._d2coord(omp, S1, S2, mu1, mu2, D1, D2, c0)

    # ---- full chart data for the residual ----
    def chart(self, mdl: Model, r, m, v, y):
        n = r.shape[0]
        out = None
        for i0 in range(0, n, self.chunk):
            sl = slice(i0, min(i0 + self.chunk, n))
            d = self._chart_block(mdl, r[sl], m[sl], v[sl], y[sl])
            if out is None:
                out = {k: [val] for k, val in d.items()}
            else:
                for k, val in d.items():
                    out[k].append(val)
        return {k: np.concatenate(vals, axis=0) for k, vals in out.items()}

    def _chart_block(self, mdl: Model, r, m, v, y):
        F, P0, dP0, P1, T1 = self._fields(r, m, v)
        M0, M1, M2 = self._moments(P0)
        c0 = M0
        Fbar = F / c0[:, None]
        om, omp = _legendre_windows_np(Fbar, self.p)
        wx = (self.wgrid * self.xgrid)[None, :] * P0 / c0[:, None]
        coords = np.einsum("ng,ngp->np", wx, om)
        a = mdl.a_tot()
        yc = y[:, None]
        # kernel fields <K_x, .> of the model directions, using
        # <K_x, chi'> = chi^eps (e.g. <K_x, (f pi)'> = (f pi)^eps)
        if mdl.is_bimodal():
            FP, _ = _mollified_drift_np(self.xgrid, r, m, v, self.eps, mdl)
            S_G = -FP + 0.5 * a * dP0                              # mass 0
        else:
            S_G = -mdl.theta * P1 - mdl.kappa * yc * P0 \
                + 0.5 * a * dP0                                    # mass 0
        T1c = T1 - Fbar * M1[:, None]            # <K_x, z pi> - Fbar M1
        if mdl.is_bimodal():
            HP, _ = _mollified_observation_np(
                self.xgrid, r, m, v, self.eps, y, mdl)
            # <K_x, h pi> = cumulative integral of (h pi)^eps, spectral on
            # the GL grid (the former cumulative Simpson rule was O(h^4):
            # ~1e-7 relative in b0/g00)
            KH = HP @ self.khmat.T
            mu0 = HP @ self.wgrid
            S_z0 = KH - Fbar * mu0[:, None] - mdl.sigma12 * P0
        else:
            S_z0 = mdl.h1 * T1c / mdl.sigma2 - mdl.sigma12 * P0
            mu0 = (mdl.h1 * M1 + mdl.h2 * y * M0) / mdl.sigma2
        aG = self._dcoord(om, S_G, c0)
        b0 = self._dcoord(om, S_z0, c0)
        g00 = self._d2coord(omp, S_z0, S_z0, mu0, mu0, b0, b0, c0)
        out = dict(c=coords, aG=aG, b0=b0, g00=g00,
                   M0=M0, M1=M1, M2=M2, OM0=mu0)
        if mdl.has_control():
            z = np.zeros_like(M1)
            dH1 = self._dcoord(om, T1c, c0)             # x pi   (mass M1)
            dP = self._dcoord(om, -P0, c0)              # -d_x pi (mass 0)
            dDD = self._dcoord(om, dP0, c0)             # d^2_x pi (mass 0)
            out.update(dH1=dH1, dP=dP, dDD=dDD,
                       dPI=np.zeros_like(b0),           # Dx[pi] = 0 exactly
                       homq=np.zeros(y.shape[0]))
            if mdl.benchmark == "G2":
                out["dTH"] = self._dcoord(om, -P1, c0)  # -d_x(x pi), mass 0
            out["g0H1"] = self._d2coord(omp, S_z0, T1c, mu0, M1, b0, dH1, c0)
            out["g0P"] = self._d2coord(omp, S_z0, -P0, mu0, z, b0, dP, c0)
            out["gH1H1"] = self._d2coord(omp, T1c, T1c, M1, M1, dH1, dH1, c0)
            out["gH1P"] = self._d2coord(omp, T1c, -P0, M1, z, dH1, dP, c0)
            out["gPP"] = self._d2coord(omp, -P0, -P0, z, z, dP, dP, c0)
        return out

    # ---- torch twin (same formulas; verified against numpy in tests) ----
    def chart_torch(self, mdl: Model, r, m, v, y, device):
        rt = torch.as_tensor(r, device=device)
        mt_ = torch.as_tensor(m, device=device)
        vt = torch.as_tensor(v, device=device)
        yt = torch.as_tensor(y, device=device)
        xg = self._tt("xgrid", device)
        W = self._tt("wgrid", device)
        x = xg[None, None, :]
        s2 = vt + self.eps ** 2
        s = torch.sqrt(s2)
        d = (x - mt_[:, :, None]) / s[:, :, None]
        pdf = torch.exp(-d ** 2 / 2.0) / np.sqrt(2.0 * np.pi)
        cdf = torch.special.ndtr(d)
        pos = pdf / s[:, :, None]
        mtl = (vt[:, :, None] * x + (self.eps ** 2) * mt_[:, :, None]) / s2[:, :, None]
        F = torch.einsum("nk,nkg->ng", rt, cdf)
        P0 = torch.einsum("nk,nkg->ng", rt, pos)
        dP0 = torch.einsum("nk,nkg->ng", rt, -d * pos / s[:, :, None])
        P1 = torch.einsum("nk,nkg->ng", rt, mtl * pos)
        T1 = torch.einsum("nk,nkg->ng", rt, mt_[:, :, None] * cdf
                          - (vt / s)[:, :, None] * pdf)
        M0 = P0 @ W
        M1 = P0 @ (W * xg)
        M2 = P0 @ (W * xg ** 2) - self.eps ** 2 * M0
        c0 = M0
        Fbar = F / c0[:, None]
        om, omp = _legendre_windows_torch(Fbar, self.p)
        wx = (W * xg)[None, :] * P0 / c0[:, None]
        coords = torch.einsum("ng,ngp->np", wx, om)
        a = mdl.a_tot()
        yc = yt[:, None]
        if mdl.is_bimodal():
            FP, _ = _mollified_drift_torch(xg, rt, mt_, vt,
                                           self.eps, mdl, device)
            S_G = -FP + 0.5 * a * dP0
        else:
            S_G = -mdl.theta * P1 - mdl.kappa * yc * P0 + 0.5 * a * dP0
        T1c = T1 - Fbar * M1[:, None]
        if mdl.is_bimodal():
            HP, _ = _mollified_observation_torch(
                xg, rt, mt_, vt, self.eps, yt, mdl, device)
            KH = HP @ self._tt("khmat", device).T
            mu0 = HP @ W
            S_z0 = KH - Fbar * mu0[:, None] - mdl.sigma12 * P0
        else:
            S_z0 = mdl.h1 * T1c / mdl.sigma2 - mdl.sigma12 * P0
            mu0 = (mdl.h1 * M1 + mdl.h2 * yt * M0) / mdl.sigma2

        def dco(S):
            return -torch.einsum("ng,ngp->np", W[None, :] * S, om) / c0[:, None]

        def d2co(S1, S2, mua, mub, D1, D2):
            G = torch.einsum("ng,ngp->np", W[None, :] * S1 * S2, omp)
            return -G / c0[:, None] ** 2 \
                - (mua[:, None] * D2 + mub[:, None] * D1) / c0[:, None]

        aG, b0 = dco(S_G), dco(S_z0)
        g00 = d2co(S_z0, S_z0, mu0, mu0, b0, b0)
        out = dict(c=coords, aG=aG, b0=b0, g00=g00,
                   M0=M0, M1=M1, M2=M2, OM0=mu0)
        if mdl.has_control():
            z = torch.zeros_like(M1)
            dH1, dP, dDD = dco(T1c), dco(-P0), dco(dP0)
            out.update(dH1=dH1, dP=dP, dDD=dDD,
                       dPI=torch.zeros_like(b0),
                       homq=torch.zeros_like(M0))
            if mdl.benchmark == "G2":
                out["dTH"] = dco(-P1)
            out["g0H1"] = d2co(S_z0, T1c, mu0, M1, b0, dH1)
            out["g0P"] = d2co(S_z0, -P0, mu0, z, b0, dP)
            out["gH1H1"] = d2co(T1c, T1c, M1, M1, dH1, dH1)
            out["gH1P"] = d2co(T1c, -P0, M1, z, dH1, dP)
            out["gPP"] = d2co(-P0, -P0, z, z, dP, dP)
        return out


class HellingerLifting(_TorchPairingMixin):
    r"""Square-root (Hellinger) chart: a fixed Gaussian frame psi_j paired
    against the square root of the mollified, floored density,

        x_j(pi)   = \int psi_j(z) rho(z) dz,
        rho       = sqrt(c0) sqrt(sp_eta(ubar)),   ubar = pi^delta / c0,
        sp_eta(p) = (p + sqrt(p^2 + 4 eta^2)) / 2  (smooth floor >= eta).

    x_j(a pi) = sqrt(a) x_j(pi), so head = "halfhom".  The floor biases
    coordinates by O(sqrt(c0 eta) ||psi_j||_L1) ~ 2e-6 at eta = 1e-12
    (test_hell_floor_sensitivity); below the floor the curvature phi'' is
    O(eta^{-3/2}), 1e18 at eta = 1e-12 (1e42 at the former 1e-28).
    delta^2 = 2.5e-3 is 16x below the smallest sampled component variance
    (sd_lo = 0.2).  With nu = <1,chi>,
    a = nu/c0, Du[chi] = (chi^delta - ubar nu)/c0 and phi = sqrt(sp_eta),
        D rho[chi] = sqrt(c0) [phi' Du[chi] + (a/2) phi],
    differentiated again for D^2 rho; the Euler identities Dx[pi] = x/2,
    D2x[pi,chi] = -Dx[chi]/2 hold exactly.  Affine-case direction fields:
        (G* pi)^delta = -theta dP1 - kappa y dP0 + (a/2) ddP0,
        zeta0^delta   = (h1 P1 + h2 y P0)/sigma2 - sigma12 dP0,
    with WindowedQuantileLifting's closed forms (delta for eps) plus
    dP1 = sum_i r_i phi_i [v_i/s_i^2 - mt_i d_i/s_i] and
    ddP0 = sum_i r_i (d_i^2 - 1) phi_i / s_i^2."""

    name = "hell"
    kind = "chart"
    head = "halfhom"

    def __init__(self, p: int = 40, a_lo: float = -10.0, a_hi: float = 10.0,
                 s: float = 0.75, delta: float = 0.05, eta: float = 1e-12,
                 L: float = 20.0, n_grid: int = 4000, chunk: int = 4096):
        # frame: 40 Gaussians of width s = 0.75 on [-10, 10] (spacing
        # 0.51, the former 0.53 of 20 on [-5, 5]), spanning the tails of
        # the means-U[-4, 4] measure (the entropic chart inherits frame,
        # floor and grid); L = 20, n_grid = 4000 as for the L-moment
        # chart (COLLOC_LIFT_GRID: spacing 0.01, mass at 5e-14,
        # every chart key within 2e-12 of a spacing-0.0025 reference)
        self.p, self.s, self.delta, self.eta = p, s, delta, eta
        self.chunk = chunk
        self.centers = np.linspace(a_lo, a_hi, p)
        x, w = np.polynomial.legendre.leggauss(n_grid)
        self.xgrid = L * x
        self.wgrid = L * w
        self.Psi = np.exp(-(self.xgrid[None, :] - self.centers[:, None]) ** 2
                          / (2 * s ** 2))          # (p, g)

    # ---- mollified grid fields ----
    def _fields(self, r, m, v):
        x = self.xgrid[None, None, :]
        s2 = v + self.delta ** 2
        s = np.sqrt(s2)
        d = (x - m[:, :, None]) / s[:, :, None]
        pos = np.exp(-d ** 2 / 2.0) / (np.sqrt(2.0 * np.pi) * s[:, :, None])
        mt = (v[:, :, None] * x + (self.delta ** 2) * m[:, :, None]) / s2[:, :, None]
        P0 = np.einsum("nk,nkg->ng", r, pos)
        dP0 = np.einsum("nk,nkg->ng", r, -(d / s[:, :, None]) * pos)
        ddP0 = np.einsum("nk,nkg->ng", r, ((d ** 2 - 1.0) / s2[:, :, None]) * pos)
        P1 = np.einsum("nk,nkg->ng", r, mt * pos)
        dP1 = np.einsum("nk,nkg->ng", r,
                        ((v / s2)[:, :, None] - mt * (d / s[:, :, None])) * pos)
        return P0, dP0, ddP0, P1, dP1

    def _kappas(self, P0, c0):
        """rho=sqrt(c0)*phi(ubar), ubar=P0/c0, and phi', phi''."""
        ub = P0 / c0
        root = np.sqrt(ub ** 2 + 4.0 * self.eta ** 2)
        sp = 0.5 * (ub + root)
        sp1 = 0.5 * (1.0 + ub / root)
        sp2 = 2.0 * self.eta ** 2 / root ** 3
        phi = np.sqrt(sp)
        phi1 = sp1 / (2.0 * phi)
        phi2 = sp2 / (2.0 * phi) - sp1 ** 2 / (4.0 * sp * phi)
        sqrtc = np.sqrt(c0)
        rho = sqrtc * phi
        return rho, ub, phi, phi1, phi2, sqrtc

    def _moments(self, P0):
        W, xg = self.wgrid, self.xgrid
        M0 = P0 @ W
        M1 = P0 @ (W * xg)
        M2 = P0 @ (W * xg ** 2) - self.delta ** 2 * M0
        return M0, M1, M2

    def coords(self, r, m, v):
        P0 = self._fields(r, m, v)[0]
        c0 = self._moments(P0)[0][:, None]
        rho = self._kappas(P0, c0)[0]
        return (rho * self.wgrid[None, :]) @ self.Psi.T

    def dcoords(self, r, m, v, rd, md, vd):
        """Dx[chi] for a mixture direction (tests)."""
        P0 = self._fields(r, m, v)[0]
        c0 = self._moments(P0)[0][:, None]
        rho, ub, _, phi1, _, sqrtc = self._kappas(P0, c0)
        chd = self._fields(rd, md, vd)[0]
        nu = self._moments(chd)[0][:, None]
        aa = nu / c0
        Du = (chd - ub * nu) / c0
        integrand = sqrtc * phi1 * Du + 0.5 * aa * rho
        return (integrand * self.wgrid[None, :]) @ self.Psi.T

    def d2coords(self, r, m, v, r1, m1, v1, r2, m2, v2):
        P0 = self._fields(r, m, v)[0]
        c0 = self._moments(P0)[0][:, None]
        _, ub, phi, phi1, phi2, sqrtc = self._kappas(P0, c0)
        f1 = self._fields(r1, m1, v1)[0]
        f2 = self._fields(r2, m2, v2)[0]
        nu1 = self._moments(f1)[0][:, None]
        nu2 = self._moments(f2)[0][:, None]
        a1, a2 = nu1 / c0, nu2 / c0
        D1 = (f1 - ub * nu1) / c0
        D2 = (f2 - ub * nu2) / c0
        integrand = sqrtc * (
            phi2 * D1 * D2
            - 0.5 * phi1 * (a1 * D2 + a2 * D1)
            - 0.25 * a1 * a2 * phi)
        return (integrand * self.wgrid[None, :]) @ self.Psi.T

    def chart(self, mdl: Model, r, m, v, y):
        n = r.shape[0]
        out = None
        chunk = self.chunk
        for i0 in range(0, n, chunk):
            sl = slice(i0, min(i0 + chunk, n))
            d = self._chart_block(mdl, r[sl], m[sl], v[sl], y[sl])
            if out is None:
                out = {k: [val] for k, val in d.items()}
            else:
                for k, val in d.items():
                    out[k].append(val)
        return {k: np.concatenate(vals, axis=0) for k, vals in out.items()}

    def _chart_block(self, mdl: Model, r, m, v, y):
        P0, dP0, ddP0, P1, dP1 = self._fields(r, m, v)
        M0, M1, M2 = self._moments(P0)
        c0 = M0[:, None]
        rho, ub, phi, phi1, phi2, sqrtc = self._kappas(P0, c0)
        a = mdl.a_tot()
        yc = y[:, None]
        if mdl.is_bimodal():
            FP, dFP = _mollified_drift_np(self.xgrid, r, m, v,
                                          self.delta, mdl)
            Gd = -dFP + 0.5 * a * ddP0
        else:
            Gd = -mdl.theta * dP1 - mdl.kappa * yc * dP0 + 0.5 * a * ddP0
        if mdl.is_bimodal():
            HP, _ = _mollified_observation_np(
                self.xgrid, r, m, v, self.delta, y, mdl)
            z0d = HP - mdl.sigma12 * dP0
            om0 = HP @ self.wgrid
        else:
            z0d = (mdl.h1 * P1 + mdl.h2 * yc * P0) / mdl.sigma2 \
                - mdl.sigma12 * dP0
            om0 = (mdl.h1 * M1 + mdl.h2 * y * M0) / mdl.sigma2
        W = self.wgrid[None, :]
        PsiT = self.Psi.T

        def direction_data(f):
            nu = (f * W).sum(axis=1, keepdims=True)
            aa = nu / c0
            Du = (f - ub * nu) / c0
            return Du, aa

        def p1(f):
            Du, aa = direction_data(f)
            val = sqrtc * phi1 * Du + 0.5 * aa * rho
            return (val * W) @ PsiT

        def p2(f, g):
            Df, af = direction_data(f)
            Dg, ag = direction_data(g)
            val = sqrtc * (
                phi2 * Df * Dg
                - 0.5 * phi1 * (af * Dg + ag * Df)
                - 0.25 * af * ag * phi)
            return (val * W) @ PsiT

        out = dict(c=(rho * W) @ PsiT, aG=p1(Gd), b0=p1(z0d),
                   g00=p2(z0d, z0d), M0=M0, M1=M1, M2=M2,
                   OM0=om0)
        if mdl.has_control():
            out["dP"] = p1(-dP0)
            out["dDD"] = p1(ddP0)
            out["dH1"] = p1(P1)
            out["dPI"] = p1(P0)
            out["homq"] = np.full(y.shape[0], 0.5)
            if mdl.benchmark == "G2":
                out["dTH"] = p1(-dP1)
            out["g0H1"] = p2(z0d, P1)
            out["g0P"] = p2(z0d, -dP0)
            out["gH1H1"] = p2(P1, P1)
            out["gH1P"] = p2(P1, -dP0)
            out["gPP"] = p2(dP0, dP0)
        return out

    def chart_torch(self, mdl: Model, r, m, v, y, device):
        rt = torch.as_tensor(r, device=device)
        mt_ = torch.as_tensor(m, device=device)
        vt = torch.as_tensor(v, device=device)
        yt = torch.as_tensor(y, device=device)
        xg = self._tt("xgrid", device)
        W = self._tt("wgrid", device)
        x = xg[None, None, :]
        s2 = vt + self.delta ** 2
        s = torch.sqrt(s2)
        d = (x - mt_[:, :, None]) / s[:, :, None]
        pos = torch.exp(-d ** 2 / 2.0) / (np.sqrt(2.0 * np.pi) * s[:, :, None])
        mtl = (vt[:, :, None] * x + (self.delta ** 2) * mt_[:, :, None]) / s2[:, :, None]
        P0 = torch.einsum("nk,nkg->ng", rt, pos)
        dP0 = torch.einsum("nk,nkg->ng", rt, -(d / s[:, :, None]) * pos)
        ddP0 = torch.einsum("nk,nkg->ng", rt,
                            ((d ** 2 - 1.0) / s2[:, :, None]) * pos)
        P1 = torch.einsum("nk,nkg->ng", rt, mtl * pos)
        dP1 = torch.einsum("nk,nkg->ng", rt,
                           ((vt / s2)[:, :, None] - mtl * (d / s[:, :, None])) * pos)
        M0 = P0 @ W
        M1 = P0 @ (W * xg)
        M2 = P0 @ (W * xg ** 2) - self.delta ** 2 * M0
        c0 = M0[:, None]
        ub = P0 / c0
        root = torch.sqrt(ub ** 2 + 4.0 * self.eta ** 2)
        sp = 0.5 * (ub + root)
        sp1 = 0.5 * (1.0 + ub / root)
        sp2 = 2.0 * self.eta ** 2 / root ** 3
        phi = torch.sqrt(sp)
        phi1 = sp1 / (2.0 * phi)
        phi2 = sp2 / (2.0 * phi) - sp1 ** 2 / (4.0 * sp * phi)
        sqrtc = torch.sqrt(c0)
        rho = sqrtc * phi
        a = mdl.a_tot()
        yc = yt[:, None]
        if mdl.is_bimodal():
            FP, dFP = _mollified_drift_torch(xg, rt, mt_, vt,
                                             self.delta, mdl, device)
            Gd = -dFP + 0.5 * a * ddP0
        else:
            Gd = -mdl.theta * dP1 - mdl.kappa * yc * dP0 + 0.5 * a * ddP0
        if mdl.is_bimodal():
            HP, _ = _mollified_observation_torch(
                xg, rt, mt_, vt, self.delta, yt, mdl, device)
            z0d = HP - mdl.sigma12 * dP0
            om0 = HP @ W
        else:
            z0d = (mdl.h1 * P1 + mdl.h2 * yc * P0) / mdl.sigma2 \
                - mdl.sigma12 * dP0
            om0 = (mdl.h1 * M1 + mdl.h2 * yt * M0) / mdl.sigma2
        Wr = W[None, :]
        PsiT = self._tt("Psi", device).T

        def direction_data(f):
            nu = (f * Wr).sum(dim=1, keepdim=True)
            aa = nu / c0
            Du = (f - ub * nu) / c0
            return Du, aa

        def p1(f):
            Du, aa = direction_data(f)
            val = sqrtc * phi1 * Du + 0.5 * aa * rho
            return (val * Wr) @ PsiT

        def p2(f, g):
            Df, af = direction_data(f)
            Dg, ag = direction_data(g)
            val = sqrtc * (
                phi2 * Df * Dg
                - 0.5 * phi1 * (af * Dg + ag * Df)
                - 0.25 * af * ag * phi)
            return (val * Wr) @ PsiT

        out = dict(c=(rho * Wr) @ PsiT, aG=p1(Gd), b0=p1(z0d),
                   g00=p2(z0d, z0d), M0=M0, M1=M1, M2=M2,
                   OM0=om0)
        if mdl.has_control():
            out["dP"] = p1(-dP0)
            out["dDD"] = p1(ddP0)
            out["dH1"] = p1(P1)
            out["dPI"] = p1(P0)
            out["homq"] = torch.full((yt.shape[0],), 0.5, dtype=yt.dtype,
                                     device=device)
            if mdl.benchmark == "G2":
                out["dTH"] = p1(-dP1)
            out["g0H1"] = p2(z0d, P1)
            out["g0P"] = p2(z0d, -dP0)
            out["gH1H1"] = p2(P1, P1)
            out["gH1P"] = p2(P1, -dP0)
            out["gPP"] = p2(dP0, dP0)
        return out


class EntropicLifting(HellingerLifting):
    r"""Local-entropy chart: HellingerLifting's frame paired against the
    entropy density of the mollified normalised density ubar = pi^delta/c0,

        x_j(pi) = \int psi_j(z) Lambda_eta(ubar(z)) dz,
        Lambda_eta(u) = u log sp_eta(u)      (sp_eta: the hell floor).

    Unlike a raw log-density (D log pi[chi] = chi/pi), the self-weighting
    keeps k1 = Lambda' = log u + 1 logarithmic, and k2 = Lambda'' = 1/u
    always meets two pi-sized fields, so the curvature integrand is a
    belief-weighted Fisher-information density, bounded in tails and
    valleys.  The floor bias is O(eta ||psi_j||_L1), far below hell's
    (test_entropic_floor_sensitivity).  x_j(a pi) = x_j(pi), so
    head = "invariant".  With nu = <1, chi>:

        Dubar[chi]    = (chi^delta - ubar nu)/c0,
        Dx_j[chi]     = \int psi_j k1(ubar) Dubar[chi],
        D2x_j[ph,chi] = \int psi_j k2(ubar) Dubar[ph] Dubar[chi]
                        - ( nu_ph Dx_j[chi] + nu_chi Dx_j[ph] ) / c0,

    and Dx[pi] = 0, D2x[pi,chi] = -Dx[chi] hold exactly.  With the floor,
    k1 = log sp + u sp'/sp, k2 = 2 sp'/sp + u (sp''/sp - (sp'/sp)^2).
    u log u is not monotone on (0, 1/e), so the coordinates do not
    determine ubar pointwise."""

    name = "entropic"
    kind = "chart"
    head = "invariant"

    def _lams(self, ub):
        """(Lambda_eta, k1, k2) at ub = pi^delta/c0 (u log u, log u + 1,
        1/u above the floor)."""
        root = np.sqrt(ub ** 2 + 4.0 * self.eta ** 2)
        sp = 0.5 * (ub + root)
        q1 = 0.5 * (1.0 + ub / root) / sp                      # (log sp)'
        q2 = 2.0 * self.eta ** 2 / (root ** 3 * sp) - q1 ** 2  # (log sp)''
        ell = np.log(sp)
        return ub * ell, ell + ub * q1, 2.0 * q1 + ub * q2

    def coords(self, r, m, v):
        P0 = self._fields(r, m, v)[0]
        c0 = self._moments(P0)[0][:, None]
        Lam = self._lams(P0 / c0)[0]
        return (Lam * self.wgrid[None, :]) @ self.Psi.T

    def dcoords(self, r, m, v, rd, md, vd):
        """Dx[chi] for a mixture direction (tests)."""
        P0 = self._fields(r, m, v)[0]
        c0 = self._moments(P0)[0][:, None]
        ub = P0 / c0
        k1 = self._lams(ub)[1]
        chd = self._fields(rd, md, vd)[0]
        nu = self._moments(chd)[0][:, None]
        D = (chd - ub * nu) / c0
        return ((k1 * D) * self.wgrid[None, :]) @ self.Psi.T

    def d2coords(self, r, m, v, r1, m1, v1, r2, m2, v2):
        P0 = self._fields(r, m, v)[0]
        c0 = self._moments(P0)[0][:, None]
        ub = P0 / c0
        _, k1, k2 = self._lams(ub)
        W = self.wgrid[None, :]
        f1 = self._fields(r1, m1, v1)[0]
        f2 = self._fields(r2, m2, v2)[0]
        nu1 = self._moments(f1)[0][:, None]
        nu2 = self._moments(f2)[0][:, None]
        D1 = (f1 - ub * nu1) / c0
        D2 = (f2 - ub * nu2) / c0
        Dx1 = ((k1 * D1) * W) @ self.Psi.T
        Dx2 = ((k1 * D2) * W) @ self.Psi.T
        return ((k2 * D1 * D2) * W) @ self.Psi.T \
            - (nu1 * Dx2 + nu2 * Dx1) / c0

    def _chart_block(self, mdl: Model, r, m, v, y):
        P0, dP0, ddP0, P1, dP1 = self._fields(r, m, v)
        M0, M1, M2 = self._moments(P0)
        c0 = M0[:, None]
        ub = P0 / c0
        Lam, k1, k2 = self._lams(ub)
        a = mdl.a_tot()
        yc = y[:, None]
        if mdl.is_bimodal():
            FP, dFP = _mollified_drift_np(self.xgrid, r, m, v,
                                          self.delta, mdl)
            Gd = -dFP + 0.5 * a * ddP0                             # mass 0
        else:
            Gd = -mdl.theta * dP1 - mdl.kappa * yc * dP0 \
                + 0.5 * a * ddP0                                   # mass 0
        if mdl.is_bimodal():
            HP, _ = _mollified_observation_np(
                self.xgrid, r, m, v, self.delta, y, mdl)
            z0d = HP - mdl.sigma12 * dP0
            mu0 = (HP @ self.wgrid)[:, None]
        else:
            z0d = (mdl.h1 * P1 + mdl.h2 * yc * P0) / mdl.sigma2 \
                - mdl.sigma12 * dP0
            mu0 = ((mdl.h1 * M1 + mdl.h2 * y * M0)
                   / mdl.sigma2)[:, None]
        W = self.wgrid[None, :]
        PsiT = self.Psi.T

        def Dn(field, mass):
            """Normalised direction D(pibar)[chi] on the grid."""
            return (field - ub * mass) / c0 if mass is not None \
                else field / c0

        def p1(D):
            return ((k1 * D) * W) @ PsiT

        def p2(Da, Db, ma, mb, Dxa, Dxb):
            G = ((k2 * Da * Db) * W) @ PsiT
            return G - (ma * Dxb + mb * Dxa) / c0

        z = np.zeros_like(mu0)
        DG, D0 = Dn(Gd, None), Dn(z0d, mu0)
        aG, b0 = p1(DG), p1(D0)
        out = dict(c=(Lam * W) @ PsiT, aG=aG, b0=b0,
                   g00=p2(D0, D0, mu0, mu0, b0, b0),
                   M0=M0, M1=M1, M2=M2, OM0=mu0[:, 0])
        if mdl.has_control():
            mH1 = M1[:, None]
            DH1, DP, DDD = Dn(P1, mH1), Dn(-dP0, None), Dn(ddP0, None)
            dH1, dP, dDD = p1(DH1), p1(DP), p1(DDD)
            out.update(dH1=dH1, dP=dP, dDD=dDD,
                       dPI=np.zeros_like(b0),
                       homq=np.zeros(y.shape[0]))
            if mdl.benchmark == "G2":
                out["dTH"] = p1(Dn(-dP1, None))
            out["g0H1"] = p2(D0, DH1, mu0, mH1, b0, dH1)
            out["g0P"] = p2(D0, DP, mu0, z, b0, dP)
            out["gH1H1"] = p2(DH1, DH1, mH1, mH1, dH1, dH1)
            out["gH1P"] = p2(DH1, DP, mH1, z, dH1, dP)
            out["gPP"] = p2(DP, DP, z, z, dP, dP)
        return out

    def chart_torch(self, mdl: Model, r, m, v, y, device):
        rt = torch.as_tensor(r, device=device)
        mt_ = torch.as_tensor(m, device=device)
        vt = torch.as_tensor(v, device=device)
        yt = torch.as_tensor(y, device=device)
        xg = self._tt("xgrid", device)
        W = self._tt("wgrid", device)
        x = xg[None, None, :]
        s2 = vt + self.delta ** 2
        s = torch.sqrt(s2)
        d = (x - mt_[:, :, None]) / s[:, :, None]
        pos = torch.exp(-d ** 2 / 2.0) / (np.sqrt(2.0 * np.pi) * s[:, :, None])
        mtl = (vt[:, :, None] * x + (self.delta ** 2) * mt_[:, :, None]) / s2[:, :, None]
        P0 = torch.einsum("nk,nkg->ng", rt, pos)
        dP0 = torch.einsum("nk,nkg->ng", rt, -(d / s[:, :, None]) * pos)
        ddP0 = torch.einsum("nk,nkg->ng", rt,
                            ((d ** 2 - 1.0) / s2[:, :, None]) * pos)
        P1 = torch.einsum("nk,nkg->ng", rt, mtl * pos)
        dP1 = torch.einsum("nk,nkg->ng", rt,
                           ((vt / s2)[:, :, None] - mtl * (d / s[:, :, None])) * pos)
        M0 = P0 @ W
        M1 = P0 @ (W * xg)
        M2 = P0 @ (W * xg ** 2) - self.delta ** 2 * M0
        c0 = M0[:, None]
        ub = P0 / c0
        root = torch.sqrt(ub ** 2 + 4.0 * self.eta ** 2)
        sp = 0.5 * (ub + root)
        q1 = 0.5 * (1.0 + ub / root) / sp
        q2 = 2.0 * self.eta ** 2 / (root ** 3 * sp) - q1 ** 2
        ell = torch.log(sp)
        Lam = ub * ell
        k1 = ell + ub * q1
        k2 = 2.0 * q1 + ub * q2
        a = mdl.a_tot()
        yc = yt[:, None]
        if mdl.is_bimodal():
            FP, dFP = _mollified_drift_torch(xg, rt, mt_, vt,
                                             self.delta, mdl, device)
            Gd = -dFP + 0.5 * a * ddP0
        else:
            Gd = -mdl.theta * dP1 - mdl.kappa * yc * dP0 + 0.5 * a * ddP0
        if mdl.is_bimodal():
            HP, _ = _mollified_observation_torch(
                xg, rt, mt_, vt, self.delta, yt, mdl, device)
            z0d = HP - mdl.sigma12 * dP0
            mu0 = (HP @ W)[:, None]
        else:
            z0d = (mdl.h1 * P1 + mdl.h2 * yc * P0) / mdl.sigma2 \
                - mdl.sigma12 * dP0
            mu0 = ((mdl.h1 * M1 + mdl.h2 * yt * M0)
                   / mdl.sigma2)[:, None]
        Wr = W[None, :]
        PsiT = self._tt("Psi", device).T

        def Dn(field, mass):
            return (field - ub * mass) / c0 if mass is not None \
                else field / c0

        def p1(D):
            return ((k1 * D) * Wr) @ PsiT

        def p2(Da, Db, ma, mb, Dxa, Dxb):
            G = ((k2 * Da * Db) * Wr) @ PsiT
            return G - (ma * Dxb + mb * Dxa) / c0

        z = torch.zeros_like(mu0)
        DG, D0 = Dn(Gd, None), Dn(z0d, mu0)
        aG, b0 = p1(DG), p1(D0)
        out = dict(c=(Lam * Wr) @ PsiT, aG=aG, b0=b0,
                   g00=p2(D0, D0, mu0, mu0, b0, b0),
                   M0=M0, M1=M1, M2=M2, OM0=mu0[:, 0])
        if mdl.has_control():
            mH1 = M1[:, None]
            DH1, DP, DDD = Dn(P1, mH1), Dn(-dP0, None), Dn(ddP0, None)
            dH1, dP, dDD = p1(DH1), p1(DP), p1(DDD)
            out.update(dH1=dH1, dP=dP, dDD=dDD,
                       dPI=torch.zeros_like(b0),
                       homq=torch.zeros_like(M0))
            if mdl.benchmark == "G2":
                out["dTH"] = p1(Dn(-dP1, None))
            out["g0H1"] = p2(D0, DH1, mu0, mH1, b0, dH1)
            out["g0P"] = p2(D0, DP, mu0, z, b0, dP)
            out["gH1H1"] = p2(DH1, DH1, mH1, mH1, dH1, dH1)
            out["gH1P"] = p2(DH1, DP, mH1, z, dH1, dP)
            out["gPP"] = p2(DP, DP, z, z, dP, dP)
        return out


class _RawMomentStandardMap(torch.nn.Module):
    r"""LEGACY (pre-October-2026) gaussmom head, kept only as a reference
    in dhgm_tests.py (the p <= 8 regression and the mpmath comparison);
    not used by any lifting.

    Fixed smooth map from normalized raw moments M_k/M_0 (k = 1..p) to
    Gaussian-standardized centered moments (m, sigma, f_3, ..., f_p):

        f_j = (mtilde_j - g_j) / (j-1)!!,   mtilde_j = E[((x-m)/sigma)^j],
        g_j = (j-1)!! (j even), 0 (j odd)   (standard-normal moments).

    Conditioning: recovering mtilde_j cancels terms ~E[(|x| + |m|)^j] down
    to (j-1)!! sigma^j.  With |m|/sigma up to 10 on the former means-
    U[-2, 2] sampler box, the float64 f_j of single Gaussians were clean
    through p = 8 (max error 1.8e-8 over 1e6 draws) but reached 16 at
    p = 20; the information is
    already lost in the raw-moment inputs.  GaussianMomentLifting
    replaces this map by the per-belief standardized dictionary of
    _StandardMomentMap."""

    def __init__(self, p: int):
        super().__init__()
        if p < 2:
            raise ValueError("gaussmom representation needs p >= 2")
        self.out_dim = p
        # W[n, i] = C(n, i) (0 for i > n), IDX[n, i] = n - i: the central
        # moments mu_n = sum_i W[n,i] M'_i (-m)^{n-i} become one fused
        # contraction (cheap under DSGNAR's Hessian differentiation)
        W = np.zeros((p + 1, p + 1))
        IDX = np.zeros((p + 1, p + 1), dtype=np.int64)
        for n in range(p + 1):
            for i in range(n + 1):
                W[n, i] = math.comb(n, i)
                IDX[n, i] = n - i
        self.register_buffer("W", torch.as_tensor(W))
        self.register_buffer("IDX", torch.as_tensor(IDX))
        dfact = np.ones(p + 1)
        for j in range(2, p + 1):
            dfact[j] = (j - 1) * dfact[j - 2]
        self.register_buffer("dfact", torch.as_tensor(dfact))
        self.register_buffer("gj", torch.as_tensor(
            np.where(np.arange(p + 1) % 2 == 0, dfact, 0.0)))
        self.register_buffer("npow", torch.arange(3, p + 1,
                                                  dtype=torch.float64))

    def forward(self, moments):
        m = moments[..., 0]
        one = torch.ones_like(moments[..., :1])
        Mn = torch.cat([one, moments], dim=-1)            # (..., p+1)
        # (-m)^i, i = 0..p, via cumprod (torch.func-safe, no in-place)
        neg = torch.cumprod(torch.cat(
            [one, (-m).unsqueeze(-1).expand_as(moments)], dim=-1), dim=-1)
        # mu[..., n] = E[(x-m)^n] (n = 0, 1 unused; mu_0 = 1, mu_1 = 0)
        mu = torch.einsum("...i,ni,...ni->...n", Mn, self.W,
                          neg[..., self.IDX])
        sig = torch.sqrt(torch.clamp(mu[..., 2], min=1e-12))
        # sigma^n for n = 3..p
        spow = torch.exp(self.npow
                         * torch.log(sig).unsqueeze(-1))   # (..., p-2)
        f = (mu[..., 3:] / spow - self.gj[3:]) / self.dfact[3:]
        return torch.cat([m.unsqueeze(-1), sig.unsqueeze(-1), f], dim=-1)


# Floor on the normalised variance of the gaussmom frame (b >= 1e-6),
# shared by the lifting and the head so that both read the same (a, b).
_GM_VAR_FLOOR = 1e-12


def _gm_frame(M0, M1, M2):
    """Frame (a, b) = (mean, std) of pi/c0 from its first raw moments,
    numpy or torch: a = M1/M0, b = sqrt(max(M2/M0 - a^2, floor)).  The
    operations are those of _StandardMomentMap.forward on the row
    q = c/c0 = (M1/M0, M2/M0, ...), so lifting and head agree bitwise."""
    q1 = M1 / M0
    q2 = M2 / M0
    var = q2 - q1 * q1
    if torch.is_tensor(var):
        return q1, torch.sqrt(torch.clamp(var, min=_GM_VAR_FLOOR))
    return q1, np.sqrt(np.maximum(var, _GM_VAR_FLOOR))


def _powers(x, p):
    """x^0, ..., x^p stacked on a new last axis, by repeated products."""
    out = [torch.ones_like(x)]
    for _ in range(p):
        out.append(out[-1] * x)
    return torch.stack(out, dim=-1)


class _StandardMomentMap(torch.nn.Module):
    r"""The gaussmom head: a fixed map from the normalised pairing row
    q = c/c0 = (q_1, q_2, n_3, ..., n_p) of GaussianMomentLifting,

        q_1 = <x, pi>/c0,  q_2 = <x^2, pi>/c0,  n_j = <z^j, pi>/c0,
        z = (x - a)/b,

    to the Gaussian-standardized centered moments (m, s, f_3, ..., f_p),

        m = q_1,  s = sqrt(q_2 - q_1^2),
        f_j = mtilde_j/(j-1)!! - 1{j even},  mtilde_j = E[((x-m)/s)^j]

    (f_3 = skewness/2, f_4 = excess kurtosis/3; every f_j vanishes on
    Gaussians).  The frame (a, b) is recovered from the row itself, as
    DETACHED values a = q_1, b = sqrt(q_2 - a^2) (_gm_frame), i.e. treated
    as constants by every derivative.  For a fixed frame the map
    F_{a,b} is exact for every belief:

        (x - m)/s = (b/s)(z - n_1),   n_1 = (q_1 - a)/b,
        mtilde_j  = (b/s)^j sum_k C(j,k) (-n_1)^{j-k} n_k,
        n_0 = 1,  n_2 = (q_2 - 2 a q_1 + a^2)/b^2,

    so F_{a,b}(Q^{a,b}(pi)) = x(pi) identically in pi, and the value,
    gradient and Hessian the residual needs are those of this composite
    at the frozen frame (a, b) = (m(pi), s(pi)).  At that point n_1 = 0
    and b/s = 1 exactly, so f_j = n_j/(j-1)!! - 1{j even}: no raw-moment
    cancellation; the only differences of large numbers left are
    q_2 - q_1^2 (s and its derivatives; ~(m/s)^2 amplification: 400x at
    |m|/s = 20 on the means-U[-4, 4] collocation measure of B).

    Order p = 20: the one 1-d map not at p = 40.  The
    features are computable at p = 40 (the (j-1)!! normalisation keeps
    them finite and far below (j-1)!!, 39!! = 3e23), but they are
    heavy-tailed on multimodal beliefs, f_j ~ w ((1-w)/w)^{j/2}/(j-1)!!
    for a far component of weight w (on 75,000 beliefs of the collocation
    measure |f_40| has median 1, q99 1.5e5, max 9e12), and the residual
    solve does not train at p = 40: on G1 DSGNAR's trust region fell to
    Delta_min after 91 steps at residual RMS 11 and mean relative value
    error 35% (October 17 2026).  Features and their
    first/second Frechet derivatives match 80-digit mpmath to 1e-12 /
    1e-9 relative on adversarial mixtures (test_gaussmom_*_mpmath).
    Functional (no in-place writes), so it runs under
    torch.func (vmap/grad/jvp/jacrev, where .detach() drops the tangent)
    inside DSGNAR.  Eager only (TORCHDYNAMO_DISABLE=1)."""

    def __init__(self, p: int):
        super().__init__()
        if p < 2:
            raise ValueError("gaussmom representation needs p >= 2")
        self.out_dim = p
        # W[j, k] = C(j, k) (0 for k > j), IDX[j, k] = j - k (0 for k > j):
        # mtilde_j = sum_k W[j,k] n_k (-n_1)^{j-k} as one contraction
        W = np.zeros((p + 1, p + 1))
        IDX = np.zeros((p + 1, p + 1), dtype=np.int64)
        for j in range(p + 1):
            for k in range(j + 1):
                W[j, k] = math.comb(j, k)
                IDX[j, k] = j - k
        self.register_buffer("W", torch.as_tensor(W))
        self.register_buffer("IDX", torch.as_tensor(IDX))
        dfact = np.ones(p + 1)
        for j in range(2, p + 1):
            dfact[j] = (j - 1) * dfact[j - 2]
        self.register_buffer("dfact", torch.as_tensor(dfact))
        self.register_buffer("gj", torch.as_tensor(
            np.where(np.arange(p + 1) % 2 == 0, 1.0, 0.0)))

    def forward(self, q):
        p = self.out_dim
        q1, q2 = q[..., 0], q[..., 1]
        a = q1.detach()
        b = torch.sqrt(torch.clamp(q2.detach() - a * a, min=_GM_VAR_FLOOR))
        m = q1
        s = torch.sqrt(torch.clamp(q2 - q1 * q1, min=_GM_VAR_FLOOR))
        if p == 2:
            return torch.stack([m, s], dim=-1)
        n1 = (q1 - a) / b                             # = 0 in value
        n2 = (q2 - 2.0 * a * q1 + a * a) / (b * b)    # = 1 in value
        one = torch.ones_like(q1).unsqueeze(-1)
        n = torch.cat([one, n1.unsqueeze(-1), n2.unsqueeze(-1),
                       q[..., 2:]], dim=-1)           # n_0..n_p
        # (-n_1)^i and (b/s)^j, i, j = 0..p, by repeated products: NOT
        # cumprod, whose forward-over-forward derivative is wrong at the
        # exact zero n_1 = 0 (torch 2.8; reverse modes are fine)
        neg = _powers(-n1, p)
        rat = _powers(b / s, p)
        mu = torch.einsum("...k,jk,...jk->...j", n, self.W,
                          neg[..., self.IDX])
        f = mu[..., 3:] * rat[..., 3:] / self.dfact[3:] - self.gj[3:]
        return torch.cat([m.unsqueeze(-1), s.unsqueeze(-1), f], dim=-1)


@functools.lru_cache(maxsize=64)
def _moment_trap_nodes(mu: float, sd_max: float, zmax: float):
    """_tanh_gauss_nodes' strip-trapezoid rule (spacing h <= 0.3/(mu
    sd_max), error ~exp(-pi^2/0.3) ~ 5e-15) truncated at +-zmax component
    sds instead of 9.5: the gaussmom pairings integrate z^j up to j = p,
    whose Gaussian-weighted mass peaks near sqrt(j) sds; at zmax = 13 the
    truncated tail of z^40 is ~1e-17 of the bulk (AF/OB/OM0 at p = 40
    agree with zmax = 18 to 4e-15).  Cached: read-only."""
    h = min(0.3, 0.3 / (mu * max(sd_max, 1e-12)))
    K = int(np.ceil(zmax / h))
    z = h * np.arange(-K, K + 1)
    w = h * np.exp(-0.5 * z ** 2) / np.sqrt(2.0 * np.pi)
    return z, w


class GaussianMomentLifting(_TorchPairingMixin):
    r"""Standardized-moment lifting ("gaussmom"): a linear dictionary,
    frozen per belief, whose normalised pairings pass through the fixed
    head _StandardMomentMap (features (m, s, f_3, ..., f_p), see there):

        psi_1 = x,   psi_2 = x^2,   psi_j = z^j (j = 3..p),
        z = (x - a)/b,   (a, b) = _gm_frame(M0, M1, M2),

    the belief's own mean and standard deviation, computed from the same
    raw moments the head reads and treated as CONSTANTS (D_pi a = 0).
    For every fixed frame the dictionary is linear, so the residual's
    linear-lifting machinery (D^2 c = 0, no Ito correction) applies
    unchanged, and the head's fixed map makes the composite exact (see
    _StandardMomentMap).  This replaces the raw-moment dictionary x^j,
    whose conversion to central moments cancelled catastrophically
    (O(1) feature errors at p = 20, _RawMomentStandardMap).

    Pairings, all in the frame: with S_k = <z^k, pi> (exact per-component
    Gaussian z-moments, mu_k = mu S'_{k-1} + (k-1) sigma^2 S'_{k-2}, no
    cancellation within a component) and j >= 3,

        c_j  = S_j,                       B1_j = a S_j + b S_{j+1},
        A1_j = j (a/b) S_{j-1} + j S_j,   A2_j = (j/b) S_{j-1},
        A3_j = j (j-1)/b^2 S_{j-2},

    the raw monomials x, x^2 for j = 1, 2 (c = M1, M2; B1 = M2, M3;
    A1 = M1, 2 M2; A2 = M0, 2 M1; A3 = 0, 2 M0); for the bounded-drift
    benchmarks AF_j = (j/b) <b1 z^{j-1}, pi> (j >= 3), <b1, pi>, 2<x b1, pi>
    and OB_j = <h z^j, pi>, <h x, pi>, <h x^2, pi>, OM0 = <h, pi>, by the
    strip-trapezoid rule _moment_trap_nodes.  An atomic batch (v = 0, the
    rollouts' particle clouds) is paired exactly at the atoms.  Every key
    the linear residual reads (c, B1, A1, A2, A3, AF, OB, OM0, M0, M1, M2,
    and through them the control loadings dP/dDD/dH1/dPI/dTH) is in this
    dictionary.  `ab` overrides the frame (tests pair a direction chi
    with pi's frame).  Train eagerly (TORCHDYNAMO_DISABLE=1)."""

    # network inputs standardized coordinate by coordinate (input_norm):
    # unscaled, the high standardized moments span stds up to ~1e4 and
    # the residual-trained networks fail (November 2026 r9 run)
    coordinatewise_input_scale = True

    name = "gaussmom"

    def __init__(self, p: int = 20, zmax: float = 13.0):
        if p < 2:
            raise ValueError("gaussmom representation needs p >= 2")
        self.p = p
        self.zmax = zmax
        self.feature_map = _StandardMomentMap(p)

    # ---- shared assembly (xp = numpy or torch) ----
    @staticmethod
    def _cat(parts):
        if torch.is_tensor(parts[0]):
            return torch.cat(parts, dim=1)
        return np.concatenate(parts, axis=1)

    @staticmethod
    def _zmoments(r, m, v, a, b, kmax):
        """S_k = sum_i r_i E_i[z^k], k = 0..kmax, (n, kmax+1)."""
        mu = (m - a[:, None]) / b[:, None]
        s2 = v / (b * b)[:, None]
        Z = [mu * 0.0 + 1.0, mu]
        for k in range(2, kmax + 1):
            Z.append(mu * Z[k - 1] + (k - 1) * s2 * Z[k - 2])
        st = torch.stack(Z, dim=-1) if torch.is_tensor(mu) \
            else np.stack(Z, axis=-1)
        einsum = torch.einsum if torch.is_tensor(mu) else np.einsum
        return einsum("nk,nkj->nj", r, st)

    @staticmethod
    def _quad(r, m, v, a, b, F, zs, ws, kmax):
        """(Q, R1, R2): Q_k = <F z^k, pi>, k = 0..kmax, (n, kmax+1), and
        the raw <F x, pi>, <F x^2, pi>, by the standardised rule (zs, ws)
        per component; F a pointwise function of x (n, K, q)."""
        tt = torch.is_tensor(m)
        sd = torch.sqrt(v) if tt else np.sqrt(v)
        x = m[:, :, None] + sd[:, :, None] * zs
        wF = r[:, :, None] * ws * F(x)
        z = (x - a[:, None, None]) / b[:, None, None]
        out, P = [], None
        for k in range(kmax + 1):
            P = z * 0.0 + 1.0 if k == 0 else P * z
            out.append((wF * P).sum((1, 2)) if tt
                       else (wF * P).sum(axis=(1, 2)))
        Q = torch.stack(out, dim=1) if tt else np.stack(out, axis=1)
        R1 = (wF * x).sum((1, 2)) if tt else (wF * x).sum(axis=(1, 2))
        R2 = (wF * x * x).sum((1, 2)) if tt \
            else (wF * x * x).sum(axis=(1, 2))
        return Q, R1, R2

    def _assemble(self, r, m, v, v_np, mdl, y, ab, nodes):
        p = self.p
        col = (lambda t: t[:, None])
        M0 = r.sum(1)
        M1 = (r * m).sum(1)
        M2 = (r * (m * m + v)).sum(1)
        M3 = (r * (m * m * m + 3.0 * m * v)).sum(1)
        a, b = _gm_frame(M0, M1, M2) if ab is None else ab
        S = self._zmoments(r, m, v, a, b, p + 1)       # S_0..S_{p+1}
        jj = np.arange(3, p + 1, dtype=np.float64)
        if torch.is_tensor(S):
            jj = torch.as_tensor(jj, device=S.device)
        bc, ac = col(b), col(a)
        cz = S[:, 3:p + 1]
        out = dict(
            c=self._cat([col(M1), col(M2), cz]),
            B1=self._cat([col(M2), col(M3),
                          ac * cz + bc * S[:, 4:p + 2]]),
            A1=self._cat([col(M1), col(2.0 * M2),
                          jj * (ac / bc) * S[:, 2:p] + jj * cz]),
            A2=self._cat([col(M0), col(2.0 * M1),
                          (jj / bc) * S[:, 2:p]]),
            A3=self._cat([col(0.0 * M0), col(2.0 * M0),
                          jj * (jj - 1.0) / (bc * bc) * S[:, 1:p - 1]]),
            M0=M0, M1=M1, M2=M2)
        if mdl is not None and mdl.is_bimodal():
            if y is None:
                raise ValueError("B1/B2 observation pairings require y")
            sd_max = float(np.sqrt(v_np.max())) if v_np.any() else 0.0
            zs, ws = nodes(_trap_rule(v_np, lambda: _moment_trap_nodes(
                mdl.drift_strip_mu(), sd_max, self.zmax)))
            QF, RF1, _ = self._quad(r, m, v, a, b, mdl.drift_fn,
                                    zs, ws, p - 1)
            out["AF"] = self._cat([col(QF[:, 0]), col(2.0 * RF1),
                                   (jj / bc) * QF[:, 2:p]])
            zs, ws = nodes(_trap_rule(v_np, lambda: _moment_trap_nodes(
                max(abs(mdl.h1), 1e-12), sd_max, self.zmax)))
            yb = y[:, None, None]
            QH, RH1, RH2 = self._quad(
                r, m, v, a, b, lambda x: mdl.observation_fn(x, yb),
                zs, ws, p)
            out.update(OB=self._cat([col(RH1), col(RH2), QH[:, 3:p + 1]]),
                       OM0=QH[:, 0])
        return out

    def pairings(self, r, m, v, mdl=None, y=None, ab=None):
        r, m, v = (np.asarray(t, dtype=np.float64) for t in (r, m, v))
        if ab is not None:
            ab = tuple(np.asarray(t, dtype=np.float64) for t in ab)
        yy = None if y is None else np.asarray(y, dtype=np.float64)
        return self._assemble(r, m, v, v, mdl, yy, ab, lambda zw: zw)

    def pairings_torch(self, r, m, v, device, mdl=None, y=None, ab=None):
        v_np = np.asarray(v)
        rt, mt, vt = (torch.as_tensor(t, device=device) for t in (r, m, v))
        if ab is not None:
            ab = tuple(torch.as_tensor(t, device=device) for t in ab)
        yt = None if y is None else torch.as_tensor(y, device=device)

        def nodes(zw):
            return tuple(torch.as_tensor(t, device=device) for t in zw)

        return self._assemble(rt, mt, vt, v_np, mdl, yt, ab, nodes)


# --------------------------------------------------------------------------
# Value network N_theta(c, c0, y, t) (the cylindrical head)
# --------------------------------------------------------------------------

class _SineLayer(torch.nn.Module):
    """SIREN layer h -> sin(w (h W^T + b)) with a trainable frequency w
    (learned as log w, initialised at 1).  Weights follow Sitzmann et al.
    2020 (first layer U(+-1/fan_in), hidden U(+-sqrt(6/fan_in)/w)); biases
    are U(+-1) in the first layer and N(0, 0.01) after.  Sines keep
    non-decaying curvature for the residual's Hessian terms."""

    def __init__(self, d_in: int, d_out: int, is_first: bool = False,
                 omega: float = 1.0):
        super().__init__()
        W = torch.empty(d_out, d_in)
        b = torch.empty(d_out)
        if is_first:
            lim = 1.0 / d_in
            W.uniform_(-lim, lim)
            b.uniform_(-1.0, 1.0)
        else:
            lim = math.sqrt(6.0 / d_in) / omega
            W.uniform_(-lim, lim)
            b.normal_(0.0, 0.01)
        self.W = torch.nn.Parameter(W)
        self.b = torch.nn.Parameter(b)
        self.log_omega = torch.nn.Parameter(
            torch.tensor(math.log(omega)))

    def forward(self, x):
        return torch.sin(torch.exp(self.log_omega) * (x @ self.W.mT + self.b))


def _make_trunk(d_in: int, width: int, depth: int,
                d_out: int) -> torch.nn.Sequential:
    """SIREN stack plus linear output layer (U(+-sqrt(3/fan_in)) weights,
    zero bias), shared by ValueNet and ActorNet."""
    layers, d = [], d_in
    for i in range(depth):
        layers += [_SineLayer(d, width, is_first=(i == 0))]
        d = width
    out = torch.nn.Linear(d, d_out)
    lim = math.sqrt(3.0 / d)
    with torch.no_grad():
        out.weight.uniform_(-lim, lim)
        out.bias.zero_()
    layers += [out]
    return torch.nn.Sequential(*layers)


class ValueNet(torch.nn.Module):
    """Cylindrical head N(c_1..c_p, c_0, y, t), c_0 = <1, pi> the mass.

    In homogeneous mode N = c_0 * MLP(features, y, t), which enforces
    V(a pi) = a V(pi) (the paper's Prop. 2.3) and removes the unbounded
    Zakai mass direction from the learning problem.  The scale-invariant
    features depend on the lifting's head:
        "linear"    (linear dictionaries):  c / c_0,
        "invariant" (wquant, entropic):     c,
        "halfhom"   (hell):                 c / sqrt(c_0).
    An optional fixed feature_map (gaussmom) is applied to this block
    before standardisation; autograd picks up its curvature."""

    def __init__(self, p: int, width: int = 128, depth: int = 3,
                 in_mean=None, in_std=None, homogeneous: bool = True,
                 head: str = "linear", feature_map=None):
        super().__init__()
        self.p = p
        self.homogeneous = homogeneous
        self.head = head
        self.feature_map = feature_map
        if not homogeneous and head != "linear":
            raise ValueError("nonlinear charts require the homogeneous head")
        if not homogeneous and feature_map is not None:
            # the feature map expects normalised coordinates, which only
            # the homogeneous path builds
            raise ValueError("feature_map liftings require the homogeneous head")
        d_feat = feature_map.out_dim if feature_map is not None else p
        d_in = (d_feat + 2) if homogeneous else (d_feat + 3)
        self.register_buffer("in_mean", torch.zeros(d_in) if in_mean is None
                             else torch.as_tensor(in_mean))
        self.register_buffer("in_std", torch.ones(d_in) if in_std is None
                             else torch.as_tensor(in_std))
        self.net = _make_trunk(d_in, width, depth, 1)

    def forward(self, x):
        # x = (c_1..c_p, c_0, y, t)
        p = self.p
        if self.homogeneous:
            c0 = x[:, p]
            if self.head == "linear":
                fb = x[:, :p] / c0[:, None]
            elif self.head == "invariant":
                fb = x[:, :p]
            elif self.head == "halfhom":
                fb = x[:, :p] / torch.sqrt(c0)[:, None]
            else:
                raise ValueError(self.head)
            if self.feature_map is not None:
                fb = self.feature_map(fb)
            feats = torch.cat([fb, x[:, p + 1:]], dim=1)
            out = self.net((feats - self.in_mean) / self.in_std).squeeze(-1)
            return c0 * out
        if self.feature_map is not None:
            fb = self.feature_map(x[:, :p])
            x = torch.cat([fb, x[:, p:]], dim=1)
        return self.net((x - self.in_mean) / self.in_std).squeeze(-1)


class ActorNet(torch.nn.Module):
    """Actor for actor-DSGNAR training: reads the critic's feature block
    (same input_norm buffers) and returns the controls in argmin_control's
    channel order.  The output is unconstrained, regressed directly on the
    bounded exact minimiser; deploy it only through actor_control.

    `homogeneous` must match the paired critic, since both share one
    input standardisation: homogeneous actors read the scale-invariant
    block (the exact minimiser is scale invariant), non-homogeneous ones
    the raw (c, c_0, y, t) row.

    The admissible box is per control: u_lo/u_hi are (d_ctrl,) buffers
    (scalars broadcast), filled from Model.u_bounds() by train() and
    load_net() (A2/M2: u_nu in [0, 1], everything else in [-1, 1]); they
    are saved with the state dict, so a checkpoint carries its box.
    u_rad, the scale of the actor-supervised residual, stays ONE scalar
    for all channels, half the widest interval (= 1 on every benchmark):
    the actor fit weights every channel's absolute error alike."""

    def __init__(self, p: int, d_ctrl: int, width: int = 128, depth: int = 3,
                 in_mean=None, in_std=None, homogeneous: bool = True,
                 head: str = "linear",
                 feature_map=None, u_lo=-1.0, u_hi=1.0):
        super().__init__()
        self.p, self.head, self.feature_map = p, head, feature_map
        self.homogeneous = homogeneous
        self.output = "raw"
        lo = np.broadcast_to(np.asarray(u_lo, dtype=np.float64),
                             (d_ctrl,)).copy()
        hi = np.broadcast_to(np.asarray(u_hi, dtype=np.float64),
                             (d_ctrl,)).copy()
        if not (lo < hi).all():
            raise ValueError("ActorNet box needs u_lo < u_hi per control")
        self.register_buffer("u_lo", torch.as_tensor(lo))
        self.register_buffer("u_hi", torch.as_tensor(hi))
        self.u_rad = 0.5 * float((hi - lo).max())
        # same guards as ValueNet
        if not homogeneous and head != "linear":
            raise ValueError("nonlinear charts require the homogeneous head")
        if not homogeneous and feature_map is not None:
            raise ValueError("feature_map liftings require the homogeneous head")
        d_feat = feature_map.out_dim if feature_map is not None else p
        d_in = (d_feat + 2) if homogeneous else (d_feat + 3)
        self.register_buffer("in_mean", torch.zeros(d_in) if in_mean is None
                             else torch.as_tensor(in_mean))
        self.register_buffer("in_std", torch.ones(d_in) if in_std is None
                             else torch.as_tensor(in_std))
        self.net = _make_trunk(d_in, width, depth, d_ctrl)

    def forward(self, x):
        # x = (c_1..c_p, c_0, y, t), as for ValueNet
        p = self.p
        if not self.homogeneous:
            # whole row, c_0 included (the non-homogeneous critic's layout)
            return self.net((x - self.in_mean) / self.in_std)
        c0 = x[:, p]
        if self.head == "linear":
            fb = x[:, :p] / c0[:, None]
        elif self.head == "invariant":
            fb = x[:, :p]
        elif self.head == "halfhom":
            fb = x[:, :p] / torch.sqrt(c0)[:, None]
        else:
            raise ValueError(self.head)
        if self.feature_map is not None:
            fb = self.feature_map(fb)
        feats = torch.cat([fb, x[:, p + 1:]], dim=1)
        return self.net((feats - self.in_mean) / self.in_std)


def clamp_box(u: torch.Tensor, lo, hi) -> torch.Tensor:
    """Clamp controls u (..., d) coordinatewise to the box [lo, hi]
    ((d,) tensors, e.g. ActorNet.u_lo/u_hi)."""
    return torch.maximum(torch.minimum(u, hi), lo)


def actor_control(actor: ActorNet, x: torch.Tensor) -> torch.Tensor:
    """Actor controls clamped coordinatewise to the actor's per-control box
    [u_lo, u_hi] (Model.u_bounds()); every deployment site must use this.
    The clamp stays out of ActorNet.forward so DSGNAR fits a smooth,
    unconstrained model."""
    return clamp_box(actor(x), actor.u_lo, actor.u_hi)


def input_standardization(lift) -> str:
    """The network-input scaling of a lifting: "pooled" for liftings with
    shared_feature_scale (wquant, the L-moments), "coordinatewise" for
    liftings with coordinatewise_input_scale (gaussmom, whose high
    standardized moments span stds up to ~1e4), "none" for every other
    lifting (since November 2026: the network reads the raw
    head features, y and t).  Recorded in every training and regression
    record (make_tables refuses a mismatch)."""
    if getattr(lift, "shared_feature_scale", False):
        return "pooled"
    if getattr(lift, "coordinatewise_input_scale", False):
        return "coordinatewise"
    return "none"


def input_norm(lift, X):
    """Input scaling (mean, std) from a pre-sample X = (features, y, t).

    "none" (every lifting but wquant and gaussmom): the identity (mean 0,
    std 1).  The pre-sample is still drawn by the callers, so the training
    streams after it are unchanged.

    "coordinatewise" (gaussmom): every column centred and divided by its
    own std.  "pooled" (wquant): centred per column, with one pooled scale
    for the whole feature block: its high modes are small but carry
    non-decaying loadings, and dividing by their tiny stds would blow up
    the residual's Hessian terms; a single scale also keeps the block's
    W_2 geometry up to one factor.  y and t get their own stds in both.

    A degenerate column (std <= 1e-12 max(1, |mean|): gaussmom's f_j on the
    K = 1 single-Gaussian slice, where they vanish) gets unit scale instead
    of 1e-8, so roundoff in it is not amplified 1e8-fold."""
    if input_standardization(lift) == "none":
        return (np.zeros(X.shape[1], dtype=X.dtype),
                np.ones(X.shape[1], dtype=X.dtype))
    in_mean = X.mean(axis=0)
    sd = X.std(axis=0)
    in_std = sd + 1e-8
    if getattr(lift, "shared_feature_scale", False):
        nf = X.shape[1] - 2
        in_std[:nf] = np.sqrt((X[:, :nf].std(axis=0) ** 2).mean()) + 1e-8
    degenerate = sd <= 1e-12 * np.maximum(1.0, np.abs(in_mean))
    in_std[degenerate] = 1.0
    return in_mean, in_std


def head_features_np(lift, batch):
    """Numpy mirror of ValueNet's homogeneous pre-standardisation feature
    block, for input_norm.  Keep in lockstep with ValueNet.forward."""
    head = getattr(lift, "head", "linear")
    c = np.asarray(batch["c"])
    c0 = np.asarray(batch["M0"])[:, None]
    if head == "linear":
        F = c / c0
    elif head == "invariant":
        F = c
    elif head == "halfhom":
        F = c / np.sqrt(c0)
    else:
        raise ValueError(head)
    fm = getattr(lift, "feature_map", None)
    if fm is not None:
        dev = next(fm.buffers()).device
        with torch.no_grad():
            F = fm(torch.as_tensor(F, device=dev)).cpu().numpy()
    return F


def assemble_x(batch: dict) -> torch.Tensor:
    """Network input (c, c_0, y, t) as one tensor."""
    return torch.cat([batch["c"], batch["M0"][:, None],
                      batch["y"][:, None], batch["t"][:, None]], dim=1)


# --------------------------------------------------------------------------
# Model pairings: alpha_j = <G(y) psi_j, pi>, beta_j(u) = <B(y,u) psi_j, pi>
# with B(y,u) psi = h psi + sigma12 psi', padded with the mass feature
# psi_0 = 1 (alpha_0 = 0, beta_0 = <h, pi>).
# --------------------------------------------------------------------------

def model_pairings(mdl: Model, batch):
    if mdl.is_carousel():
        # 2-d: alpha = AF + (a_11 A3X + a_22 A3Y)/2, beta = OB + sigma12 A2Y
        # (correlated noise enters through d_2 only), beta_mass = OM0
        y = batch["y"]
        alpha = batch["AF"] + 0.5 * (mdl.carousel_a11() * batch["A3X"]
                                     + mdl.carousel_a22() * batch["A3Y"])
        beta_core = batch["OB"] + mdl.sigma12 * batch["A2Y"]
        beta_mass = batch["OM0"]
        if torch.is_tensor(alpha):
            zcol = torch.zeros_like(y[:, None])
            return (torch.cat([alpha, zcol], dim=1),
                    torch.cat([beta_core, beta_mass[:, None]], dim=1))
        return (np.concatenate([alpha, np.zeros_like(y[:, None])], axis=1),
                np.concatenate([beta_core, beta_mass[:, None]], axis=1))
    c, B1 = batch["c"], batch["B1"]
    A2, A3 = batch["A2"], batch["A3"]
    M0, M1 = batch["M0"], batch["M1"]
    y = batch["y"]
    if mdl.is_bimodal():
        # bounded drift b1: AF = <b1 psi', pi> by quadrature
        alpha = batch["AF"] + 0.5 * mdl.a_tot() * A3
    else:
        alpha = mdl.theta * batch["A1"] + mdl.kappa * y[:, None] * A2 \
            + 0.5 * mdl.a_tot() * A3
    if mdl.is_bimodal():
        # bounded h = tanh(h1 x + h2 y)/sigma2: OB = <h psi, pi>,
        # OM0 = <h, pi>
        beta_core = batch["OB"] + mdl.sigma12 * A2
        beta_mass = batch["OM0"]
    else:
        beta_core = (mdl.h1 * B1 + mdl.h2 * y[:, None] * c) \
            / mdl.sigma2 + mdl.sigma12 * A2
        beta_mass = (mdl.h1 * M1 + mdl.h2 * y * M0) / mdl.sigma2
    if torch.is_tensor(c):
        zcol = torch.zeros_like(y[:, None])
        alpha = torch.cat([alpha, zcol], dim=1)
        beta = torch.cat([beta_core, beta_mass[:, None]], dim=1)
    else:
        alpha = np.concatenate([alpha, np.zeros_like(y[:, None])], axis=1)
        beta = np.concatenate([beta_core, beta_mass[:, None]], axis=1)
    return alpha, beta


def g_pairings(mdl: Model, batch):
    """Exact u = 0 pairings of the terminal part G = <g(.,y), pi>:
       drift_g = <G(y) g(.,y), pi>,
       gy_B    = <B(y,0) d_y g, pi> = <h d_y g + sigma12 d_x d_y g, pi>,
       gyy     = <d^2_yy g, pi>.
    Control deltas are added by the control blocks.  Bump-cost benchmarks
    use the bump_moments keys, drift_g = GBF + (a_tot/2) GB2; B1/B2's
    y-part phi(y) (obs_cost_derivs) gives gy_B = phi'(y) OM0 and
    gyy = phi''(y) M0, and both vanish for the x-only A/M costs."""
    M0, M1, M2, y = batch["M0"], batch["M1"], batch["M2"], batch["y"]
    if mdl.is_carousel():
        # x-only 2-d bump; M2's control deltas (GDR, GDT, GB2Y) are
        # added in _m2_scalars
        drift_g = batch["GBF"] + 0.5 * (
            mdl.carousel_a11() * batch["GB2X"]
            + mdl.carousel_a22() * batch["GB2Y"])
        zero = 0.0 * M0
        return drift_g, zero, zero
    if mdl.has_bump_costs():
        # phi(y) is constant in x, so it drops out of drift_g, and the
        # sigma12 cross term of gy_B vanishes (separable cost)
        drift_g = batch["GBF"] + 0.5 * mdl.a_tot() * batch["GB2"]
        _, php, phpp = obs_cost_derivs(mdl, y)
        return drift_g, php * batch["OM0"], phpp * M0
    drift_g = (2 * mdl.theta * mdl.qTx) * M2 \
        + 2 * y * (mdl.kappa * mdl.qTx + mdl.theta * mdl.qTxy) * M1 \
        + (2 * mdl.kappa * mdl.qTxy * y ** 2 + mdl.a_tot() * mdl.qTx) * M0
    if mdl.g3 or mdl.g4:
        # Q's y-independent quartic terminal (gy_B, gyy unchanged):
        # G x^3 = 3 th x^3 + 3 ka y x^2 + 3 a_tot x,
        # G x^4 = 4 th x^4 + 4 ka y x^3 + 6 a_tot x^2
        M3, M4 = batch["M3"], batch["M4"]
        drift_g = drift_g + mdl.g3 * (
            3 * mdl.theta * M3 + 3 * mdl.kappa * y * M2
            + 3 * mdl.a_tot() * M1) + mdl.g4 * (
            4 * mdl.theta * M4 + 4 * mdl.kappa * y * M3
            + 6 * mdl.a_tot() * M2)
    gy_B = (2 * mdl.qTxy * mdl.h1 * M2
            + (2 * mdl.qTxy * mdl.h2 + 2 * mdl.qTy * mdl.h1) * y * M1
            + 2 * mdl.qTy * mdl.h2 * y ** 2 * M0) / mdl.sigma2 \
        + mdl.sigma12 * 2 * mdl.qTxy * M0
    gyy = 2 * mdl.qTy * M0
    return drift_g, gy_B, gyy


# --------------------------------------------------------------------------
# HJB residual for the hard-ansatz value function
#   V = G(pi,y) + (T-t) N(c,y,t),  G = <g(.,y), pi>.
#
# Linear liftings use the pairings alpha_j, beta_j(u) (no curvature).
# Chart liftings (kind == "chart") carry aG, b0 and, when controlled,
# unit-gain direction loadings (gains applied here):
#   dTH = Dx[-d_x(x pi)]   (theta channel, G2)
#   dP  = Dx[-d_x pi]      (kappa / additive-drift / sigma12 channels)
#   dDD = Dx[d^2_x pi]     (a_tot(u_s) drift channel)
#   dH1 = Dx[x pi]         (h1 noise channel)
#   dPI = Dx[pi]           (h2 / observation-shift channels)
#   homq                   (the chart's homogeneity degree q)
# and curvature pairs g00, g0H1, g0P, gH1H1, gH1P, gPP over the noise
# directions {zeta_0, x pi, -d_x pi}.  The y pi and pi directions follow
# from the Euler identities Dx[y pi] = y dPI, D^2x[y pi, chi] =
# y (q-1) Dx[chi] and D^2x[pi, chi] = (q-1) Dx[chi].  The chart Ito term
# (tau/2) sum_j dN/dx_j D^2x_j[B(u)*pi, B(u)*pi] is quadratic in u and
# joins the exact inner minimisation: clipped scalar quadratics for the
# drift channels, a box QP (min_box_quadratic) for the coupled noise
# channels.  Control order:
#   G2: (u_th, u_ka, u_h1, u_h2, u_s)
#   B2: (u_push, u_obs, u_s)
#   G3: (u_1, u_2, u_3) = (signal drift, observation drift, sigma12 shift)
# The mass coordinate stays linear (alpha_0 = 0, beta_0 = <h(u), pi>).
# --------------------------------------------------------------------------

def _dir_loadings(mdl: Model, batch, is_chart):
    """Unit-gain direction loadings L[key] (n, p), the chart homogeneity
    degree q, and the curvature lookup (zero for linear liftings)."""
    if is_chart:
        L = {k: batch[k] for k in ("dP", "dDD", "dH1", "dPI") if k in batch}
        if "dTH" in batch:
            L["dTH"] = batch["dTH"]
        qh = batch["homq"][:, None]
        gam = {k: batch[k] for k in ("g00", "g0H1", "g0P",
                                     "gH1H1", "gH1P", "gPP")}
    else:
        c = batch["c"]
        L = dict(dP=batch["A2"], dDD=batch["A3"], dH1=batch["B1"], dPI=c)
        if "A1" in batch:
            L["dTH"] = batch["A1"]
        qh = torch.ones_like(c[:, :1])
        gam = {k: torch.zeros_like(c) for k in
               ("g00", "g0H1", "g0P", "gH1H1", "gH1P", "gPP")}
    return L, qh, gam


def _noise_dirs(mdl: Model, batch, is_chart, y, M0, M1):
    """Noise directions d beta / d u_i (gains included) of the G2/B2/G3
    bracket as padded [loading, mass] vectors (n, p+1): a list of
    (name, vector) in control order.  They depend on the batch only, so
    callers contract them in one batched hvp."""
    L, _, _ = _dir_loadings(mdl, batch, is_chart)
    dirs = []
    if mdl.benchmark == "G2":
        # dh/du_h1 = g_h1 x/sigma2: direction x pi, mass M1
        g_1 = mdl.g_h1 / mdl.sigma2
        dirs.append(("H1", torch.cat([g_1 * L["dH1"],
                                      (g_1 * M1)[:, None]], dim=1)))
    if mdl.benchmark == "G2":
        # dh/du_h2 = g_h2 y/sigma2: direction y pi, Dx[y pi] = y dPI
        g_2 = mdl.g_h2 / mdl.sigma2
        dirs.append(("H2", torch.cat([g_2 * y[:, None] * L["dPI"],
                                      (g_2 * y * M0)[:, None]], dim=1)))
    if mdl.benchmark in ("B2", "G3"):
        # observation shift h -> h + (g_obs/sigma2) u_obs: direction pi,
        # mass M0
        g_ob = mdl.g_obs / mdl.sigma2
        dirs.append(("OBS", torch.cat([g_ob * L["dPI"],
                                       (g_ob * M0)[:, None]], dim=1)))
    dirs.append(("S", torch.cat([mdl.g_s12 * L["dP"],
                                 torch.zeros_like(y[:, None])], dim=1)))
    return dirs


def _control_blocks(mdl: Model, batch, is_chart, gc, Hb, dirs, HB,
                    tau, y, M0, M1, M2, p):
    """Exact G2/B2/G3 control quadratics, shared by _hjb_residual_core
    (minimise or evaluate at u) and argmin_control.

    `dirs` are _noise_dirs' vectors and `HB` the Hessian contractions
    against them, in the same order.  Returns (drift, A, bN):
      drift = [(a_i, b_i)]: scalar quadratics a_i u^2 + b_i u for the
              drift channels, in control order;
      A (n, dN, dN), bN (n, dN): the coupled noise-channel quadratic
              u_N' A u_N + bN . u_N, in control order;
    all (n,)-batched torch tensors."""
    L, qh, gam = _dir_loadings(mdl, batch, is_chart)
    gc_p = gc[:, :p]
    ku = mdl.kappa_u * M0

    # ---- drift channels: (loading vector, terminal-cost derivative) ----
    drift = []
    if mdl.benchmark == "G2":
        b_th = tau * (gc_p * (mdl.g_th * L["dTH"])).sum(dim=1) \
            + mdl.g_th * (2 * mdl.qTx * M2 + 2 * mdl.qTxy * y * M1)
        drift.append((ku, b_th))
        b_ka = tau * (gc_p * (mdl.g_ka * y[:, None] * L["dP"])).sum(dim=1) \
            + mdl.g_ka * y * (2 * mdl.qTx * M1 + 2 * mdl.qTxy * y * M0)
        drift.append((ku, b_ka))
    elif mdl.benchmark in ("B2", "G3"):
        # terminal-cost derivative <d_x g, pi> (B2: GB1, G3: moments)
        if mdl.has_bump_costs():
            gx_term = mdl.g_push * batch["GB1"]
        else:
            gx_term = mdl.g_push * (2 * mdl.qTx * M1
                                    + 2 * mdl.qTxy * y * M0)
        b_pu = tau * (gc_p * (mdl.g_push * L["dP"])).sum(dim=1) + gx_term
        drift.append((ku, b_pu))

    # ---- noise channels ----
    dN = len(dirs)

    # chart curvature pairs over {zeta_0 ("0"), H1, S}; H2/OBS pairs
    # follow from the Euler identities (section comment above)
    qm1 = qh - 1.0                            # (n, 1)
    b0c = batch["b0"] if is_chart else None

    def gam_pair(a, b):
        """Curvature loading vector (n, p) for the ordered pair of noise
        directions a, b in {"0", "H1", "H2", "OBS", "S"} (unit gains)."""
        key = {("0", "H1"): "g0H1", ("0", "S"): "g0P",
               ("H1", "H1"): "gH1H1", ("H1", "S"): "gH1P",
               ("S", "S"): "gPP", ("0", "0"): "g00"}
        ab = tuple(sorted((a, b), key=lambda s: ("0", "H1", "H2", "OBS",
                                                 "S").index(s)))
        eul = [nm for nm in ab if nm in ("H2", "OBS")]
        if not eul:
            return gam[key[ab]]
        fac = y[:, None] if "H2" in eul else 1.0
        if len(eul) == 2:                     # (H2, H2) or (OBS, OBS)
            if eul == ["H2", "H2"]:
                fac = y[:, None] ** 2
            return fac * qm1 * L["dPI"]       # (q-1) Dx[pi]
        other = ab[0] if ab[1] in ("H2", "OBS") else ab[1]
        base = {"0": b0c, "H1": L["dH1"], "S": L["dP"]}[other]
        return fac * qm1 * base

    gains = {"H1": mdl.g_h1 / mdl.sigma2, "H2": mdl.g_h2 / mdl.sigma2,
             "OBS": mdl.g_obs / mdl.sigma2, "S": mdl.g_s12}
    pa = p + 1
    # assembled functionally (no in-place writes) so it also runs under
    # torch.func.vmap in the DSGNAR interface
    bN_cols = []
    A_upper = {}
    for i, (nm_i, v_i) in enumerate(dirs):
        g_i = gains[nm_i]
        b_i = tau * (Hb[:, :pa] * v_i).sum(dim=1) \
            + mdl.sigma2 * tau * HB[i][:, pa]
        if is_chart:
            b_i = b_i + tau * (gc_p * (g_i * gam_pair("0", nm_i))).sum(dim=1)
        if nm_i == "H1":
            # sigma2 * d(gy_B)/du_h1 with dh/du_h1 = g_h1 x/sigma2
            b_i = b_i + mdl.g_h1 * (
                2 * mdl.qTxy * M2 + 2 * mdl.qTy * y * M1)
        elif nm_i == "H2":
            b_i = b_i + mdl.g_h2 * y * (
                2 * mdl.qTxy * M1 + 2 * mdl.qTy * y * M0)
        elif nm_i == "OBS":
            # sigma2 * d(gy_B)/du_obs with <d_y g, pi> = phi'(y) M0 on B2
            # (separable bump cost), the moment form on G3
            if mdl.has_bump_costs():
                b_i = b_i + mdl.g_obs * obs_cost_derivs(mdl, y)[1] * M0
            else:
                b_i = b_i + mdl.g_obs * (
                    2 * mdl.qTxy * M1 + 2 * mdl.qTy * y * M0)
        elif nm_i == "S":
            b_i = b_i + tau * (gc_p * (mdl.sigma12 * mdl.g_s12
                                       * L["dDD"])).sum(dim=1)
            if mdl.has_bump_costs():
                # sigma12 g_s12 <d_xx g, pi>; the sigma2 g_s12
                # <d_x d_y g, pi> term vanishes (separable cost)
                b_i = b_i + mdl.sigma12 * mdl.g_s12 * batch["GB2"]
            else:
                b_i = b_i + 2 * mdl.sigma12 * mdl.g_s12 * mdl.qTx * M0 \
                    + mdl.sigma2 * mdl.g_s12 * 2 * mdl.qTxy * M0
        bN_cols.append(b_i)
        for j, (nm_j, v_j) in enumerate(dirs):
            if j < i:
                continue
            g_j = gains[nm_j]
            a_ij = 0.5 * tau * (HB[i][:, :pa] * v_j).sum(dim=1)
            if is_chart:
                a_ij = a_ij + 0.5 * tau * (gc_p * (
                    g_i * g_j * gam_pair(nm_i, nm_j))).sum(dim=1)
            if i == j:
                a_ij = a_ij + ku
                if nm_i == "S":
                    a_ij = a_ij + tau * (gc_p * (0.5 * mdl.g_s12 ** 2
                                                 * L["dDD"])).sum(dim=1)
                    if mdl.has_bump_costs():
                        a_ij = a_ij + 0.5 * mdl.g_s12 ** 2 * batch["GB2"]
                    else:
                        a_ij = a_ij + mdl.g_s12 ** 2 * mdl.qTx * M0
            A_upper[(i, j)] = a_ij
    bN = torch.stack(bN_cols, dim=1)
    A = torch.stack([torch.stack([A_upper[(min(i, j), max(i, j))]
                                  for j in range(dN)], dim=1)
                     for i in range(dN)], dim=1)
    return drift, A, bN


# --------------------------------------------------------------------------
# Benchmark A2: controlled-sigma2 blocks (the _unu_* helpers serve M2 too).
#
# With s = s(u_nu) = sigma2 (1 - nu_gain u_nu), S = sigma12 + g_s12 u_s and
# h_u = tanh(h1 x + h2 y)/s, the noise loading splits over two
# u_nu-independent directions,
#
#   beta(u) = (1/s) [T] + S [P],   [T] = tanh(h1 x + h2 y) pi,  [P] = -d_x pi,
#
# so H[T] = sigma2 (H beta(0) - sigma12 H[P]) and H[P] are formed once and
# the u-dependence of the bracket is elementwise algebra:
#
#   pi-pi   0.5 tau <D^2V beta, beta> + chart curvature
#           = (1/s)^2 QTT + 2 (1/s) S QTP + S^2 QPP,
#   pi-y    s tau [H beta(u)]_y = C_T + s S C_P,
#   yy      0.5 s^2 (gyy + tau h_yy),
#   drift   a_tot(u_s) via DD, u_p via UPb + kappa_u M0.
#
# With no u_obs channel nothing couples: at fixed u_nu the u_s problem is
# a clipped scalar quadratic.  u_nu comes from a grid plus golden-section
# search on detached coefficients (_unu_search; envelope theorem), then
# one tracked evaluation (_unu_value).  All elementwise, so vmap-safe.
# A2/M2 training must run eagerly (TORCHDYNAMO_DISABLE=1).
# --------------------------------------------------------------------------

def _a2_dirs(mdl: Model, batch, is_chart, y, M0):
    """A2's directions {"bT", "T", "P"}: padded (n, p+1) vectors T, P and
    the raw [T] loading bT.  Only P is contracted (in the caller's
    batched hvp); HB_T is algebra on Hb and HB_P."""
    L, _, _ = _dir_loadings(mdl, batch, is_chart)
    s2, s12 = mdl.sigma2, mdl.sigma12
    if is_chart:
        bT = s2 * (batch["b0"] - s12 * L["dP"])       # Dx[tanh(.) pi]
    else:
        bT = s2 * batch["OB"]                         # <tanh(.) psi, pi>
    return {"bT": bT,
            "T": torch.cat([bT, (s2 * batch["OM0"])[:, None]], dim=1),
            "P": torch.cat([L["dP"], torch.zeros_like(y[:, None])], dim=1)}


def _a2_scalars(mdl: Model, batch, is_chart, gc, Hb, vd, HB_P,
                tau, M0, p, Y2):
    """Direction scalars (all (n,)) of A2's noise bracket, see the section
    comment.  Hb: Hessian contraction at beta(0); vd: _a2_dirs; HB_P:
    contraction against vd["P"]; Y2 = gyy + tau h_yy."""
    L, qh, gam = _dir_loadings(mdl, batch, is_chart)
    gc_p = gc[:, :p]
    pa = p + 1
    s2, s12 = mdl.sigma2, mdl.sigma12
    vT, vP = vd["T"], vd["P"]

    HB_T = s2 * (Hb - s12 * HB_P)

    if is_chart:
        gTT = s2 ** 2 * (gam["g00"] - 2 * s12 * gam["g0P"]
                         + s12 ** 2 * gam["gPP"])
        gTP = s2 * (gam["g0P"] - s12 * gam["gPP"])
        gPPc = gam["gPP"]
    else:
        gTT = gTP = gPPc = None

    def q_form(HX, vY, gXY):
        val = (HX[:, :pa] * vY).sum(dim=1)
        if gXY is not None:
            val = val + (gc_p * gXY).sum(dim=1)
        return 0.5 * tau * val

    return {
        "QTT": q_form(HB_T, vT, gTT),
        "QTP": q_form(HB_T, vP, gTP),
        "QPP": q_form(HB_P, vP, gPPc),
        "C_T": tau * HB_T[:, pa],
        "C_P": tau * HB_P[:, pa],
        "Y2": Y2,
        # a_tot(u_s) channel loading (drift pairing + bump-terminal part)
        "DD": tau * (gc_p * L["dDD"]).sum(dim=1) + batch["GB2"],
        # u_p scalar quadratic: kappa_u M0 u_p^2 + UPb u_p
        "UPb": tau * (gc_p * (mdl.g_push * L["dP"])).sum(dim=1)
        + mdl.g_push * batch["GB1"],
        "a_up": mdl.kappa_u * M0,
        "M0": M0,
    }


def _unu_fixed(mdl: Model, sc):
    """The u_nu-independent coefficients (ku, A22) of _unu_qp, hoisted out
    of the u_nu search loop (A2 and M2)."""
    ku = mdl.kappa_u * sc["M0"]
    return ku, mdl.g_s12 ** 2 * (sc["QPP"] + 0.5 * sc["DD"]) + ku


def _unu_qp(mdl: Model, sc, unu, fixed=None):
    """(const, A22, b2) of the fixed-u_nu scalar quadratic in u_s (A2/M2);
    const collects the u_s-independent noise terms and the kappa_nu
    price."""
    s = mdl.sigma2_u(unu)
    ai = 1.0 / s
    s12 = mdl.sigma12
    gs = mdl.g_s12
    ku, A22 = _unu_fixed(mdl, sc) if fixed is None else fixed
    const = ai ** 2 * sc["QTT"] + 2 * ai * s12 * sc["QTP"] \
        + s12 ** 2 * sc["QPP"] + sc["C_T"] + s * s12 * sc["C_P"] \
        + 0.5 * s ** 2 * sc["Y2"] + mdl.kappa_nu * unu ** 2 * sc["M0"]
    b2 = gs * (2 * ai * sc["QTP"] + 2 * s12 * sc["QPP"] + s * sc["C_P"]
               + s12 * sc["DD"])
    return const, A22, b2


def _unu_value(mdl: Model, sc, unu, need_arg=False, fixed=None):
    """Noise-bracket value at fixed u_nu with u_s minimised exactly (A2/M2).
    unu may carry leading broadcast dims against the (n,) scalars; returns
    (value of unu.shape, argmin of unu.shape + (1,) if need_arg)."""
    const, A22, b2 = _unu_qp(mdl, sc, unu, fixed=fixed)
    A22b, b2b = torch.broadcast_tensors(A22, b2)
    # u_s is the channel just before u_nu (A2: 1, M2: 2)
    lo, hi = mdl.ctrl_box(mdl.unu_index() - 1)
    mv = _min_quadratic(A22b, b2b, torch.zeros_like(b2b), lo, hi)
    if not need_arg:
        return const + mv, None
    us = _argmin_scalar_quad(A22b, b2b, lo, hi)
    return const + mv, us[..., None]


def _unu_search(mdl: Model, sc_det):
    """Outer u_nu minimisation (A2/M2): _unu_grid_golden around the exact
    u_s solve."""
    fx = _unu_fixed(mdl, sc_det)

    def val(unu):
        return _unu_value(mdl, sc_det, unu, fixed=fx)[0]

    return _unu_grid_golden(mdl, sc_det["M0"], val)


def _unu_grid_golden(mdl: Model, ref, val):
    """Detached minimiser (n,) over the u_nu box [unu_lo, unu_hi] = [0, 1]
    of val(unu) -> (n,): a nu_nodes grid on the box, then nu_refine
    golden-section steps on the bracketing cell (clipped to the box),
    elementwise and vmap-safe (fixed iteration count, torch.where).
    `ref` (n,) supplies dtype/device.  The caller re-evaluates the
    objective once with tracked coefficients (envelope theorem)."""
    lo, hi = mdl.ctrl_box(mdl.unu_index())
    K = max(3, int(mdl.nu_nodes))
    step = (hi - lo) / (K - 1)
    grid = lo + step * torch.arange(K, dtype=ref.dtype, device=ref.device)

    vals = val(grid[:, None] * torch.ones_like(ref))               # (K, n)
    idx = vals.argmin(dim=0)
    best_grid_val = vals.gather(0, idx[None, :])[0]
    centers = lo + idx.to(ref.dtype) * step
    a_ = (centers - step).clamp_min(lo)
    b_ = (centers + step).clamp_max(hi)
    invphi = (5.0 ** 0.5 - 1.0) / 2.0
    x1 = b_ - invphi * (b_ - a_)
    x2 = a_ + invphi * (b_ - a_)
    f1 = val(x1)
    f2 = val(x2)
    for _ in range(int(mdl.nu_refine)):
        keep_lo = f1 < f2
        a_n = torch.where(keep_lo, a_, x1)
        b_n = torch.where(keep_lo, x2, b_)
        x1_n = torch.where(keep_lo, b_n - invphi * (b_n - a_n), x2)
        x2_n = torch.where(keep_lo, x1, a_n + invphi * (b_n - a_n))
        xe = torch.where(keep_lo, x1_n, x2_n)
        fe = val(xe)
        f1_n = torch.where(keep_lo, fe, f2)
        f2_n = torch.where(keep_lo, f1, fe)
        a_, b_, x1, x2, f1, f2 = a_n, b_n, x1_n, x2_n, f1_n, f2_n
    unur = 0.5 * (a_ + b_)
    fr = val(unur)
    # guard against a refinement bracket that missed the global basin
    unu = torch.where(fr <= best_grid_val, unur, centers)
    return unu.detach()


# --------------------------------------------------------------------------
# Benchmark M2: carousel controlled-sigma2 blocks.
#
# A2's two-direction structure on the 2-d signal, with
#
#   beta(u) = (1/s) [T] + S [P],  [T] = tanh(h1 x_1 + h2 y) pi,
#   [P] = -d_2 pi (loading A2Y),
#
# the same scalars and _unu_* helpers (yy = s^2 Y2 / 2 with gyy = 0), and
# the a_22 delta (S^2 - sigma12^2)/2 * DD.  u_r, u_t are independent
# clipped scalar quadratics (a = kappa_u M0, b = URb/UTb =
# tau <g_c, DR/DT> + GDR/GDT).  Control order (u_r, u_t, u_s, u_nu).
# No chart branch: the tensor lifts are all linear.
# --------------------------------------------------------------------------

def _m2_dirs(mdl: Model, batch, y):
    """M2's directions {"bT", "T", "P"}: the 2-d twin of _a2_dirs with
    [P] = -d_2 pi (linear lifts only, so bT comes from OB)."""
    bT = mdl.sigma2 * batch["OB"]
    return {"bT": bT,
            "T": torch.cat([bT, (mdl.sigma2 * batch["OM0"])[:, None]],
                           dim=1),
            "P": torch.cat([batch["A2Y"], torch.zeros_like(y[:, None])],
                           dim=1)}


def _m2_scalars(mdl: Model, batch, gc, Hb, vd, HB_P, tau, M0, p, Y2):
    """Direction scalars of M2's noise bracket; arguments as for
    _a2_scalars (vd from _m2_dirs, Y2 = tau h_yy since gyy = 0)."""
    gc_p = gc[:, :p]
    pa = p + 1
    s2, s12 = mdl.sigma2, mdl.sigma12
    vT, vP = vd["T"], vd["P"]
    HB_T = s2 * (Hb - s12 * HB_P)

    def q_form(HX, vY):
        return 0.5 * tau * (HX[:, :pa] * vY).sum(dim=1)

    return {
        "QTT": q_form(HB_T, vT),
        "QTP": q_form(HB_T, vP),
        "QPP": q_form(HB_P, vP),
        "C_T": tau * HB_T[:, pa],
        "C_P": tau * HB_P[:, pa],
        "Y2": Y2,
        # a_22(u_s) channel loading (drift pairing + bump-terminal part)
        "DD": tau * (gc_p * batch["A3Y"]).sum(dim=1) + batch["GB2Y"],
        # u_r / u_t scalar quadratics: a_u u^2 + URb/UTb u
        "URb": tau * (gc_p * batch["DR"]).sum(dim=1) + batch["GDR"],
        "UTb": tau * (gc_p * batch["DT"]).sum(dim=1) + batch["GDT"],
        "a_u": mdl.kappa_u * M0,
        "M0": M0,
    }


def hjb_residual(mdl: Model, net, batch: dict, u=None) -> torch.Tensor:
    """HJB residual (n,).  With `u` (n, n_ctrl), in argmin_control's
    channel order, the Hamiltonian is evaluated at u (actor-critic path);
    u = None minimises it exactly."""
    x = assemble_x(batch).requires_grad_(True)
    N = net(x)
    grad = torch.autograd.grad(N.sum(), x, create_graph=True)[0]

    return _hjb_residual_core(mdl, batch, N, grad, _rev_hvp_many(grad, x),
                              u=u)


def _rev_hvp_many(grad, x):
    """Reverse-over-reverse hvp_many, (k, n, p+3) -> (k, n, p+3), one
    autograd.grad per direction.  Left unbatched: it is the independent
    reference the forward-mode DSGNAR residual is tested against, and it
    runs only at evaluation and deployment."""
    def hvp_many(V):
        return torch.stack([torch.autograd.grad((grad * V[i]).sum(), x,
                                                create_graph=True)[0]
                            for i in range(V.shape[0])], dim=0)
    return hvp_many


def _hjb_residual_core(mdl: Model, batch: dict, N, grad, hvp_many,
                       u=None) -> torch.Tensor:
    """HJB residual from the network output N (n,), input gradient grad
    (n, p+3) and a batched Hessian-vector map hvp_many((k, n, p+3)) ->
    (k, n, p+3).  No autograd calls of its own: hjb_residual feeds it
    reverse-mode quantities, make_dsgnar_residual per-point torch.func
    ones under vmap."""
    is_chart = "g00" in batch
    M0, M1, M2 = batch["M0"], batch["M1"], batch["M2"]
    y, t = batch["y"], batch["t"]
    p = batch["c"].shape[1]
    pa = p + 1                                # features incl. the mass feature
    tau = mdl.T - t

    gc, gt = grad[:, :pa], grad[:, pa + 1]

    zcol = torch.zeros_like(y[:, None])
    if is_chart:
        alpha = torch.cat([batch["aG"], zcol], dim=1)
        beta_mass = batch["OM0"] if mdl.is_bimodal() \
            else (mdl.h1 * M1 + mdl.h2 * y * M0) / mdl.sigma2
        beta = torch.cat([batch["b0"], beta_mass[:, None]], dim=1)
    else:
        alpha, beta = model_pairings(mdl, batch)

    # Every Hessian direction depends on `batch` alone, so all are
    # contracted in one batched call sharing a single primal pass (2 rows
    # uncontrolled, 3 for A2/M2, 4 for B2/G3, 5 for G2).  Rows are
    # addressed by name: argmin_control builds a different stack.
    tan = [("beta", torch.cat([beta, zcol, zcol], dim=1)),
           ("y", torch.cat([torch.zeros_like(grad[:, :pa]),
                            torch.ones_like(zcol),
                            torch.zeros_like(grad[:, pa + 1:])], dim=1))]
    dirs = vd = None
    if mdl.benchmark in ("G2", "B2", "G3"):
        dirs = _noise_dirs(mdl, batch, is_chart, y, M0, M1)
        tan += [(nm, torch.cat([v, zcol, zcol], dim=1)) for nm, v in dirs]
    elif mdl.benchmark == "A2":
        vd = _a2_dirs(mdl, batch, is_chart, y, M0)
        tan += [("P", torch.cat([vd["P"], zcol, zcol], dim=1))]
    elif mdl.benchmark == "M2":
        vd = _m2_dirs(mdl, batch, y)
        tan += [("P", torch.cat([vd["P"], zcol, zcol], dim=1))]
    HV = hvp_many(torch.stack([v for _, v in tan], dim=0))
    H = {nm: HV[i] for i, (nm, _) in enumerate(tan)}
    Hb, Hy = H["beta"], H["y"]

    q_bb = (Hb[:, :pa] * beta).sum(dim=1)     # beta' H_cc beta
    h_by = Hb[:, pa]                          # sum_j H_{c_j y} beta_j
    h_yy = Hy[:, pa]

    drift_g, gy_B, gyy = g_pairings(mdl, batch)

    vt = -N + tau * gt
    drift = drift_g + tau * (gc * alpha).sum(dim=1)
    if mdl.has_bump_costs():
        # <f(., y), pi> = GB0 + phi(y) M0; phi = 0 off B1/B2
        F0 = batch["GB0"] + obs_cost_derivs(mdl, y)[0] * M0
    else:
        F0 = mdl.qx * M2 + 2 * mdl.qxy * y * M1 + mdl.qy * y ** 2 * M0

    # control-independent part of the bracket
    base = 0.5 * tau * q_bb + mdl.sigma2 * (gy_B + tau * h_by) \
        + 0.5 * mdl.sigma2 ** 2 * (gyy + tau * h_yy) + F0
    if is_chart:
        # nonlinear-coordinate Ito correction at u = 0
        base = base + 0.5 * tau * (gc[:, :p] * batch["g00"]).sum(dim=1)

    if mdl.benchmark in ("G1", "Q", "B1", "A1", "M1"):
        # uncontrolled: the inner problem is vacuous
        inner = base
    elif mdl.benchmark == "M2":
        # u_r, u_t are scalar quadratics; the noise bracket is rebuilt
        # from the direction scalars, replacing (not correcting) the u = 0
        # noise part of `base`, since 1/s(u_nu) is not polynomial
        sc = _m2_scalars(mdl, batch, gc, Hb, vd, H["P"],
                         tau, M0, p, gyy + tau * h_yy)
        base_m2 = F0
        if u is None:
            ur_min = _min_quadratic(sc["a_u"], sc["URb"],
                                    torch.zeros_like(sc["a_u"]),
                                    *mdl.ctrl_box(0))
            ut_min = _min_quadratic(sc["a_u"], sc["UTb"],
                                    torch.zeros_like(sc["a_u"]),
                                    *mdl.ctrl_box(1))
            sc_det = {k: t.detach() for k, t in sc.items()}
            unu = _unu_search(mdl, sc_det)
            noise_min = _unu_value(mdl, sc, unu)[0]
            inner = base_m2 + ur_min + ut_min + noise_min
        else:
            ur, ut, us, unu = u[:, 0], u[:, 1], u[:, 2], u[:, 3]
            s = mdl.sigma2_u(unu)
            ai = 1.0 / s
            S12u = mdl.sigma12 + mdl.g_s12 * us
            pipi = ai ** 2 * sc["QTT"] + 2 * ai * S12u * sc["QTP"] \
                + S12u ** 2 * sc["QPP"]
            cross = sc["C_T"] + s * S12u * sc["C_P"]
            yy = 0.5 * s ** 2 * sc["Y2"]
            atot_delta = (mdl.sigma12 * mdl.g_s12 * us
                          + 0.5 * (mdl.g_s12 * us) ** 2) * sc["DD"]
            inner = base_m2 + pipi + cross + yy + atot_delta \
                + sc["a_u"] * ur ** 2 + sc["URb"] * ur \
                + sc["a_u"] * ut ** 2 + sc["UTb"] * ut \
                + mdl.kappa_u * us ** 2 * M0 \
                + mdl.kappa_nu * unu ** 2 * M0
    elif mdl.benchmark == "A2":
        # as M2, with u_p the only drift channel
        sc = _a2_scalars(mdl, batch, is_chart, gc, Hb, vd,
                         H["P"], tau, M0, p, gyy + tau * h_yy)
        base_a2 = F0
        if u is None:
            up_min = _min_quadratic(sc["a_up"], sc["UPb"],
                                    torch.zeros_like(sc["a_up"]),
                                    *mdl.ctrl_box(0))
            sc_det = {k: t.detach() for k, t in sc.items()}
            unu = _unu_search(mdl, sc_det)
            noise_min = _unu_value(mdl, sc, unu)[0]
            inner = base_a2 + up_min + noise_min
        else:
            up, us, unu = u[:, 0], u[:, 1], u[:, 2]
            s = mdl.sigma2_u(unu)
            ai = 1.0 / s
            S12u = mdl.sigma12 + mdl.g_s12 * us
            pipi = ai ** 2 * sc["QTT"] + 2 * ai * S12u * sc["QTP"] \
                + S12u ** 2 * sc["QPP"]
            cross = sc["C_T"] + s * S12u * sc["C_P"]
            yy = 0.5 * s ** 2 * sc["Y2"]
            atot_delta = (mdl.sigma12 * mdl.g_s12 * us
                          + 0.5 * (mdl.g_s12 * us) ** 2) * sc["DD"]
            inner = base_a2 + pipi + cross + yy + atot_delta \
                + sc["a_up"] * up ** 2 + sc["UPb"] * up \
                + mdl.kappa_u * us ** 2 * M0 \
                + mdl.kappa_nu * unu ** 2 * M0
    elif mdl.benchmark in ("G2", "B2", "G3"):
        dr, A, bN = _control_blocks(mdl, batch, is_chart, gc, Hb, dirs,
                                    [H[nm] for nm, _ in dirs],
                                    tau, y, M0, M1, M2, p)
        nD = len(dr)
        if u is None:
            lo, hi = mdl.u_bounds()
            inner = base
            for i, (a_i, b_i) in enumerate(dr):
                inner = inner + _min_quadratic(a_i, b_i,
                                               torch.zeros_like(a_i),
                                               float(lo[i]), float(hi[i]))
            inner = inner + min_box_quadratic(A, bN, lo[nD:], hi[nD:])[0]
        else:
            inner = base
            for i, (a_i, b_i) in enumerate(dr):
                inner = inner + a_i * u[:, i] ** 2 + b_i * u[:, i]
            uN = u[:, nD:]
            # u' A u via matmul: the einsum form lowers through
            # aten.diagonal, which Inductor has mis-compiled in the DSGNAR
            # kernels
            AuN = (uN.unsqueeze(-2) @ A).squeeze(-2)
            inner = inner + (AuN * uN).sum(dim=1) + (uN * bN).sum(dim=1)
    else:
        raise ValueError(mdl.benchmark)

    # discount term -gamma V, V = (T-t) N + <g, pi>
    Gval = terminal_G_batch(mdl, batch)
    V = tau * N + Gval
    return vt + drift + inner - mdl.gamma * V


def _solve_sym(Aff, rhs):
    """Batched adjugate solve Aff x = rhs for f = len(rhs) in {1, 2, 3}
    (no torch.linalg; autograd-friendly), by component: Aff a nested list
    of (n,) tensors, rhs a list of (n,) tensors.  The system is scaled by
    its largest entry before the determinant check, so the degeneracy
    guard does not depend on the belief mass.  Returns (x components, ok);
    rejected faces are covered by their boundary faces."""
    f = len(rhs)
    scale = Aff[0][0].detach().abs()
    for i in range(f):
        for j in range(i, f):
            scale = torch.maximum(scale, Aff[i][j].detach().abs())
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    Aff = [[a / scale for a in row] for row in Aff]
    rhs = [r / scale for r in rhs]
    if f == 1:
        det = Aff[0][0]
        ok = det.abs() > 1e-10
        d = torch.where(ok, det, torch.ones_like(det))
        return [rhs[0] / d], ok
    if f == 2:
        a, b_ = Aff[0][0], Aff[0][1]
        c_, d_ = Aff[1][0], Aff[1][1]
        det = a * d_ - b_ * c_
        ok = det.abs() > 1e-10
        dd = torch.where(ok, det, torch.ones_like(det))
        x0 = (d_ * rhs[0] - b_ * rhs[1]) / dd
        x1 = (-c_ * rhs[0] + a * rhs[1]) / dd
        return [x0, x1], ok
    if f == 3:
        A = Aff
        c00 = A[1][1] * A[2][2] - A[1][2] * A[2][1]
        c01 = A[1][2] * A[2][0] - A[1][0] * A[2][2]
        c02 = A[1][0] * A[2][1] - A[1][1] * A[2][0]
        det = A[0][0] * c00 + A[0][1] * c01 + A[0][2] * c02
        ok = det.abs() > 1e-10
        dd = torch.where(ok, det, torch.ones_like(det))
        c10 = A[0][2] * A[2][1] - A[0][1] * A[2][2]
        c11 = A[0][0] * A[2][2] - A[0][2] * A[2][0]
        c12 = A[0][1] * A[2][0] - A[0][0] * A[2][1]
        c20 = A[0][1] * A[1][2] - A[0][2] * A[1][1]
        c21 = A[0][2] * A[1][0] - A[0][0] * A[1][2]
        c22 = A[0][0] * A[1][1] - A[0][1] * A[1][0]
        x0 = (c00 * rhs[0] + c10 * rhs[1] + c20 * rhs[2]) / dd
        x1 = (c01 * rhs[0] + c11 * rhs[1] + c21 * rhs[2]) / dd
        x2 = (c02 * rhs[0] + c12 * rhs[1] + c22 * rhs[2]) / dd
        return [x0, x1, x2], ok
    raise ValueError(f)


def min_box_quadratic(A, b, lo, hi, need_arg=False):
    """Exact elementwise minimum of u' A u + b . u over the box
    prod_i [lo_i, hi_i], d <= 3, batched: A (n, d, d) symmetric, possibly
    indefinite; b (n, d); lo/hi scalars (a cube) or length-d sequences
    (per-coordinate bounds, e.g. slices of Model.u_bounds()).

    Enumerates the stationary point of the restriction to every face
    (27 candidates at d = 3, 9 at d = 2, 3 at d = 1), discarding those
    outside their face or with a near-singular system; corners are always
    kept, which makes the enumeration complete for any quadratic.  Returns
    (min (n,), argmin (n, d) if need_arg else None), differentiable a.e.
    through the candidate values; ties go to the first candidate.  Works on
    scalar components of A and b (cheaper than gathers at these sizes);
    fixed face coordinates stay python floats."""
    import itertools
    n, d = b.shape
    dims = list(range(d))
    # per-coordinate bounds as python floats (fixed face coordinates)
    los = [float(x) for x in np.broadcast_to(np.asarray(lo, float), (d,))]
    his = [float(x) for x in np.broadcast_to(np.asarray(hi, float), (d,))]
    # (n,) component views (basic indexing, no kernel launch)
    Ae = {(i, j): A[:, i, j] for i in dims for j in dims}
    be = [b[:, j] for j in dims]
    all_ok = torch.ones_like(be[0], dtype=torch.bool)
    cands_u, cands_v = [], []
    # functional assembly (no in-place writes), so it is vmap-safe
    for k in range(d + 1):
        for free in itertools.combinations(dims, k):
            fixed = [i for i in dims if i not in free]
            for corner in itertools.product(*[[los[i], his[i]]
                                              for i in fixed]):
                cols = dict(zip(fixed, corner))
                ok = all_ok
                if free:
                    fi = list(free)
                    rhs = [-0.5 * be[i] for i in fi]
                    for kk, i in enumerate(fi):
                        row = None
                        for j in fixed:
                            term = Ae[(i, j)] * cols[j]
                            row = term if row is None else row + term
                        if row is not None:
                            rhs[kk] = rhs[kk] - row
                    sol, oks = _solve_sym([[Ae[(i, j)] for j in fi]
                                           for i in fi], rhs)
                    for kk, i in enumerate(fi):
                        cols[i] = sol[kk]
                    ok = ok & oks
                    for i in fi:
                        ok = ok & (cols[i] >= los[i]) & (cols[i] <= his[i])
                quad = lin = None
                for j in dims:
                    uaj = None
                    for i in dims:
                        term = cols[i] * Ae[(i, j)]
                        uaj = term if uaj is None else uaj + term
                    term = uaj * cols[j]
                    quad = term if quad is None else quad + term
                    term = cols[j] * be[j]
                    lin = term if lin is None else lin + term
                val = quad + lin
                if ok is not all_ok:
                    val = torch.where(ok, val,
                                      torch.full_like(val, float("inf")))
                cands_v.append(val)
                if need_arg:
                    cands_u.append(torch.stack(
                        [cols[i] if torch.is_tensor(cols[i])
                         else torch.full_like(be[0], cols[i])
                         for i in dims], dim=1))
    vals = torch.stack(cands_v, dim=0)                       # (m, n)
    mv, idx = vals.min(dim=0)
    if not need_arg:
        return mv, None
    U = torch.stack(cands_u, dim=0)                          # (m, n, d)
    uarg = U.gather(0, idx[None, :, None].expand(1, n, d))[0]
    return mv, uarg


def _min_quadratic(a, b, c, lo, hi):
    """min over u in [lo,hi] of a u^2 + b u + c, elementwise; robust to
    nonconvex a.  1e-12 is an absolute degeneracy guard on a."""
    u_int = torch.where(a > 1e-12, (-b / (2 * a.clamp_min(1e-12))).clamp(lo, hi),
                        torch.full_like(a, lo))
    vals = [a * u ** 2 + b * u + c
            for u in (u_int, torch.full_like(a, lo), torch.full_like(a, hi))]
    return torch.minimum(torch.minimum(vals[0], vals[1]), vals[2])


def _argmin_scalar_quad(a_q, b_q, lo, hi):
    """argmin over [lo,hi] of a_q u^2 + b_q u, elementwise (candidates as
    in _min_quadratic)."""
    u_int = torch.where(a_q > 1e-12,
                        (-b_q / (2 * a_q.clamp_min(1e-12))).clamp(lo, hi),
                        torch.full_like(a_q, lo))
    cands = torch.stack([u_int, torch.full_like(a_q, lo),
                         torch.full_like(a_q, hi)], dim=0)
    vals = a_q * cands ** 2 + b_q * cands
    return cands.gather(0, vals.argmin(dim=0, keepdim=True)).squeeze(0).detach()


def argmin_control(mdl: Model, net, batch: dict) -> torch.Tensor:
    """Greedy feedback u*(pi, y, t), shape (n, n_ctrl), in channel order
    G2: (u_th, u_ka, u_h1, u_h2, u_s); B2: (u_push, u_obs, u_s);
    G3: (u_1, u_2, u_3); A2: (u_p, u_s, u_nu); M2: (u_r, u_t, u_s, u_nu).
    Exact: scalar argmins for the drift channels, the box-QP enumeration
    for the coupled noise channels (G2/B2/G3), and the nested u_nu search
    around the scalar u_s solve (A2/M2).  Every channel is minimised over
    its own interval of Model.u_bounds() ([-1, 1], u_nu in [0, 1]).  Used
    for closed-loop deployment and the actor-gap diagnostic."""
    if not mdl.has_control():
        raise ValueError("benchmark %s is uncontrolled" % mdl.benchmark)
    is_chart = "g00" in batch
    M0, M1, M2 = batch["M0"], batch["M1"], batch["M2"]
    y, t = batch["y"], batch["t"]
    p = batch["c"].shape[1]
    tau = mdl.T - t
    x = assemble_x(batch).requires_grad_(True)
    N = net(x)
    grad = torch.autograd.grad(N.sum(), x, create_graph=True)[0]
    gc = grad[:, :p + 1]
    zcol = torch.zeros_like(y[:, None])
    if is_chart:
        beta_mass = batch["OM0"] if mdl.is_bimodal() \
            else (mdl.h1 * M1 + mdl.h2 * y * M0) / mdl.sigma2
        beta = torch.cat([batch["b0"], beta_mass[:, None]], dim=1)
    else:
        _, beta = model_pairings(mdl, batch)

    hvp_many = _rev_hvp_many(grad, x)
    # one batched hvp per branch, rows addressed by name as in
    # _hjb_residual_core; e_y is needed only for A2/M2
    if mdl.benchmark == "A2":
        # scalar u_p, then the u_nu search around the scalar u_s solve
        pa = p + 1
        vd = _a2_dirs(mdl, batch, is_chart, y, M0)
        tan = [("beta", torch.cat([beta, zcol, zcol], dim=1)),
               ("y", torch.cat([torch.zeros_like(grad[:, :pa]),
                                torch.ones_like(zcol),
                                torch.zeros_like(grad[:, pa + 1:])], dim=1)),
               ("P", torch.cat([vd["P"], zcol, zcol], dim=1))]
        HV = hvp_many(torch.stack([v for _, v in tan], dim=0))
        H = {nm: HV[i] for i, (nm, _) in enumerate(tan)}
        h_yy = H["y"][:, pa]
        _, _, gyy = g_pairings(mdl, batch)
        sc = _a2_scalars(mdl, batch, is_chart, gc, H["beta"], vd,
                         H["P"], tau, M0, p, gyy + tau * h_yy)
        up = _argmin_scalar_quad(sc["a_up"], sc["UPb"], *mdl.ctrl_box(0))
        sc_det = {k: t.detach() for k, t in sc.items()}
        unu = _unu_search(mdl, sc_det)
        _, us = _unu_value(mdl, sc_det, unu, need_arg=True)
        return torch.cat([up[:, None], us, unu[:, None]], dim=1).detach()
    if mdl.benchmark == "M2":
        # scalar u_r, u_t, then the u_nu search around the u_s solve
        pa = p + 1
        vd = _m2_dirs(mdl, batch, y)
        tan = [("beta", torch.cat([beta, zcol, zcol], dim=1)),
               ("y", torch.cat([torch.zeros_like(grad[:, :pa]),
                                torch.ones_like(zcol),
                                torch.zeros_like(grad[:, pa + 1:])], dim=1)),
               ("P", torch.cat([vd["P"], zcol, zcol], dim=1))]
        HV = hvp_many(torch.stack([v for _, v in tan], dim=0))
        H = {nm: HV[i] for i, (nm, _) in enumerate(tan)}
        h_yy = H["y"][:, pa]
        _, _, gyy = g_pairings(mdl, batch)
        sc = _m2_scalars(mdl, batch, gc, H["beta"], vd, H["P"],
                         tau, M0, p, gyy + tau * h_yy)
        ur = _argmin_scalar_quad(sc["a_u"], sc["URb"], *mdl.ctrl_box(0))
        ut = _argmin_scalar_quad(sc["a_u"], sc["UTb"], *mdl.ctrl_box(1))
        sc_det = {k: t.detach() for k, t in sc.items()}
        unu = _unu_search(mdl, sc_det)
        _, us = _unu_value(mdl, sc_det, unu, need_arg=True)
        return torch.cat([ur[:, None], ut[:, None], us,
                          unu[:, None]], dim=1).detach()
    dirs = _noise_dirs(mdl, batch, is_chart, y, M0, M1)
    tan = [("beta", torch.cat([beta, zcol, zcol], dim=1))]
    tan += [(nm, torch.cat([v, zcol, zcol], dim=1)) for nm, v in dirs]
    HV = hvp_many(torch.stack([v for _, v in tan], dim=0))
    H = {nm: HV[i] for i, (nm, _) in enumerate(tan)}
    dr, A, bN = _control_blocks(mdl, batch, is_chart, gc, H["beta"], dirs,
                                [H[nm] for nm, _ in dirs],
                                tau, y, M0, M1, M2, p)
    lo, hi = mdl.u_bounds()
    nD = len(dr)
    us = [_argmin_scalar_quad(a_i, b_i, float(lo[i]), float(hi[i]))
          for i, (a_i, b_i) in enumerate(dr)]
    _, uN = min_box_quadratic(A, bN, lo[nD:], hi[nD:], need_arg=True)
    return torch.cat([u[:, None] for u in us] + [uN], dim=1).detach()


def residual_at_truth(mdl: Model, ana: AnalyticSolution, batch_np: dict):
    M0, M1, M2 = batch_np["M0"], batch_np["M1"], batch_np["M2"]
    y, t = batch_np["y"], batch_np["t"]
    tau = mdl.T - t
    P11, P12, P22, r = ana.P_r(tau)
    dP11, dP12, dP22, dr = ana.P_r_dot(tau)
    vt = -(dP11 * M2 + 2 * dP12 * M1 * y + (dP22 * y ** 2 + dr) * M0)
    drift = (2 * mdl.theta * P11) * M2 \
        + 2 * y * (mdl.kappa * P11 + mdl.theta * P12) * M1 \
        + (2 * mdl.kappa * P12 * y ** 2 + mdl.a_tot() * P11) * M0
    # <B a_y, pi> = <h a_y + sigma12 d_x a_y, pi>,  a_y = 2 P12 x + 2 P22 y
    ay_B = (2 * P12 * mdl.h1 * M2
            + (2 * P12 * mdl.h2 + 2 * P22 * mdl.h1) * y * M1
            + 2 * P22 * mdl.h2 * y ** 2 * M0) / mdl.sigma2 \
        + mdl.sigma12 * 2 * P12 * M0
    ayy = 2 * P22 * M0
    F0 = mdl.qx * M2 + 2 * mdl.qxy * y * M1 + mdl.qy * y ** 2 * M0
    # discount term -gamma V* = -gamma <a, pi>
    Va = P11 * M2 + 2 * P12 * M1 * y + (P22 * y ** 2 + r) * M0
    res = vt + drift + mdl.sigma2 * ay_B + 0.5 * mdl.sigma2 ** 2 * ayy + F0 \
        - mdl.gamma * Va
    return res


# --------------------------------------------------------------------------
# DSGNAR interface
#
# DSGNAR (doubly-sketched Gauss-Newton trust region; Webb, Jerad & Cartis,
# arXiv:2607.02194; PyTorch port in DSGNAR-PyTorch-Port) consumes per-point
# residual functions r(u, row), batched with torch.func.vmap and
# differentiated with jacrev.  Collocation batches are packed into one
# (n, w) row matrix, and each point's input derivatives use torch.func.
# --------------------------------------------------------------------------

try:
    from dsgnar import DSGNAR as _DSGNAR
    from dsgnar.training import TargetRatioController as _TargetRatioController
    _DSGNAR_ERR = None
except ImportError as _e:                      # evaluation-only environments
    _DSGNAR = _TargetRatioController = None
    _DSGNAR_ERR = _e


def pack_batch(batch: dict):
    """Pack a collocation batch into one (n, w) row matrix plus its layout
    ((key, width), ...); width 0 marks a 1-D field.  Keys are sorted, so
    the layout is deterministic."""
    cols, layout = [], []
    for k in sorted(batch.keys()):
        v = batch[k]
        if v.ndim == 1:
            cols.append(v[:, None])
            layout.append((k, 0))
        else:
            cols.append(v)
            layout.append((k, v.shape[1]))
    return torch.cat(cols, dim=1), tuple(layout)


def _unpack_row(row, layout):
    """Rebuild one packed row as a batch of one ((1,) / (1, w) tensors)."""
    out, off = {}, 0
    for k, w in layout:
        if w == 0:
            out[k] = row[off:off + 1]
            off += 1
        else:
            out[k] = row[off:off + w].unsqueeze(0)
            off += w
    return out


def make_dsgnar_residual(mdl: Model, layout):
    """HJB residual as a DSGNAR per-point function residual_fn(u, row), `u`
    the optimiser's functional network call.  Input derivatives use
    torch.func so it composes with vmap/jacrev; an optional "_u" field
    carries frozen actor controls (actor-critic critic step)."""

    def residual_fn(u, row):
        b = _unpack_row(row, layout)
        u_ctrl = b.pop("_u", None)
        x = assemble_x(b)[0]                       # (p+3,)

        def scalar_net(xv):
            return u(xv.unsqueeze(0))[0]

        gfn = torch.func.grad(scalar_net)
        g, N = torch.func.grad_and_value(scalar_net)(x)

        def hvp_many(V):                           # (k,1,p+3)->(k,1,p+3)
            # one vmapped forward-over-reverse over the direction stack;
            # x is unbatched inside vmap, so only the tangent carries k
            HV = torch.vmap(lambda v: torch.func.jvp(gfn, (x,), (v,))[1])
            return HV(V[:, 0]).unsqueeze(1)

        r = _hjb_residual_core(mdl, b, N.unsqueeze(0), g.unsqueeze(0),
                               hvp_many, u=u_ctrl)
        return r.reshape(1)

    return residual_fn


def make_actor_supervised_residual(layout, u_rad: float):
    """Least-squares residual of the raw actor output against ``_target``
    (the frozen critic's detached exact minimizer), divided by the scalar
    ActorNet.u_rad (half the widest control interval, 1 on every
    benchmark; not a per-channel radius, see ActorNet).  No clamp here:
    deployment clamps via actor_control."""
    scale = max(float(u_rad), torch.finfo(torch.get_default_dtype()).eps)

    def residual_fn(u, row):
        b = _unpack_row(row, layout)
        target = b.pop("_target")
        raw = u(assemble_x(b))
        return ((raw - target) / scale).reshape(-1)

    return residual_fn


def _dsgnar_solve(opt, residual_fn, points, tcfg, verbose=True, t0=None,
                  tag=""):
    """One DSGNAR solve on a fixed collocation set, with the two-stage
    target-ratio schedule (DSGNAR paper, Algorithm 5).  Stops when the
    trust-region radius falls below Delta_min (dsgnar_min_radius), the
    loss stalls, or the step cap is hit.  Returns [(step, loss)]."""
    controller = _TargetRatioController(tcfg.dsgnar_target_ratio,
                                        tcfg.dsgnar_stage2)
    t0 = time.time() if t0 is None else t0
    hist, step = [], 0
    while True:
        loss, m = opt.step([(residual_fn, points)],
                           target_ratio=controller.target)
        step += 1
        controller.update(m["lam"])
        hist.append((step, float(loss)))
        if verbose and (step % 25 == 0 or step == 1):
            print(f"  {tag}step {step:4d}  loss {loss:.4e}  "
                  f"radius {opt.radius:.2e}  lam {m['lam']:.2e}  "
                  f"[{time.time()-t0:.0f}s]")
        if opt.radius < tcfg.dsgnar_min_radius:
            why = "radius below Delta_min"
            break
        # stall stop: a stagnating solve's radius can chatter just above
        # Delta_min, so without this only the step cap would end it
        w =tcfg.dsgnar_stall_window
        if w and step > w:
            prev = hist[-1 - w][1]
            if prev > 0 and (prev - float(loss)) / prev < tcfg.dsgnar_stall_tol:
                why = (f"loss stalled (<{tcfg.dsgnar_stall_tol:g} relative "
                       f"over {w} steps)")
                break
        if tcfg.dsgnar_max_steps and step >= tcfg.dsgnar_max_steps:
            why = f"step cap ({tcfg.dsgnar_max_steps})"
            break
    if verbose:
        print(f"  {tag}{step} steps, loss {loss:.4e} -- {why} "
              f"[{time.time()-t0:.0f}s]")
    return hist


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------

@dataclasses.dataclass
class TrainConfig:
    width: int = 128
    depth: int = 3
    seed: int = 0
    n_val: int = 16384
    norm_sample: int = 16384
    homogeneous: bool = True
    device: str = ""              # "" = CPU; e.g. "cuda:0" for GPU training
    # inner minimisation: "exact" (pointwise), or "actor-dsgnar" (raw actor
    # regressed on each frozen critic's exact minimizer, clamped only for
    # critic evaluation/deployment).  Ignored for uncontrolled benchmarks.
    inner: str = "exact"
    # ---- DSGNAR ----
    # exact: ONE solve on one fixed collocation set; actor-dsgnar: a fresh
    # set per critic and per actor solve.  Rounded down to a multiple of 4.
    n_colloc: int = 75_000
    dsgnar_residual_sketch: int = 7_000   # CountSketch rows
    dsgnar_parameter_sketch: int = 7_000  # SRCT columns
    dsgnar_min_radius: float = 1e-7      # Delta_min convergence tolerance
    dsgnar_max_steps: int = 1000  # per-solve step cap (0 = run to Delta_min)
    dsgnar_target_ratio: float = 0.075   # stage-1 target decrease ratio
    dsgnar_stage2: float = 0.5           # stage-2 ratio (Algorithm 5)
    # Per-call point budgets for DSGNAR._split (memory knobs).  7 500
    # divides n_colloc evenly, so there is no ragged tail chunk, whose
    # extra pts.shape would trigger a second trace+compile of every
    # kernel.  Chunking reassociates fp64 sums and moves the CountSketch
    # draws: trajectories change, the method does not.
    dsgnar_batch: int = 7_500       # sketch macro-batch
    dsgnar_probe_batch: int = 7_500   # probe-evaluation batch
    # Rows per column-sketch block in DSGNAR's SRCT: caps the transform's
    # peak (~10x the Jacobian block) bit-identically; None = unchunked.
    dsgnar_srct_row_chunk: int | None = 2_500
    # Stall stop: end a solve whose loss improved by less than
    # dsgnar_stall_tol (relative) over dsgnar_stall_window steps (0
    # disables).  Catches solves stuck near Delta_min without firing on
    # healthy ones.
    dsgnar_stall_window: int = 100
    dsgnar_stall_tol: float = 1e-3
    # ---- actor-critic schedule (inner = "actor-dsgnar") ----
    # rounds x (critic solve, actor solve) + a closing critic; the first
    # small_rounds pairs use the small sketch, the rest the full one.
    actor_dsgnar_rounds: int = 8
    actor_dsgnar_small_rounds: int = 6
    actor_dsgnar_small_sketch: int = 3_500
    actor_dsgnar_full_sketch: int = 7_000
    actor_target_batch: int = 1_024
    actor_diag_points: int = 2_048


def mixture_raw_moments(r, m, v, kmax=4):
    """Exact raw moments M_k = <x^k, pi>, k = 3..kmax, of a (padded)
    Gaussian mixture via mu_k = m mu_{k-1} + (k-1) v mu_{k-2}; zero-mass
    padding contributes 0.  Returns {"M3": ..., "M4": ...}.  The cost
    functional reads the true density, never a chart mollifier."""
    mu = [np.ones_like(m), m, m ** 2 + v]
    for k in range(3, kmax + 1):
        mu.append(m * mu[k - 1] + (k - 1) * v * mu[k - 2])
    out = {}
    for k in range(3, kmax + 1):
        out["M%d" % k] = (r * mu[k]).sum(axis=1)
    return out


def mixture_raw_moments_torch(r, m, v, device, kmax=4):
    """torch twin of mixture_raw_moments, evaluated on `device`."""
    rt = torch.as_tensor(r, device=device)
    mt = torch.as_tensor(m, device=device)
    vt = torch.as_tensor(v, device=device)
    mu = [torch.ones_like(mt), mt, mt ** 2 + vt]
    for k in range(3, kmax + 1):
        mu.append(mt * mu[k - 1] + (k - 1) * vt * mu[k - 2])
    out = {}
    for k in range(3, kmax + 1):
        out["M%d" % k] = (rt * mu[k]).sum(dim=1)
    return out


def _moment_row_chunks(n, per_row, cap=32_000_000):
    """Row slices keeping each (n, K, q) float64 temporary of the torch
    cost quadratures below `cap` entries (256 MB).  Rows are a free index
    of every reduction, so chunking is bit-identical; it only bounds
    device memory (large particle-cloud batches)."""
    step = max(1, int(cap // max(int(per_row), 1)))
    return [(i, min(i + step, n)) for i in range(0, n, step)]


_GH_NODES, _GH_WEIGHTS = np.polynomial.hermite_e.hermegauss(24)


@functools.lru_cache(maxsize=64)
def _tanh_gauss_nodes(mu: float, sd_max: float):
    """Standardised equispaced-trapezoid rule (z_k, w_k) for pairing
    tanh(mu .) against Gaussian components, E[g(m + sd Z)] ~ sum_k w_k
    g(m + sd z_k).  Gauss--Hermite converges slowly here (tanh has poles
    at Im x = pi/(2 mu)); the trapezoid rule on a strip-analytic
    integrand converges like exp(-pi^2 / (mu h_x)), so a physical spacing
    h_x <= 0.3/mu at the widest component (sd_max) is machine-grade for
    every width.  The +-9.5 sd truncation adds ~1e-20.  Cached on
    (mu, sd_max): treat (z, w) as read-only."""
    h = min(0.3, 0.3 / (mu * max(sd_max, 1e-12)))
    K = int(np.ceil(9.5 / h))
    z = h * np.arange(-K, K + 1)
    w = h * np.exp(-0.5 * z ** 2) / np.sqrt(2.0 * np.pi)
    return z, w


def bump_cost_derivs(mdl, x):
    """(g, g', g'') of the x-cost at x (numpy or torch).
    A1/A2: asymmetric bounded nonnegative well-occupancy cost
        g(x) = bump_G [(1 + bump_asym) - bump_asym e^{-(x+x*)^2/2w^2}
                       - e^{-(x-x*)^2/2w^2}]
    (defaults: ambient level 4, left/right well depths 3/1).
    B1/B2: quadratic penalty g(x) = bump_B x^2 (default x^2; B's y-cost
    is obs_cost_derivs)."""
    w2 = mdl.bump_w ** 2
    exp = torch.exp if torch.is_tensor(x) else np.exp
    if not mdl.is_bistable():
        # B1/B2: constant g'' materialised at x's shape for broadcasting
        kB = float(mdl.bump_B)
        gpp_c = torch.full_like(x, 2.0 * kB) if torch.is_tensor(x) \
            else np.full_like(np.asarray(x, dtype=float), 2.0 * kB)
        return kB * x ** 2, 2.0 * kB * x, gpp_c
    g = mdl.bump_G * (1.0 + mdl.bump_asym)      # ambient level
    gp = gpp = 0.0
    wells = ((mdl.x_star, mdl.bump_G),
             (-mdl.x_star, mdl.bump_asym * mdl.bump_G))
    for a, G in wells:
        d = x - a
        E = exp(-d ** 2 / (2.0 * w2))
        g = g - G * E
        gp = gp + G * (d / w2) * E
        gpp = gpp - G * (d ** 2 / w2 ** 2 - 1.0 / w2) * E
    return g, gp, gpp


def obs_cost_derivs(mdl, y):
    """(phi, phi', phi'') of the B1/B2 y-cost
        phi(y) = bump_B (1 - e^{-y^2/2 wy^2}),       wy = bump_wy,
    nonnegative with minimum 0 at the origin and independent of bump_G;
    identically zero for every other benchmark.  numpy or torch.  Being
    constant in x, it pairs as phi-derivatives times M0 or <h, pi> = OM0
    (no quadrature), and the sigma12 cross term vanishes (the cost is
    additively separable)."""
    if mdl.benchmark not in ("B1", "B2"):
        z = 0.0 * y
        return z, z, z
    w2 = mdl.bump_wy ** 2
    exp = torch.exp if torch.is_tensor(y) else np.exp
    E = exp(-y ** 2 / (2.0 * w2))
    kB = float(mdl.bump_B)
    return (kB * (1.0 - E), kB * (y / w2) * E,
            -kB * (y ** 2 / w2 ** 2 - 1.0 / w2) * E)


@functools.lru_cache(maxsize=64)
def _bump_gauss_nodes(w: float, sd_max: float):
    """Trapezoid rule (z_k, w_k) as in _tanh_gauss_nodes, for pairing
    width-w Gaussian bumps (and their products with the drift) against
    Gaussian components.  The bump integrand standardises to a Gaussian
    of std ~ w/sd, with aliasing error ~exp(-2 (pi w / (h sd))^2), so
    h <= 0.35 w / sd_max is machine-grade; h <= 0.3/sd_max keeps the
    unit-pole-scale drift of the GBF pairing within its strip rule.
    Cached on (w, sd_max): treat (z, wts) as read-only."""
    sd = max(sd_max, 1e-12)
    h = min(0.25, 0.3 / sd, 0.35 * w / sd)
    K = int(np.ceil(9.5 / h))
    z = h * np.arange(-K, K + 1)
    wts = h * np.exp(-0.5 * z ** 2) / np.sqrt(2.0 * np.pi)
    return z, wts


def bump_moments(r, m, v, mdl):
    """Cost-side pairings of the x-cost (bump_cost_derivs) against a
    Gaussian mixture, by per-component trapezoid rule on the true density:
        GB0 = <g, pi>,   GB1 = <g', pi>,   GB2 = <g'', pi>,
        GBF = <b1 g', pi>.
    GB0 is the running/terminal cost; the generator pairing is
    drift_g = <G g, pi> = GBF + (a_tot/2) GB2 (+ u_p GB1 under control).
    B's y-part is handled by obs_cost_derivs."""
    zs, ws = _trap_rule(v, lambda: _bump_gauss_nodes(
        mdl.bump_w, float(np.sqrt(v.max()))))
    z = zs[None, None, :]
    w = ws[None, None, :]
    x = m[:, :, None] + np.sqrt(v)[:, :, None] * z
    g, gp, gpp = bump_cost_derivs(mdl, x)
    b1 = mdl.drift_fn(x)
    return {"GB0": np.einsum("nk,nkq->n", r, w * g),
            "GB1": np.einsum("nk,nkq->n", r, w * gp),
            "GB2": np.einsum("nk,nkq->n", r, w * gpp),
            "GBF": np.einsum("nk,nkq->n", r, w * b1 * gp)}


def bump_moments_torch(r, m, v, mdl, device):
    """torch twin of bump_moments (node set rebuilt per batch from its
    widest component), row-chunked on `device`."""
    rt = torch.as_tensor(r, device=device)
    mt = torch.as_tensor(m, device=device)
    vt = torch.as_tensor(v, device=device)
    zs, ws = _trap_rule(v, lambda: _bump_gauss_nodes(
        mdl.bump_w, float(np.sqrt(vt.max().item()))))
    z = torch.as_tensor(zs, device=device)[None, None, :]
    w = torch.as_tensor(ws, device=device)[None, None, :]
    acc = {k: [] for k in ("GB0", "GB1", "GB2", "GBF")}
    for i0, i1 in _moment_row_chunks(mt.shape[0], mt.shape[1] * len(zs)):
        x = mt[i0:i1, :, None] + vt[i0:i1].sqrt()[:, :, None] * z
        g, gp, gpp = bump_cost_derivs(mdl, x)
        b1 = mdl.drift_fn(x)
        rc = rt[i0:i1]
        acc["GB0"].append(torch.einsum("nk,nkq->n", rc, w * g))
        acc["GB1"].append(torch.einsum("nk,nkq->n", rc, w * gp))
        acc["GB2"].append(torch.einsum("nk,nkq->n", rc, w * gpp))
        acc["GBF"].append(torch.einsum("nk,nkq->n", rc, w * b1 * gp))
    return {k: torch.cat(vs) for k, vs in acc.items()}


def carousel_bump_derivs(mdl, x1, x2):
    """Per-axis factors of the M1/M2 ring-fold cost
    g = bump_G_M (1 - E1(x_1) E2(x_2)), E1 = exp(-(x_1 - x_star)^2/2w^2),
    E2 = exp(-x_2^2/2w^2), as ((E1, E1', E1''), (E2, E2', E2'')).  g is
    separable, so cost quadratures factorise per axis wherever the drift
    does not enter.  numpy or torch."""
    w2 = mdl.bump_w ** 2
    exp = torch.exp if torch.is_tensor(x1) else np.exp
    out = []
    for xx, a in ((x1, mdl.x_star), (x2, 0.0)):
        d = xx - a
        E = exp(-d ** 2 / (2.0 * w2))
        Ep = -(d / w2) * E
        Epp = (d ** 2 / w2 ** 2 - 1.0 / w2) * E
        out.append((E, Ep, Epp))
    return out


def carousel_g(mdl, x):
    """Pointwise M1/M2 ring-fold cost g(x) = bump_G_M (1 - exp(-|x -
    x_star e_1|^2 / 2 w^2)) at x (..., 2), numpy or torch; nonnegative,
    0 at the fold.  Used by the deployment loops and reference solvers."""
    (E1, _, _), (E2, _, _) = carousel_bump_derivs(mdl, x[..., 0],
                                                  x[..., 1])
    return mdl.bump_G_M * (1.0 - E1 * E2)


def carousel_moments(r, m, v, mdl):
    """Cost-side pairings of the M1/M2 ring-fold cost against an
    axis-aligned 2-d Gaussian mixture (m, v of shape (n, K, 2)), the
    carousel analogue of bump_moments:

        GB0 = <g, pi>,  GB2X = <d_11 g, pi>,  GB2Y = <d_22 g, pi>  (separable)
        GBF = <b1 . grad g, pi>                                   (dense)
        GDR = <dir_r . grad g, pi>,  GDT = <dir_t . grad g, pi>    (M2 only)

    GB0 is the running/terminal cost, drift_g = GBF + (a_11 GB2X +
    a_22(0) GB2Y)/2, and GDR/GDT (with GB2Y via a_22(u_s)) give the
    control terms.  Per-axis rules from _bump_gauss_nodes; the dense keys
    use their tensor product, row-chunked."""
    n, K = r.shape
    zs1, ws1 = _trap_rule(v, lambda: _bump_gauss_nodes(
        mdl.bump_w, float(np.sqrt(v[:, :, 0].max()))))
    zs2, ws2 = _trap_rule(v, lambda: _bump_gauss_nodes(
        mdl.bump_w, float(np.sqrt(v[:, :, 1].max()))))
    sd1 = np.sqrt(v[:, :, 0])[:, :, None]
    sd2 = np.sqrt(v[:, :, 1])[:, :, None]
    x1 = m[:, :, 0][:, :, None] + sd1 * zs1                 # (n, K, q1)
    x2 = m[:, :, 1][:, :, None] + sd2 * zs2                 # (n, K, q2)
    (E1, E1p, E1pp), (E2, E2p, E2pp) = carousel_bump_derivs(mdl, x1, x2)
    e1 = (ws1 * E1).sum(axis=2)                             # (n, K)
    e2 = (ws2 * E2).sum(axis=2)
    e1pp = (ws1 * E1pp).sum(axis=2)
    e2pp = (ws2 * E2pp).sum(axis=2)
    G = mdl.bump_G_M
    # the constant part pairs exactly: G <1, pi> = G * mass
    out = {"GB0": G * (r.sum(axis=1) - (r * e1 * e2).sum(axis=1)),
           "GB2X": -G * (r * e1pp * e2).sum(axis=1),
           "GB2Y": -G * (r * e1 * e2pp).sum(axis=1)}
    ctrl = mdl.benchmark == "M2"
    keys = ["GBF"] + (["GDR", "GDT"] if ctrl else [])
    acc = {k: np.zeros(n) for k in keys}
    step = max(1, int(24_000_000 // max(K * len(zs1) * len(zs2), 1)))
    for i0 in range(0, n, step):
        i1 = min(i0 + step, n)
        X = np.stack(np.broadcast_arrays(
            x1[i0:i1, :, :, None], x2[i0:i1, :, None, :]), axis=-1)
        w2d = r[i0:i1, :, None, None] * ws1[:, None] * ws2[None, :]
        gx = -G * (E1p[i0:i1, :, :, None] * E2[i0:i1, :, None, :])
        gy = -G * (E1[i0:i1, :, :, None] * E2p[i0:i1, :, None, :])
        b = mdl.drift_fn(X)
        acc["GBF"][i0:i1] = np.einsum(
            "nkab,nkab->n", w2d, b[..., 0] * gx + b[..., 1] * gy)
        if ctrl:
            dr, dt = mdl.carousel_push_dirs(X)
            acc["GDR"][i0:i1] = np.einsum(
                "nkab,nkab->n", w2d, dr[..., 0] * gx + dr[..., 1] * gy)
            acc["GDT"][i0:i1] = np.einsum(
                "nkab,nkab->n", w2d, dt[..., 0] * gx + dt[..., 1] * gy)
    out.update(acc)
    return out


def carousel_moments_torch(r, m, v, mdl, device):
    """torch twin of carousel_moments (node rules rebuilt per batch from
    each axis' widest component), evaluated on `device`."""
    rt = torch.as_tensor(r, device=device)
    mt = torch.as_tensor(m, device=device)
    vt = torch.as_tensor(v, device=device)
    n, K = rt.shape
    zs1, ws1 = _trap_rule(v, lambda: _bump_gauss_nodes(
        mdl.bump_w, float(vt[:, :, 0].max().item()) ** 0.5))
    zs2, ws2 = _trap_rule(v, lambda: _bump_gauss_nodes(
        mdl.bump_w, float(vt[:, :, 1].max().item()) ** 0.5))
    z1 = torch.as_tensor(zs1, device=device)
    z2 = torch.as_tensor(zs2, device=device)
    w1 = torch.as_tensor(ws1, device=device)
    w2 = torch.as_tensor(ws2, device=device)
    x1 = mt[:, :, 0][:, :, None] + vt[:, :, 0].sqrt()[:, :, None] * z1
    x2 = mt[:, :, 1][:, :, None] + vt[:, :, 1].sqrt()[:, :, None] * z2
    (E1, E1p, E1pp), (E2, E2p, E2pp) = carousel_bump_derivs(mdl, x1, x2)
    e1 = (w1 * E1).sum(dim=2)
    e2 = (w2 * E2).sum(dim=2)
    e1pp = (w1 * E1pp).sum(dim=2)
    e2pp = (w2 * E2pp).sum(dim=2)
    G = mdl.bump_G_M
    # the constant part pairs exactly: G <1, pi> = G * mass
    out = {"GB0": G * (rt.sum(dim=1) - (rt * e1 * e2).sum(dim=1)),
           "GB2X": -G * (rt * e1pp * e2).sum(dim=1),
           "GB2Y": -G * (rt * e1 * e2pp).sum(dim=1)}
    ctrl = mdl.benchmark == "M2"
    keys = ["GBF"] + (["GDR", "GDT"] if ctrl else [])
    acc = {k: torch.zeros(n, device=device) for k in keys}
    step = max(1, int(24_000_000 // max(K * len(zs1) * len(zs2), 1)))
    for i0 in range(0, n, step):
        i1 = min(i0 + step, n)
        X = torch.stack(torch.broadcast_tensors(
            x1[i0:i1, :, :, None], x2[i0:i1, :, None, :]), dim=-1)
        w2d = rt[i0:i1, :, None, None] * w1[:, None] * w2[None, :]
        gx = -G * (E1p[i0:i1, :, :, None] * E2[i0:i1, :, None, :])
        gy = -G * (E1[i0:i1, :, :, None] * E2p[i0:i1, :, None, :])
        b = mdl.drift_fn(X)
        acc["GBF"][i0:i1] = torch.einsum(
            "nkab,nkab->n", w2d, b[..., 0] * gx + b[..., 1] * gy)
        if ctrl:
            dr, dt = mdl.carousel_push_dirs(X)
            acc["GDR"][i0:i1] = torch.einsum(
                "nkab,nkab->n", w2d, dr[..., 0] * gx + dr[..., 1] * gy)
            acc["GDT"][i0:i1] = torch.einsum(
                "nkab,nkab->n", w2d, dt[..., 0] * gx + dt[..., 1] * gy)
    out.update(acc)
    return out


def batch_from_params(lift, mdl, r, m, v, y, t):
    """make_batch_np on fixed mixture parameters, so several liftings can
    read the same beliefs (common streams)."""
    if getattr(lift, "kind", "linear") == "chart":
        d = lift.chart(mdl, r, m, v, y)
    else:
        d = lift.pairings(r, m, v, mdl=mdl, y=y)
    d["y"], d["t"] = y, t
    if mdl.is_carousel():
        # 2-d cost quadratures; no 1-d M3/M4
        d.update(carousel_moments(r, m, v, mdl))
        return d
    d.update(mixture_raw_moments(r, m, v))      # exact M3, M4 (benchmark Q)
    if mdl.has_bump_costs():
        d.update(bump_moments(r, m, v, mdl))
    return d


def make_batch_np(lift, rng, n, scfg, mdl):
    r, m, v, y, t = sample_beliefs(mdl, rng, n, scfg)
    return batch_from_params(lift, mdl, r, m, v, y, t)


def batch_from_params_torch(lift, mdl, r, m, v, y, t, device):
    """batch_from_params with features and cost quadratures evaluated on
    `device` (numpy mixture parameters in)."""
    if getattr(lift, "kind", "linear") == "chart":
        d = lift.chart_torch(mdl, r, m, v, y, device)
    else:
        d = lift.pairings_torch(r, m, v, device, mdl=mdl, y=y)
    d["y"] = torch.as_tensor(y, device=device)
    d["t"] = torch.as_tensor(t, device=device)
    if mdl.is_carousel():
        d.update(carousel_moments_torch(r, m, v, mdl, device))
        return d
    d.update(mixture_raw_moments_torch(r, m, v, device))
    if mdl.has_bump_costs():
        d.update(bump_moments_torch(r, m, v, mdl, device))
    return d


def make_batch_torch(lift, rng, n, scfg, mdl, device):
    """make_batch_np's stream (numpy sampler), features built on `device`."""
    r, m, v, y, t = sample_beliefs(mdl, rng, n, scfg)
    return batch_from_params_torch(lift, mdl, r, m, v, y, t, device)


def to_torch(d, device=None):
    return {k: torch.as_tensor(np.ascontiguousarray(v), device=device)
            for k, v in d.items()}


_NORM_KEYS = ("c", "M0", "y", "t")


def _lift_row_chunk(lift, base=4096):
    """Rows per feature chunk: `base` (4096) for every lifting whose grid
    has at most 2400 nodes (the Gauss--Hermite maps, gaussmom, hermite2's
    per-axis grid), proportionally fewer for the wider 1-d grids of
    COLLOC_LIFT_GRID (3276 rows at hermite's 3000 nodes, 2457 at the
    charts' 4000), which caps the (rows, K, grid) intermediates at the
    2400-node footprint.  The collocation stream of train()/
    supervised_floor() is drawn per chunk, so they share this value."""
    g = len(getattr(lift, "xgrid", ()))
    return base if g <= 2400 else max(256, base * 2400 // g)


def _norm_presample(lift, mdl, rng, n, scfg, device=None):
    """The (c, M0, y, t) block that input_norm() reads, from ONE parameter
    draw of `n` rows (so the caller's rng state afterwards is the same on
    either path).

    With a `device`, features come from batch_from_params_torch in
    4096-row chunks, like draw_colloc() and evaluate().  Its reductions
    reassociate against numpy's, so in_mean/in_std (checkpoint buffers)
    differ from the host path in the last bits.

    Without a device: linear liftings are chunked at 4096 rows to bound
    memory (rows are a free index, so this is bit-identical); chart
    liftings (wquant/hell/entropic) take one call, because their BLAS
    reductions block by operand shape and chunking would change bits."""
    r, m, v, y, t = sample_beliefs(mdl, rng, n, scfg)
    ch = _lift_row_chunk(lift)
    if device is not None:
        parts = []
        for i in range(0, n, ch):
            sl = slice(i, min(i + ch, n))
            d = batch_from_params_torch(lift, mdl, r[sl], m[sl], v[sl],
                                        y[sl], t[sl], device)
            parts.append({k: d[k].detach().cpu().numpy()
                          for k in _NORM_KEYS})
        return {k: np.concatenate([p[k] for p in parts]) for k in _NORM_KEYS}
    if getattr(lift, "kind", "linear") == "chart":
        d = batch_from_params(lift, mdl, r, m, v, y, t)
        return {k: d[k] for k in _NORM_KEYS}
    parts = []
    for i in range(0, n, ch):
        sl = slice(i, min(i + ch, n))
        d = batch_from_params(lift, mdl, r[sl], m[sl], v[sl], y[sl], t[sl])
        parts.append({k: d[k] for k in _NORM_KEYS})
    return {k: np.concatenate([p[k] for p in parts]) for k in _NORM_KEYS}


def train(mdl: Model, lift, tcfg: TrainConfig, scfg: SamplerConfig = None,
          verbose: bool = True):
    train_t0 = time.perf_counter()
    if tcfg.seed in (123, 1234):
        print("WARNING: training seed %d collides with a held-out "
              "evaluation stream seed (123 common / 1234 Gaussian); "
              "evaluation would no longer be held out." % tcfg.seed)
    rng = np.random.default_rng(tcfg.seed)
    torch.manual_seed(tcfg.seed)        # deterministic network init
    dev = torch.device(tcfg.device) if tcfg.device else None
    scfg = scfg or collocation_scfg(mdl.benchmark)
    if not tcfg.homogeneous and scfg.mass_lo == scfg.mass_hi:
        print("WARNING: non-homogeneous head on a single-mass collocation "
              "measure: the mass direction is never sampled (use "
              "NONHOMOG_SCFG)")

    # fixed input normalisation from a pre-sample (see _norm_presample)
    pre =_norm_presample(lift, mdl, rng, tcfg.norm_sample, scfg, dev)
    if tcfg.homogeneous:
        X = np.concatenate([head_features_np(lift, pre),
                            pre["y"][:, None], pre["t"][:, None]], axis=1)
    else:
        X = np.concatenate([pre["c"], pre["M0"][:, None],
                            pre["y"][:, None], pre["t"][:, None]], axis=1)
    in_mean, in_std = input_norm(lift, X)
    net = ValueNet(lift.p, tcfg.width, tcfg.depth,
                   in_mean=in_mean, in_std=in_std,
                   homogeneous=tcfg.homogeneous,
                   head=getattr(lift, "head", "linear"),
                   feature_map=getattr(lift, "feature_map", None))
    if dev is not None:
        net = net.to(dev)

    actor = None
    if tcfg.inner not in ("exact", "actor-dsgnar"):
        raise ValueError("inner must be exact or actor-dsgnar")
    use_actor = tcfg.inner == "actor-dsgnar" and mdl.has_control()
    if tcfg.inner == "actor-dsgnar" and not mdl.has_control():
        print("WARNING: inner=%r on the uncontrolled benchmark %s; "
              "falling back to the vacuous exact path."
              % (tcfg.inner, mdl.benchmark))
    critic_solve_count = 1
    actor_solve_count = 0
    critic_dsgnar_steps = 0
    actor_dsgnar_steps = 0
    actor_round_diagnostics = []
    actor_sketch_schedule = []
    if use_actor:
        actor = ActorNet(lift.p, mdl.n_ctrl(), tcfg.width, tcfg.depth,
                         in_mean=in_mean, in_std=in_std,
                         homogeneous=tcfg.homogeneous,
                         head=getattr(lift, "head", "linear"),
                         feature_map=getattr(lift, "feature_map", None),
                         u_lo=mdl.u_bounds()[0], u_hi=mdl.u_bounds()[1])
        if dev is not None:
            actor = actor.to(dev)

    if _DSGNAR is None:
        raise ImportError(
            "the PDE-residual training requires the DSGNAR optimiser "
            "(from the repository root: pip install -e ./DSGNAR-PyTorch-Port)") from _DSGNAR_ERR

    n_col = max(4, (tcfg.n_colloc // 4) * 4)

    def draw_colloc(n, chunk=None, source_rng=None):
        # chunked to cap quadrature-heavy lifting intermediates
        chunk = chunk or _lift_row_chunk(lift)
        source_rng = rng if source_rng is None else source_rng
        outs = []
        for i in range(0, n, chunk):
            m = min(chunk, n - i)
            if dev is not None:
                outs.append(make_batch_torch(lift, source_rng, m, scfg,
                                             mdl, dev))
            else:
                outs.append(to_torch(make_batch_np(
                    lift, source_rng, m, scfg, mdl)))
        if len(outs) == 1:
            return outs[0]
        return {k: torch.cat([o[k] for o in outs]) for k in outs[0]}

    def new_dsgnar(module, residual_sketch, parameter_sketch, seed):
        # batch knobs pass through verbatim: they are DSGNAR._split
        # budgets, and chunk balancing is left to the optimiser so a
        # user-set memory knob is never overridden here
        return _DSGNAR(module,
                       residual_sketch=residual_sketch,
                       parameter_sketch=parameter_sketch,
                       batch_size=tcfg.dsgnar_batch,
                       probe_batch_size=tcfg.dsgnar_probe_batch,
                       srct_row_chunk=tcfg.dsgnar_srct_row_chunk,
                       seed=seed)

    def batch_slice(batch, i, j):
        return {k: v[i:j] for k, v in batch.items()}

    def exact_actor_targets(batch):
        n = next(iter(batch.values())).shape[0]
        out = []
        for i in range(0, n, tcfg.actor_target_batch):
            ch = batch_slice(batch, i, i + tcfg.actor_target_batch)
            out.append(argmin_control(mdl, net, ch).detach())
        net.zero_grad(set_to_none=True)
        return torch.cat(out, dim=0)

    def actor_predictions(batch, raw=False):
        n = next(iter(batch.values())).shape[0]
        out = []
        with torch.no_grad():
            for i in range(0, n, tcfg.actor_target_batch):
                ch = batch_slice(batch, i, i + tcfg.actor_target_batch)
                pred = actor(assemble_x(ch))
                if not raw:
                    pred = clamp_box(pred, actor.u_lo, actor.u_hi)
                out.append(pred)
        return torch.cat(out, dim=0)

    def actor_hamiltonian_gap(batch, controls):
        n = controls.shape[0]
        out = []
        for i in range(0, n, tcfg.actor_target_batch):
            j = i + tcfg.actor_target_batch
            ch = batch_slice(batch, i, j)
            r_actor = hjb_residual(mdl, net, ch,
                                   u=controls[i:j]).detach()
            r_exact = hjb_residual(mdl, net, ch).detach()
            out.append(r_actor - r_exact)
        net.zero_grad(set_to_none=True)
        return torch.cat(out)

    if tcfg.actor_target_batch < 1:
        raise ValueError("actor_target_batch must be positive")
    history = []
    t0 = time.time()

    if use_actor:
        rounds = int(tcfg.actor_dsgnar_rounds)
        small_rounds = int(tcfg.actor_dsgnar_small_rounds)
        if rounds < 1:
            raise ValueError("actor_dsgnar_rounds must be positive")
        if not 0 <= small_rounds <= rounds:
            raise ValueError("actor_dsgnar_small_rounds must lie in [0, rounds]")
        if min(tcfg.actor_dsgnar_small_sketch,
               tcfg.actor_dsgnar_full_sketch) < 1:
            raise ValueError("actor DSGNAR sketches must be positive")
        critic_solve_count = rounds + 1
        actor_solve_count = rounds
        diag_n = max(4, (tcfg.actor_diag_points // 4) * 4)
        # large prime offset: diagnostic stream independent of training
        diag_rng = np.random.default_rng(tcfg.seed + 1_000_003)
        diag = draw_colloc(diag_n, source_rng=diag_rng)
        # one optimiser/residual closure per (role, sketch), reused across
        # rounds: reset() keeps compiled kernels, new closures recompile
        critic_opts, actor_opts = {}, {}
        critic_layout = actor_layout = None
        residual_c = residual_a = None

        for r in range(rounds):
            sketch = (tcfg.actor_dsgnar_small_sketch
                      if r < small_rounds
                      else tcfg.actor_dsgnar_full_sketch)
            actor_sketch_schedule.append(int(sketch))

            # critic solve on a fresh fixed set, at the deployed (clamped)
            # controls of the current actor
            colloc = draw_colloc(n_col)
            with torch.no_grad():
                u_a = actor_control(actor, assemble_x(colloc))
            points_c, layout_c = pack_batch({**colloc, "_u": u_a})
            del colloc, u_a
            if critic_layout is None:
                critic_layout = layout_c
                residual_c = make_dsgnar_residual(mdl, critic_layout)
            elif layout_c != critic_layout:
                raise RuntimeError("critic collocation layout changed")
            if sketch not in critic_opts:
                seed_off = (0 if sketch == tcfg.actor_dsgnar_small_sketch
                            else 2)
                critic_opts[sketch] = new_dsgnar(
                    net, sketch, sketch, tcfg.seed + seed_off)
            opt_c = critic_opts[sketch]
            opt_c.reset()
            hist_c = _dsgnar_solve(
                opt_c, residual_c, points_c, tcfg, verbose=verbose, t0=t0,
                tag=f"[critic {r + 1}/{rounds + 1}] ")
            history.extend(hist_c)
            critic_dsgnar_steps += len(hist_c)
            del points_c

            # actor solve on another fresh set; exact targets from the
            # newly frozen critic are computed once and held fixed
            diag_before = actor_predictions(diag)
            diag_target = exact_actor_targets(diag)
            actor_colloc = draw_colloc(n_col)
            actor_target = exact_actor_targets(actor_colloc)
            actor_rows = {k: actor_colloc[k]
                          for k in ("c", "M0", "y", "t")}
            del actor_colloc
            points_a, layout_a = pack_batch(
                {**actor_rows, "_target": actor_target})
            if actor_layout is None:
                actor_layout = layout_a
                residual_a = make_actor_supervised_residual(
                    actor_layout, actor.u_rad)
            elif layout_a != actor_layout:
                raise RuntimeError("actor collocation layout changed")
            if sketch not in actor_opts:
                seed_off = (1 if sketch == tcfg.actor_dsgnar_small_sketch
                            else 3)
                actor_opts[sketch] = new_dsgnar(
                    actor, sketch, sketch, tcfg.seed + seed_off)
            opt_actor = actor_opts[sketch]
            opt_actor.reset()
            hist_a = _dsgnar_solve(
                opt_actor, residual_a, points_a, tcfg,
                verbose=verbose, t0=t0,
                tag=f"[actor {r + 1}/{rounds}] ")
            history.extend(hist_a)
            actor_dsgnar_steps += len(hist_a)
            del points_a

            train_raw = actor_predictions(actor_rows, raw=True)
            train_deployed = clamp_box(train_raw, actor.u_lo, actor.u_hi)
            diag_after = actor_predictions(diag)
            gap = actor_hamiltonian_gap(diag, diag_after)
            diag_rec = {
                "round": r + 1,
                "sketch": int(sketch),
                "train_target_raw_mae": float(
                    (train_raw - actor_target).abs().mean().item()),
                "train_target_mae": float(
                    (train_deployed - actor_target).abs().mean().item()),
                "heldout_target_mae": float(
                    (diag_after - diag_target).abs().mean().item()),
                "heldout_hamiltonian_gap_mean": float(gap.mean().item()),
                "heldout_hamiltonian_gap_q95": float(
                    torch.quantile(gap, 0.95).item()),
                "heldout_policy_drift_mae": float(
                    (diag_after - diag_before).abs().mean().item()),
            }
            actor_round_diagnostics.append(diag_rec)
            if verbose:
                print("  [actor %d/%d diagnostics] target MAE %.4e  "
                      "H-gap %.4e  drift %.4e"
                      % (r + 1, rounds,
                         diag_rec["heldout_target_mae"],
                         diag_rec["heldout_hamiltonian_gap_mean"],
                         diag_rec["heldout_policy_drift_mae"]))
            del actor_rows, actor_target, train_raw, train_deployed
            del diag_before, diag_target, diag_after, gap

        # closing critic (full sketch) at the final actor, so the returned
        # critic matches it; no actor update follows
        colloc = draw_colloc(n_col)
        with torch.no_grad():
            u_a = actor_control(actor, assemble_x(colloc))
        points_c, layout_c = pack_batch({**colloc, "_u": u_a})
        if layout_c != critic_layout:
            raise RuntimeError("closing critic collocation layout changed")
        sketch = tcfg.actor_dsgnar_full_sketch
        if sketch not in critic_opts:
            critic_opts[sketch] = new_dsgnar(
                net, sketch, sketch, tcfg.seed + 2)
        opt_c = critic_opts[sketch]
        opt_c.reset()
        hist_c = _dsgnar_solve(
            opt_c, residual_c, points_c, tcfg, verbose=verbose, t0=t0,
            tag=f"[critic {rounds + 1}/{rounds + 1}, closing] ")
        history.extend(hist_c)
        critic_dsgnar_steps += len(hist_c)

    else:
        opt = new_dsgnar(net, tcfg.dsgnar_residual_sketch,
                         tcfg.dsgnar_parameter_sketch, tcfg.seed)
        pts, layout = pack_batch(draw_colloc(n_col))
        rfn = make_dsgnar_residual(mdl, layout)
        hist_c = _dsgnar_solve(opt, rfn, pts, tcfg,
                               verbose=verbose, t0=t0)
        history.extend(hist_c)
        critic_dsgnar_steps += len(hist_c)

    net.__dict__["_actor"] = actor
    net.__dict__["_training_wall_s"] = time.perf_counter() - train_t0
    net.__dict__["_critic_solve_count"] = critic_solve_count
    net.__dict__["_actor_solve_count"] = actor_solve_count
    net.__dict__["_critic_dsgnar_steps"] = critic_dsgnar_steps
    net.__dict__["_actor_dsgnar_steps"] = actor_dsgnar_steps
    net.__dict__["_actor_round_diagnostics"] = actor_round_diagnostics
    net.__dict__["_actor_sketch_schedule"] = actor_sketch_schedule
    return net, history


def evaluate(mdl: Model, lift, net, seed: int = 123,
             n_val: int = 16384, scfg: SamplerConfig = None,
             actor_target_batch: int = 1024):
    """Held-out diagnostics of a trained net on n_val beliefs of `scfg`
    (default: the evaluation measure evaluation_scfg(mdl.benchmark),
    seed 123): RMS residual (at the clamped actor control in actor mode,
    with the Hamiltonian gap and the actor's control error), and on
    benchmarks with a closed-form value the mean/q95 relative value
    error normalised by E|V|."""
    scfg = scfg or evaluation_scfg(mdl.benchmark)
    dev = next(net.parameters()).device
    rng = np.random.default_rng(seed)
    # one-shot parameter draw (stream-identical to make_batch_np, hence to
    # supervised_floor and the compare scripts at equal (seed, scfg, n)),
    # then 4096-row chunked features (torch path when the net is off-CPU)
    r, m, v, y, t = sample_beliefs(mdl, rng, n_val, scfg)
    chunks = []
    ch = _lift_row_chunk(lift)
    for i in range(0, n_val, ch):
        sl = slice(i, min(i + ch, n_val))
        args = (lift, mdl, r[sl], m[sl], v[sl], y[sl], t[sl])
        chunks.append(batch_from_params_torch(*args, dev)
                      if dev.type != "cpu"
                      else to_torch(batch_from_params(*args), dev))
    bt = chunks[0] if len(chunks) == 1 else \
        {k: torch.cat([c[k] for c in chunks]) for k in chunks[0]}
    # host copy of the block the analytic comparisons read
    bn ={k: bt[k].cpu().numpy() for k in ("M0", "M1", "M2", "y", "t")}
    out = {}

    # held-out residual; in actor mode it is taken at the clamped actor
    # control, and the Hamiltonian gap E[H(u_actor) - min_u H] >= 0 and
    # the actor's MAE to the exact minimizer are also reported
    actor = net.__dict__.get("_actor")
    if actor is not None:
        with torch.no_grad():
            u_a = actor_control(actor, assemble_x(bt))
        res = hjb_residual(mdl, net, bt, u=u_a).detach().cpu().numpy()
        res_min = hjb_residual(mdl, net, bt).detach().cpu().numpy()
        gap = res - res_min
        out["actor_gap_mean"] = float(gap.mean())
        out["actor_gap_q95"] = float(np.quantile(gap, 0.95))
        out["residual_rms_exactmin"] = float(np.sqrt((res_min ** 2).mean()))
        targets = []
        for i in range(0, n_val, actor_target_batch):
            ch = {k: v[i:i + actor_target_batch] for k, v in bt.items()}
            targets.append(argmin_control(mdl, net, ch).detach())
        u_star = torch.cat(targets)
        out["actor_target_mae"] = float((u_a - u_star).abs().mean().item())
        net.zero_grad(set_to_none=True)
    else:
        res = hjb_residual(mdl, net, bt).detach().cpu().numpy()
    wgt = 1.0 + bn["M0"] ** 2   # empirical emphasis weight, not dimensionally derived
    out["residual_rms"] = float(np.sqrt((res ** 2).mean()))
    out["residual_q95_weighted"] = float(np.quantile(np.abs(res) / wgt, 0.95))

    if mdl.has_analytic():
        ana = AnalyticSolution(mdl)
        out["residual_at_truth_rms"] = float(np.sqrt(
            (residual_at_truth(mdl, ana, bn) ** 2).mean()))
        v_true = ana.value(bn["M0"], bn["M1"], bn["M2"], bn["y"], bn["t"])
        with torch.no_grad():
            N = net(assemble_x(bt)).cpu().numpy()
        G = terminal_G(mdl, bn["M0"], bn["M1"], bn["M2"], bn["y"])
        v_net = G + (mdl.T - bn["t"]) * N
        err = np.abs(v_net - v_true)
        out["value_mean_rel_err"] = float(err.mean() / np.abs(v_true).mean())
        out["value_q95_rel_err"] = float(np.quantile(err, 0.95)
                                         / np.abs(v_true).mean())
        out["value_mean_abs"] = float(np.abs(v_true).mean())
    return out


def terminal_G(mdl: Model, M0, M1, M2, y, M3=0.0, M4=0.0):
    """G = <g(., y), pi> for the moment-expressible terminal costs: the
    quadratic G family, plus g3 M3 + g4 M4 for benchmark Q's pure-x terms
    g3 x^3 + g4 x^4.  Bump-cost benchmarks (A, B, M) must use
    terminal_G_batch or terminal_G_params."""
    if mdl.has_bump_costs():
        raise ValueError("bump-cost terminal <g,pi> is not a moment "
                         "expression; use terminal_G_batch/terminal_G_params")
    return mdl.qTx * M2 + 2 * mdl.qTxy * M1 * y \
        + mdl.qTy * y ** 2 * M0 \
        + mdl.g3 * M3 + mdl.g4 * M4


def terminal_G_batch(mdl: Model, batch):
    """G = <g(., y), pi> from an assembled batch: GB0 + phi(y) M0 for the
    bump benchmarks, the moment expression otherwise."""
    if mdl.has_bump_costs():
        return batch["GB0"] \
            + obs_cost_derivs(mdl, batch["y"])[0] * batch["M0"]
    return terminal_G(mdl, batch["M0"], batch["M1"], batch["M2"],
                      batch["y"], batch.get("M3", 0.0),
                      batch.get("M4", 0.0))


def terminal_G_params(mdl: Model, r, m, v, y):
    """G = <g(., y), pi> from raw (padded) mixture parameters."""
    if mdl.is_carousel():
        return carousel_moments(r, m, v, mdl)["GB0"]
    if mdl.has_bump_costs():
        return bump_moments(r, m, v, mdl)["GB0"] \
            + obs_cost_derivs(mdl, y)[0] * r.sum(axis=1)
    M0 = r.sum(axis=1)
    M1 = (r * m).sum(axis=1)
    M2 = (r * (m ** 2 + v)).sum(axis=1)
    Ms = mixture_raw_moments(r, m, v)
    return terminal_G(mdl, M0, M1, M2, y, Ms["M3"], Ms["M4"])


def make_supervised_residual(mdl: Model, layout):
    """Supervised regression as a DSGNAR per-point residual
    V_theta(row) - V_ref(row), with V_theta = G + (T-t) N_theta the full
    hard-terminal Ansatz and V_ref packed under "_target"."""

    def residual_fn(u, row):
        b = _unpack_row(row, layout)
        tgt = b.pop("_target")
        x = assemble_x(b)[0]
        N = u(x.unsqueeze(0))[0]
        G = terminal_G_batch(mdl, b)
        V = G + (mdl.T - b["t"]) * N
        return (V - tgt).reshape(1)

    return residual_fn


def supervised_floor(mdl: Model, lift, tcfg: TrainConfig, target_of_params,
                     scfg: SamplerConfig = None,
                     eval_scfg: SamplerConfig = None, eval_seed: int = 123,
                     verbose: bool = True, return_net: bool = False):
    """Supervised approximation error ("floor") of a lifting: regress the
    hard Ansatz V_theta = <g, pi> + (T-t) N_theta directly on V_ref by one
    DSGNAR solve, with train()'s normalisation and collocation stream,
    and report the value error on the held-out evaluation stream.

    `target_of_params(r, m, v, y, t) -> V_ref` evaluates the reference on
    raw (padded) mixture parameters: analytic (G1), polynomial (Q),
    kernel (B1, A1, M1), or the conditionally Gaussian FD reference
    (G2, G3; pass collocation_scfg(benchmark, K_max=1) as scfg,
    evaluation_scfg(benchmark, K_max=1) as eval_scfg and eval_seed=1234).
    The fit (and standardisation) stream defaults to the training measure
    collocation_scfg(mdl.benchmark), the held-out stream to the
    evaluation measure evaluation_scfg(mdl.benchmark).  Returns the record,
    or (record, net) with return_net (the fitted network, for a
    checkpoint).  A diagnostic only, never part of the solver.
    Fitting V rather than N avoids amplifying reference error by 1/(T-t)."""
    if _DSGNAR is None:
        raise ImportError(
            "the supervised approximation diagnostic requires DSGNAR "
            "(from the repository root: pip install -e ./DSGNAR-PyTorch-Port)") from _DSGNAR_ERR
    rng = np.random.default_rng(tcfg.seed)
    torch.manual_seed(tcfg.seed)        # deterministic network init
    dev = torch.device(tcfg.device) if tcfg.device else None
    scfg = scfg or collocation_scfg(mdl.benchmark)
    eval_scfg = eval_scfg or evaluation_scfg(mdl.benchmark)

    # same pre-sample as train() (stream, device branch, chunking), hence
    # the same in_mean/in_std as the residual-trained net
    pre =_norm_presample(lift, mdl, rng, tcfg.norm_sample, scfg, dev)
    if tcfg.homogeneous:                # same feature assembly as train()
        X = np.concatenate([head_features_np(lift, pre),
                            pre["y"][:, None], pre["t"][:, None]], axis=1)
    else:
        X = np.concatenate([pre["c"], pre["M0"][:, None],
                            pre["y"][:, None], pre["t"][:, None]], axis=1)
    in_mean, in_std = input_norm(lift, X)
    net = ValueNet(lift.p, tcfg.width, tcfg.depth,
                   in_mean=in_mean, in_std=in_std,
                   homogeneous=tcfg.homogeneous,
                   head=getattr(lift, "head", "linear"),
                   feature_map=getattr(lift, "feature_map", None))
    # Optional warm start from a residual-trained checkpoint
    # (tcfg.floor_init, set by dhgm_supervised --init-from): a converged
    # direct fit from any initialisation is still a valid upper estimate
    # of the approximation error.  Used where cold direct fits stall.
    init_ck =getattr(tcfg, "floor_init", None)
    if init_ck:
        init_lift, init_net, init_mdl = load_net(init_ck)
        if (init_lift.name, init_lift.p, init_mdl.benchmark) != \
                (lift.name, lift.p, mdl.benchmark):
            raise ValueError(
                f"--init-from {init_ck}: checkpoint is "
                f"({init_lift.name}, p={init_lift.p}, "
                f"{init_mdl.benchmark}), the floor is ({lift.name}, "
                f"p={lift.p}, {mdl.benchmark})")
        sd = {k: v for k, v in init_net.state_dict().items()
              if not k.startswith("feature_map.")}
        # the warm start carries the residual-trained network's in_mean /
        # in_std buffers in (load_state_dict below): on G2/G3 the fit's
        # own pre-sample (single Gaussians) differs
        # from the residual cell's (mixtures).  Its scaling KIND must match
        # this lifting's (a checkpoint from another standardisation regime
        # is refused).
        want_std = input_standardization(lift)
        got_std = torch.load(init_ck, map_location="cpu",
                             weights_only=False).get("input_standardization")
        ident = bool((sd["in_mean"] == 0).all() and (sd["in_std"] == 1).all())
        if (got_std is not None and got_std != want_std) \
                or (want_std == "none") != ident:
            raise ValueError(
                f"--init-from {init_ck}: checkpoint input scaling "
                f"{got_std or ('none' if ident else 'standardised')}, this "
                f"fit's is {want_std}; retrain the residual cell first")
        _missing, _unexpected = net.load_state_dict(sd, strict=False)
        assert not _unexpected, _unexpected
    if dev is not None:
        net = net.to(dev)

    def value_target(r, m, v, y, t):
        """(V_ref, G) on raw mixture parameters."""
        v_ref = np.asarray(target_of_params(r, m, v, y, t))
        G = terminal_G_params(mdl, r, m, v, y)
        return v_ref, G

    # fixed collocation set, drawn like train()'s draw_colloc (same
    # stream), with V_ref packed into the rows
    t0 = time.time()
    n_col = max(4, (tcfg.n_colloc // 4) * 4)
    chunks = []
    ch = _lift_row_chunk(lift)          # train()'s draw_colloc chunks
    for i in range(0, n_col, ch):
        k = min(ch, n_col - i)
        r, m, v, y, t = sample_beliefs(mdl, rng, k, scfg)
        if dev is not None:
            bt = batch_from_params_torch(lift, mdl, r, m, v, y, t, dev)
        else:
            bt = to_torch(batch_from_params(lift, mdl, r, m, v, y, t))
        v_ref, _ = value_target(r, m, v, y, t)
        bt["_target"] = torch.as_tensor(v_ref, device=dev)
        chunks.append(bt)
    colloc = chunks[0] if len(chunks) == 1 else \
        {k2: torch.cat([c[k2] for c in chunks]) for k2 in chunks[0]}
    pts, layout = pack_batch(colloc)
    rfn = make_supervised_residual(mdl, layout)
    opt = _DSGNAR(net,
                  residual_sketch=tcfg.dsgnar_residual_sketch,
                  parameter_sketch=tcfg.dsgnar_parameter_sketch,
                  batch_size=tcfg.dsgnar_batch,
                  probe_batch_size=tcfg.dsgnar_probe_batch,  # see new_dsgnar
                  srct_row_chunk=tcfg.dsgnar_srct_row_chunk,
                  seed=tcfg.seed)
    hist = _dsgnar_solve(opt, rfn, pts, tcfg, verbose=verbose, t0=t0,
                         tag="[floor] ")

    # held-out evaluation: one-shot parameter draw (stream-identical to
    # evaluate() and the compare scripts); features chunked for memory
    rng_e = np.random.default_rng(eval_seed)
    r, m, v, y, t = sample_beliefs(mdl, rng_e, tcfg.n_val, eval_scfg)
    v_true, G = value_target(r, m, v, y, t)
    Ns = []
    for i in range(0, tcfg.n_val, ch):
        sl = slice(i, min(i + ch, tcfg.n_val))
        if dev is not None:
            bt = batch_from_params_torch(lift, mdl, r[sl], m[sl], v[sl],
                                         y[sl], t[sl], dev)
        else:
            bt = to_torch(batch_from_params(lift, mdl, r[sl], m[sl], v[sl],
                                            y[sl], t[sl]))
        with torch.no_grad():
            Ns.append(net(assemble_x(bt)).cpu().numpy())
    v_net = G + (mdl.T - t) * np.concatenate(Ns)
    err = np.abs(v_net - v_true)
    scale = np.abs(v_true).mean()
    rec = {"floor_mean_rel_err": float(err.mean() / scale),
           "floor_q95_rel_err": float(np.quantile(err, 0.95) / scale),
           "floor_E_abs_V_ref": float(scale),
           "optimizer": "dsgnar", "n_colloc": n_col,
           "supervised_target": "V=G+(T-t)N",
           "dsgnar_residual_sketch": tcfg.dsgnar_residual_sketch,
           "dsgnar_parameter_sketch": tcfg.dsgnar_parameter_sketch,
           "eval_seed": eval_seed, "eval_K_max": eval_scfg.K_max,
           "mean_range": [scfg.mean_lo, scfg.mean_hi],
           "mass_range": [scfg.mass_lo, scfg.mass_hi],
           "input_standardization": input_standardization(lift),
           "eval_mean_range": [eval_scfg.mean_lo, eval_scfg.mean_hi],
           "eval_mass_range": [eval_scfg.mass_lo, eval_scfg.mass_hi],
           "dsgnar_steps": len(hist),
           "dsgnar_final_loss": (hist[-1][1] if hist else None)}
    return (rec, net) if return_net else rec


LIFTINGS = {"hermite": HermiteLifting, "mixture": MixtureLifting,
            "fourier": FourierLifting, "cdf": CDFLifting,
            "gaussmom": GaussianMomentLifting,
            "wquant": WindowedQuantileLifting, "hell": HellingerLifting,
            "entropic": EntropicLifting,
            # tensor (2-d) dictionaries of the carousel benchmarks
            "hermite2": Hermite2Lifting, "mixture2": Mixture2Lifting,
            "cdf2": CDF2Lifting}


def lifting_lookup_error(name, path=None):
    """KeyError (returned, not raised) for a lifting name not in LIFTINGS;
    ``path`` names the artifact it was read from, if any."""
    where = f" (read from {path})" if path else ""
    known = ", ".join(sorted(LIFTINGS))
    return KeyError(f"unknown lifting {name!r}{where}; the registered "
                    f"liftings are {known}")


def make_lifting(name: str, **kwargs):
    if name not in LIFTINGS:
        raise lifting_lookup_error(name)
    return LIFTINGS[name](**kwargs)


def lift_grid_kwargs(benchmark, name: str) -> dict:
    """The COLLOC_LIFT_GRID grid (L, n_grid) of lifting `name`; {} for
    the Gauss--Hermite/closed-form maps.  `benchmark` (a name or a Model)
    is accepted for the call sites' sake: one grid table serves every
    benchmark, sized for the widest collocation measure (means U[-4, 4]
    on B, which contains the U[-3, 3] of A and M and the U[-2, 2] of
    G)."""
    del benchmark
    return dict(COLLOC_LIFT_GRID.get(name, {}))


def lifting_kwargs_for(benchmark, name: str, **kwargs) -> dict:
    """Constructor kwargs of lifting `name` for `benchmark`: kwargs plus
    the grid of COLLOC_LIFT_GRID (lift_grid_kwargs).  An explicit grid
    argument that contradicts the table raises."""
    grid = lift_grid_kwargs(benchmark, name)
    bad = {k: (kwargs[k], v) for k, v in grid.items()
           if k in kwargs and kwargs[k] != v}
    if bad:
        raise ValueError(f"lifting {name!r} for {benchmark}: grid "
                         f"arguments {bad} contradict COLLOC_LIFT_GRID")
    return {**kwargs, **grid}


def lifting_for(benchmark, name: str, **kwargs):
    """The lifting `name` as used on `benchmark`: make_lifting with the
    quadrature grid of COLLOC_LIFT_GRID ([-20, 20]: hermite 3000 nodes,
    wquant/hell/entropic 4000, hermite2 1000 per axis; equal to the class
    defaults).  Every construction of a lifting for a benchmark goes
    through here (or load_net)."""
    return make_lifting(name, **lifting_kwargs_for(benchmark, name,
                                                   **kwargs))


def check_lift_grid(benchmark, name: str, kwargs, where=""):
    """Raise unless the grid arguments (L, n_grid) implied by the
    constructor `kwargs` equal those of lifting_for(benchmark, name)."""
    got = resolved_lift_kwargs(name, **(kwargs or {}))
    want = resolved_lift_kwargs(name, **lift_grid_kwargs(benchmark, name))
    bad = {k: (got[k], want[k]) for k in ("L", "n_grid")
           if k in want and got.get(k) != want[k]}
    if bad:
        raise ValueError(f"{where}: lifting {name!r} on {benchmark} built "
                         f"with grid {bad} (got, COLLOC_LIFT_GRID); the "
                         f"checkpoint predates the round-3 grid table")


def resolved_lift_kwargs(name: str, **kwargs):
    """Every constructor argument of lifting `name` (class defaults
    overridden by kwargs), JSON-serialisable.  dhgm_run.py stores it in
    each checkpoint and job record, so load_net rebuilds the exact
    dictionary even after a default changes."""
    import inspect
    if name not in LIFTINGS:
        raise lifting_lookup_error(name)
    sig = inspect.signature(LIFTINGS[name].__init__)
    out = {k: prm.default for k, prm in sig.parameters.items()
           if k != "self" and prm.default is not inspect.Parameter.empty}
    out.update(kwargs)
    return out


def load_net(path: str, device=None, strict_grid: bool = True):
    """Rebuild (lift, net, mdl) from a dhgm_run.py --save-net checkpoint.
    in_mean/in_std are buffers, so the training normalisation is restored
    exactly.  An actor checkpoint's raw ActorNet is attached as
    net.__dict__['_actor'] (as in train()); deploy it via actor_control.

    The lifting is rebuilt from the stored resolved constructor arguments
    (lift_kwargs_resolved) when present, else from any stored lift_kwargs
    over the CURRENT lifting defaults.  A checkpoint whose cost_regime
    stamp differs from COST_REGIME (from before the October 2026 rework)
    loads with a warning and is not valid for regime-5 results.  The
    stamp is exposed as net.__dict__['_cost_regime'].  The rebuilt
    quadrature grid must match COLLOC_LIFT_GRID (check_lift_grid): e.g. a
    checkpoint on an older [-16, 16] or [-24, 24] grid is refused unless
    strict_grid=False (diagnostics only)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck["lifting"] not in LIFTINGS:
        raise lifting_lookup_error(ck["lifting"], path)
    lkw = ck.get("lift_kwargs_resolved") or ck.get("lift_kwargs") or {}
    if strict_grid:
        check_lift_grid(ck["benchmark"], ck["lifting"], lkw, where=path)
    lift = make_lifting(ck["lifting"], **lkw)
    if ck.get("cost_regime") != COST_REGIME:
        print(f"WARNING: {path}: cost_regime {ck.get('cost_regime')!r} != "
              f"{COST_REGIME} (stale checkpoint; lifting rebuilt with "
              f"{'stored' if ck.get('lift_kwargs_resolved') else 'current'}"
              " hyperparameters)")
    mdl = Model(benchmark=ck["benchmark"], **(ck.get("model_kwargs") or {}))
    tc = ck["tcfg"]
    dev = torch.device(device) if device else None
    net = ValueNet(lift.p, tc["width"], tc["depth"],
                   homogeneous=tc["homogeneous"],
                   head=getattr(lift, "head", "linear"),
                   feature_map=getattr(lift, "feature_map", None))
    # feature_map buffers are constants rebuilt by make_lifting; ignore
    # any serialized copies
    sd = {k: v for k, v in ck["state_dict"].items()
          if not k.startswith("feature_map.")}
    missing, unexpected = net.load_state_dict(sd, strict=False)
    assert not unexpected, unexpected
    assert all(k.startswith("feature_map.") for k in missing), missing
    if dev is not None:
        net = net.to(dev)
    net.eval()
    actor = None
    if "actor_state_dict" in ck:
        lo, hi = mdl.u_bounds()
        actor = ActorNet(lift.p, mdl.n_ctrl(), tc["width"], tc["depth"],
                         head=getattr(lift, "head", "linear"),
                         feature_map=getattr(lift, "feature_map", None),
                         u_lo=lo, u_hi=hi,
                         homogeneous=tc["homogeneous"])
        asd = {k: v for k, v in ck["actor_state_dict"].items()
               if not k.startswith("feature_map.")}
        a_missing, a_unexpected = actor.load_state_dict(asd, strict=False)
        assert not a_unexpected, a_unexpected
        legacy_box = {"u_lo", "u_hi"} & set(a_missing)
        assert all(k.startswith("feature_map.") or k in legacy_box
                   for k in a_missing), a_missing
        if legacy_box:
            # pre-regime-5 checkpoint (scalar box): keep the model's box
            print(f"WARNING: {path}: actor checkpoint predates the "
                  "per-control box; deploying with Model.u_bounds()")
        elif not (np.array_equal(actor.u_lo.numpy(), lo)
                  and np.array_equal(actor.u_hi.numpy(), hi)):
            raise ValueError(
                f"{path}: actor box ({actor.u_lo.tolist()}, "
                f"{actor.u_hi.tolist()}) differs from Model.u_bounds() "
                f"({lo.tolist()}, {hi.tolist()})")
        if dev is not None:
            actor = actor.to(dev)
        actor.eval()
    net.__dict__["_actor"] = actor
    net.__dict__["_cost_regime"] = ck.get("cost_regime")
    return lift, net, mdl


def run_experiment(lifting: str, benchmark: str, tcfg: TrainConfig = TrainConfig(),
                   verbose: bool = True, lift_kwargs: dict = None,
                   model_kwargs: dict = None, scfg: SamplerConfig = None,
                   eval_scfg: SamplerConfig = None):
    """Train and evaluate one cell.  `scfg` (default
    collocation_scfg(benchmark): unit mass, means U[-4, 4] on B,
    U[-3, 3] on A and M, U[-2, 2] on G) is
    the collocation/standardisation (training) measure; the held-out
    evaluation (seed 123) is on `eval_scfg`, default the evaluation
    measure evaluation_scfg(benchmark) (unit mass, means U[-2, 2]) --
    also for the non-homogeneous ablation, which trains on a mass range
    (NONHOMOG_SCFG).  The record stores the training measure as
    mean_range/mass_range and the evaluation measure as
    eval_mean_range/eval_mass_range/eval_K_max."""
    mdl = Model(benchmark=benchmark, **(model_kwargs or {}))
    # the quadrature grid (COLLOC_LIFT_GRID) joins the kwargs
    lkw = lifting_kwargs_for(benchmark, lifting, **(lift_kwargs or {}))
    lift = make_lifting(lifting, **lkw)
    if verbose:
        print(f"== lifting={lifting} (p={lift.p}), benchmark={benchmark} "
              f"(T={mdl.T:g}) ==")
    cuda_dev = torch.device(tcfg.device) if tcfg.device else None
    if cuda_dev is not None and cuda_dev.type != "cuda":
        cuda_dev = None
    if cuda_dev is not None:
        torch.zeros(1, device=cuda_dev)          # initialise the context
        torch.cuda.reset_peak_memory_stats(cuda_dev)
    net, hist = train(mdl, lift, tcfg, scfg=scfg, verbose=verbose)
    peak_train = (torch.cuda.max_memory_allocated(cuda_dev) / 2 ** 30
                  if cuda_dev is not None else None)
    peak_resv = (torch.cuda.max_memory_reserved(cuda_dev) / 2 ** 30
                 if cuda_dev is not None else None)
    train_scfg = scfg or collocation_scfg(mdl.benchmark)
    eval_scfg = eval_scfg or evaluation_scfg(mdl.benchmark)
    out = evaluate(mdl, lift, net, n_val=tcfg.n_val, scfg=eval_scfg,
                   actor_target_batch=tcfg.actor_target_batch)
    out.update(T=mdl.T, cost_regime=COST_REGIME,
               # training (collocation) measure
               mass_range=[train_scfg.mass_lo, train_scfg.mass_hi],
               mean_range=[train_scfg.mean_lo, train_scfg.mean_hi],
               input_standardization=input_standardization(lift),
               # held-out evaluation measure (seed 123)
               eval_mass_range=[eval_scfg.mass_lo, eval_scfg.mass_hi],
               eval_mean_range=[eval_scfg.mean_lo, eval_scfg.mean_hi],
               eval_K_max=eval_scfg.K_max,
               lift_kwargs=lkw,
               lift_kwargs_resolved=resolved_lift_kwargs(lifting, **lkw),
               peak_gpu_mem_train_gib=peak_train,
               peak_gpu_mem_reserved_train_gib=peak_resv)
    resolved_model_kwargs = dict(model_kwargs or {})
    resolved_model_kwargs.setdefault("gamma", mdl.gamma)
    # record what ran: train() uses exact on uncontrolled benchmarks
    inner_eff = tcfg.inner if mdl.has_control() else "exact"
    actor_critic_schedule = None
    if inner_eff == "actor-dsgnar":
        actor_critic_schedule = {
            "actor_updates": tcfg.actor_dsgnar_rounds,
            "critic_solves": tcfg.actor_dsgnar_rounds + 1,
            "small_rounds": tcfg.actor_dsgnar_small_rounds,
            "pair_sketches": net.__dict__.get("_actor_sketch_schedule"),
            "closing_critic_sketch": tcfg.actor_dsgnar_full_sketch,
            "n_colloc_per_solve": tcfg.n_colloc,
        }
    out.update(lifting=lifting, benchmark=mdl.benchmark, p=lift.p,
               width=tcfg.width, depth=tcfg.depth, seed=tcfg.seed,
               homogeneous=tcfg.homogeneous,
               inner=inner_eff, model_kwargs=resolved_model_kwargs,
               actor_backend_generation=(
                   "double-dsgnar-v1" if inner_eff == "actor-dsgnar"
                   else None),
               optimizer="dsgnar", n_colloc=tcfg.n_colloc,
               training_wall_s=net.__dict__.get("_training_wall_s"),
               critic_solves=net.__dict__.get("_critic_solve_count"),
               actor_solves=net.__dict__.get("_actor_solve_count"),
               critic_optimizer="dsgnar",
               actor_optimizer=("dsgnar" if inner_eff == "actor-dsgnar"
                                else None),
               critic_dsgnar_steps=net.__dict__.get("_critic_dsgnar_steps"),
               actor_dsgnar_steps=net.__dict__.get("_actor_dsgnar_steps"),
               actor_sketch_schedule=net.__dict__.get(
                   "_actor_sketch_schedule"),
               actor_round_diagnostics=net.__dict__.get(
                   "_actor_round_diagnostics"),
               actor_critic_schedule=actor_critic_schedule,
               dsgnar_steps=len(hist),
               dsgnar_final_loss=(hist[-1][1] if hist else None))
    if verbose:
        print(json.dumps(out, indent=2))
    return out, net
