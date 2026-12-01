r"""
Closed-loop particle-filter rollouts for the carousel benchmark M2, the
2-d analogue of dhgm_rollout_a2.py.

Per (initial belief, leg) the physical pair (X, Y), X in R^2, is
simulated under the leg's control, the DHGM legs' belief is tracked by a
2-d particle filter that sees only Y and the model, and the discounted
cost is recorded per episode:

  controls   u = (u_r, u_t, u_s, u_nu), u_r, u_t, u_s in [-1, 1], the
             sensing control u_nu in [0, 1], s(u_nu) = sigma2 (1 - nu_gain
             u_nu), S(u_s) = sigma12 + g_s12 u_s;
  physical   dX = b1(X, u) dt + sigma1 dB + S(u_s) e_2 dW,
                  b1(x, u) = [tanh(1 - |x|^2) x + x_perp
                              + u_r x + u_t x_perp] / sqrt(1 + |x|^2),
             dY = tanh(h1 X_1 + h2 Y) dt + s(u_nu) dW;
  filter     the N-particle reference-measure filter with
             h_u(x, y) = tanh(h1 x_1 + h2 y) / s(u_nu), driven by the
             self-whitened increment dO = dY / s(u_nu); systematic
             resampling at ESS < N/2;
  costs      discounted g(X) + kappa_u (u_r^2 + u_t^2 + u_s^2)
             + kappa_nu u_nu^2 plus g(X_T), with the ring-fold bump
             g(x) = bump_G_M (1 - exp(-|x - x_star e_1|^2 / 2 w^2));
  legs       u0 (exactly M1), fi (the full-information feedback on the
             TRUE state, u_nu = 0), and the DHGM greedy ("exact") and
             actor policies of the tensor maps hermite2, mixture2, cdf2.

Initial beliefs: N(0, I_2) and 0.5 N((0, x_star), MIX_SD^2 I)
+ 0.5 N((0, -x_star), MIX_SD^2 I).  Every leg at a belief runs on ONE
stream of 50,000 episodes (dhgm_rollout_lib.STREAM, score_seeds).  Euler
step 1/500, decision interval 1/100 (T = 3: 1500 steps, 300 decisions).
Per leg, besides the dhgm_rollout_lib statistics: fold_prob
(P(|X_T - x_star e_1| < 0.5)), upper_mass (terminal posterior mass on
x_2 > 0, filter legs) and the per-control usage.  The u0 leg is checked
against the M1 kernel value.

Usage:
  python3 dhgm_rollout_m2.py --device cuda:0                   # all legs
  python3 dhgm_rollout_m2.py --anchors 0 --legs exact/hermite2
  python3 dhgm_rollout_m2.py --merge
  python3 dhgm_rollout_m2.py --quick --lifts hermite2          # smoke
"""

from __future__ import annotations

import torch

from dhgm_rollout_lib import (BenchSpec, LIFT_ORDER_2D, M2_ANCHORS,
                              kernel_refs, rollout_main)

torch.set_default_dtype(torch.float64)

LIFT_ORDER = LIFT_ORDER_2D
ANCHORS = M2_ANCHORS


def terminal_diag(env):
    """Terminal ring-fold occupancy and posterior upper-branch mass."""
    X = env.X
    d = (X - torch.tensor([env.mdl.x_star, 0.0], device=X.device)) \
        .norm(dim=-1)
    out = {"fold_prob": float((d < 0.5).double().mean())}
    if env.filter_on:
        r, x = env.cloud()
        out["upper_mass"] = float((r * (x[..., 1] > 0).to(r.dtype))
                                  .sum(dim=1).mean())
    return out


def _add_args(ap):
    ap.add_argument("--m1-reference", default="results_m1/m1_reference.npz",
                    help="M1 kernel reference (u = 0 check at merge)")


def _refs(args, mdl):
    return kernel_refs(args.m1_reference, "M2", mdl, ANCHORS)


SPEC = BenchSpec("M2", LIFT_ORDER_2D, "N", _refs,
                 terminal_diag=terminal_diag, add_args=_add_args)


if __name__ == "__main__":
    rollout_main(SPEC, __doc__)
