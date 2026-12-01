r"""
Closed-loop particle-filter rollouts for benchmark A2.

Per (initial belief, leg) the physical pair (X, Y) is simulated under the
leg's control, the DHGM legs' belief is tracked by a particle filter that
sees only Y and the model, and the discounted cost is recorded per
episode:

  controls   u = (u_p, u_s, u_nu), u_p, u_s in [-1, 1], the sensing
             control u_nu in [0, 1], s(u_nu) = sigma2 (1 - nu_gain u_nu)
             in [1/2, 1] (no u_obs: informationally null under A's x-only
             cost);
  physical   dX = (b_A(X) + g_push u_p) dt + s1 dB + s12(u_s) dW,
                  b_A(x) = mu_a tanh(x) (1 - tanh(x)^2 / c),
             dY = tanh(h1 X + h2 Y) dt + s(u_nu) dW;
  filter     the N-particle reference-measure filter (the paper's
             Deployment section) with
             h_u(x, y) = tanh(h1 x + h2 y) / s(u_nu),
             driven by the self-whitened increment dO = dY / s(u_nu),
             reconstructed from the controller's own applied u_nu;
             systematic resampling at ESS < N/2;
  costs      discounted g(X) + kappa_u (u_p^2 + u_s^2) + kappa_nu u_nu^2
             plus g(X_T), g the asymmetric well bump of bump_cost_derivs
             (left well bump_asym = 3 times deeper);
  legs       u0 (exactly A1), fi (the full-information feedback on the
             TRUE state, u_nu = 0), and the DHGM greedy ("exact") and
             actor policies of every feature map.

Initial beliefs: N(0, 0.25) and 0.5 N(-x_star, MIX_SD^2) +
0.5 N(x_star, MIX_SD^2).  Every leg at a belief runs on ONE stream of
50,000 episodes (dhgm_rollout_lib.STREAM, score_seeds).  Euler step
1/500, decision interval 1/100 (T = 5: 2500 steps, 500 decisions).  Per
leg, besides the dhgm_rollout_lib statistics: commit_prob, commit_left,
commit_right (P(X_T within 0.5 of a well)), right_mass (terminal
posterior mass on x > 0, filter legs) and the per-control usage
(u_abs_mean, u_mean and its half-horizon means; u_nu is the last
channel).  The u0 leg is checked against the A1 kernel value.

Usage:
  python3 dhgm_rollout_a2.py --device cuda:0                   # all legs
  python3 dhgm_rollout_a2.py --anchors 1 --legs actor --lifts hermite,hell
  python3 dhgm_rollout_a2.py --merge
  python3 dhgm_rollout_a2.py --quick --lifts hermite           # smoke
"""

from __future__ import annotations

import torch

from dhgm_rollout_lib import (A2_ANCHORS, BenchSpec, LIFT_ORDER,
                              kernel_refs, rollout_main)

torch.set_default_dtype(torch.float64)

ANCHORS = A2_ANCHORS


def terminal_diag(env):
    """Terminal well commitment and posterior right-well mass."""
    X, xs = env.X, env.mdl.x_star
    left = float(((X + xs).abs() < 0.5).double().mean())
    right = float(((X - xs).abs() < 0.5).double().mean())
    out = {"commit_prob": left + right, "commit_left": left,
           "commit_right": right}
    if env.filter_on:
        r, x = env.cloud()
        out["right_mass"] = float((r * (x > 0).to(r.dtype)).sum(dim=1)
                                  .mean())
    return out


def _add_args(ap):
    ap.add_argument("--a1-reference", default="results_a1/a1_reference.npz",
                    help="A1 kernel reference (u = 0 check at merge)")


def _refs(args, mdl):
    return kernel_refs(args.a1_reference, "A2", mdl, ANCHORS)


SPEC = BenchSpec("A2", LIFT_ORDER, "N", _refs, terminal_diag=terminal_diag,
                 add_args=_add_args)


if __name__ == "__main__":
    rollout_main(SPEC, __doc__)
