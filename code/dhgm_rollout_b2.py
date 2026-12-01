r"""
Closed-loop particle-filter rollouts for benchmark B2.

Per (initial belief, leg) the physical pair (X, Y) is simulated under the
leg's control, the DHGM legs' belief is tracked by a particle filter that
sees only Y and the model, and the discounted cost is recorded per
episode:

  controls   u = (u_p, u_obs, u_s) in [-1, 1]^3;
  physical   dX = (b_amp mu_b tanh(mu_b X) + g_push u_p) dt + s1 dB
                  + s12(u_s) dW,   b_amp = 1/3, mu_b = 1,
             dY = [tanh(h1 X + h2 Y) + g_obs u_obs] dt + s2 dW;
  filter     the N-particle reference-measure filter (the paper's
             Deployment section) with
             h(x, y) = [tanh(h1 x + h2 y) + g_obs u_obs] / s2,
             driven by the whitened increment dY / s2; systematic
             resampling at ESS < N/2;
  costs      discounted bump_B [X^2 + phi(Y)] + kappa_u |u|^2 plus the
             terminal g, phi(y) = 1 - exp(-y^2 / 2 wy^2);
  legs       u0 (no control; exactly B1), fi (the full-information
             feedback of dhgm_fo_reference on the TRUE state), and the
             DHGM greedy ("exact") and actor policies of every feature
             map (dhgm_rollout_lib.make_controller on the atomic particle
             measure), the control held for 5 Euler steps.

Every leg at an initial belief runs on ONE stream of 50,000 episodes
(dhgm_rollout_lib.STREAM, score_seeds): same X_0, B, W and filter
randomness, so differences are paired per episode.  Euler step 1/500,
decision interval 1/100 (T = 3: 1500 steps, 300 decisions).  The merged
JSON reports raw means J +- sd/sqrt(n), the paired differences vs u0 and
fi, the fraction of the u0-to-fi gap closed (delta-method se), the
filter calibration (terminal tracking ratio, posterior variance) and the
per-control usage; the u0 leg is checked against the B1 kernel value.

Each invocation runs a subset of legs and writes one part file per
(belief, leg) under --parts-dir; --merge combines them (see
dhgm_rollout_lib.rollout_main).

Usage:
  python3 dhgm_rollout_b2.py --device cuda:0                   # all legs
  python3 dhgm_rollout_b2.py --anchors 0 --legs u0,fi,exact/hermite
  python3 dhgm_rollout_b2.py --merge
  python3 dhgm_rollout_b2.py --quick --lifts hermite           # smoke
"""

from __future__ import annotations

import torch

from dhgm_rollout_lib import (BenchSpec, GAUSS_ANCHORS, LIFT_ORDER,
                              kernel_refs, rollout_main)

torch.set_default_dtype(torch.float64)

ANCHORS = GAUSS_ANCHORS                   # (m0, v0); y0 = 0, t0 = 0


def _add_args(ap):
    ap.add_argument("--b1-reference", default="results_b1/b1_reference.npz",
                    help="B1 kernel reference (u = 0 check at merge)")


def _refs(args, mdl):
    return kernel_refs(args.b1_reference, "B2", mdl, ANCHORS)


SPEC = BenchSpec("B2", LIFT_ORDER, "N", _refs, add_args=_add_args)


if __name__ == "__main__":
    rollout_main(SPEC, __doc__)
