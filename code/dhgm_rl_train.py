r"""
RL training CLI for the DHGM benchmarks.

Trains one (algorithm, benchmark, training belief, seed) run on the
batched CRN environment of dhgm_rl_env.py with stable-baselines3 /
sb3-contrib:

  recppo      RecurrentPPO (PPO + LSTM) on raw observations (t/T, Y, the
              five whitened increments of the last decision interval, the
              previous applied control)
  sac-belief  SAC on the particle-filter belief: (t/T, Y, the Hermite
              features c_j / c_0, j = 1..40, delta = 1, of the
              --n-particles filter, obs dim 42; M2: the 210 tensor Hermite
              features of total degree <= 19, obs dim 212)

Action spaces are the per-control box Model.u_bounds() (u_nu in [0, 1]).
Episodes have 100 T decisions (Euler step 1/500, a decision every 1/100):
100 on G2/G3 (T = 1), 500 on A2 (T = 5), 300 on B2/M2 (T = 3).  The
physical discount e^{-gamma t} is in the reward; the algorithm discount
--gamma-alg is 1 for both agents, with t/T in the observation.  SAC
trains after every vec step (--n-env transitions) with
gradient_steps = utd * n_env.

Budget: --steps (default --budget-per-T x T = 3e6 T transitions: 3e6 on
G2/G3, 1.5e7 on A2, 9e6 on B2/M2, i.e. 30,000 training episodes on every
benchmark).  At --n-evals (30) log-spaced thresholds from
--eval-min-per-T x T = 2e4 T to the budget (and at the end) the
deterministic policy is scored on the SELECTION stream: --n-eval (512)
episodes with the seeds dhgm_rollout_lib.select_seeds, disjoint from the
training streams (train_seeds, 7e6+) and from the 50,000-episode scoring
streams of the rollouts and dhgm_compare_rl.py.  Each eval appends
{target, steps, wall_s, eval_s, J, se} to <results-dir>/curve_<tag>.json
(atomic writes) and saves a checkpoint; dhgm_compare_rl.py keeps the
checkpoint with the lowest selection J.

The defaults ARE the paper's configuration (Table "tab:appH-config"; no
tuning), so a bare command reproduces a paper run:
  SAC   lr 1e-3, target entropy -q ("auto"), automatic entropy
        coefficient, discount 1, utd 0.125 (32 gradient steps per vec step
        of 256 transitions), batch 4096, replay buffer = the whole budget,
        updates from 1e4 transitions, actor and two critics with two
        hidden layers of width 256;
  PPO   (sb3-contrib RecurrentPPO) lr 3e-4, no entropy bonus, discount 1,
        n_steps = one episode (100 T decisions) per env, 10 epochs,
        minibatch 3200, GAE 0.95, clip 0.2, LSTM 256 (policy and value)
        each followed by one hidden layer of width 256;
  both  256 parallel episodes, seed 0.
SB3 settings not listed are the library defaults.

Checkpoints go to --scratch/<tag>, linked from <results-dir>/<tag>
(dhgm_rl_links.py restores missing links).  --resume-from <model.zip>
continues to the total --steps target, reloading buffer_final.pkl from
the same directory if present (--save-buffer) and appending to the
existing curve.  The curve JSON records the effective args.

Usage (from code/):
  python3 dhgm_rl_train.py --algo sac-belief --benchmark B2 --anchor 0
  python3 dhgm_rl_train.py --algo recppo --benchmark M2 --anchor 1
(tag default <sacb|rppo>_<bench>_a<anchor>_s<seed>, the name
dhgm_compare_rl.py looks for).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from dhgm_common import Model
from dhgm_rl_env import HERM2_DEG, HERM_P, make_env, make_sb3_env
from dhgm_rollout_lib import (N_SELECT, select_seeds, train_anchors,
                              train_seeds as train_stream_seeds)

ALGO_OBS = {"recppo": "raw", "sac-belief": "belief"}
ALGO_SHORT = {"recppo": "rppo", "sac-belief": "sacb"}


def save_curve(curve, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(curve, fh, indent=2)
    os.replace(tmp, path)


def eval_policy(model, core, venv):
    """(J, se) of one lockstep batch of CRN eval episodes under the
    deterministic policy; reseeding makes every call draw identically."""
    core.reseed(core.seeds)
    obs = venv.reset()
    states = None
    starts = np.ones(core.n_env, dtype=bool)
    infos = None
    for _ in range(core.n_blocks):
        acts, states = model.predict(obs, state=states,
                                     episode_start=starts,
                                     deterministic=True)
        obs, _, dones, infos = venv.step(acts)
        starts = dones
    cost = np.array([inf["episode_cost"] for inf in infos])
    return float(cost.mean()), float(cost.std() / np.sqrt(len(cost)))


def make_callback():
    from stable_baselines3.common.callbacks import BaseCallback

    class CurveCallback(BaseCallback):
        """Log-spaced CRN evals + checkpoints, appended to the curve JSON."""

        def __init__(self, eval_core, eval_venv, thresholds, curve,
                     curve_path, ckpt_dir, base_wall=0.0, base_eval=0.0):
            super().__init__(verbose=0)
            self.eval_core, self.eval_venv = eval_core, eval_venv
            self.th = [int(t) for t in thresholds]
            self.curve, self.curve_path = curve, curve_path
            self.ckpt_dir = ckpt_dir
            self.base_wall, self._eval_s = base_wall, base_eval
            self._i, self._t0 = 0, None

        def _on_training_start(self):
            self._t0 = time.perf_counter()
            while self._i < len(self.th) \
                    and self.th[self._i] <= self.model.num_timesteps:
                self._i += 1                 # resume: skip done evals

        def wall(self):
            if self._t0 is None:         # resume already past --steps
                return self.base_wall
            return self.base_wall + time.perf_counter() - self._t0

        def _on_step(self):
            if self._i < len(self.th) \
                    and self.num_timesteps >= self.th[self._i]:
                while self._i < len(self.th) \
                        and self.num_timesteps >= self.th[self._i]:
                    self._i += 1
                self.record(self.th[self._i - 1])
            return True

        def record(self, target):
            t1 = time.perf_counter()
            J, se = eval_policy(self.model, self.eval_core, self.eval_venv)
            self._eval_s += time.perf_counter() - t1
            rec = {"target": int(target), "steps": int(self.num_timesteps),
                   "wall_s": round(self.wall(), 1),
                   "eval_s": round(self._eval_s, 1), "J": J, "se": se}
            self.curve["records"].append(rec)
            save_curve(self.curve, self.curve_path)
            self.model.save(os.path.join(
                self.ckpt_dir, f"ckpt_{self.num_timesteps:09d}"))
            print(f"[eval] steps {self.num_timesteps:>9d}  "
                  f"wall {rec['wall_s']:9.1f}s  J {J:.5f} (se {se:.4f})",
                  flush=True)

    return CurveCallback


# The paper's configuration (Table tab:appH-config): per-algorithm
# defaults of the options that differ between the agents.
ALGO_DEFAULTS = {
    "sac-belief": dict(lr=1e-3, batch_size=4096),
    "recppo": dict(lr=3e-4, batch_size=3200),
}


def build_parser():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", required=True, choices=sorted(ALGO_OBS))
    ap.add_argument("--benchmark", default="B2",
                    choices=["B2", "G3", "A2", "G2", "M2"])
    ap.add_argument("--anchor", type=int, default=0, choices=[0, 1])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None,
                    help="total env-transition target (also with "
                         "--resume-from); default --budget-per-T x T")
    ap.add_argument("--budget-per-T", type=float, default=3e6,
                    help="transitions per unit horizon (3e6: 30,000 "
                         "episodes on every benchmark)")
    ap.add_argument("--tag", default=None,
                    help="run tag (default "
                         "<sacb|rppo>_<bench>_a<anchor>_s<seed>)")
    ap.add_argument("--device", default="cuda:0")
    # agent settings (defaults = the paper's configuration)
    ap.add_argument("--lr", type=float, default=None,
                    help="learning rate (default 1e-3 SAC, 3e-4 recppo)")
    ap.add_argument("--gamma-alg", type=float, default=1.0,
                    help="algorithm discount (1; the physical discount is "
                         "in the reward)")
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--target-entropy", default="auto",
                    help="SAC target entropy ('auto' = -q, q the number "
                         "of controls)")
    ap.add_argument("--ent-coef", type=float, default=0.0,
                    help="recppo entropy bonus (0: none)")
    ap.add_argument("--lstm", type=int, default=256)        # recppo
    ap.add_argument("--utd", type=float, default=0.125,
                    help="SAC gradient updates per env transition")
    ap.add_argument("--batch-size", type=int, default=None,
                    help="default 4096 (SAC) / 3200 (recppo minibatch)")
    ap.add_argument("--n-env", type=int, default=256)
    ap.add_argument("--n-epochs", type=int, default=10)     # recppo
    ap.add_argument("--gae-lambda", type=float, default=0.95)  # recppo
    ap.add_argument("--clip-range", type=float, default=0.2)   # recppo
    ap.add_argument("--buffer-size", type=int, default=None,
                    help="SAC replay size (default: the whole budget)")
    ap.add_argument("--learning-starts", type=int, default=10_000)
    ap.add_argument("--n-particles", type=int, default=1024)
    ap.add_argument("--herm-p", type=int, default=HERM_P,
                    help="1-d Hermite features of the SAC observation "
                         "(40, delta = 1)")
    ap.add_argument("--herm2-deg", type=int, default=HERM2_DEG,
                    help="M2: total degree of the tensor Hermite features "
                         "(19: 210 features, delta = 1)")
    # evaluation / io
    ap.add_argument("--n-eval", type=int, default=N_SELECT)
    ap.add_argument("--n-evals", type=int, default=30)
    ap.add_argument("--eval-min-per-T", type=float, default=20_000,
                    help="first checkpoint at this x T transitions")
    ap.add_argument("--results-dir", default="results_rl")
    ap.add_argument(
        "--scratch",
        default=os.environ.get("DHGM_RL_SCRATCH", "/scratch/hebner/rework_rl"),
    )
    ap.add_argument("--save-buffer", action="store_true",
                    help="pickle the final replay buffer (needed only to "
                         "extend a finished SAC run with --resume-from)")
    ap.add_argument("--relink", action="store_true",
                    help="repoint an existing <results-dir>/<tag> symlink "
                         "that targets another run directory")
    ap.add_argument("--resume-from", default=None,
                    help="model .zip from which to continue training")
    return ap


def parse_args(argv=None):
    """Parsed arguments with the per-algorithm and budget defaults
    resolved (before vars(args) enters the curve JSON)."""
    args = build_parser().parse_args(argv)
    args.T = Model(benchmark=args.benchmark).T
    if args.steps is None:
        args.steps = int(round(args.budget_per_T * args.T))
    for k, v in ALGO_DEFAULTS[args.algo].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    if args.buffer_size is None:
        args.buffer_size = args.steps
    return args


def main():
    args = parse_args()
    T = args.T
    eval_min = int(round(args.eval_min_per_T * T))

    tag = args.tag or (f"{ALGO_SHORT[args.algo]}_{args.benchmark}"
                       f"_a{args.anchor}_s{args.seed}")
    obs_mode = ALGO_OBS[args.algo]
    a_i = args.anchor
    anchors = train_anchors(args.benchmark)
    dev = args.device

    os.makedirs(args.results_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.scratch, tag)
    os.makedirs(ckpt_dir, exist_ok=True)
    link = os.path.join(args.results_dir, tag)
    target = os.path.realpath(ckpt_dir)
    if os.path.islink(link) and os.path.realpath(link) != target:
        if not args.relink:
            raise SystemExit(
                f"{link} points to {os.path.realpath(link)}, not to this "
                f"run's {target}; pass --relink to repoint it (the old "
                f"run directory is kept)")
        os.remove(link)
    elif os.path.lexists(link) and not os.path.islink(link):
        raise SystemExit(f"{link} exists and is not a symlink")
    if not os.path.lexists(link):
        os.symlink(target, link)

    # training streams and the selection stream, disjoint from each other
    # and from the scoring streams
    train_seeds = train_stream_seeds(args.seed, a_i)
    eval_seeds = select_seeds(a_i)
    env_kw = dict(n_particles=args.n_particles, herm_p=args.herm_p,
                  herm2_deg=args.herm2_deg)
    core = make_env(args.benchmark, a_i, obs_mode, args.n_env, device=dev,
                    seeds=train_seeds, **env_kw)
    eval_core = make_env(args.benchmark, a_i, obs_mode, args.n_eval,
                         device=dev, seeds=eval_seeds, **env_kw)
    venv = make_sb3_env(core)
    eval_venv = make_sb3_env(eval_core)

    # SB3 policies are float32 (the adaptor steps the core in float64)
    torch.set_default_dtype(torch.float32)
    import gymnasium
    import stable_baselines3 as sb3
    import sb3_contrib

    common = dict(learning_rate=args.lr, gamma=args.gamma_alg,
                  verbose=0, seed=args.seed, device=dev)
    bs = args.batch_size
    if args.algo == "recppo":
        model = sb3_contrib.RecurrentPPO(
            "MlpLstmPolicy", venv, n_steps=core.n_blocks, batch_size=bs,
            n_epochs=args.n_epochs, ent_coef=args.ent_coef,
            gae_lambda=args.gae_lambda, clip_range=args.clip_range,
            policy_kwargs=dict(lstm_hidden_size=args.lstm,
                               net_arch=dict(pi=[args.width],
                                             vf=[args.width])),
            **common)
    else:
        te = args.target_entropy
        model = sb3.SAC(
            "MlpPolicy", venv, batch_size=bs,
            buffer_size=args.buffer_size,
            learning_starts=args.learning_starts,
            train_freq=(1, "step"),
            gradient_steps=max(1, int(round(args.utd * args.n_env))),
            ent_coef="auto",
            target_entropy="auto" if te == "auto" else float(te),
            policy_kwargs=dict(net_arch=[args.width, args.width]),
            **common)

    curve_path = os.path.join(args.results_dir, f"curve_{tag}.json")
    base_wall = base_eval = 0.0
    if args.resume_from:
        model = type(model).load(args.resume_from, env=venv, device=dev)
        buf = os.path.join(os.path.dirname(args.resume_from),
                           "buffer_final.pkl")
        if hasattr(model, "load_replay_buffer") and os.path.exists(buf):
            model.load_replay_buffer(buf)
            print(f"[resume] replay buffer reloaded: {buf}", flush=True)
        print(f"[resume] {args.resume_from} at {model.num_timesteps} "
              f"steps -> target {args.steps}", flush=True)
    if args.resume_from and os.path.exists(curve_path):
        with open(curve_path) as fh:
            curve = json.load(fh)
        curve["completed"] = False
        if curve["records"]:
            base_wall = curve["records"][-1]["wall_s"]
            base_eval = curve["records"][-1]["eval_s"]
    else:
        curve = {"tag": tag, "argv": sys.argv[1:], "args": vars(args),
                 "benchmark": args.benchmark, "T": T,
                 "n_steps_episode": core.n_steps,
                 "n_decisions": core.n_blocks,
                 "anchor": list(anchors[a_i]), "obs_mode": obs_mode,
                 "obs_dim": core.obs_dim,
                 "ckpt_dir": os.path.realpath(ckpt_dir),
                 "train_seeds": list(train_seeds),
                 "eval_seeds": list(eval_seeds),
                 "eval_stream": "selection",
                 "versions": {"torch": torch.__version__,
                              "gymnasium": gymnasium.__version__,
                              "stable_baselines3": sb3.__version__,
                              "sb3_contrib": sb3_contrib.__version__},
                 "records": [], "completed": False}
    save_curve(curve, curve_path)

    lo = min(eval_min, args.steps)
    th = sorted({int(round(t)) for t in
                 np.geomspace(lo, args.steps, args.n_evals)}
                | {args.steps})
    print(f"[cfg] {tag}: {args.algo} ({obs_mode}, obs dim {core.obs_dim}) "
          f"on {args.benchmark} (T {T}, {core.n_blocks} decisions) "
          f"initial belief {anchors[a_i]} seed {args.seed}, {args.steps} "
          f"transitions, n_env {args.n_env}, device {dev}", flush=True)
    if args.algo == "recppo":
        algo_cfg = (f"ent_coef {args.ent_coef}  n_steps/env {core.n_blocks}  "
                    f"n_epochs {args.n_epochs}  gae {args.gae_lambda}  "
                    f"clip {args.clip_range}  lstm {args.lstm}")
    else:
        q = core.n_ctrl
        algo_cfg = (f"target_entropy {args.target_entropy}"
                    + (f" (= -{q})" if args.target_entropy == "auto" else "")
                    + f"  utd {args.utd} "
                    f"({max(1, int(round(args.utd * args.n_env)))} grad "
                    f"steps / vec step)  buffer {args.buffer_size}  "
                    f"learning_starts {args.learning_starts}  "
                    f"herm_p {args.herm_p}"
                    + (f" herm2_deg {args.herm2_deg}"
                       if args.benchmark == "M2" else ""))
    print(f"[cfg] lr {args.lr}  gamma_alg {args.gamma_alg}  "
          f"width {args.width}  batch {bs}  {algo_cfg}  "
          f"evals {len(th)} from {th[0]}", flush=True)

    cb = make_callback()(eval_core, eval_venv, th, curve, curve_path,
                         ckpt_dir, base_wall=base_wall,
                         base_eval=base_eval)
    # SB3 adds num_timesteps to the target when reset_num_timesteps is
    # False, so pass the remaining budget: --steps is always the total.
    remaining = (args.steps if not args.resume_from
                 else max(0, args.steps - model.num_timesteps))
    if remaining > 0:
        model.learn(total_timesteps=remaining, callback=cb,
                    reset_num_timesteps=not args.resume_from)
    elif not curve["records"]:
        # Resumed at/past --steps with no records: they cannot be
        # reconstructed (a synthesized one would understate wall_s), so
        # refuse before persisting a completed-but-empty curve.
        raise SystemExit(
            f"{tag}: --resume-from {args.resume_from} is already at "
            f"{model.num_timesteps} >= {args.steps} steps but "
            f"{curve_path} carries no evaluation records; restore that "
            f"curve JSON, or delete {ckpt_dir} to retrain from scratch")

    if hasattr(model, "save_replay_buffer") and args.save_buffer:
        model.save_replay_buffer(os.path.join(ckpt_dir, "buffer_final"))
    model.save(os.path.join(ckpt_dir, "model_final"))
    curve["completed"] = True
    curve["num_timesteps"] = int(model.num_timesteps)
    curve["total_wall_s"] = round(cb.wall(), 1)
    assert curve["records"], (tag, "no evaluation records to complete")
    save_curve(curve, curve_path)
    last = curve["records"][-1]
    print(f"[done] {tag}: {model.num_timesteps} steps in "
          f"{curve['total_wall_s']:.0f}s, final J {last['J']:.5f} "
          f"(se {last['se']:.4f}) -> {curve_path}", flush=True)


if __name__ == "__main__":
    main()
