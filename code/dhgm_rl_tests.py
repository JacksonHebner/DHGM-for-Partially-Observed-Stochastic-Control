"""Regression checks for the closed-loop evaluation, the RL environment
and training contract, and the RL scoring.

Run from code/ with `python dhgm_rl_tests.py`, or from the repository root:
    OMP_NUM_THREADS=1 python -m unittest discover -s code -p dhgm_rl_tests.py
CPU only; a few seconds.
"""

import dataclasses
import importlib.util
from pathlib import Path
import shlex
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from dhgm_common import Hermite2Lifting, HermiteLifting, Model
from dhgm_compare_rl import ckpt_path, score_condition, score_fingerprint
from dhgm_rl_env import (HERM2_DEG, HERM_P, BeliefRLEnv,
                         hermite2_cloud_features, hermite_cloud_features,
                         make_env, run_episodes)
from dhgm_rl_train import parse_args as rl_train_args
from dhgm_rollout_lib import (all_seed_triples, conditions, gap_fraction,
                              list_parts, load_part, n_steps_for,
                              normalized_cost, paired_diff, sim_model,
                              stream_config, write_part)

torch.set_default_dtype(torch.float64)


class RolloutRegressionTests(unittest.TestCase):
    def test_final_model_metadata_does_not_reuse_last_checkpoint_score(self):
        with tempfile.TemporaryDirectory() as directory:
            tag = "rppo_B2_a0_s0"
            model_dir = Path(directory) / tag
            model_dir.mkdir()
            scored = {"steps": 1000192, "J": 24.3}
            checkpoint = model_dir / "ckpt_001000192.zip"
            checkpoint.touch()
            for endpoint in (1000192, 1024000):
                with self.subTest(endpoint=endpoint):
                    curve = {"records": [scored], "num_timesteps": endpoint}
                    final_path, final_record = ckpt_path(
                        directory, tag, "final", curve)
                    self.assertEqual(Path(final_path),
                                     model_dir / "model_final.zip")
                    self.assertEqual(final_record["steps"], endpoint)
                    self.assertIsNone(final_record["J"])
                    best_path, best_record = ckpt_path(
                        directory, tag, "best", curve)
                    self.assertEqual(Path(best_path), checkpoint)
                    self.assertEqual(best_record, scored)

    def test_tracking_ratio_uses_total_squared_error_in_each_dimension(self):
        for benchmark in ("B2", "M2"):
            with self.subTest(benchmark=benchmark):
                env = make_env(benchmark, 0, "belief", 16, n_steps=10,
                               u_every=5, n_particles=32, herm_p=2,
                               herm2_deg=1)
                _, info = run_episodes(env)
                expected = (info["terminal_track_mse"]
                            / info["terminal_mean_postvar"])
                self.assertAlmostEqual(info["track_ratio"], expected)

    def test_replacing_the_policy_invalidates_cached_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            policy = Path(directory) / "model_final.zip"
            policy.write_bytes(b"policy version A")
            record = {"steps": 100, "J": 2.0}
            curve = {"records": [record], "num_timesteps": 100}
            cfg = {"n_roll": 16, "n_particles": 8, "n_steps": 10,
                   "u_every": 5}
            first = score_fingerprint(policy, record, {}, cfg, curve)
            policy.write_bytes(b"policy version B")
            self.assertNotEqual(first, score_fingerprint(policy, record, {},
                                                         cfg, curve))

    def test_optimal_reference_rejects_changed_prices_and_gains(self):
        for benchmark in ("G2", "G3", "A2", "B2", "M2"):
            original = Model(benchmark=benchmark)
            self.assertIs(sim_model(original, original, "checkpoint",
                                    controlled_reference=True), original)
            for field in ("kappa_u", "g_s12", "gamma", "T"):
                with self.subTest(benchmark=benchmark, field=field):
                    changed = dataclasses.replace(
                        original, **{field: getattr(original, field) + 0.1})
                    with self.assertRaisesRegex(ValueError, field):
                        sim_model(changed, original, "checkpoint",
                                  controlled_reference=True)
                    if field not in ("gamma", "T"):
                        self.assertIs(sim_model(changed, original,
                                                "checkpoint"), changed)

    def test_rl_comparison_rejects_mismatch_before_simulating(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(
                quick=True, n_roll=None, chunk=None, seed=0,
                parts_dir=directory, rollout_parts_dir=directory,
                results_dir=directory, verify_dhgm=False, force=False,
                allow_incomplete=False, fo_dir=directory,
                ckpt_dir={"B2": directory})
            Path(directory, "ckpt_hermite.pt").touch()
            cond = conditions("B2")["mirror"]
            checkpoint_model = Model(benchmark="B2", kappa_u=2.0)
            with patch("dhgm_compare_rl.load_net",
                       return_value=(None, None, checkpoint_model)), \
                    patch("dhgm_compare_rl.BeliefRLEnv") as env:
                with self.assertRaisesRegex(ValueError, "kappa_u"):
                    score_condition("B2", "mirror", cond, ["exact/hermite"],
                                    args, torch.device("cpu"))
                env.assert_not_called()


class StreamAndEstimatorTests(unittest.TestCase):
    def test_seed_triples_are_disjoint(self):
        seeds = [s for t in all_seed_triples() for s in t]
        self.assertEqual(len(seeds), len(set(seeds)))

    def test_step_lengths_are_fixed_in_physical_time(self):
        # G: T = 1 (100 decisions), A: T = 5 (500), B and M: T = 3 (300)
        for bench, T in (("G2", 1.0), ("G3", 1.0), ("B2", 3.0),
                         ("A2", 5.0), ("M2", 3.0)):
            mdl = Model(benchmark=bench)
            self.assertEqual(mdl.T, T)
            cfg = stream_config(mdl)
            self.assertEqual(cfg["n_steps"], round(500 * T))
            self.assertEqual(cfg["n_decisions"], round(100 * T))
            self.assertAlmostEqual(cfg["dt"], 1 / 500)
            env = BeliefRLEnv(mdl, 2, anchor=conditions(bench)["a0"]
                              ["anchor"], obs_mode="raw")
            self.assertEqual(env.n_steps, n_steps_for(mdl))
            self.assertEqual(env.n_blocks, round(100 * T))

    def test_gap_fraction_delta_method(self):
        rng = np.random.default_rng(0)
        n = 4000
        z = rng.normal(size=n)
        c0 = 10 + 2 * z + rng.normal(size=n)
        cfi = 4 + 2 * z + 0.5 * rng.normal(size=n)
        c = 7 + 2 * z + 0.7 * rng.normal(size=n)
        g = gap_fraction(c0, c, cfi)
        self.assertAlmostEqual(g["mean"], (c0 - c).mean()
                               / (c0 - cfi).mean())
        # bootstrap se agrees with the delta method
        boot = []
        for _ in range(400):
            i = rng.integers(0, n, n)
            boot.append((c0[i] - c[i]).mean() / (c0[i] - cfi[i]).mean())
        self.assertLess(abs(np.std(boot) / g["se"] - 1), 0.15)
        nc = normalized_cost(c, c0, cfi)
        self.assertAlmostEqual(nc["mean"], 1 - g["mean"])
        d = paired_diff(c, c0)
        self.assertAlmostEqual(d["mean"], (c - c0).mean())
        self.assertAlmostEqual(d["se"], (c - c0).std(ddof=1) / np.sqrt(n))

    def test_part_files_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            cost = np.arange(5, dtype=np.float64) / 3
            write_part(directory, "B2", "a0", "exact/hermite",
                       {"leg": "exact/hermite", "J": 1.0}, cost)
            row, back = load_part(directory, "B2", "a0", "exact/hermite")
            self.assertEqual(row["leg"], "exact/hermite")
            self.assertTrue(np.array_equal(back, cost))
            self.assertEqual(list_parts(directory, "B2"),
                             {"a0": {"exact/hermite": str(Path(
                                 directory, "b2",
                                 "a0__exact-hermite.json"))}})


class ObservationAndBoxTests(unittest.TestCase):
    def test_hermite_features_match_the_liftings(self):
        self.assertEqual((HERM_P, HERM2_DEG), (40, 19))
        g = torch.Generator().manual_seed(0)
        r = torch.softmax(torch.randn(5, 64, generator=g), dim=1)
        # particles out to |x| ~ 10 (the tails of the collocation measure)
        x = 3.0 * torch.randn(5, 64, generator=g)
        lift = HermiteLifting(p=HERM_P, delta=1.0)
        pr = lift.pairings_torch(r, x, torch.zeros_like(x), "cpu")
        ref = pr["c"] / pr["M0"][:, None]
        got = hermite_cloud_features(r, x, HERM_P, 1.0)
        self.assertEqual(got.shape, (5, 40))
        self.assertLess(float((got - ref).abs().max()), 1e-13)
        x2 = 1.2 * torch.randn(5, 64, 2, generator=g)
        lift2 = Hermite2Lifting(deg=19, delta=1.0)
        mdl = Model(benchmark="M2")
        pr2 = lift2.pairings(r.numpy(), x2.numpy(), np.zeros(x2.shape),
                             mdl=mdl, y=np.zeros(5))
        ref2 = pr2["c"] / pr2["M0"][:, None]
        got2 = hermite2_cloud_features(r, x2, HERM2_DEG + 1, 1.0,
                                       rows=2).numpy()
        self.assertEqual(got2.shape, (5, 210))
        self.assertLess(float(np.abs(got2 - ref2).max()), 1e-13)

    def test_observation_dims_and_scaling(self):
        for bench, q in (("B2", 3), ("A2", 3), ("G2", 5), ("M2", 4)):
            env = make_env(bench, 0, "belief", 4, n_steps=10, u_every=5,
                           n_particles=16)
            obs = env.reset()
            self.assertEqual(obs.shape[1],
                             2 + (210 if bench == "M2" else 40))
            self.assertLessEqual(float(obs[:, 2:].abs().max()), 1.0)
            env = make_env(bench, 0, "raw", 4, n_steps=10, u_every=5)
            self.assertEqual(env.reset().shape[1], 2 + 5 + q)

    def test_sensing_control_box(self):
        for bench in ("A2", "M2"):
            mdl = Model(benchmark=bench)
            lo, hi = mdl.u_bounds()
            k = mdl.unu_index()
            self.assertEqual((lo[k], hi[k]), (0.0, 1.0))
            env = make_env(bench, 0, "raw", 3, n_steps=10, u_every=5)
            env.reset()
            u = torch.tensor([[-2.0] * mdl.n_ctrl(), [2.0] * mdl.n_ctrl(),
                              [0.5] * mdl.n_ctrl()])
            env.step(u)
            self.assertTrue(torch.equal(env.u_prev[:, k],
                                        torch.tensor([0.0, 1.0, 0.5])))
            self.assertTrue(torch.equal(env.u_prev[0, :k],
                                        torch.full((k,), -1.0)))


def _rework_jobs():
    """code/campaign/rework_jobs.py (stdlib only), loaded by path."""
    path = Path(__file__).resolve().parent / "campaign" / "rework_jobs.py"
    spec = importlib.util.spec_from_file_location("rework_jobs", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TrainingContractTests(unittest.TestCase):
    """dhgm_rl_train.py's defaults are the paper's configuration (Table
    tab:appH-config), and the campaign's RL jobs run exactly that."""

    BUDGET = {"G2": 3_000_000, "G3": 3_000_000, "A2": 15_000_000,
              "B2": 9_000_000, "M2": 9_000_000}

    def test_sac_defaults(self):
        for bench, steps in self.BUDGET.items():
            with self.subTest(benchmark=bench):
                a = rl_train_args(["--algo", "sac-belief",
                                   "--benchmark", bench])
                self.assertEqual(a.steps, steps)
                self.assertEqual(a.buffer_size, steps)    # whole budget
                self.assertEqual(
                    (a.lr, a.target_entropy, a.gamma_alg, a.utd,
                     a.batch_size, a.learning_starts, a.width, a.n_env,
                     a.seed, a.herm_p, a.herm2_deg, a.n_particles),
                    (1e-3, "auto", 1.0, 0.125, 4096, 10_000, 256, 256,
                     0, 40, 19, 1024))
                self.assertEqual(round(a.utd * a.n_env), 32)
                self.assertEqual((a.n_evals, a.n_eval), (30, 512))
                self.assertEqual(a.eval_min_per_T * a.T, 2e4 * a.T)

    def test_ppo_defaults(self):
        for bench, steps in self.BUDGET.items():
            with self.subTest(benchmark=bench):
                a = rl_train_args(["--algo", "recppo", "--benchmark", bench])
                self.assertEqual(a.steps, steps)
                self.assertEqual(
                    (a.lr, a.ent_coef, a.gamma_alg, a.n_epochs,
                     a.batch_size, a.gae_lambda, a.clip_range, a.width,
                     a.lstm, a.n_env, a.seed),
                    (3e-4, 0.0, 1.0, 10, 3200, 0.95, 0.2, 256, 256, 256,
                     0))
                # n_steps = one episode per env: 100 T decisions, and the
                # rollout (256 episodes) splits into whole minibatches
                env = make_env(bench, 0, "raw", 2)
                self.assertEqual(env.n_blocks, round(100 * a.T))
                self.assertEqual(env.n_blocks * a.n_env % a.batch_size, 0)

    def test_campaign_jobs_run_the_defaults(self):
        jobs = _rework_jobs().group_rl()
        self.assertEqual(len(jobs), 20)
        seen = set()
        for job in jobs:
            argv = shlex.split(job["cmd"])
            i = next(k for k, t in enumerate(argv)
                     if t.endswith("dhgm_rl_train.py"))
            got = rl_train_args(argv[i + 1:])
            base = rl_train_args(["--algo", got.algo,
                                  "--benchmark", got.benchmark])
            for k in ("lr", "target_entropy", "gamma_alg", "ent_coef",
                      "utd", "batch_size", "buffer_size", "steps",
                      "learning_starts", "width", "lstm", "n_epochs",
                      "herm_p", "herm2_deg", "n_env", "n_evals", "n_eval",
                      "eval_min_per_T", "seed"):
                self.assertEqual(getattr(got, k), getattr(base, k),
                                 (job["id"], k))
            short = {"sac-belief": "sacb", "recppo": "rppo"}[got.algo]
            tag = f"{short}_{got.benchmark}_a{got.anchor}_s0"
            self.assertEqual(got.tag, tag)    # dhgm_compare_rl's naming
            self.assertIn(f"results_rl/curve_{tag}.json", job["outputs"])
            self.assertEqual(job.get("machine"), "morph")
            seen.add(tag)
        self.assertEqual(len(seen), 20)


if __name__ == "__main__":
    unittest.main()
