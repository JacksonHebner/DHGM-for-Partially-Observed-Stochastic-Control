r"""
CRN-paired scoring of the LTY baseline (dhgm_lty_train.py runs) against
DHGM, with LTY's own metric and diagnostics, written to
results_lty/compare_lty.json for the table generators in paper/.

The policy of a run is its KEPT checkpoint, the snapshot with the lowest
cost on the 512-episode selection stream (dhgm_lty_curve.py,
results_lty/curve_lty_<B>_a<i>.json), as for the RL runs; the closed-loop
legs of the kept checkpoints at every condition, transfer beliefs
included, and of the final iterates are also scored by dhgm_compare_rl.py
(legs lty_a<i>, lty_a<i>_final), which is what the paper's tables read.

At each training belief a of a benchmark (the conditions "a0", "a1" of
dhgm_rollout_lib) the legs are scored on the rollout scoring stream
score_seeds(a) (50,000 episodes, 1024-particle filter, Euler 1/500, a
decision every 0.01), so they pair episode by episode with the rollout
parts of DHGM, u = 0 and full information and with the RL legs:

  crn       the u = 0 leg recomputed here must equal the rollout part
            bitwise, else the run aborts (--verify-dhgm also recomputes the
            DHGM greedy leg exact/<lift> and requires bitwise identity);
  lty       the LTY policy through the deployment filter (BeliefRLEnv
            obs_mode="filter"), the filter's normalized weights r entering
            as L = N r;
  particle  LTY's own metric: the particle-problem objective of the policy
            by a fresh particle Monte Carlo under Q (100,000 systems x 1024
            particles, LTY's N_MC), with the ESS/N of the never-resampled
            weights and the control use under Q; u = 0 on 20,000 systems;
diagnostics (post hoc):
  zero      the observation-side control (u_nu on A2/M2, u_obs on B2)
            forced to 0: deployed (paired with lty) and in the policy's own
            particle objective (paired, 20,000 systems);
  scale     the particle objective with the policy fed N w^k instead of the
            raw L^k (paired, 20,000 systems);
  mass      deployment on the filter's tracked unnormalized mass,
            L = c0 N r (dhgm_lty.MassTrackEnv).

Parts: run_state/compare_lty_parts/<bench>/a<i>__<leg>.{json,npz};
--merge combines them with results_lty/train_*.json and memory.json into
results_lty/compare_lty.json (schema "compare-lty-v1"):

  benchmarks.<B>: {control_names, dhgm_lift, conditions.<a0|a1>: {
      anchor, seeds, stream,
      legs.lty: J, se, n, dJ_vs_greedy, dJ_vs_u0, dJ_vs_fi, norm_cost,
                frac_closed, dJ_vs_rl {sacb, rppo}, usage, box, wall_s,
                peak_mem_gb, track_ratio, ckpt, ckpt_sha256,
      particle: {J, se, n_sys, N, ess_at_T, ess_by_decision, usage_Q,
                 u0 {J, se, n_sys}, wall_s},
      train: {wall_s, train_s, epochs, s_per_epoch_median, peak_mem_gb,
              n_dec, n_params, valid_J_at, ckpt_sha256 (final iterate)},
      kept: {epoch, J_select, se_select, ckpt, ckpt_sha256},
      crn_identity, diagnostics {zero, scale, mass}}}
  memory: results_lty/memory.json;  method: the configuration.
Paired statistics as in dhgm_rollout_lib (raw means, ddof 1).

    python dhgm_compare_lty.py --benchmarks G3 --legs crn,lty,particle
    python dhgm_compare_lty.py --benchmarks B2 --legs zero,scale,mass
    python dhgm_compare_lty.py --merge
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

import dhgm_lty as ld
from dhgm_common import COST_REGIME, Model, load_net
from dhgm_rl_env import BeliefRLEnv, run_episodes  # noqa: F401
from dhgm_rollout_lib import (CONTROL_NAMES, DEFAULT_CHUNK, STREAM,
                              anchor_label, chunk_controller, device_info,
                              file_sha256, gap_fraction, leg_stats,
                              load_part, make_controller, normalized_cost,
                              paired_diff, progress_hook, run_leg,
                              score_seeds, sim_model, stream_config,
                              train_anchors, write_part)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results_lty")
PARTS = os.path.join(HERE, "run_state", "compare_lty_parts")
ROLLOUT_PARTS = os.path.join(HERE, "run_state", "rollout_parts")
RL_PARTS = os.path.join(HERE, "run_state", "compare_rl_parts")
LEGS = ("crn", "lty", "particle", "zero", "scale", "mass")
N_MC = 100_000                 # LTY's N_MC for the particle objective
N_MC_SMALL = 20_000            # u = 0 and the paired diagnostics
MC_CHUNK = 2000

METHOD = {
    "algorithm": "LTY arXiv:2606.09055, Algorithm 1 (direct approach, Adam)",
    "particles_N": 1024, "weights": "log-Euler, no resampling",
    "policy": "one DeepSets network per decision (every 0.01): "
              "Phi1 R^{n+2}->32->32->10, Phi2 10->32->32->q, tanh, "
              "Xavier-uniform, zero biases; input (X^k, Y, L^k); "
              "output clipped to the box",
    "loss": "particle-problem objective (LTY (2.16)), discount 0.1",
    "optimizer": "Adam lr 1e-3, batch M = 128, K = 3000 epochs, "
                 "pathwise gradients through the Euler simulation",
    "selection": "kept checkpoint = lowest cost on the 512-episode "
                 "selection stream among 30 snapshots at epochs spaced "
                 "logarithmically from 20 to 3000 (as the RL runs); the "
                 "final iterate is scored too (dhgm_compare_rl.py)",
    "euler_dt": 1.0 / 500, "decision_every": 0.01, "dtype": "float64",
    "deployment": "1024-particle filter of the rollout streams, L = N r",
    "seeds": "dhgm_lty seed registry (_sid), one seed per belief",
    "preregistration": "lty_direct_baseline/PREREGISTRATION.md"}


def dhgm_lift(bench):
    return "hermite2" if bench == "M2" else "hermite"


def kept(bench, a_i):
    """Kept checkpoint of a run: the curve's record of it."""
    cp = os.path.join(RESULTS, f"curve_lty_{bench}_a{a_i}.json")
    if not os.path.exists(cp):
        raise SystemExit(f"no curve {cp} (dhgm_lty_curve.py)")
    with open(cp) as fh:
        c = json.load(fh)
    return c["kept"]


def ckpt_path(bench, a_i):
    path = os.path.join(HERE, kept(bench, a_i)["ckpt"])
    if file_sha256(path) != kept(bench, a_i)["ckpt_sha256"]:
        raise SystemExit(f"{path} is not the kept checkpoint")
    return path


class BoxUse:
    """Fractions of decisions at the lower / upper box face per control,
    plus mean u and |u| (fed every controller chunk)."""

    def __init__(self, lo, hi, dev):
        self.lo = torch.as_tensor(lo, device=dev)
        self.hi = torch.as_tensor(hi, device=dev)
        self.s = torch.zeros(4, len(lo), dtype=torch.float64, device=dev)
        self.n = 0

    def __call__(self, i, u):
        u = u.detach().to(torch.float64)
        self.s[0] += u.sum(0)
        self.s[1] += u.abs().sum(0)
        self.s[2] += (u <= self.lo + 1e-12).sum(0)
        self.s[3] += (u >= self.hi - 1e-12).sum(0)
        self.n += u.shape[0]

    def report(self):
        a = (self.s / max(self.n, 1)).cpu().numpy()
        return {"u_mean": a[0].tolist(), "u_abs_mean": a[1].tolist(),
                "frac_at_lo": a[2].tolist(), "frac_at_hi": a[3].tolist(),
                "n_decisions": int(self.n)}


def particle_mc(prob, policy, n_sys, N, seed, usage=None, ess=True):
    """Per-system particle objective (and per-decision ESS/N) of a policy,
    chunks of MC_CHUNK systems from one generator."""
    g = ld.cuda_gen(seed, prob.dev)
    vals, E = [], []
    with torch.no_grad():
        for s in range(0, n_sys, MC_CHUNK):
            m = min(MC_CHUNK, n_sys - s)
            eo = [] if ess else None
            vals.append(prob.objective(policy, m, N, g, ess_out=eo,
                                       u_hook=usage).cpu())
            if ess:
                E.append(torch.stack(eo).float().cpu())
    v = torch.cat(vals).double().numpy()
    if not ess:
        return v, None
    E = torch.cat(E, dim=1).numpy()
    t = np.arange(E.shape[0]) * ld.U_EVERY * prob.dt
    rep = {"t": t.tolist(), "mean": E.mean(1).tolist(),
           "q05": np.quantile(E, 0.05, axis=1).tolist(),
           "min": E.min(1).tolist(),
           "at_T": {"mean": float(E[-1].mean()),
                    "q05": float(np.quantile(E[-1], 0.05)),
                    "q01": float(np.quantile(E[-1], 0.01)),
                    "min": float(E[-1].min()),
                    "frac_below_half": float((E[-1] < 0.5).mean())}}
    return v, rep


def mstats(v):
    return {"J": float(v.mean()), "se": float(v.std(ddof=1)
                                              / np.sqrt(len(v))),
            "n_sys": int(len(v))}


def score_condition(bench, a_i, legs, args, dev):
    md = Model(benchmark=bench)
    cfg = stream_config(md, STREAM)
    cfg["chunk"] = DEFAULT_CHUNK[bench]
    anc = train_anchors(bench)[a_i]
    seeds = score_seeds(a_i)
    cond = f"a{a_i}"
    lf = dhgm_lift(bench)
    env_kw = dict(n_steps=cfg["n_steps"], u_every=cfg["u_every"],
                  n_particles=cfg["n_particles"], device=dev, seeds=seeds)
    base = {"benchmark": bench, "cond": cond, "anchor_index": a_i,
            "anchor": anchor_label(anc), "seeds": list(seeds),
            "config": cfg, "cost_regime": COST_REGIME, **device_info(dev)}
    r_u0, c_u0 = load_part(ROLLOUT_PARTS, bench, cond, "u0")
    r_g, c_g = load_part(ROLLOUT_PARTS, bench, cond, f"exact/{lf}")
    for nm, r in (("u0", r_u0), (f"exact/{lf}", r_g)):
        if r is None:
            raise SystemExit(f"{bench} {cond}: no rollout part {nm}")
        for k in ("n_roll", "n_particles", "n_steps", "u_every", "chunk"):
            if r["config"][k] != cfg[k]:
                raise SystemExit(f"{bench} {cond} {nm}: stream {k} "
                                 f"{r['config'][k]} != {cfg[k]}")
        if list(r["seeds"]) != list(seeds):
            raise SystemExit(f"{bench} {cond} {nm}: seeds {r['seeds']}")
    cp = ckpt_path(bench, a_i)
    need_policy = any(lg != "crn" for lg in legs)
    if need_policy and not os.path.exists(cp):
        raise SystemExit(f"no LTY checkpoint {cp} (dhgm_lty_train.py)")
    policy = ld.load_policy(cp, dev)[0] if need_policy else None
    prov = ({"ckpt": os.path.relpath(cp, HERE),
             "ckpt_sha256": file_sha256(cp)} if need_policy else {})
    lo, hi = md.u_bounds()
    print(f"[{bench} {cond}] legs {legs}", flush=True)

    def done(leg, row, cost=None):
        row = dict(base, leg=leg, **prov, **row)
        if cost is None:
            cost = np.zeros(1)
        write_part(PARTS, bench, cond, leg, row, cost)

    if "crn" in legs:
        env = BeliefRLEnv(md, cfg["n_roll"], anchor=anc, obs_mode="raw",
                          **env_kw)
        cost0, _, wall0, _ = run_leg(env)
        same = bool(np.array_equal(cost0, c_u0))
        crn = {"u0": {"bitwise": same,
                      "max_abs_diff": float(np.abs(cost0 - c_u0).max()),
                      "J_part": r_u0["J"], "wall_s": wall0}}
        print(f"  [crn] u0 vs rollout part: "
              f"{'bitwise PASS' if same else '** FAIL **'}", flush=True)
        if not same:
            raise SystemExit(f"{bench} {cond}: u0 costs differ from the "
                             "rollout stream")
        del env
        if args.verify_dhgm:
            gpath = os.path.join(HERE, r_g["ckpt"])
            if file_sha256(gpath) != r_g["ckpt_sha256"]:
                raise SystemExit(f"{gpath} changed since its rollout part")
            lift, net, mdl_ck = load_net(gpath, dev)
            mdl_sim = sim_model(mdl_ck, md, r_g["ckpt"],
                                controlled_reference=bench in ("G2", "G3"))
            inner = make_controller(lift, net, mdl_ck, "exact", dev)
            env = BeliefRLEnv(mdl_sim, cfg["n_roll"], anchor=anc,
                              obs_mode="filter", **env_kw)
            cg, _, wg, _ = run_leg(env, controller=chunk_controller(
                inner, cfg["chunk"]),
                block_hook=progress_hook(f"{cond} verify exact/{lf}"))
            same = bool(np.array_equal(cg, c_g))
            crn[f"exact/{lf}"] = {"bitwise": same,
                                  "max_abs_diff": float(np.abs(cg - c_g)
                                                        .max()),
                                  "J_part": r_g["J"], "wall_s": wg}
            print(f"  [crn] exact/{lf} recomputed: "
                  f"{'bitwise PASS' if same else '** FAIL **'}", flush=True)
            del env, net, lift
            if not same:
                raise SystemExit("DHGM greedy leg not reproduced bitwise")
        old, _ = load_part(PARTS, bench, cond, "crn")
        if old is not None:            # keep checks that were not redone
            crn = {**old.get("crn", {}), **crn}
        done("crn", {"crn": crn})

    if "lty" in legs:
        box = BoxUse(lo, hi, dev)
        ctrl = chunk_controller(ld.deploy_controller(policy, record=box),
                                cfg["chunk"])
        env = BeliefRLEnv(md, cfg["n_roll"], anchor=anc, obs_mode="filter",
                          **env_kw)
        cost, info, wall, peak = run_leg(
            env, controller=ctrl, block_hook=progress_hook(f"{cond} lty"))
        row = leg_stats(cost)
        row.update({k: v for k, v in info.items()
                    if k in ("usage", "track_ratio", "terminal_mean_postvar",
                             "terminal_track_mse")})
        row.update(box=box.report(), wall_s=wall, peak_mem_gb=peak)
        done("lty", row, cost)
        print(f"  [lty] J {row['J']:.5f} (se {row['se']:.5f})  dJ vs greedy "
              f"{paired_diff(cost, c_g)['mean']:+.5f}  wall {wall:.0f}s",
              flush=True)
        del env

    prob = None
    if any(lg in legs for lg in ("particle", "zero", "scale")):
        prob = ld.ParticleProblem(bench, a_i, device=dev)

    if "particle" in legs:
        torch.cuda.reset_peak_memory_stats(dev)
        rows = {}
        for nm, pol, n, seed in (
                ("lty", policy, N_MC, ld.eval_seed(bench, a_i)),
                ("u0", ld.FixedControl(md, np.zeros(md.n_ctrl()),
                                       device=dev),
                 N_MC_SMALL, ld.eval_seed(bench, a_i) + 1)):
            usage = BoxUse(lo, hi, dev)
            ld.sync(dev)
            t0 = ld.now()
            v, ess = particle_mc(prob, pol, n, 1024, seed, usage)
            ld.sync(dev)
            rows[nm] = {**mstats(v), "seed": seed, "ess": ess,
                        "usage_Q": usage.report(),
                        "wall_s": round(ld.now() - t0, 1)}
            print(f"  [particle {nm}] {v.mean():.5f} +- "
                  f"{rows[nm]['se']:.5f}  ESS/N at T "
                  f"{ess['at_T']['mean']:.3f}", flush=True)
        done("particle", {"N": 1024, **rows,
                          "peak_mem_gb": round(torch.cuda
                                               .max_memory_allocated(dev)
                                               / 2 ** 30, 2)})

    if "zero" in legs:
        k = ld.zero_channel(md)
        if k is None:
            print("  [zero] no observation-side control on this benchmark "
                  "-- skipped", flush=True)
        else:
            zc = ld.ZeroControl(policy, k)
            env = BeliefRLEnv(md, cfg["n_roll"], anchor=anc,
                              obs_mode="filter", **env_kw)
            cz, info, wall, _ = run_leg(env, controller=chunk_controller(
                ld.deploy_controller(zc), cfg["chunk"]),
                block_hook=progress_hook(f"{cond} zero"))
            seed = ld.eval_seed(bench, a_i) + 11
            v0 = particle_mc(prob, policy, N_MC_SMALL, 1024, seed,
                             ess=False)[0]
            v1 = particle_mc(prob, zc, N_MC_SMALL, 1024, seed, ess=False)[0]
            d = v1 - v0
            done("zero", {"control": CONTROL_NAMES[bench][k], "index": k,
                          **leg_stats(cz), "usage": info["usage"],
                          "wall_s": wall,
                          "particle_lty": mstats(v0),
                          "particle_zero": mstats(v1),
                          "particle_zero_minus_lty": {
                              "mean": float(d.mean()),
                              "se": float(d.std(ddof=1)
                                          / np.sqrt(len(d)))}}, cz)
            print(f"  [zero {CONTROL_NAMES[bench][k]}] J {cz.mean():.5f}  "
                  f"own objective {d.mean():+.5f}", flush=True)
            del env

    if "scale" in legs:
        seed = ld.eval_seed(bench, a_i) + 7
        v0 = particle_mc(prob, policy, N_MC_SMALL, 1024, seed, ess=False)[0]
        v1 = particle_mc(prob, ld.NormalizedFeed(policy), N_MC_SMALL, 1024,
                         seed, ess=False)[0]
        d = v1 - v0
        done("scale", {"particle_raw_L": mstats(v0),
                       "particle_normalized": mstats(v1),
                       "normalized_minus_raw": {
                           "mean": float(d.mean()),
                           "se": float(d.std(ddof=1) / np.sqrt(len(d)))}})
        print(f"  [scale] normalized - raw {d.mean():+.5f}", flush=True)

    if "mass" in legs:
        env = ld.mass_track_env(md, cfg["n_roll"], anchor=anc,
                                obs_mode="filter", **env_kw)
        ctrl = ld.mass_controller(policy, env, cfg["chunk"])
        cm, info, wall, _ = run_leg(env, controller=ctrl,
                                    block_hook=progress_hook(f"{cond} mass"))
        done("mass", {**leg_stats(cm), "usage": info["usage"],
                      "wall_s": wall,
                      "logc0_by_decision": ctrl.stats[::10],
                      "logc0_at_last_decision": ctrl.stats[-1]}, cm)
        print(f"  [mass] J {cm.mean():.5f}", flush=True)
        del env
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def merge(args):
    out = {"schema": "compare-lty-v1", "cost_regime": COST_REGIME,
           "method": METHOD, "benchmarks": {}}
    mp = os.path.join(RESULTS, "memory.json")
    if os.path.exists(mp):
        with open(mp) as fh:
            out["memory"] = json.load(fh)
    missing = []
    for bench in ld.BENCHMARKS:
        lf = dhgm_lift(bench)
        bo = {"control_names": list(CONTROL_NAMES[bench]),
              "dhgm_lift": lf, "conditions": {}}
        for a_i in (0, 1):
            cond = f"a{a_i}"
            r_lty, c = load_part(PARTS, bench, cond, "lty")
            if r_lty is None:
                missing.append(f"{bench}/{cond}/lty")
                continue
            sha = kept(bench, a_i)["ckpt_sha256"]
            for lg in ("lty", "particle", "zero", "scale", "mass"):
                r, _ = load_part(PARTS, bench, cond, lg)
                if r is not None and r.get("ckpt_sha256") != sha:
                    raise SystemExit(f"{bench} {cond}: part {lg} was scored "
                                     "for another checkpoint than the kept "
                                     "one; rescore it")
            _, c_u0 = load_part(ROLLOUT_PARTS, bench, cond, "u0")
            _, c_fi = load_part(ROLLOUT_PARTS, bench, cond, "fi")
            r_g, c_g = load_part(ROLLOUT_PARTS, bench, cond, f"exact/{lf}")
            leg = {k: v for k, v in r_lty.items()
                   if k not in ("benchmark", "cond", "anchor_index",
                                "anchor", "seeds", "config", "cost_regime",
                                "leg", "device", "torch")}
            leg["dJ_vs_greedy"] = paired_diff(c, c_g)
            leg["dJ_vs_u0"] = paired_diff(c, c_u0)
            if c_fi is not None:
                leg["dJ_vs_fi"] = paired_diff(c, c_fi)
                leg["norm_cost"] = normalized_cost(c, c_u0, c_fi)
                leg["frac_closed"] = gap_fraction(c_u0, c, c_fi)
            rl = {}
            for algo in ("sacb", "rppo"):
                _, c_rl = load_part(RL_PARTS, bench, cond, f"{algo}_a{a_i}")
                if c_rl is not None:
                    rl[algo] = paired_diff(c, c_rl)
            if rl:
                leg["dJ_vs_rl"] = rl
            cd = {"anchor": r_lty["anchor"], "seeds": r_lty["seeds"],
                  "stream": r_lty["config"], "legs": {"lty": leg},
                  "greedy": {"leg": f"exact/{lf}", "J": r_g["J"],
                             "se": r_g["se"],
                             "ckpt_sha256": r_g["ckpt_sha256"]}}
            rp, _ = load_part(PARTS, bench, cond, "particle")
            if rp is not None:
                cd["particle"] = {
                    "J": rp["lty"]["J"], "se": rp["lty"]["se"],
                    "n_sys": rp["lty"]["n_sys"], "N": rp["N"],
                    "ess_at_T": rp["lty"]["ess"]["at_T"],
                    "ess_by_decision": {k: rp["lty"]["ess"][k]
                                        for k in ("t", "mean", "q05",
                                                  "min")},
                    "usage_Q": rp["lty"]["usage_Q"],
                    "u0": {k: rp["u0"][k] for k in ("J", "se", "n_sys")},
                    "u0_ess_at_T": rp["u0"]["ess"]["at_T"],
                    "wall_s": rp["lty"]["wall_s"] + rp["u0"]["wall_s"]}
            else:
                missing.append(f"{bench}/{cond}/particle")
            tp = os.path.join(RESULTS, f"train_{bench}_a{a_i}.json")
            if os.path.exists(tp):
                with open(tp) as fh:
                    t = json.load(fh)
                v = {x["epoch"]: x["J"] for x in t["valid"]}
                cd["train"] = {
                    "wall_s": t["train_wall_s"],
                    "train_s": t["train_wall_s"] - sum(x["wall_s"]
                                                       for x in t["valid"]),
                    "epochs": t["epochs"],
                    "s_per_epoch_median": float(np.median(t["epoch_s"])),
                    "peak_mem_gb": t["peak_mem_gb"], "n_dec": t["n_dec"],
                    "n_params": t["n_params"], "device": t["device"],
                    "valid_J_at": {str(e): v[e] for e in sorted(v)},
                    "ckpt_sha256": t.get("ckpt_sha256")}
                kp = kept(bench, a_i)
                if kp["ckpt_sha256"] != leg.get("ckpt_sha256"):
                    raise SystemExit(f"{bench} {cond}: the scored "
                                     "checkpoint is not the kept one")
                cd["kept"] = {"epoch": kp["epoch"], "J_select": kp["J"],
                              "se_select": kp["se"], "ckpt": kp["ckpt"],
                              "ckpt_sha256": kp["ckpt_sha256"]}
            else:
                missing.append(f"{bench}/{cond}/train")
            rc, _ = load_part(PARTS, bench, cond, "crn")
            if rc is not None:
                cd["crn_identity"] = rc["crn"]
            else:
                missing.append(f"{bench}/{cond}/crn")
            dg = {}
            rz, cz = load_part(PARTS, bench, cond, "zero")
            if rz is not None:
                dg["zero"] = {"control": rz["control"],
                              "J": rz["J"], "se": rz["se"],
                              "dJ_vs_lty": paired_diff(cz, c),
                              "dJ_vs_greedy": paired_diff(cz, c_g),
                              "particle_zero_minus_lty":
                                  rz["particle_zero_minus_lty"]}
            rs, _ = load_part(PARTS, bench, cond, "scale")
            if rs is not None:
                dg["scale"] = {"normalized_minus_raw":
                               rs["normalized_minus_raw"]}
            rm, cm = load_part(PARTS, bench, cond, "mass")
            if rm is not None:
                dg["mass"] = {"J": rm["J"], "se": rm["se"],
                              "dJ_vs_lty": paired_diff(cm, c),
                              "dJ_vs_greedy": paired_diff(cm, c_g),
                              "logc0_at_last_decision":
                                  rm["logc0_at_last_decision"]}
            if dg:
                dg["note"] = ("post-hoc diagnostics, not pre-registered "
                              "(lty_direct_baseline/REPORT.md Sec. 8)")
                cd["diagnostics"] = dg
            bo["conditions"][cond] = cd
        out["benchmarks"][bench] = bo
    out["missing"] = missing
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "compare_lty.json")
    with open(path + ".tmp", "w") as fh:
        json.dump(out, fh, indent=1)
    os.replace(path + ".tmp", path)
    print(f"wrote {path}; missing: {missing or 'none'}", flush=True)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmarks", default=",".join(ld.BENCHMARKS))
    ap.add_argument("--anchors", default="0,1")
    ap.add_argument("--legs", default="crn,lty,particle",
                    help="comma list of " + ", ".join(LEGS)
                         + " (default: the pre-registered legs)")
    ap.add_argument("--verify-dhgm", action="store_true",
                    help="with crn: recompute the DHGM greedy leg too")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    if args.merge:
        return merge(args)
    legs = [s for s in args.legs.split(",") if s]
    bad = [s for s in legs if s not in LEGS]
    if bad:
        raise SystemExit(f"unknown legs {bad}; legs are {LEGS}")
    dev = torch.device(args.device)
    for bench in args.benchmarks.split(","):
        for a_i in [int(a) for a in args.anchors.split(",") if a != ""]:
            score_condition(bench, a_i, legs, args, dev)


if __name__ == "__main__":
    main()
