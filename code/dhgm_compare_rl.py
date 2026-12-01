r"""
Final CRN-paired scoring of the RL baselines against DHGM, written to
results_rl/compare_rl.json for the table and figure generators in paper/.

Conditions (dhgm_rollout_lib.conditions): per benchmark the two training
beliefs "a0", "a1" and the transfer beliefs (G2, G3, B2: "mirror"
N(-1.5, 0.25); A2: "well" N(-1, 0.0625); M2: "branchplus"
N((0, 1), 0.0625 I), "branchminus" N((0, -1), 0.0625 I)).  Each
condition has ONE stream of 50,000 episodes (dhgm_rollout_lib.STREAM);
every leg at the condition runs on it, so all differences are paired
per episode:

  u0              no control
  fi              the full-information feedback on the TRUE state
                  (dhgm_fo_reference)
  exact/<lift>    the DHGM greedy policy of the Hermite network
                  (hermite2 on M2)
  actor/<lift>    the DHGM actor of the Hermite actor--critic network
  sacb_a0, sacb_a1, rppo_a0, rppo_a1
                  belief SAC / recurrent PPO trained at training belief
                  0 or 1 (seed --seed, default 0), checkpoint = lowest
                  cost on the 512-episode SELECTION stream of its curve
                  (dhgm_rl_train.py), disjoint from every scoring stream
  sacb_a<i>_final, rppo_a<i>_final
                  the final iterates (model_final.zip) of the runs
                  trained at belief i, scored at belief i only
  lty_a0, lty_a1  the LTY direct particle method (dhgm_lty_train.py)
                  trained at belief 0 or 1, checkpoint = lowest cost on the
                  same SELECTION stream (dhgm_lty_curve.py), deployed
                  through the 1024-particle filter (L = N r)
  lty_a<i>_final  its final iterate (results_lty/ckpt_<B>_a<i>.pt), at
                  belief i only

At the training beliefs the scoring stream IS the rollout stream of
dhgm_rollout_<bench>.py: the u0 leg is recomputed and must equal the
rollout part's per-episode costs bitwise (the CRN identity check,
recorded under crn_identity), and the fi and DHGM legs are taken from
the rollout parts (--verify-dhgm recomputes the greedy leg and checks it
bitwise too).  At the transfer beliefs every leg is computed here, with
the rollout drivers' controller chunk (the DHGM legs' last-ulp
reproducibility depends on it).

Each invocation scores a subset (--benchmarks, --conditions, --legs) and
writes one part file per (condition, leg) under --parts-dir; --merge
combines them into --out with the paired statistics: dJ vs u0, fi and
the DHGM greedy leg, the normalized cost (J - J_FI)/(J0 - J_FI) and the
gap fraction with delta-method se, and the per-control usage (mean |u|)
and terminal posterior variance of every leg.

Usage:
  python3 dhgm_compare_rl.py --benchmarks B2 --device cuda:0   # all legs
  python3 dhgm_compare_rl.py --benchmarks M2 --conditions branchplus
  python3 dhgm_compare_rl.py --merge
  python3 dhgm_compare_rl.py --quick --benchmarks B2           # smoke
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from dhgm_common import COST_REGIME, Model, load_net
from dhgm_rl_env import BeliefRLEnv
from dhgm_rl_links import DEFAULT_SCRATCH, restore_links
from dhgm_rollout_lib import (CONTROL_NAMES, DEFAULT_CHUNK, QUICK_STREAM,
                              STREAM, anchor_label, chunk_controller,
                              conditions, device_info, fi_state_controller,
                              file_sha256, gap_fraction, leg_stats,
                              list_parts, load_part, make_controller,
                              normalized_cost, paired_diff, progress_hook,
                              run_leg,
                              sim_model, stream_config, write_part)

torch.set_default_dtype(torch.float64)

ALGO_OBS = {"sacb": "belief", "rppo": "raw"}
LTY_DIR = "results_lty"
BENCHMARKS = ("G2", "G3", "A2", "B2", "M2")


def dhgm_lift(bench):
    return "hermite2" if bench == "M2" else "hermite"


@contextlib.contextmanager
def default_dtype(dt):
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dt)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


def load_curve(results_dir, tag):
    with open(os.path.join(results_dir, f"curve_{tag}.json")) as fh:
        return json.load(fh)


def ckpt_path(results_dir, tag, select, curve):
    """(path, record) of the frozen policy: 'best' -> the argmin-J
    record's checkpoint of the selection-stream evals; 'final' ->
    model_final.zip with its completed step count and no selection J
    (its weights can differ from the last evaluated checkpoint)."""
    if select == "final":
        return os.path.join(results_dir, tag, "model_final.zip"), \
            {"steps": curve["num_timesteps"], "J": None}
    rec = min(curve["records"], key=lambda r: r["J"])
    path = os.path.join(results_dir, tag, f"ckpt_{rec['steps']:09d}.zip")
    if not os.path.exists(path):              # tolerate off-by-one resumes
        cands = glob.glob(os.path.join(results_dir, tag, "ckpt_*.zip"))
        steps = {int(os.path.basename(c)[5:-4]): c for c in cands}
        path = steps[min(steps, key=lambda s: abs(s - rec["steps"]))]
    return path, rec


def load_policy(path, algo, dev):
    import sb3_contrib
    import stable_baselines3 as sb3
    cls = sb3_contrib.RecurrentPPO if algo == "rppo" else sb3.SAC
    with default_dtype(torch.float32):
        return cls.load(path, device=dev)


def sb3_policy(model, dev):
    """Deterministic SB3 policy as run_episodes' policy(obs, k): float32
    numpy observations in, float64 actions out (the env clamps them to
    the box; SAC's are in the box by construction).  The recurrent state
    restarts at k = 0."""
    state = {"s": None}

    def policy(obs, k):
        o = obs.detach().cpu().numpy().astype(np.float32)
        starts = np.full(o.shape[0], k == 0)
        with default_dtype(torch.float32):
            a, state["s"] = model.predict(o, state=state["s"],
                                          episode_start=starts,
                                          deterministic=True)
        return torch.as_tensor(np.asarray(a), dtype=torch.float64,
                               device=dev)

    return policy


def score_fingerprint(path, rec, env_kw, cfg, curve):
    """Identify checkpoint contents, selection record and scoring
    settings; any change invalidates a cached RL part."""
    return {"ckpt": os.path.basename(path),
            "ckpt_sha256": file_sha256(path),
            "ckpt_steps": int(rec["steps"]), "J_select": rec["J"],
            "n_records": len(curve["records"]),
            "num_timesteps": curve.get("num_timesteps"),
            "stream": {k: cfg[k] for k in ("n_roll", "n_particles",
                                           "n_steps", "u_every")},
            "env_kw": env_kw}


def _resolve_legs(bench, sel, train_index=None):
    """Leg names at a condition.  "rl" = the four kept checkpoints
    (sacb/rppo trained at belief 0/1) plus, at a training belief a, the
    FINAL iterates of the two runs trained there (<algo>_a<a>_final);
    "lty" = the same for the LTY runs."""
    lf = dhgm_lift(bench)

    def group(algos):
        kept = [f"{a}_a{i}" for a in algos for i in (0, 1)]
        fin = ([f"{a}_a{train_index}_final" for a in algos]
               if train_index is not None else [])
        return kept + fin
    rl, lty = group(("sacb", "rppo")), group(("lty",))
    base = ["u0", "fi", f"exact/{lf}", f"actor/{lf}"]
    out = []
    for s in [t.strip() for t in sel.split(",") if t.strip()]:
        if s == "all":
            out += base + rl + lty
        elif s == "dhgm":
            out += [f"exact/{lf}", f"actor/{lf}"]
        elif s == "rl":
            out += rl
        elif s == "lty":
            out += lty
        elif s in base + rl + lty:
            out.append(s)
        else:
            raise SystemExit(f"unknown leg {s!r}; legs are "
                             f"{base + rl + lty} or all|dhgm|rl|lty")
    return list(dict.fromkeys(out))


def lty_ckpt(bench, a_i, select):
    """(path, curve, record) of an LTY policy: 'best' -> the kept
    checkpoint of results_lty/curve_lty_<B>_a<i>.json (lowest selection
    cost), 'final' -> the final iterate results_lty/ckpt_<B>_a<i>.pt."""
    cpath = os.path.join(LTY_DIR, f"curve_lty_{bench}_a{a_i}.json")
    if not os.path.exists(cpath):
        return None, None, None
    with open(cpath) as fh:
        curve = json.load(fh)
    if curve.get("eval_stream") != "selection" or not curve.get("completed"):
        raise SystemExit(f"{cpath}: not a completed selection-stream curve")
    if select == "final":
        rec = next(r for r in curve["records"] if r["epoch"] == curve["iters"])
        path = os.path.join(LTY_DIR, f"ckpt_{bench}_a{a_i}.pt")
    else:
        rec = min(curve["records"], key=lambda r: r["J"])
        path = curve["kept"]["ckpt"]
        assert rec["epoch"] == curve["kept"]["epoch"], cpath
    if file_sha256(path) != rec["ckpt_sha256"]:
        raise SystemExit(f"{path} is not the checkpoint of {cpath}")
    return path, curve, rec


def _stream_cfg(bench, args):
    cfg = stream_config(Model(benchmark=bench),
                        QUICK_STREAM if args.quick else STREAM)
    if args.n_roll is not None:
        cfg["n_roll"] = args.n_roll
    cfg["chunk"] = DEFAULT_CHUNK[bench] if args.chunk is None else args.chunk
    return cfg


def _same_stream(a, b):
    return all(a.get(k) == b.get(k)
               for k in ("n_roll", "n_particles", "n_steps", "u_every",
                         "chunk"))


def score_condition(bench, cname, cond, legs, args, dev):
    """Score the selected legs at one condition and write their parts."""
    mdl = Model(benchmark=bench)
    cfg = _stream_cfg(bench, args)
    seeds = cond["seeds"]
    a_tr = cond["train_index"]
    lf = dhgm_lift(bench)
    base = {"benchmark": bench, "cond": cname,
            "anchor": anchor_label(cond["anchor"]), "seeds": list(seeds),
            "train_index": a_tr, "config": cfg, "cost_regime": COST_REGIME,
            **device_info(dev)}
    env_kw = dict(n_steps=cfg["n_steps"], u_every=cfg["u_every"],
                  device=dev, seeds=seeds)
    print(f"[{bench}/{cname}] belief {cond['anchor']} seeds {seeds} "
          f"stream n {cfg['n_roll']}", flush=True)

    def rollout_part(leg):
        row, cost = load_part(args.rollout_parts_dir, bench, cname, leg)
        if row is None:
            return None, None
        if not _same_stream(row["config"], cfg):
            raise SystemExit(
                f"{bench}/{cname}/{leg}: the rollout part's stream "
                f"{row['config']} differs from {cfg}")
        return row, cost

    for leg in legs:
        old, _ = load_part(args.parts_dir, bench, cname, leg)
        row = dict(base, leg=leg)
        is_rl = leg.split("_")[0] in ALGO_OBS
        if leg.startswith("lty_"):
            a_name = leg.split("_")[1]
            select = "final" if leg.endswith("_final") else "best"
            path, curve, rec = lty_ckpt(bench, int(a_name[1]), select)
            if path is None:
                print(f"  [{leg}] no LTY curve -- skipped", flush=True)
                continue
            fp = {"ckpt": os.path.basename(path),
                  "ckpt_sha256": rec["ckpt_sha256"],
                  "ckpt_epoch": rec["epoch"], "J_select": rec["J"],
                  "stream": {k: cfg[k] for k in ("n_roll", "n_particles",
                                                 "n_steps", "u_every",
                                                 "chunk")}}
            if (old is not None and not args.force
                    and old.get("score_fp") == fp
                    and _same_stream(old["config"], cfg)):
                print(f"  [{leg}] part present -- skipped", flush=True)
                continue
            import dhgm_lty as ld
            policy = ld.load_policy(path, dev)[0]
            ctrl = chunk_controller(ld.deploy_controller(policy),
                                    cfg["chunk"])
            env = BeliefRLEnv(mdl, cfg["n_roll"], anchor=cond["anchor"],
                              obs_mode="filter",
                              n_particles=cfg["n_particles"], **env_kw)
            cost, info, wall, peak = run_leg(
                env, controller=ctrl, block_hook=progress_hook(
                    f"{cname} {leg}"))
            del policy
            row.update(tag=curve["tag"], select=select, ckpt=path,
                       ckpt_epoch=rec["epoch"], J_select=rec["J"],
                       score_fp=fp, train_s=curve["train_s"],
                       source="computed")
        elif is_rl:
            algo, a_name = leg.split("_")[:2]
            select = "final" if leg.endswith("_final") else "best"
            tag = f"{algo}_{bench}_{a_name}_s{args.seed}"
            cpath = os.path.join(args.results_dir, f"curve_{tag}.json")
            if not os.path.exists(cpath):
                print(f"  [{leg}] no curve {cpath} -- skipped", flush=True)
                continue
            curve = load_curve(args.results_dir, tag)
            if curve.get("eval_stream") != "selection":
                raise SystemExit(
                    f"{cpath}: checkpoints were not selected on the "
                    "selection stream (pre-rework curve); retrain")
            if not curve.get("completed") and not args.allow_incomplete:
                print(f"  [{leg}] {tag} not completed -- skipped",
                      flush=True)
                continue
            link = os.path.realpath(os.path.join(args.results_dir, tag))
            if curve.get("ckpt_dir") and link != curve["ckpt_dir"]:
                raise SystemExit(
                    f"{args.results_dir}/{tag} resolves to {link}, but the "
                    f"curve's checkpoints are in {curve['ckpt_dir']}; "
                    f"repoint the link (dhgm_rl_links.py --relink)")
            if select == "final" and not curve.get("completed"):
                print(f"  [{leg}] {tag} has no final model yet -- skipped",
                      flush=True)
                continue
            path, rec = ckpt_path(args.results_dir, tag, select, curve)
            # observation settings of the run (herm2_deg: M2 tensor
            # degree, 19 in every curve that predates the option)
            ekw = {k: curve["args"][k] for k in ("n_particles", "herm_p")}
            ekw["herm2_deg"] = curve["args"].get("herm2_deg", 19)
            fp = score_fingerprint(path, rec, ekw, cfg, curve)
            if (old is not None and not args.force
                    and old.get("score_fp") == fp
                    and _same_stream(old["config"], cfg)):
                print(f"  [{leg}] part present -- skipped", flush=True)
                continue
            model = load_policy(path, algo, dev)
            env = BeliefRLEnv(mdl, cfg["n_roll"], anchor=cond["anchor"],
                              obs_mode=ALGO_OBS[algo],
                              n_particles=ekw["n_particles"],
                              herm_p=ekw["herm_p"],
                              herm2_deg=ekw["herm2_deg"], **env_kw)
            cost, info, wall, peak = run_leg(env,
                                             policy=sb3_policy(model, dev))
            del model
            row.update(tag=tag, select=select, ckpt=path,
                       ckpt_steps=rec["steps"],
                       J_select=rec["J"], score_fp=fp,
                       train_wall_s=curve.get("total_wall_s"),
                       train_steps=curve.get("num_timesteps"),
                       source="computed")
        elif leg == "u0":
            env = BeliefRLEnv(mdl, cfg["n_roll"], anchor=cond["anchor"],
                              obs_mode="raw", **env_kw)
            cost, info, wall, peak = run_leg(env)
            row["source"] = "computed"
            if a_tr is not None:
                rrow, rcost = rollout_part("u0")
                if rcost is None:
                    print("  [u0] no rollout part to check the CRN "
                          "identity against", flush=True)
                    row["crn_identity"] = None
                else:
                    same = bool(np.array_equal(cost, rcost))
                    row["crn_identity"] = {
                        "bitwise": same,
                        "max_abs_diff": float(np.abs(cost - rcost).max()),
                        "J_rollout": rrow["J"]}
                    print(f"  [u0] CRN identity vs the rollout u0 leg: "
                          f"{'bitwise PASS' if same else '** FAIL **'}",
                          flush=True)
                    if not same:
                        raise SystemExit(f"{bench}/{cname}: u0 costs differ "
                                         "from the rollout stream")
        else:
            prov = {}
            if a_tr is not None and not (args.verify_dhgm
                                         and leg == f"exact/{lf}"):
                rrow, rcost = rollout_part(leg)
                if rcost is not None:
                    rrow = {k: v for k, v in rrow.items()
                            if k not in ("cond", "leg")}
                    row.update(rrow, leg=leg, cond=cname, source="rollout",
                               rollout_parts_dir=args.rollout_parts_dir)
                    write_part(args.parts_dir, bench, cname, leg, row,
                               rcost)
                    print(f"  [{leg:14s}] J {row['J']:.5f} (se "
                          f"{row['se']:.4f})  from the rollout parts",
                          flush=True)
                    continue
                print(f"  [{leg}] no rollout part -- computed here",
                      flush=True)
            if leg == "fi":
                try:
                    ctrl, ref = fi_state_controller(bench, dev, args.fo_dir)
                except (FileNotFoundError, AssertionError) as exc:
                    print(f"  [fi] no usable full-information reference "
                          f"({str(exc)[:160]}) -- skipped", flush=True)
                    continue
                from dhgm_fo_reference import fo_anchor_value, fo_path
                env = BeliefRLEnv(mdl, cfg["n_roll"], anchor=cond["anchor"],
                                  obs_mode="raw", **env_kw)
                cost, info, wall, peak = run_leg(env, state_controller=ctrl)
                fop = fo_path(bench, args.fo_dir)
                prov = {"fo_reference": fop, "fo_sha256": file_sha256(fop),
                        "V_FO": fo_anchor_value(ref, mdl, cond["anchor"])}
            else:
                mode = leg.split("/")[0]
                suffix = "" if mode == "exact" else "_actor"
                ck = os.path.join(args.ckpt_dir[bench],
                                  f"ckpt_{lf}{suffix}.pt")
                if not os.path.exists(ck):
                    print(f"  [{leg}] no checkpoint {ck} -- skipped",
                          flush=True)
                    continue
                lift, net, mdl_ck = load_net(ck, dev)
                sim_model(mdl_ck, mdl, ck, controlled_reference=True)
                inner = make_controller(lift, net, mdl_ck, mode, dev)
                ctrl = chunk_controller(inner, cfg["chunk"])
                env = BeliefRLEnv(mdl, cfg["n_roll"], anchor=cond["anchor"],
                                  obs_mode="filter",
                                  n_particles=cfg["n_particles"], **env_kw)
                cost, info, wall, peak = run_leg(
                    env, controller=ctrl,
                    block_hook=progress_hook(f"{cname} {leg}"))
                prov = {"ckpt": ck, "ckpt_sha256": file_sha256(ck)}
                if "check" in inner.fast_info:
                    prov["fast_chart"] = {"used": bool(inner.fast_info["on"]),
                                          **inner.fast_info["check"]}
                if a_tr is not None:
                    rrow, rcost = rollout_part(leg)
                    if rcost is not None:
                        same = bool(np.array_equal(cost, rcost))
                        prov["crn_identity"] = {
                            "bitwise": same,
                            "max_abs_diff": float(np.abs(cost - rcost)
                                                  .max()),
                            "J_rollout": rrow["J"]}
                        print(f"  [{leg}] CRN identity vs the rollout leg: "
                              f"{'bitwise PASS' if same else '** FAIL **'}",
                              flush=True)
            row.update(prov, source="computed")
        row.update(leg_stats(cost))
        row.update({k: v for k, v in info.items()
                    if k in ("usage", "track_ratio", "terminal_mean_postvar",
                             "terminal_track_mse")})
        row.update(wall_s=wall, peak_mem_gb=peak)
        write_part(args.parts_dir, bench, cname, leg, row, cost)
        print(f"  [{leg:14s}] J {row['J']:.5f} (se {row['se']:.4f})  "
              f"wall {wall:.0f}s  peak {peak} GB", flush=True)
        del env
        if dev.type == "cuda":
            torch.cuda.empty_cache()


def merge(args, benches):
    """Combine the parts into --out with the paired statistics."""
    report = {"schema": "compare-rl-v2", "cost_regime": COST_REGIME,
              "seed": args.seed, "benchmarks": {}}
    if os.path.exists(args.out):
        try:
            prev = json.load(open(args.out))
            if prev.get("schema") == "compare-rl-v2":
                report["benchmarks"] = prev.get("benchmarks", {})
        except json.JSONDecodeError:
            pass
    for bench in benches:
        have = list_parts(args.parts_dir, bench)
        if not have:
            print(f"[merge] {bench}: no parts", flush=True)
            continue
        lf = dhgm_lift(bench)
        greedy = f"exact/{lf}"
        bout = {"control_names": list(CONTROL_NAMES[bench]),
                "dhgm_lift": lf, "conditions": {}}
        for cname, cond in conditions(bench).items():
            if cname not in have:
                continue
            parts = {leg: load_part(args.parts_dir, bench, cname, leg)
                     for leg in have[cname]}
            cfgs = [p[0]["config"] for p in parts.values()]
            if any(not _same_stream(c, cfgs[0]) for c in cfgs):
                raise SystemExit(f"[merge] {bench}/{cname}: legs on "
                                 "different streams")
            c0 = parts["u0"][1] if "u0" in parts else None
            cfi = parts["fi"][1] if "fi" in parts else None
            cg = parts[greedy][1] if greedy in parts else None
            legs = {}
            for leg, (row, cost) in parts.items():
                out = {k: v for k, v in row.items()
                       if k not in ("benchmark", "cond", "anchor", "seeds",
                                    "config", "cost_regime", "leg",
                                    "train_index", "model_kwargs")}
                if c0 is not None and leg != "u0":
                    out["dJ_vs_u0"] = paired_diff(cost, c0)
                if cfi is not None and leg != "fi":
                    out["dJ_vs_fi"] = paired_diff(cost, cfi)
                if cg is not None and leg != greedy:
                    out["dJ_vs_greedy"] = paired_diff(cost, cg)
                if c0 is not None and cfi is not None \
                        and leg not in ("u0", "fi"):
                    out["norm_cost"] = normalized_cost(cost, c0, cfi)
                    out["frac_closed"] = gap_fraction(c0, cost, cfi)
                legs[leg] = out
            order = ["u0", "fi", greedy, f"actor/{lf}", "sacb_a0",
                     "sacb_a1", "rppo_a0", "rppo_a1", "lty_a0", "lty_a1"]
            if cond["train_index"] is not None:
                order += [f"{a}_a{cond['train_index']}_final"
                          for a in ("sacb", "rppo", "lty")]
            bout["conditions"][cname] = {
                "anchor": anchor_label(cond["anchor"]),
                "seeds": list(cond["seeds"]),
                "train_index": cond["train_index"],
                "stream": cfgs[0],
                "legs": {k: legs[k] for k in order if k in legs},
                "missing_legs": [k for k in order if k not in legs],
                "crn_identity": {
                    k: legs[k]["crn_identity"] for k in legs
                    if legs[k].get("crn_identity") is not None}}
        report["benchmarks"][bench] = bout
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out + ".tmp", "w") as fh:
        json.dump(report, fh, indent=2)
    os.replace(args.out + ".tmp", args.out)
    print(f"[merge] written {args.out}", flush=True)
    return report


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--benchmarks", default=",".join(BENCHMARKS))
    ap.add_argument("--conditions", default=None,
                    help="comma list of condition names (a0, a1, mirror, "
                         "well, branchplus, branchminus; default all of "
                         "each benchmark's)")
    ap.add_argument("--legs", default="all",
                    help="all | dhgm | rl | lty | u0 | fi | exact/<lift> | "
                         "actor/<lift> | sacb_a0 | sacb_a1 | rppo_a0 | "
                         "rppo_a1 | lty_a0 | lty_a1 (comma list)")
    ap.add_argument("--seed", type=int, default=0,
                    help="RL training seed of the scored policies")
    ap.add_argument("--n-roll", type=int, default=None,
                    help=f"episodes per stream (default {STREAM['n_roll']})")
    ap.add_argument("--chunk", type=int, default=None,
                    help="DHGM controller chunk (default: the rollout "
                         "drivers' DEFAULT_CHUNK of the benchmark)")
    ap.add_argument("--verify-dhgm", action="store_true",
                    help="at the training beliefs recompute the DHGM "
                         "greedy leg and check bitwise identity with "
                         "the rollout part (the fi/actor legs are always "
                         "taken from the rollout parts there)")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="score RL runs whose curve is not completed")
    ap.add_argument("--force", action="store_true",
                    help="recompute RL parts whose fingerprint matches")
    ap.add_argument("--merge", action="store_true",
                    help="score nothing: merge the parts into --out")
    ap.add_argument("--parts-dir", default=None,
                    help="default run_state/compare_rl_parts "
                         "(quick: run_state/compare_rl_parts_quick)")
    ap.add_argument("--rollout-parts-dir", default=None,
                    help="the rollout drivers' parts (default "
                         "run_state/rollout_parts; quick: "
                         "run_state/rollout_parts_quick)")
    ap.add_argument("--results-dir", default="results_rl")
    ap.add_argument(
        "--scratch",
        default=os.environ.get("DHGM_RL_SCRATCH", DEFAULT_SCRATCH),
        help="checkpoint storage used to restore ignored run links",
    )
    for b in BENCHMARKS:
        ap.add_argument(f"--{b.lower()}-ckpt-dir",
                        default=f"results_{b.lower()}")
    ap.add_argument("--fo-dir", default="results_fo")
    ap.add_argument("--quick", action="store_true",
                    help=f"smoke stream {QUICK_STREAM}")
    ap.add_argument("--out", default=None,
                    help="default results_rl/compare_rl.json (quick: "
                         "<parts-dir>/compare_rl_quick.json)")
    args = ap.parse_args()
    q = "_quick" if args.quick else ""
    args.parts_dir = args.parts_dir or f"run_state/compare_rl_parts{q}"
    args.rollout_parts_dir = (args.rollout_parts_dir
                              or f"run_state/rollout_parts{q}")
    if args.out is None:
        args.out = (os.path.join(args.parts_dir, "compare_rl_quick.json")
                    if args.quick else "results_rl/compare_rl.json")
    args.ckpt_dir = {b: getattr(args, f"{b.lower()}_ckpt_dir")
                     for b in BENCHMARKS}
    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    if args.merge:
        merge(args, benches)
        return

    _, _, conflicts = restore_links(
        Path(args.results_dir), Path(args.scratch).expanduser())
    if conflicts:
        print("[rl-links] conflicts: existing links are used as they are",
              flush=True)
    dev = torch.device(args.device)
    print(f"[compare_rl] argv {sys.argv[1:]}", flush=True)
    for bench in benches:
        conds = conditions(bench)
        want = (list(conds) if args.conditions is None else
                [c.strip() for c in args.conditions.split(",")
                 if c.strip() in conds])
        for cname in want:
            legs = _resolve_legs(bench, args.legs,
                                 conds[cname]["train_index"])
            score_condition(bench, cname, conds[cname], legs, args, dev)


if __name__ == "__main__":
    main()
