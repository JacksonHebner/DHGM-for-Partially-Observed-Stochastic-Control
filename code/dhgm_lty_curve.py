"""
LTY baseline, learning curve and checkpoint selection: the LTY analogue of
the checkpoint evaluations of dhgm_rl_train.py, so that the LTY runs are
selected and plotted exactly as the SAC and PPO runs are.

A run of dhgm_lty_train.py --snapshots 30 saves the policy at 30 epochs
spaced logarithmically from K/150 to K (K = 3000: epochs 20 ... 3000), the
RL grid 2T x 10^4 ... 3T x 10^6 transitions as a fraction of the budget.
Each snapshot is deployed through the 1024-particle filter (BeliefRLEnv
obs_mode="filter", L = N r) on the 512-episode SELECTION stream of its
training belief, select_seeds(a) (the stream of the RL checkpoint
evaluations, disjoint from training and scoring), and the snapshot with
the lowest cost is kept.

The run of record is the original training run (results_lty/ckpt_<B>_a<i>.pt
and train_<B>_a<i>.json); the snapshot run repeats it with the same seeds
and code, which reproduces it to floating-point round-off (repro.json).  So
the K-th point of the curve is the original final iterate itself, the other
29 are the repeated run's snapshots, and the repeated run's own final
iterate is checked against the original (parameter difference and paired
selection cost, recorded under repro).  The x-coordinates are those of the
original run: graph capture plus the epoch times up to the snapshot,
monitoring validations excluded (as the RL times exclude checkpoint
evaluation).

Output: results_lty/curve_lty_<B>_a<i>.json (schema lty-curve-v1) with the
records, the kept checkpoint and the repro check; a kept snapshot other
than the final iterate is copied to results_lty/ckpt_<B>_a<i>_e<epoch>.pt.

    python dhgm_lty_curve.py --bench G2 --anchor 0 \\
        --run-dir /scratch/hebner/rework_lty/runs
"""

import argparse
import json
import os
import shutil

import numpy as np
import torch

import dhgm_lty as ld
from dhgm_rl_env import make_env
from dhgm_rollout_lib import (DEFAULT_CHUNK, N_SELECT, chunk_controller,
                              device_info, file_sha256, run_leg,
                              select_seeds)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results_lty")


def curve_path(bench, a_i):
    return os.path.join(RESULTS, f"curve_lty_{bench}_a{a_i}.json")


def final_path(bench, a_i):
    return os.path.join(RESULTS, f"ckpt_{bench}_a{a_i}.pt")


def kept_path(bench, a_i, epoch, iters):
    """The kept checkpoint in results_lty/: the original final iterate, or
    a copy of the kept snapshot."""
    if epoch == iters:
        return final_path(bench, a_i)
    return os.path.join(RESULTS, f"ckpt_{bench}_a{a_i}_e{epoch:05d}.pt")


def load_curve(bench, a_i):
    with open(curve_path(bench, a_i)) as fh:
        return json.load(fh)


def train_seconds(rec, epoch):
    """Training seconds of the run of record up to `epoch`: graph capture
    plus the epoch times (monitoring validations excluded)."""
    return float(sum(rec.get("graph_capture_s", [0.0]))
                 + np.sum(rec["epoch_s"][:epoch]))


def evaluate(bench, a_i, path, dev):
    """Per-episode costs of one checkpoint on the selection stream."""
    policy = ld.load_policy(path, dev)[0]
    env = make_env(bench, a_i, "filter", N_SELECT, device=dev,
                   seeds=select_seeds(a_i), n_particles=1024)
    ctrl = chunk_controller(ld.deploy_controller(policy), DEFAULT_CHUNK[bench])
    cost, _, wall, _ = run_leg(env, controller=ctrl)
    del env, policy
    return cost, wall


def max_param_diff(p1, p2):
    a = torch.load(p1, map_location="cpu", weights_only=False)["state_dict"]
    b = torch.load(p2, map_location="cpu", weights_only=False)["state_dict"]
    assert a.keys() == b.keys()
    return max(float((a[k] - b[k]).abs().max()) for k in a)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True, choices=ld.BENCHMARKS)
    ap.add_argument("--anchor", type=int, required=True, choices=(0, 1))
    ap.add_argument("--run-dir", required=True,
                    help="--out-dir of the snapshot run (dhgm_lty_train.py "
                         "--snapshots 30 --out-dir ...)")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    dev = torch.device(args.device)
    bench, a_i = args.bench, args.anchor
    tag = f"{bench}_a{a_i}"

    with open(os.path.join(RESULTS, f"train_{tag}.json")) as fh:
        orig = json.load(fh)
    rerun_json = os.path.join(args.run_dir, f"train_{tag}.json")
    with open(rerun_json) as fh:
        rerun = json.load(fh)
    if not rerun.get("completed"):
        raise SystemExit(f"{rerun_json}: run not completed")
    K = orig["epochs"]
    for k in ("iters", "M", "N", "lr", "dtype"):
        if rerun["args"][k] != orig["args"][k]:
            raise SystemExit(f"{tag}: snapshot run {k} {rerun['args'][k]} "
                             f"!= run of record {orig['args'][k]}")
    if rerun["seeds"] != orig["seeds"]:
        raise SystemExit(f"{tag}: snapshot run seeds differ")
    snaps = rerun["snapshots"]
    epochs = snaps["epochs"]
    if len(epochs) != 30 or epochs[-1] != K:
        raise SystemExit(f"{tag}: snapshot epochs {epochs}")
    fpath = final_path(bench, a_i)
    if file_sha256(fpath) != orig["ckpt_sha256"]:
        raise SystemExit(f"{fpath} is not the run of record's checkpoint")

    records, costs = [], {}
    for e in epochs:
        snap = os.path.join(snaps["dir"], f"ckpt_{e:05d}.pt")
        path = fpath if e == K else snap
        cost, wall = evaluate(bench, a_i, path, dev)
        costs[e] = cost
        records.append({"epoch": e, "train_s": round(train_seconds(orig, e),
                                                      2),
                        "J": float(cost.mean()),
                        "se": float(cost.std(ddof=1) / np.sqrt(len(cost))),
                        "ckpt": path, "ckpt_sha256": file_sha256(path),
                        "source": "run of record" if e == K
                        else "snapshot run", "eval_s": wall})
        print(f"[{tag}] epoch {e:5d}  J {records[-1]['J']:.5f} "
              f"(se {records[-1]['se']:.5f})", flush=True)

    # the snapshot run's own final iterate against the run of record
    snapK = os.path.join(snaps["dir"], f"ckpt_{K:05d}.pt")
    cK, _ = evaluate(bench, a_i, snapK, dev)
    d = cK - costs[K]
    repro = {"snapshot_final": snapK,
             "params_max_abs_diff": max_param_diff(snapK, fpath),
             "selection_cost_max_abs_diff": float(np.abs(d).max()),
             "selection_J_diff": float(d.mean())}
    print(f"[{tag}] snapshot run vs run of record at epoch {K}: params "
          f"{repro['params_max_abs_diff']:.2e}, selection costs "
          f"{repro['selection_cost_max_abs_diff']:.2e}", flush=True)

    best = min(records, key=lambda r: r["J"])
    kp = kept_path(bench, a_i, best["epoch"], K)
    if best["epoch"] != K:
        shutil.copyfile(best["ckpt"], kp + ".tmp")
        os.replace(kp + ".tmp", kp)
    if file_sha256(kp) != best["ckpt_sha256"]:
        raise SystemExit(f"{kp}: copy differs from the kept snapshot")
    out = {"schema": "lty-curve-v1", "tag": f"lty_{tag}", "bench": bench,
           "a_i": a_i, "anchor": orig["anchor"],
           "T": orig["n_dec"] / 100.0, "iters": K,
           "eval_stream": "selection", "eval_seeds": list(select_seeds(a_i)),
           "n_eval": N_SELECT, "n_particles": 1024,
           "run_of_record": os.path.relpath(fpath, HERE),
           "snapshot_run": {"train_json": rerun_json, "dir": snaps["dir"],
                            "train_wall_s": rerun["train_wall_s"]},
           "train_s": round(train_seconds(orig, K), 2),
           "records": records,
           "kept": {"epoch": best["epoch"], "J": best["J"], "se": best["se"],
                    "ckpt": os.path.relpath(kp, HERE),
                    "ckpt_sha256": best["ckpt_sha256"]},
           "repro": repro, "completed": True, **device_info(dev)}
    path = curve_path(bench, a_i)
    with open(path + ".tmp", "w") as fh:
        json.dump(out, fh, indent=1)
    os.replace(path + ".tmp", path)
    print(f"[{tag}] kept epoch {best['epoch']} (J {best['J']:.5f}); wrote "
          f"{path}", flush=True)


if __name__ == "__main__":
    main()
