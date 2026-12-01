#!/usr/bin/env python3
"""Job list of the October 2026 numerics rework.

Prints JSONL job specs for code/campaign (one per line).  p = 40 for every
1-d map but gaussmom (p = 20), 75,000 collocation points (DSGNAR batches of
7,500), horizons G 1 / A 5 / B 3 / M 3, B drift (1/3) tanh x; B trains on
means U[-4, 4], A and M on U[-3, 3], G on U[-2, 2]
(dhgm_common.COLLOC_MEAN_HALFWIDTH, since 2026-10-20), evaluation on
U[-2, 2] (on G equal to the training range).  The current generation is
job prefix r9_ (--exclude-lift wquant: the wquant networks were not
retrained), with the gaussmom cells rerun as r10_.  Groups:

  train   residual-trained cells: main matrix (8 maps x {G1, B1, A1}; 8 maps x
          {exact, actor} x {G2, G3, B2, A2}; 3 tensor maps x M1 and x {exact,
          actor} x M2), the Hermite order sweep p in {8, 16, 24, 32} on G1, B1,
          A1 (p = 40 is the main cell)
  floorG  regression floors on G1, G2, G3 (G1 closed form; the kept G2/G3 FD
          payloads, mirrored on morph and phoenix /scratch)
  floorR  regression floors on A1, B1, M1 (need the regime-5 kernel references;
          warm starts depend on the residual cells)
  floors  floorG + floorR
  compare open-loop scoring (dhgm_compare*.py) of G1, G2, G3, A1, B1, A2, B2,
          M1, M2 on the evaluation measure
  rollout closed-loop legs on the 50,000-episode streams + one merge per
          benchmark (u0/fi/ref parts already present are skipped by the engine)
  rl      production RL training (SAC, recurrent PPO)
  evalscore  re-scoring of existing checkpoints without retraining (no deps;
          same ids as compare/floors: do not combine with them
          under one prefix)

Every regression cell has two floor jobs, a cold fit (floor_<b>_<tag>_cold) and a
warm fit from the residual checkpoint (floor_<b>_<tag>); the paper reports the
smaller error.  Every floor job lists its fitted-network checkpoint
(floor_ckpt_path) among its outputs.  Memory declarations: measured peaks of 3-step probes of the production
configuration (2026-10-17) with ~30%
margin for allocator fragmentation over long solves.

Reference dependencies (files, not jobs: built by dhgm_*_reference.py
before launch) are listed by REF_DEPS / --ref-deps.

Usage:
  python3 rework_jobs.py train floors compare rollout --prefix r9_ \
      --exclude-lift wquant > jobs.jsonl
  python3 rework_jobs.py train floors compare rollout --prefix r9_ --ref-deps
"""

from __future__ import annotations

import argparse
import json
import sys

PY = "/scratch/hebner/dhgm_review_env/bin/python"   # torch 2.8.0, on both hosts
LIFTS = ["hermite", "mixture", "fourier", "cdf", "gaussmom", "wquant", "hell", "entropic"]
TENSOR = ["hermite2", "mixture2", "cdf2"]
P_SWEEP = [8, 16, 24, 32]        # Hermite order sweep; p = 40 is the main cell
# Production DSGNAR settings (the TrainConfig defaults, spelled out): 75,000
# collocation points, 7,000-row sketches, sketch/probe batches of 7,500 (divide
# 75,000: no ragged-chunk recompile).
BASE = ("--seed 0 --n-colloc 75000 --dsgnar-sketch 7000 --dsgnar-batch 7500 "
        "--dsgnar-probe-batch 7500 --device cuda:0")
# Training-seed exceptions (benchmark, lifting) -> seed, both policies.  G2
# L-moment: seed 0's greedy critic trained poorly (control error 24%, its
# policy +90% of V_ref from N(1.5, 0.25)); seeds 1-3 train well (October 20
# 2026 seed study; noted in the paper).
TRAIN_SEED = {("G2", "wquant"): 1}
# Declared GPU memory (GiB) by cell kind; see train_mem_timeout / floor_job.
MEM = {"exact": 26, "actor": 40, "actor_g2": 64, "gaussmom_ctl": 64,
       "m_exact": 36, "m2_actor": 74, "floor": 20, "floor_m1": 36}

# Reference payloads (relative to code/).  The kernel/FD payloads are symlinks
# into /scratch (dhgm_rework_202610/refs3, dhgm_full_rerun_20260919), which is
# per host; on 2026-10-17 every payload below was present on morph AND phoenix
# at the same paths (same sizes), so jobs reading them run anywhere; --pin-refs
# pins them to morph instead.  The FO payloads are plain files in the repo.
FD = {"G2": ["results_g2/fd_reference_G2.npz"],
      "G3": ["results_g3/fd_reference_G3.npz",
             "results_g3/fd_reference_G3_u3frozen.npz"]}
KERNEL = {"A1": "results_a1/a1_reference.npz", "B1": "results_b1/b1_reference.npz",
          "M1": "results_m1/m1_reference.npz"}
FO = {B: f"results_fo/fo_reference_{B}.npz" for B in ("G2", "G3", "A2", "B2", "M2")}
REF_DEPS = {}        # job id -> reference files it reads (filled by the builders)
REFS_ANY = True      # False with --pin-refs


def needs_refs(job, paths, pin=True):
    """Record the reference files a job reads; with --pin-refs, pin it to
    morph (pin=False for the plain FO files)."""
    REF_DEPS[job["id"]] = sorted(set(REF_DEPS.get(job["id"], [])) | set(paths))
    if pin and not REFS_ANY:
        job["machine"] = "morph"
    return job


def tag(lift, p=None):
    return lift if p is None else f"{lift}_p{p}"


def cell_paths(bench, lift, p=None, inner="exact"):
    """Mirror of dhgm_run.cell_paths (kept local so this file has no imports)."""
    b = bench.lower()
    t = tag(lift, p)
    act = "_actor" if inner == "actor-dsgnar" else ""
    if bench == "G1":
        return f"results_g1/g1_{t}.json", f"results_g1/ckpt_g1_{t}.pt"
    return f"results_{b}/job_{t}{act}.json", f"results_{b}/ckpt_{t}{act}.pt"


def floor_path(bench, lift, p=None, cold=False):
    """Mirror of dhgm_supervised.out_path: the warm fit's JSON, or the cold
    fit's ([g1_]floor_cold_<tag>.json)."""
    t = ("cold_" if cold else "") + tag(lift, p)
    if bench == "G1":
        return f"results_g1/g1_floor_{t}.json"
    return f"results_{bench.lower()}/floor_{t}.json"


def floor_ckpt_path(bench, lift, p=None, cold=False):
    """Mirror of dhgm_supervised.floor_ckpt_path for the default floor JSON."""
    t = ("cold_" if cold else "") + tag(lift, p)
    if bench == "G1":
        return f"results_g1/g1_floor_ckpt_{t}.pt"
    return f"results_{bench.lower()}/floor_ckpt_{t}.pt"


def eager(lift, bench):
    return lift == "gaussmom" or bench in ("A2", "M2")


def train_job(bench, lift, inner="exact", p=None):
    out, ckpt = cell_paths(bench, lift, p, inner)
    args = [f"--lifting {lift}", f"--benchmark {bench}"]
    if inner != "exact" or bench in ("G2", "G3", "B2", "A2", "M2"):
        args.append(f"--inner {inner}")
    if p is not None:
        args.append(f"--p {p}")
    base = BASE.replace("--seed 0", f"--seed {TRAIN_SEED.get((bench, lift), 0)}")
    if lift == "gaussmom":
        # memory-only knob (method unchanged; 3,750 divides 75,000): at
        # p = 40 the gaussmom probe pass at 7,500 points peaked at 73 GiB
        # (B2 actor) and exceeded the 94 GiB H100 on G2 actor; kept at
        # p = 20 (which needs no more memory than p = 40) for headroom on
        # the shared GPUs
        base = base.replace("--dsgnar-probe-batch 7500", "--dsgnar-probe-batch 3750")
    cmd = f"{PY} dhgm_run.py {' '.join(args)} {base} --out {out} --save-net {ckpt}"
    env = {"TORCHDYNAMO_DISABLE": "1"} if eager(lift, bench) else {}
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    actor = inner == "actor-dsgnar"
    jid = "train_" + "_".join(x for x in [
        bench.lower(), tag(lift, p), "actor" if actor else None] if x)
    mem, timeout = train_mem_timeout(bench, lift, actor)
    if actor:
        prio = 30
    elif bench in ("M1", "M2", "G2", "G3", "B2", "A2"):
        prio = 20
    else:
        prio = 15
    if p is not None:
        prio = 10
    return {"id": jid, "cmd": cmd, "env": env, "gpu_mem_gib": mem,
            "outputs": [out, ckpt], "priority": prio, "timeout_h": timeout,
            "cpu_threads": 6, "max_retries": 2}


def train_mem_timeout(bench, lift, actor):
    """(gpu_mem_gib, timeout_h) of a training cell.  Peaks (allocated/reserved
    GiB) of 3-step probes at 75,000 points, p = 40, batches of 7,500
    (2026-10-17): G1 hermite 16.0/17.6, B1 wquant
    19.1/20.3, G2 hermite exact 15.9/17.5, B2 wquant exact 19.3/20.5, A2 wquant
    exact 20.0/21.2; actors: G2 (hermite, cdf, wquant, hell) 44.2/45.4 -- the
    actor solve's 5 x 7,500 residual rows, the same for every map -- (round 2:
    54.9/63.4 at batch 10,000), B2 hell 26.6/28.3, A2 hermite 26.9/27.4, A2
    entropic 26.9/28.3; M1 hermite2 25.2/27.5, M2 cdf2 exact 18.1/18.9, M2
    actors mixture2 53.7/54.5, hermite2 55.3/56.3.  gaussmom (probe batch
    3,750, see train_job): G1 21.4/22.8, G2 exact 44.9/50.0, G2 actor 45.0/50.1,
    B2 actor (probe batch 2,500) 26.9/28.0.  Declared: peak reserved + ~30%.
    Timeouts: round-2 walls (50,000 points) were <= 0.5 h (uncontrolled/exact)
    and <= 2.1 h (actor); x1.5 for the points, x~2 for p = 40 and the wider
    grids, x2 for GPU sharing; gaussmom critic steps take ~22 s (contended),
    up to 1,000 per solve."""
    if actor:
        if bench == "M2":
            return MEM["m2_actor"], 24
        return (MEM["actor_g2"] if bench == "G2" else MEM["actor"]), 16
    if bench in ("M1", "M2"):
        return MEM["m_exact"], 12
    if lift == "gaussmom":
        return (MEM["gaussmom_ctl"] if bench in ("G2", "G3", "B2", "A2")
                else MEM["exact"] + 4), 16
    return MEM["exact"], 8


def floor_job(bench, lift, p=None, init=None, deps=(), priority=8):
    """The warm fit (init: the residual checkpoint) or, with init=None, the
    cold fit of a regression cell; the paper reports the smaller error."""
    cold = not init
    out = floor_path(bench, lift, p, cold)
    args = [f"--lifting {lift}", f"--benchmark {bench}", "--floor"]
    if p is not None:
        args.append(f"--p {p}")
    if init:
        args.append(f"--init-from {init}")
    cmd = f"{PY} dhgm_run.py {' '.join(args)} {BASE} --out {out}"
    env = {"TORCHDYNAMO_DISABLE": "1"} if lift == "gaussmom" else {}
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    jid = f"floor_{bench.lower()}_{tag(lift, p)}{'_cold' if cold else ''}"
    # probes: G1 hell floor 9.7/11.9 GiB (alloc/reserved); M1 floors are
    # bounded by M1 training (hermite2 25.2/27.5)
    mem = MEM["floor_m1"] if bench == "M1" else MEM["floor"]
    job = {"id": jid, "cmd": cmd, "env": env, "gpu_mem_gib": mem,
           "outputs": [out, floor_ckpt_path(bench, lift, p, cold)],
           "priority": priority, "timeout_h": 12, "cpu_threads": 6, "max_retries": 2,
           "deps": list(deps)}
    if bench in FD:
        needs_refs(job, FD[bench][:1])
    elif bench in KERNEL:
        needs_refs(job, [KERNEL[bench]])
    return job


def group_train():
    jobs = []
    for L in LIFTS:
        for B in ("G2", "G3", "B2", "A2"):
            jobs.append(train_job(B, L, "actor-dsgnar"))
            jobs.append(train_job(B, L, "exact"))
        for B in ("G1", "B1", "A1"):
            jobs.append(train_job(B, L))
    for L in TENSOR:
        jobs.append(train_job("M2", L, "actor-dsgnar"))
        jobs.append(train_job("M2", L, "exact"))
        jobs.append(train_job("M1", L))
    for B in ("G1", "B1", "A1"):
        for p in P_SWEEP:
            jobs.append(train_job(B, "hermite", p=p))
    return jobs


def group_floorG():
    """G1 (closed form) and G2/G3 floors (FD payloads; morph only with
    --pin-refs), all maps at p = 40 (gaussmom 20), plus the G1 Hermite order
    sweep."""
    jobs = []
    for L in LIFTS:
        for B in ("G1", "G2", "G3"):   # warm start: the greedy critic on G2/G3
            jobs += floor_pair(B, L)
    for p in P_SWEEP:
        jobs += floor_pair("G1", "hermite", p)
    return jobs


def floor_pair(B, L, p=None):
    """The cold and the warm fit of one regression cell (the warm one waits
    for its residual-trained cell)."""
    _, ck = cell_paths(B, L, p)
    train = f"train_{B.lower()}_{tag(L, p)}"
    return [floor_job(B, L, p=p), floor_job(B, L, p=p, init=ck, deps=[train])]


def group_floors():
    return group_floorG() + group_floorR()


def group_floorR():
    jobs = []
    for L in LIFTS:
        for B in ("B1", "A1"):
            jobs += floor_pair(B, L)
    for p in P_SWEEP:
        for B in ("B1", "A1"):
            jobs += floor_pair(B, "hermite", p)
    for L in TENSOR:
        jobs += floor_pair("M1", L)
    return jobs


CL_ENV = {"TORCHDYNAMO_DISABLE": "1"}
ROLL_DRIVER = {"A2": "dhgm_rollout_a2.py", "B2": "dhgm_rollout_b2.py",
               "M2": "dhgm_rollout_m2.py", "G2": "dhgm_rollout_g.py --benchmark G2",
               "G3": "dhgm_rollout_g.py --benchmark G3"}


def group_compare():
    """Open-loop scoring on the evaluation measure (16,384 held-out beliefs):
    G1 (closed form; main maps, Hermite order sweep),
    G2/G3 (FD references), A1/B1 (kernel references; order sweep),
    A2/B2 (improvement over the A1/B1 kernels), M1/M2 (M1 kernel)."""
    jobs = []
    for B in ("G1", "G2", "G3", "A1", "B1", "A2", "B2"):
        b = B.lower()
        deps = []
        for L in LIFTS:
            deps.append(f"train_{b}_{L}")
            if B in ("G2", "G3", "A2", "B2"):
                deps.append(f"train_{b}_{L}_actor")
        if B in ("G1", "A1", "B1"):
            deps += [f"train_{b}_hermite_p{p}" for p in P_SWEEP]
        job = {"id": f"compare_{b}", "cmd": f"{PY} dhgm_compare.py --benchmark {B} --device cuda:0",
               "env": CL_ENV, "gpu_mem_gib": 24, "deps": deps,
               "outputs": [f"results_{b}/compare_{b}.json"], "priority": 12,
               "timeout_h": 12, "cpu_threads": 6}
        if B in FD:
            needs_refs(job, FD[B])
        elif B != "G1":
            needs_refs(job, [KERNEL[B[0] + "1"]])     # A2/B2: the A1/B1 kernel
        jobs.append(job)
    for B in ("M1", "M2"):
        b = B.lower()
        deps = [f"train_{b}_{L}" for L in TENSOR]
        if B == "M2":
            deps += [f"train_m2_{L}_actor" for L in TENSOR]
        jobs.append(needs_refs(
            {"id": f"compare_{b}", "cmd": f"{PY} dhgm_compare_m.py --benchmark {B} --device cuda:0",
             "env": CL_ENV, "gpu_mem_gib": 30, "deps": deps,
             "outputs": [f"results_{b}/compare_{b}.json"], "priority": 12,
             "timeout_h": 16, "cpu_threads": 6}, [KERNEL["M1"]]))
    return jobs


def group_rollout():
    """One job per (benchmark, training belief, leg) on the 50,000-episode
    streams, then a CPU merge per benchmark.  Legs whose part already exists
    with the same stream (the kept u0/fi/ref parts of G2, G3, A2) exit at
    once.  Memory: round-2 peaks <= 12 GB at p = 20 and 2400-node grids.
    Controller peaks at p = 40 (one 4096-belief chunk
    of 1024-particle clouds, untrained nets, 2026-10-17): wquant 21.8-22.0 GiB
    (its (rows x grid x p) Legendre windows on the 4000-node grid), hermite
    9.3, hell 3.7, gaussmom 3.1; plus the filter's ~3.4 (M2 8.8): wquant legs
    declare 32 GiB."""
    jobs = []
    for B in ("A2", "B2", "M2", "G2", "G3"):
        b = B.lower()
        lifts = TENSOR if B == "M2" else LIFTS
        legs = ["u0", "fi"] + (["ref"] if B in ("G2", "G3") else [])
        legs += [f"{m}/{L}" for m in ("exact", "actor") for L in lifts]
        leg_ids = []
        for a in (0, 1):
            for leg in legs:
                deps = []
                mem = 20 if B == "M2" else 16
                if "/" in leg:
                    m, L = leg.split("/")
                    deps = [f"train_{b}_{L}" + ("_actor" if m == "actor" else "")]
                    if L == "wquant":
                        mem = 32
                slug = leg.replace("/", "-")
                jid = f"roll_{b}_a{a}_{slug}"
                leg_ids.append(jid)
                job = {"id": jid,
                       "cmd": f"{PY} {ROLL_DRIVER[B]} --anchors {a} --legs {leg} --device cuda:0",
                       "env": CL_ENV, "gpu_mem_gib": mem, "deps": deps,
                       "outputs": [f"run_state/rollout_parts/{b}/a{a}__{slug}.json"],
                       "priority": 12, "timeout_h": 16, "cpu_threads": 4}
                if leg == "fi":
                    needs_refs(job, [FO[B]], pin=False)
                elif leg == "ref":
                    needs_refs(job, FD[B][:1])
                jobs.append(job)
        merge = {"id": f"merge_{b}", "cmd": f"{PY} {ROLL_DRIVER[B]} --merge",
                 "env": CL_ENV, "gpus": 0, "deps": leg_ids,
                 "outputs": [f"results_{b}/rollout_{b}.json"], "priority": 40,
                 "timeout_h": 2, "cpu_threads": 4, "machine": "morph"}
        needs_refs(merge, FD[B][:1] if B in FD else [KERNEL[B[0] + "1"]])
        jobs.append(merge)
    return jobs


def group_evalscore():
    """Re-scoring on the evaluation measure without retraining (priority 50):
    open-loop scoring and every
    regression floor again (same set and warm starts as floorG + floorR, no
    deps).  The old floor JSONs (append-lists) must be archived before these
    floors run, so the generators read only the new records."""
    env = {"TORCHDYNAMO_DISABLE": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    jobs = []
    for B in ("G1", "G2", "G3", "A1", "B1", "A2", "B2"):
        b = B.lower()
        jobs.append({"id": f"compare_{b}", "cmd": f"{PY} dhgm_compare.py --benchmark {B} --device cuda:0",
                     "env": dict(env), "gpu_mem_gib": 24, "deps": [],
                     "outputs": [f"results_{b}/compare_{b}.json"], "priority": 50,
                     "timeout_h": 12, "cpu_threads": 6})
    for B in ("M1", "M2"):
        b = B.lower()
        jobs.append({"id": f"compare_{b}", "cmd": f"{PY} dhgm_compare_m.py --benchmark {B} --device cuda:0",
                     "env": dict(env), "gpu_mem_gib": 30, "deps": [],
                     "outputs": [f"results_{b}/compare_{b}.json"], "priority": 50,
                     "timeout_h": 16, "cpu_threads": 6})
    floors = group_floorG() + group_floorR()
    for j in floors:
        j["priority"] = 50
        j["deps"] = []
    return jobs + floors


# Production RL configurations (no tuning): SAC lr 1e-3, target entropy -q
# (the "auto" default), discount 1; recurrent PPO lr 3e-4, no entropy
# bonus, discount 1 (the --gamma-alg default).
# These ARE the dhgm_rl_train.py defaults, so the
# flags only pick the agent; dhgm_rl_tests.TrainingContractTests checks that
# every RL job runs the defaults.
RL_FLAGS = {"sacb": "--algo sac-belief",
            "rppo": "--algo recppo"}
RL_T = {"G2": 1, "G3": 1, "A2": 5, "B2": 3, "M2": 3}   # dhgm_common.HORIZON


def group_rl():
    """Production RL: 5 benchmarks x 2 training beliefs x {SAC, PPO}, seed 0,
    budget 3e6 T transitions (dhgm_rl_train.py default: G2/G3 3e6, A2 1.5e7,
    B2/M2 9e6).  Pinned to morph (checkpoints in morph /scratch/hebner/rework_rl,
    linked from results_rl/<tag>; dhgm_compare_rl.py runs there).  Timeout
    4 h per 1e6 transitions + 4 h (G 16 h, B/M 40 h, A 64 h): ~70 transitions/s,
    a third of the contended rate measured in round 2."""
    jobs = []
    for algo, flags in RL_FLAGS.items():
        for B in ("G2", "G3", "A2", "B2", "M2"):
            for a in (0, 1):
                tag = f"{algo}_{B}_a{a}_s0"
                cmd = (f"{PY} dhgm_rl_train.py {flags} --benchmark {B} --anchor {a} --seed 0 "
                       f"--tag {tag} --scratch /scratch/hebner/rework_rl --relink --device cuda:0")
                jobs.append({"id": f"rl_{tag}", "cmd": cmd, "env": {}, "gpu_mem_gib": 6,
                             "outputs": [f"results_rl/curve_{tag}.json",
                                         f"results_rl/{tag}/model_final.zip"],
                             "priority": 45, "timeout_h": 4 * 3 * RL_T[B] + 4,
                             "cpu_threads": 4, "max_retries": 1, "machine": "morph"})
    return jobs


def group_crl():
    """compare_rl DHGM legs (the Hermite networks; hermite2 on M2) at every
    condition (at the training beliefs copied from the rollout parts, at
    the transfer beliefs computed), their merge, and the LTY merge (pairs
    LTY with the DHGM greedy rollout parts).  The RL and LTY legs are kept."""
    jobs = []
    for B in ("G2", "G3", "A2", "B2", "M2"):
        b = B.lower()
        jobs.append({"id": f"crl_{b}",
                     "cmd": f"{PY} dhgm_compare_rl.py --benchmarks {B} --legs dhgm --device cuda:0",
                     "env": CL_ENV, "gpu_mem_gib": 20 if B == "M2" else 16,
                     "deps": [f"merge_{b}"],
                     "outputs": [], "priority": 12, "timeout_h": 24,
                     "cpu_threads": 4, "machine": "morph"})
    jobs.append({"id": "crl_merge", "cmd": f"{PY} dhgm_compare_rl.py --merge",
                 "env": CL_ENV, "gpus": 0,
                 "deps": [f"crl_{b}" for b in ("g2", "g3", "a2", "b2", "m2")],
                 "outputs": ["results_rl/compare_rl.json"], "priority": 40,
                 "timeout_h": 2, "cpu_threads": 4, "machine": "morph"})
    jobs.append({"id": "lty_merge", "cmd": f"{PY} dhgm_compare_lty.py --merge",
                 "env": CL_ENV, "gpus": 0,
                 "deps": [f"merge_{b}" for b in ("g2", "g3", "a2", "b2", "m2")],
                 "outputs": ["results_lty/compare_lty.json"], "priority": 40,
                 "timeout_h": 2, "cpu_threads": 4, "machine": "morph"})
    return jobs


def main():
    global REFS_ANY
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="+",
                    choices=["train", "floorG", "floorR", "floors", "compare",
                             "rollout", "rl", "evalscore", "crl"])
    ap.add_argument("--pin-refs", action="store_true",
                    help="pin reference-reading jobs to morph (default: any host; "
                         "the kernel/FD payloads are mirrored to phoenix /scratch)")
    ap.add_argument("--refs-any", "--g-refs-any", dest="refs_any", action="store_true",
                    help="accepted for compatibility (the default now)")
    ap.add_argument("--prefix", default="",
                    help="prepended to every job id and dependency (a new "
                         "generation of the same jobs in the same queue)")
    ap.add_argument("--exclude-lift", action="append", default=[],
                    help="drop every job of this lifting (its id names it, e.g. "
                         "train_g2_wquant, roll_g2_a0_exact-wquant) and the "
                         "dependencies on them (their outputs are kept); November "
                         "2026: wquant, whose pooled input scaling is unchanged")
    ap.add_argument("--ref-deps", action="store_true",
                    help="print, instead of the jobs, a JSON map reference file -> "
                         "job ids that read it (launch order: build the file first)")
    a = ap.parse_args()
    REFS_ANY = not a.pin_refs
    jobs = []
    for g in a.groups:
        jobs += {"train": group_train, "floorG": group_floorG,
                 "floorR": group_floorR, "floors": group_floors,
                 "compare": group_compare, "rollout": group_rollout, "rl": group_rl,
                 "evalscore": group_evalscore, "crl": group_crl}[g]()
    if a.exclude_lift:
        def names(jid):
            return any(L in jid.replace("-", "_").split("_") for L in a.exclude_lift)
        drop = {j["id"] for j in jobs if names(j["id"])}
        jobs = [j for j in jobs if j["id"] not in drop]
        for j in jobs:
            j["deps"] = [d for d in j.get("deps", []) if d not in drop]
    if a.prefix:
        for j in jobs:
            j["id"] = a.prefix + j["id"]
            j["deps"] = [a.prefix + d for d in j.get("deps", [])]
    ids = [j["id"] for j in jobs]
    assert len(ids) == len(set(ids)), "duplicate ids"
    if a.ref_deps:
        by_ref = {}
        for jid, refs in REF_DEPS.items():
            if a.prefix + jid in set(ids):
                for r in refs:
                    by_ref.setdefault(r, []).append(a.prefix + jid)
        json.dump({r: sorted(v) for r, v in sorted(by_ref.items())}, sys.stdout, indent=1)
        sys.stdout.write("\n")
        return
    for j in jobs:
        sys.stdout.write(json.dumps(j) + "\n")
    print(f"# {len(jobs)} jobs", file=sys.stderr)


if __name__ == "__main__":
    main()
