"""
LTY baseline, training: Algorithm 1 of Lauriere, Tan & Yang (direct
approach using Adam) for one benchmark and one training belief.  Each epoch
draws a fresh batch of M particle systems (initial particles, particle
noises, Q-Brownian observation increments) from the run's training
generator, takes the batch mean of the particle-problem cost (LTY (3.4),
discounted), its pathwise gradient through the Euler simulation, and one
Adam step.  The output is the final iterate theta^(K).

Every `valid_every` epochs the objective is also evaluated, without
gradient, on a FIXED set of validation systems (same seed every time, so
successive values are paired); this is monitoring only and selects
nothing.

Defaults are the paper's configuration (LTY's published settings: hidden
width 32, latent 10, two hidden layers, Adam lr 1e-3, batch 128, K = 3000;
N = 1024 particles; float64), fixed before any training run.
Outputs: results_lty/ckpt_<B>_a<i>.pt (the policy) and
results_lty/train_<B>_a<i>.json (curve, timing, memory, seeds); the resume
state lives in run_state/lty_train/<tag>/.

    python dhgm_lty_train.py --bench B2 --anchor 0          # one run
    python dhgm_lty_train.py --bench A2 --anchor 0 --probe 4 # timing only
    python dhgm_lty_train.py --memory-table                 # results_lty/memory.json
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

import dhgm_lty as ld

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results_lty")
STATE = os.path.join(HERE, "run_state", "lty_train")


def peak_gb(dev):
    return round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 3)


def snapshot_epochs(iters, n):
    """n epochs from iters/150 to iters, logarithmically spaced (the RL
    runs' np.geomspace(2T x 10^4, 3T x 10^6, 30) grid in budget fraction)."""
    if n <= 0:
        return []
    return sorted({int(round(e)) for e in np.geomspace(iters / 150.0, iters,
                                                        n)})


def snapshot_path(snap_dir, epoch):
    return os.path.join(snap_dir, f"ckpt_{epoch:05d}.pt")


def validate(prob, policy, M, N, seed, chunk):
    g = ld.cuda_gen(seed, prob.dev)
    vals = []
    with torch.no_grad():
        for s in range(0, M, chunk):
            vals.append(prob.objective(policy, min(chunk, M - s), N, g))
    v = torch.cat(vals).double().cpu().numpy()
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=ld.BENCHMARKS)
    ap.add_argument("--anchor", type=int, choices=(0, 1))
    ap.add_argument("--memory-table", action="store_true",
                    help="measure the GPU memory of the full autograd graph "
                         "(M = 4, 8; eager) and of the production path "
                         "(M = 128) on every benchmark, one subprocess "
                         "each -> results_lty/memory.json")
    ap.add_argument("--iters", type=int, default=3000)       # LTY K
    ap.add_argument("--M", type=int, default=128)            # LTY batch
    ap.add_argument("--N", type=int, default=1024)           # particles
    ap.add_argument("--lr", type=float, default=1e-3)        # LTY
    ap.add_argument("--dtype", default="float64",
                    choices=("float64", "float32"))
    ap.add_argument("--no-ckpt", action="store_true",
                    help="full autograd graph (memory measurement only)")
    ap.add_argument("--no-fused", action="store_true",
                    help="eager decision blocks instead of torch.compile "
                         "(same expressions, dhgm_lty_tests.py gate F)")
    ap.add_argument("--no-graph", action="store_true",
                    help="eager epochs (bitwise the same trajectory as the "
                         "default CUDA-graph replay, ~3x slower)")
    ap.add_argument("--valid-every", type=int, default=100)
    ap.add_argument("--valid-M", type=int, default=512)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--snapshots", type=int, default=0,
                    help="also save this many policy snapshots at epochs "
                         "spaced logarithmically from iters/150 to iters "
                         "(the RL checkpoint grid, 2T x 10^4 to 3T x 10^6 "
                         "transitions), for dhgm_lty_curve.py")
    ap.add_argument("--snap-dir", default=None,
                    help="directory of the snapshots (default "
                         "<out-dir>/snap_<tag>)")
    ap.add_argument("--probe", type=int, default=0,
                    help="run this many epochs, save nothing but timing")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out-dir", default=None,
                    help="directory of ckpt/train JSON (default results_lty)")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if args.memory_table:
        return memory_table(args)
    if args.bench is None or args.anchor is None:
        ap.error("--bench and --anchor are required")

    torch.set_default_dtype(torch.float64)
    dev = torch.device(args.device)
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    bench, a_i = args.bench, args.anchor
    tag = args.tag or f"{bench}_a{a_i}"
    out_dir = args.out_dir or RESULTS
    ckpt_path = os.path.join(out_dir, f"ckpt_{tag}.pt")
    rec_path = os.path.join(out_dir, f"train_{tag}.json")
    prob = ld.ParticleProblem(bench, a_i, dtype=dtype, device=dev,
                              fused=not args.no_fused)
    policy = ld.make_policy(bench, seed=ld.init_seed(bench, a_i),
                            dtype=dtype, device=dev)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    gen = ld.cuda_gen(ld.train_seed(bench, a_i), dev)
    n_par = sum(p.numel() for p in policy.parameters())
    rec = {"bench": bench, "a_i": a_i, "anchor": ld.anchor_name(bench, a_i),
           "code": "dhgm_lty_train.py",
           "argv": sys.argv, "args": vars(args), "n_params": n_par,
           "n_dec": prob.n_dec, "n_steps": prob.n_steps, "dt": prob.dt,
           "policy": policy.config(), "torch": torch.__version__,
           "device": torch.cuda.get_device_name(dev),
           "seeds": {"init": ld.init_seed(bench, a_i),
                     "train": ld.train_seed(bench, a_i),
                     "valid": ld.valid_seed(bench, a_i)},
           "loss": [], "valid": [], "epoch_s": []}
    start = 0
    resume = os.path.join(STATE if args.out_dir is None else out_dir,
                          tag, "resume.pt")
    if not args.probe and os.path.exists(resume):
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        policy.load_state_dict(ck["policy"])
        opt.load_state_dict(ck["opt"])
        gen.set_state(ck["gen"].to(torch.uint8))
        rec = ck["rec"]
        rec.setdefault("resumed_at", []).append(ck["epoch"])
        start = ck["epoch"]
        print(f"[{tag}] resumed at epoch {start}", flush=True)
    snap_at = set(snapshot_epochs(args.iters, args.snapshots))
    snap_dir = args.snap_dir or os.path.join(out_dir, f"snap_{tag}")
    if not args.probe:
        os.makedirs(out_dir, exist_ok=True)
        os.makedirs(os.path.dirname(resume), exist_ok=True)
        if snap_at:
            os.makedirs(snap_dir, exist_ok=True)
            rec["snapshots"] = {"dir": os.path.abspath(snap_dir),
                                "epochs": sorted(snap_at)}
    print(f"[{tag}] {bench} belief {rec['anchor']}  n_dec {prob.n_dec}  "
          f"n_steps {prob.n_steps}  M {args.M}  N {args.N}  params {n_par}"
          f"  dtype {args.dtype}  ckpt {not args.no_ckpt}", flush=True)
    torch.cuda.reset_peak_memory_stats(dev)
    t_run = ld.now() - rec.get("train_wall_s", 0.0)
    n_ep = args.probe or args.iters

    def do_valid(epoch):
        ld.sync(dev)
        t0 = ld.now()
        J, se = validate(prob, policy, args.valid_M, args.N,
                         ld.valid_seed(bench, a_i), min(args.valid_M, 512))
        ld.sync(dev)
        rec["valid"].append({"epoch": epoch, "J": J, "se": se,
                             "wall_s": round(ld.now() - t0, 2)})
        print(f"[{tag}] epoch {epoch:5d}  valid J {J:.5f} +- {se:.5f}",
              flush=True)

    if start == 0 and not args.probe:
        do_valid(0)
    graph = None
    if not args.no_graph and start < n_ep:
        ld.sync(dev)
        t0 = ld.now()
        graph = ld.GraphEpoch(prob, policy, args.M, args.N,
                              ckpt=not args.no_ckpt)
        ld.sync(dev)
        rec.setdefault("graph_capture_s", []).append(round(ld.now() - t0, 2))
        print(f"[{tag}] CUDA graph captured in {ld.now() - t0:.1f}s",
              flush=True)
    for ep in range(start, n_ep):
        ld.sync(dev)
        t0 = ld.now()
        if graph is not None:
            graph.draw(gen)
            loss = graph.replay()
        else:
            nz = prob.draw(args.M, args.N, gen)
            opt.zero_grad(set_to_none=True)
            loss = prob.objective_pre(policy, nz,
                                      ckpt=not args.no_ckpt).mean()
            loss.backward()
        opt.step()
        lv = float(loss.detach())
        ld.sync(dev)
        dt_ep = ld.now() - t0
        if not np.isfinite(lv):
            raise SystemExit(f"[{tag}] non-finite loss at epoch {ep}")
        rec["loss"].append(lv)
        rec["epoch_s"].append(round(dt_ep, 4))
        if args.probe:
            print(f"[{tag}] probe epoch {ep}  loss {lv:.4f}  {dt_ep:.2f}s  "
                  f"peak {peak_gb(dev)} GB", flush=True)
            continue
        if ep + 1 in snap_at:
            ld.save_policy(snapshot_path(snap_dir, ep + 1), policy, bench,
                           a_i, meta={"epochs": ep + 1,
                                      "train_seed": ld.train_seed(bench,
                                                                  a_i)})
        if (ep + 1) % args.valid_every == 0:
            do_valid(ep + 1)
            print(f"[{tag}] epoch {ep + 1:5d}  batch loss {lv:.5f}  "
                  f"{np.mean(rec['epoch_s'][-args.valid_every:]):.2f} "
                  f"s/epoch  peak {peak_gb(dev)} GB", flush=True)
        if (ep + 1) % args.save_every == 0 or ep + 1 == n_ep:
            rec["train_wall_s"] = round(ld.now() - t_run, 1)
            rec["peak_mem_gb"] = max(rec.get("peak_mem_gb", 0.0),
                                     peak_gb(dev))
            tmp = resume + ".tmp"
            torch.save({"policy": policy.state_dict(),
                        "opt": opt.state_dict(), "gen": gen.get_state(),
                        "rec": rec, "epoch": ep + 1}, tmp)
            os.replace(tmp, resume)
    rec["train_wall_s"] = round(ld.now() - t_run, 1)
    rec["peak_mem_gb"] = max(rec.get("peak_mem_gb", 0.0), peak_gb(dev))
    if args.probe:
        es = rec["epoch_s"]
        rec["probe_s_per_epoch"] = float(np.mean(es[1:])) if len(es) > 1 \
            else es[0]
        print(json.dumps({k: rec[k] for k in ("bench", "a_i", "n_dec",
                                               "n_params", "peak_mem_gb",
                                               "probe_s_per_epoch")}),
              flush=True)
        return
    rec["completed"] = True
    rec["epochs"] = n_ep
    ld.save_policy(ckpt_path, policy, bench, a_i,
                   meta={"epochs": n_ep,
                         "train_seed": ld.train_seed(bench, a_i)})
    from dhgm_rollout_lib import file_sha256
    rec["ckpt"] = os.path.relpath(ckpt_path, HERE)
    rec["ckpt_sha256"] = file_sha256(ckpt_path)
    with open(rec_path + ".tmp", "w") as fh:
        json.dump(rec, fh, indent=1)
    os.replace(rec_path + ".tmp", rec_path)
    print(f"[{tag}] done: {n_ep} epochs, {rec['train_wall_s']:.0f}s, peak "
          f"{rec['peak_mem_gb']} GB", flush=True)


def memory_table(args):
    """One subprocess per probe (fresh allocator state, as measured in the
    study): full autograd graph at M = 4 and 8 (eager, no recomputation,
    one epoch) and the production path at M = 128 (three epochs); the full
    graph is linear in M, so it is extrapolated to M = 128."""
    import subprocess
    out = {}
    for b in ld.BENCHMARKS:
        rows = {}
        for key, extra in (("full_M4", ["--probe", "1", "--no-graph",
                                         "--no-fused", "--no-ckpt",
                                         "--M", "4"]),
                           ("full_M8", ["--probe", "1", "--no-graph",
                                         "--no-fused", "--no-ckpt",
                                         "--M", "8"]),
                           ("production", ["--probe", "3"])):
            cmd = [sys.executable, os.path.abspath(__file__), "--bench", b,
                   "--anchor", "0", "--device", args.device] + extra
            res = subprocess.run(cmd, capture_output=True, text=True,
                                 check=True)
            line = [ln for ln in res.stdout.splitlines()
                    if ln.startswith("{")][-1]
            rows[key] = json.loads(line)
        m4, m8 = rows["full_M4"]["peak_mem_gb"], rows["full_M8"]["peak_mem_gb"]
        slope = (m8 - m4) / 4.0
        n_dec = rows["production"]["n_dec"]
        out[b] = {"euler_steps": n_dec * ld.U_EVERY, "decisions": n_dec,
                  "full_graph_gb_M4": m4, "full_graph_gb_M8": m8,
                  "full_graph_gb_M128": m4 + 124 * slope,
                  "bytes_per_particle_step":
                      slope * 2 ** 30 / (1024 * n_dec * ld.U_EVERY),
                  "production_gb": rows["production"]["peak_mem_gb"],
                  "production_s_per_epoch":
                      rows["production"]["probe_s_per_epoch"]}
        print(b, json.dumps(out[b]), flush=True)
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "memory.json"), "w") as fh:
        json.dump({"N": 1024, "dtype": "float64", "device":
                   torch.cuda.get_device_name(0), "torch": torch.__version__,
                   "benchmarks": out}, fh, indent=1)


if __name__ == "__main__":
    main()
