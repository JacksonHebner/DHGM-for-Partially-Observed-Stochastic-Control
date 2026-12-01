r"""Learning curves of the baselines (the paper's baselines appendix).

Ten panels: columns G2, G3, A2, B2, M2, rows initial belief 1 and 2; cost
against the fraction of the training budget (environment transitions /
3T x 10^6 for SAC and PPO, epochs / 3000 for LTY; both grids start at
1/150), one SAC, one PPO and one LTY run per panel.  Each quantity is
relative to the no-control cost on its own stream:

* points: J_ckpt - J0^sel, the 30 evaluations of results_rl/curve_<tag>.json
  and results_lty/curve_lty_<B>_a<i>.json on the 512-episode SELECTION
  stream (seeds 110000 + a, 120000 + a, 130000 + a; disjoint from the
  scoring stream; the same stream for the three runs of a panel).  J0^sel, the no-control
  cost of that stream, is not in the curve records: it is simulated here
  (u = 0 through dhgm_rl_env.make_env in raw mode on the curve's
  eval_seeds, 512 episodes, seconds on a GPU) and cached in
  results_rl/selection_u0.json.  The curves were evaluated on CUDA with the
  RL interpreter (torch 2.8); a CPU
  evaluation draws different random numbers (same law), so build the cache
  with that interpreter and --device cuda:N.  (Sanity check: the first PPO
  checkpoints, an untrained near-zero policy, sit close to J0^sel.);
* horizontal lines, on the 50,000-episode scoring stream of
  results_rl/compare_rl.json: greedy DHGM (dashed), no control (dotted,
  zero) and, on G2/G3, the reference value V^ref (dash-dotted; refs.V_ref of
  rollout_g{2,3}.json), each minus the no-control cost of that stream.

The y-range covers the reference lines and the lower three quarters of the
checkpoint values, which clips some early SAC transients.

Usage:  python fig_rl_curves.py [--partial] [--device cuda:0]
"""

import json
import time

import numpy as np

import figstyle
import make_tables as mt

BELIEF = {B: mt.BELIEF_RL[B] for B in mt.RL_BENCH}
SERIES = [("sacb", "belief-state SAC", "#e8662e"),
          ("rppo", "recurrent PPO", "#1b9e77"),
          ("lty", "LTY", "#7b3294")]
C_DHGM, C_ZERO, C_VREF = "#1f4e9c", "0.45", "k"
N_SEL = 512
SEL_CACHE = "results_rl/selection_u0.json"


def checkpoint_curve(d):
    """Checkpoint evaluations of one run, sorted by steps (resumed runs deduplicated)."""
    by_steps = {r["steps"]: r for r in d["records"]}
    return sorted(by_steps.values(), key=lambda r: r["steps"])


def selection_u0(B, a, seeds, device):
    """No-control cost of the selection stream of (B, a) (cached)."""
    path = mt.CODE / SEL_CACHE
    cache = json.loads(path.read_text()) if path.exists() else {}
    key = f"{B}/a{a}"
    e = cache.get(key)
    if e and e["seeds"] == list(seeds) and e["n"] == N_SEL and e["cost_regime"] == mt.COST_REGIME:
        return e
    import os
    import sys
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    sys.path.insert(0, str(mt.CODE))
    import torch
    from dhgm_rl_env import make_env
    from dhgm_rollout_lib import run_leg
    torch.set_default_dtype(torch.float64)
    t0 = time.time()
    env = make_env(B, a, "raw", N_SEL, device=device, seeds=tuple(seeds))
    cost, _, _, _ = run_leg(env)
    dev = torch.device(device)
    e = {"J": float(cost.mean()), "se": float(cost.std(ddof=1) / np.sqrt(len(cost))), "n": N_SEL,
         "seeds": list(seeds), "device": (torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"),
         "torch": torch.__version__, "cost_regime": mt.COST_REGIME,
         "note": "u = 0 on the RL checkpoint-selection stream (fig_rl_curves.py)"}
    cache[key] = e
    path.write_text(json.dumps(cache, indent=1) + "\n")
    print(f"  selection-stream J0 {B} belief {a + 1}: {e['J']:.4f} (se {e['se']:.4f}, "
          f"{time.time() - t0:.0f}s on {e['device']})")
    if e["device"] == "cpu":
        print("  ** WARNING: computed on the CPU; the curves were evaluated on CUDA (different draws)")
    return e


def panel_data(g, B, a, device):
    cond = f"a{a}"
    dhgm = g.val(lambda: mt.crl_pol(B, cond, "greedy")["J"])
    u0 = g.val(lambda: mt.crl_pol(B, cond, "zero")["J"])
    vref = g.val(lambda: mt.roll_ref(B, a, "V_ref")) if B in mt.CTL_G else None
    runs = {}
    for alg, _, _ in SERIES:
        if alg == "lty":
            d = g.val(lambda: mt.lty_curve(B, a))
            if d is not None:
                runs[alg] = d
            continue
        d = g.val(lambda alg=alg: mt.curve(f"{alg}_{B}_a{a}_s0", complete=False))
        if d is None:
            continue
        if d["args"].get("n_eval") != N_SEL:
            raise ValueError(f"curve_{alg}_{B}_a{a}_s0.json: n_eval {d['args'].get('n_eval')} != {N_SEL}")
        runs[alg] = d
    if not runs:
        return None
    seeds = {tuple(d["eval_seeds"]) for d in runs.values()}
    assert len(seeds) == 1, (B, a, seeds)
    J0sel = selection_u0(B, a, seeds.pop(), device)["J"]
    T = next(iter(runs.values()))["T"]
    out = {"curves": {}, "T": T, "J0sel": J0sel, "J0score": u0,
           "dhgm": None if None in (dhgm, u0) else dhgm - u0,
           "vref": None if None in (vref, u0) else vref - u0}
    for alg, d in runs.items():
        if alg == "lty":
            recs = d["records"]
            x = np.array([r["epoch"] for r in recs], float) / d["iters"]
        else:
            recs = checkpoint_curve(d)
            x = np.array([r["steps"] for r in recs], float) / d["args"]["steps"]
        out["curves"][alg] = (x, np.array([r["J"] for r in recs], float) - J0sel)
    return out


def ywindow(p):
    ys = np.concatenate([y for _, y in p["curves"].values()])
    refs = [0.0] + [v for v in (p["dhgm"], p["vref"]) if v is not None]
    lo = min(refs + [float(ys.min())])
    hi = max(refs + [float(np.quantile(ys, 0.75))])
    return lo - 0.08 * (hi - lo), hi + 0.10 * (hi - lo)


def main():
    ap = mt.fig_argparser(__doc__)
    ap.add_argument("--device", default=None, help="device for the selection-stream J0 (default cuda:0 if "
                                                   "available)")
    args = ap.parse_args()
    device = args.device
    if device is None:
        try:
            import torch
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    g = mt.FigData("fig_rl_curves", args.partial)
    P = {(B, a): panel_data(g, B, a, device) for B in mt.RL_BENCH for a in (0, 1)}
    g.finish()

    plt = figstyle.apply()
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter

    fig, axes = plt.subplots(2, 5, figsize=(6.5, 3.4))
    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.115, top=0.868, wspace=0.52, hspace=0.40)
    for j, B in enumerate(mt.RL_BENCH):
        for a in (0, 1):
            ax = axes[a, j]
            p = P[(B, a)]
            ax.set_title(f"{B}, {BELIEF[B][a]}", fontsize=7.5, pad=3)
            if a == 1:
                ax.set_xlabel("fraction of budget", fontsize=7, labelpad=1)
            if j == 0:
                ax.set_ylabel(r"$J-J_0$", fontsize=8, labelpad=1)
            if p is None:
                continue
            for alg, _, color in SERIES:
                if alg in p["curves"]:
                    x, y = p["curves"][alg]
                    ax.plot(x, y, color=color, lw=0.7, alpha=0.85, marker="o", ms=1.2, zorder=3)
            ax.axhline(0.0, color=C_ZERO, lw=0.9, ls=":", zorder=2)
            if p["dhgm"] is not None:
                ax.axhline(p["dhgm"], color=C_DHGM, lw=1.0, ls="--", zorder=4)
            if p["vref"] is not None:
                ax.axhline(p["vref"], color=C_VREF, lw=0.8, ls="-.", zorder=4)
            ax.set_xscale("log")
            # first checkpoint at 1/150 of the budget (2T x 10^4 transitions, epoch 20)
            ax.set_xlim(1 / 150 / 1.45, 1.4)
            ax.xaxis.set_major_locator(FixedLocator([0.01, 0.1, 1]))
            ax.xaxis.set_major_formatter(FixedFormatter(["0.01", "0.1", "1"]))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_ylim(*ywindow(p))
            ax.yaxis.set_major_locator(plt.MaxNLocator(4))
            ax.tick_params(labelsize=6.5, pad=1.5)
            ax.grid(True, which="major", color="0.9", lw=0.4)
            print(f"{B} belief {a + 1}: J0 selection {p['J0sel']:.3f}, scoring {p['J0score']}; "
                  f"DHGM {p['dhgm']}" + (f", V^ref {p['vref']:+.3f}" if p["vref"] is not None else ""))
    handles = [Line2D([], [], color=c, lw=0.8, marker="o", ms=2.2) for _, _, c in SERIES]
    labels = [lab for _, lab, _ in SERIES]
    handles += [Line2D([], [], color=C_DHGM, lw=1.0, ls="--"), Line2D([], [], color=C_ZERO, lw=0.9, ls=":"),
                Line2D([], [], color=C_VREF, lw=0.8, ls="-.")]
    labels += ["DHGM greedy", "no control", r"reference value $V^{\mathrm{ref}}$"]
    fig.legend(handles, labels, loc="upper center", ncol=6, fontsize=7, frameon=False,
               bbox_to_anchor=(0.54, 1.0), handlelength=2.0, columnspacing=0.9, handletextpad=0.4)
    od = mt.PAPER / "figures"
    od.mkdir(exist_ok=True)
    fig.savefig(od / "rl_curves.pdf")
    plt.close(fig)
    print("wrote", od / "rl_curves.pdf")


if __name__ == "__main__":
    main()
