#!/usr/bin/env python3
r"""Figure: fraction of the no-control to full-information gap closed on
A2, B2 and M2, per feature map and policy, at both initial beliefs.

    frac = (J_0 - J) / (J_0 - J_FI),

a ratio of two paired means over the 50,000 common-random-number episodes of
the belief (rollout_<b>.json, frac_closed; J_FI is the full-information
feedback on the true state, on the same stream).  frac = 1 would match the
full-information policy.  Error bars span +-2 paired (delta-method)
standard errors.  Panels: (a, d) A2, (b, e) B2, (c, f) M2 with the tensor
maps; top row belief 1, bottom row belief 2.

Usage:  python fig_gap_closed.py [--partial]
"""

from __future__ import annotations

import numpy as np

import figstyle
import make_tables as mt

FEATS_1D = [(n, mt.KEY[n], mt.LABEL[n]) for n in mt.FEATS]
FEATS_2D = [(n, mt.KEY[n], mt.LABEL[n[:-1]]) for n in mt.TENSOR]
LABELS = {"A2": (r"$N(0,0.25)$", r"$\frac{1}{2}N(\pm1,0.0625)$"),
          "B2": (r"$N(0,0.5)$", r"$N(1.5,0.25)$"),
          "M2": (r"$N(0,I_2)$", r"$\frac{1}{2}N((0,\pm1),0.0625I_2)$")}
BENCH = [(B, FEATS_2D if B == "M2" else FEATS_1D, LABELS[B]) for B in mt.CTL_N]
MODES = [("exact", "greedy"), ("actor", "actor")]


def collect(g):
    data = {}
    for B, feats, _ in BENCH:
        for a in (0, 1):
            for mode, mname in MODES:
                for key, rkey, _ in feats:
                    v = g.val(lambda B=B, a=a, mode=mode, key=key: mt.n_frac(B, a, f"{mode}/{key}"))
                    if v is not None:
                        data[(B, a, mname, rkey)] = v
    return data


def main():
    args = mt.fig_argparser(__doc__).parse_args()
    g = mt.FigData("fig_gap_closed", args.partial)
    data = collect(g)
    g.finish()
    for B, feats, _ in BENCH:
        for a in (0, 1):
            fr = [data[k][0] for k in data if k[:2] == (B, a)]
            if fr:
                print(f"  {B} belief {a + 1}: frac {min(fr):+.3f} .. {max(fr):+.3f}")

    plt = figstyle.apply()
    from matplotlib import gridspec
    from matplotlib.lines import Line2D

    col = "#2a78d6"
    fig = plt.figure(figsize=(6.5, 3.75))
    gs = gridspec.GridSpec(2, 3, figure=fig, width_ratios=[8, 8, 6.6],
                           hspace=0.42, wspace=0.26, left=0.095, right=0.98,
                           bottom=0.235, top=0.862)
    off = {"greedy": -0.17, "actor": 0.17}
    for c, (B, feats, labels) in enumerate(BENCH):
        top = None
        for a in (0, 1):
            ax = fig.add_subplot(gs[a, c], sharex=top)
            top = top or ax
            x = np.arange(len(feats))
            lo, hi = np.inf, -np.inf
            for _, m in MODES:
                pts = [(j, *data[(B, a, m, f)]) for j, (_, f, _) in enumerate(feats) if (B, a, m, f) in data]
                if not pts:
                    continue
                j, fr, se = (np.array(v) for v in zip(*pts))
                ax.errorbar(j + off[m], fr, yerr=2 * se, fmt="o", ms=3.6,
                            mfc=col if m == "greedy" else "white", mec=col,
                            mew=0.9, ecolor=col, elinewidth=0.8, capsize=0, zorder=3)
                lo, hi = min(lo, (fr - 2 * se).min()), max(hi, (fr + 2 * se).max())
            if np.isfinite(lo):
                pad = 0.12 * max(hi - lo, 1e-3)
                lo, hi = lo - pad, hi + pad
                if lo < 0 < hi:
                    ax.axhline(0, color="0.35", lw=0.6, zorder=1)
                ax.set_ylim(lo, hi)
            ax.set_xlim(-0.6, len(feats) - 0.4)
            ax.grid(True, axis="y", color="0.9", lw=0.5)
            ax.set_xticks(x)
            ax.tick_params(axis="x", length=0)
            ax.set_title(f"({'abcdef'[3 * a + c]}) {B}, {labels[a]}", fontsize=9)
            if a == 1:
                ax.set_xticklabels([lab for _, _, lab in feats], rotation=40,
                                   ha="right", rotation_mode="anchor", fontsize=8)
            else:
                ax.tick_params(labelbottom=False)
            if c == 0:
                ax.set_ylabel("gap closed")
            ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    h = [Line2D([], [], marker="o", ls="", ms=4, mfc=col, mec=col, mew=0.9),
         Line2D([], [], marker="o", ls="", ms=4, mfc="white", mec=col, mew=0.9)]
    fig.legend(h, ["greedy policy", "actor\u2013critic policy"], loc="upper center",
               ncol=2, frameon=False, bbox_to_anchor=(0.53, 1.005),
               handletextpad=0.3, columnspacing=1.5)
    out = mt.PAPER / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "gap_closed.pdf")
    print("wrote", out / "gap_closed.pdf")


if __name__ == "__main__":
    main()
