#!/usr/bin/env python3
r"""Figure: transfer of the RL and DHGM policies across initial beliefs.

One panel per benchmark (G2, G3, A2, B2, M2).  Rows: the DHGM greedy and
actor policies (Hermite network; tensor Hermite on M2) and the single SAC /
PPO / LTY run trained at belief 1 or 2 (its selected checkpoint).  Columns: the
two training beliefs and the transfer beliefs of compare_rl.json (mirror;
A2 well; M2 branchplus/branchminus).  Cells show the normalized cost
(J - J_FI)/(J_0 - J_FI) of compare_rl.json (norm_cost), with J_0 the
no-control and J_FI the full-information cost on the same stream; outlined
cells mark each baseline policy at its own training belief.  The values equal the
\res{RLx.<B>.<v>.norm.<pol>} keys; main() compares them with tables_poc.tex
when that file defines them.

Usage:  python fig_rl_transfer.py [--partial]
"""

from __future__ import annotations

import re

import numpy as np

import figstyle
import make_tables as mt

LABELS = {"G2": [r"$N(0,0.5)$", r"$N(1.5,0.25)$", r"$N(-1.5,0.25)$"],
          "G3": [r"$N(0,0.5)$", r"$N(1.5,0.25)$", r"$N(-1.5,0.25)$"],
          "A2": [r"$N(0,0.25)$", r"$\frac{1}{2}N(\pm1,0.0625)$", r"$N(-1,0.0625)$"],
          "B2": [r"$N(0,0.5)$", r"$N(1.5,0.25)$", r"$N(-1.5,0.25)$"],
          "M2": [r"$N(0,I_2)$", r"$\frac{1}{2}N((0,\pm1),0.0625I_2)$",
                 r"$N((0,1),0.0625I_2)$", r"$N((0,-1),0.0625I_2)$"]}
ROWS = [("greedy", "DHGM greedy"), ("actor", "DHGM actor\u2013critic"),
        ("sac1", "SAC, trained at (1)"), ("sac2", "SAC, trained at (2)"),
        ("ppo1", "PPO, trained at (1)"), ("ppo2", "PPO, trained at (2)"),
        ("lty1", "LTY, trained at (1)"), ("lty2", "LTY, trained at (2)")]


def collect(g):
    out = {}
    for B in mt.RL_BENCH:
        cs = mt.conds(B)
        Z = np.full((len(ROWS), len(cs)), np.nan)
        for j, (cond, _) in enumerate(cs):
            for i, (pol, _) in enumerate(ROWS):
                v = g.val(lambda B=B, c=cond, p=pol: mt.entry(mt.crl_pol(B, c, p), "results_rl/compare_rl.json",
                                                             "norm_cost", "mean"))
                if v is not None:
                    Z[i, j] = v
        out[B] = Z
    return out


def check(out):
    p = mt.PAPER / "tables_poc.tex"
    if not p.exists():
        return
    res = dict(re.findall(r"\\defres\{([^}]*)\}\{([^}]*)\}", p.read_text()))
    bad = n = 0
    for B in mt.RL_BENCH:
        for j in range(out[B].shape[1]):
            for i, (k, _) in enumerate(ROWS):
                key = f"RLx.{B}.{j + 1}.norm.{k}"
                if key in res and np.isfinite(out[B][i, j]):
                    n += 1
                    if abs(float(res[key].strip("$")) - round(out[B][i, j], 3)) > 1e-9:
                        bad += 1
                        print("  MISMATCH", key, res[key], out[B][i, j])
    print(f"  tables_poc.tex RLx keys: {bad} mismatches in {n} compared")


def main():
    args = mt.fig_argparser(__doc__).parse_args()
    g = mt.FigData("fig_rl_transfer", args.partial)
    out = collect(g)
    g.finish()
    check(out)
    for B in mt.RL_BENCH:
        print(B, "normalized cost (rows:", ", ".join(k for k, _ in ROWS), ")")
        for i, (k, _) in enumerate(ROWS):
            print(f"  {k:7s} " + "  ".join(f"{x:6.3f}" for x in out[B][i]))

    plt = figstyle.apply()
    from matplotlib import gridspec
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.patches import Rectangle
    import matplotlib.cm as cm

    vmax = 2.2
    norm = TwoSlopeNorm(vmin=0.0, vcenter=1.0, vmax=vmax)
    cmap = LinearSegmentedColormap.from_list(
        "div", ["#1c5cab", "#86b6ef", "#f0efec", "#f4a38c", "#c0392b"])
    cmap.set_bad("#f4f3f0")
    fig = plt.figure(figsize=(6.5, 5.6))
    outer = gridspec.GridSpec(2, 1, figure=fig, hspace=0.50, left=0.155,
                              right=0.985, top=0.96, bottom=0.135)
    top = outer[0].subgridspec(1, 3, width_ratios=[3, 3, 3], wspace=0.08)
    bot = outer[1].subgridspec(1, 3, width_ratios=[3, 4, 2], wspace=0.08)
    slots = [top[0], top[1], top[2], bot[0], bot[1]]
    for p, (B, slot) in enumerate(zip(mt.RL_BENCH, slots)):
        ax = fig.add_subplot(slot)
        Z = out[B]
        nr, nc = Z.shape
        ax.imshow(np.ma.masked_invalid(np.clip(Z, 0, vmax)), cmap=cmap, norm=norm, aspect="auto",
                  interpolation="nearest")
        for i in range(nr):
            for j in range(nc):
                z = Z[i, j]
                if not np.isfinite(z):
                    continue
                dark = z < 0.3 or z > 1.75
                ax.text(j, i, f"{z:.3f}", ha="center", va="center", fontsize=7.2,
                        color="white" if dark else "0.1")
        for i, (k, _) in enumerate(ROWS):
            if k[-1] in "12":
                j = int(k[-1]) - 1
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                       ec="0.05", lw=1.3, zorder=5))
        ax.axhline(1.5, color="white", lw=1.5)
        ax.set_xticks(range(nc))
        labs = [("(1) " if j == 0 else "(2) " if j == 1 else "") + lab
                for j, lab in enumerate(LABELS[B])]
        ax.set_xticklabels(labs, rotation=30, ha="right", rotation_mode="anchor", fontsize=7.2)
        ax.set_yticks(range(nr))
        if p in (0, 3):
            ax.set_yticklabels([lab for _, lab in ROWS], fontsize=7.8)
        else:
            ax.set_yticklabels([])
        ax.tick_params(length=0, pad=2)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(B, fontsize=9.5, pad=3)
    cax = fig.add_subplot(bot[2])
    pos = cax.get_position()
    cax.set_position([pos.x0 + 0.015, pos.y0, 0.022, pos.height])
    cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_ticks([0, 0.5, 1, 1.5, 2])
    cb.set_ticklabels(["0  full information", "0.5", "1  no control", "1.5", "2"])
    cb.ax.tick_params(labelsize=7.2, length=2)
    cb.outline.set_linewidth(0.5)
    cb.set_label(r"$(J-J_{\mathrm{FI}})/(J_0-J_{\mathrm{FI}})$", fontsize=8, labelpad=2)
    cb.ax.yaxis.set_label_position("left")
    od = mt.PAPER / "figures"
    od.mkdir(exist_ok=True)
    fig.savefig(od / "rl_transfer.pdf")
    print("wrote", od / "rl_transfer.pdf")


if __name__ == "__main__":
    main()
