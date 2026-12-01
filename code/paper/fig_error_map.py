"""Heat map of mean relative value error (%), feature maps x benchmarks.

Columns: G1, A1, B1, M1 (tensor maps; only hermite/mixture/cdf rows) and the
controlled G2, G3 (greedy critics, single-Gaussian beliefs).  Below the
error, the small numbers are the regression error in parentheses and the
held-out RMS residual in brackets (for G2/G3 on the full mixture stream).
Data: make_tables accessors (unc_acc, unc_reg, ctl_acc, ctl_reg).

Usage:  python fig_error_map.py [--partial]
"""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm

import feature_style as fs
import figstyle
import make_tables as mt

COLUMNS = ["G1", "A1", "B1", "M1", "G2", "G3"]
COL_LABEL = {"M1": "M1 (tensor)"}


def gather(g):
    err = np.full((len(fs.FEATS), len(COLUMNS)), np.nan)
    reg = np.full_like(err, np.nan)
    res = np.full_like(err, np.nan)
    for j, B in enumerate(COLUMNS):
        for i, n in enumerate(fs.FEATS):
            if B in mt.UNC or B == "M1":
                name = mt.TENSOR_OF.get(n) if B == "M1" else n
                if name is None:
                    continue
                a = g.val(lambda B=B, k=name: mt.unc_acc(B, k))
                r = g.val(lambda B=B, k=name: mt.unc_reg(B, k))
                if a:
                    err[i, j], res[i, j] = a["err"], a["res"]
                if r:
                    reg[i, j] = r["reg"]
            else:
                a = g.val(lambda B=B, n=n: mt.ctl_acc(B, "exact", n))
                r = g.val(lambda B=B, n=n: mt.ctl_reg(B, n))
                if a:
                    err[i, j], res[i, j] = a["err"], a["res"]
                if r is not None:
                    reg[i, j] = r
    return 100 * err, 100 * reg, res


def fmt(v, floor):
    """Two significant figures, no exponent; values below `floor` print as '<floor'."""
    if not np.isfinite(v):
        return "--"
    if v >= 10:
        return f"{v:.0f}"
    if v >= 1:
        return f"{v:.1f}"
    if v < floor:
        return "<" + f"{floor:f}".rstrip("0")
    e = int(np.floor(np.log10(v)))
    dec = max(0, 1 - e)  # two significant figures
    s = f"{v:.{dec}f}"
    if abs(float(s)) >= 10.0 ** (e + 1):  # rounding carried into the next decade
        s = f"{v:.{max(0, dec - 1)}f}"
    return s


def main():
    args = mt.fig_argparser(__doc__).parse_args()
    g = mt.FigData("fig_error_map", args.partial)
    err, reg, res = gather(g)
    g.finish()
    plt = figstyle.apply()
    cmap = LinearSegmentedColormap.from_list("blues", fs.BLUE_RAMP)
    cmap.set_bad("#f4f3f0")
    norm = LogNorm(vmin=3e-4, vmax=2e2)

    fig, ax = plt.subplots(figsize=(6.5, 4.1))
    masked = np.ma.masked_invalid(np.clip(err, 3e-4, None))
    im = ax.imshow(masked, cmap=cmap, norm=norm, aspect="auto")
    for i in range(err.shape[0]):
        for j in range(err.shape[1]):
            v = err[i, j]
            if not np.isfinite(v):
                continue
            dark = norm(max(v, 3e-4)) > 0.58
            small = "#f4f7fc" if dark else "#2e2d2a"
            ax.text(j, i - 0.22, fmt(v, 1e-4), ha="center", va="center", fontsize=8.5,
                    color="white" if dark else fs.INK)
            ax.text(j, i + 0.08, f"({fmt(reg[i, j], 1e-3)})", ha="center", va="center",
                    fontsize=7, color=small)
            ax.text(j, i + 0.335, f"[{fmt(res[i, j], 1e-5)}]", ha="center", va="center",
                    fontsize=7, color=small)
    ax.set_xticks([])
    for j, c in enumerate(COLUMNS):
        ax.text(j, -0.62, COL_LABEL.get(c, c), ha="center", va="bottom", fontsize=9, color=fs.INK)
    ax.set_yticks(range(len(fs.FEATS)), [fs.LABEL[n] for n in fs.FEATS])
    ax.tick_params(length=0, pad=3)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    # separators: linear | nonlinear feature maps, uncontrolled | controlled benchmarks
    ax.axhline(4.5, color="white", lw=3)
    ax.axvline(3.5, color="white", lw=3)
    for x0, x1, lab in ((-0.45, 3.4, "uncontrolled"), (3.6, 5.45, "controlled, greedy policy")):
        ax.plot([x0, x1], [-1.12, -1.12], color=fs.INK2, lw=0.6, clip_on=False)
        ax.text(0.5 * (x0 + x1), -1.2, lab, ha="center", va="bottom", fontsize=8.5, color=fs.INK2)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, aspect=18)
    cb.set_label("mean relative value error (%)", fontsize=8.5)
    cb.ax.tick_params(labelsize=7.5, width=0.5, length=2)
    ticks = [1e-3, 1e-2, 1e-1, 1, 10, 100]
    cb.set_ticks(ticks, labels=["0.001", "0.01", "0.1", "1", "10", "100"])
    cb.ax.minorticks_off()
    cb.outline.set_linewidth(0.5)
    fig.tight_layout()
    out = mt.PAPER / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "error_map.pdf")
    print("wrote", out / "error_map.pdf")


if __name__ == "__main__":
    main()
