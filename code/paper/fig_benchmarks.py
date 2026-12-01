#!/usr/bin/env python3
r"""Figure: drift and cost of the nonlinear benchmark families.

Panels: (a) A, asymmetric double well; (b) B, unstable drift, with the
y-cost as inset; (c) M, ring oscillator (streamlines over the cost).  The
cost amplitudes are read from dhgm_common.Model (regime 5):
  A: g(x) = bump_G [(1 + bump_asym) - bump_asym e^{-(x+x*)^2/2w^2} - e^{-(x-x*)^2/2w^2}]
     = 4 - 3 e^{-(x+1)^2/2w^2} - e^{-(x-1)^2/2w^2},  w = 0.35;
  B: g(x, y) = bump_B x^2 + bump_B (1 - e^{-y^2/2 wy^2}) = x^2 + 1 - e^{-y^2/2};
  M: g(x) = bump_G_M (1 - e^{-|x - x* e1|^2/2w^2}) = 4 (1 - e^{-2|x - e1|^2}).
Every run checks the closed forms below against Model.drift_fn,
bump_cost_derivs, obs_cost_derivs and carousel_g.

Usage:  CUDA_VISIBLE_DEVICES='' python fig_benchmarks.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import figstyle  # noqa: E402
import make_tables as mt  # noqa: E402

sys.path.insert(0, str(mt.CODE))
import dhgm_common as dc  # noqa: E402

MA, MB, MM = dc.Model(benchmark="A1"), dc.Model(benchmark="B1"), dc.Model(benchmark="M1")


def drift_a(x):
    th = np.tanh(x)
    return MA.mu_a * th * (1.0 - th ** 2 / np.tanh(MA.x_star) ** 2)


def cost_a(x):
    w2 = MA.bump_w ** 2
    return MA.bump_G * ((1.0 + MA.bump_asym)
                        - MA.bump_asym * np.exp(-(x + MA.x_star) ** 2 / (2 * w2))
                        - np.exp(-(x - MA.x_star) ** 2 / (2 * w2)))


def drift_b(x):
    return MB.b_amp * MB.mu_b * np.tanh(MB.mu_b * x)


def cost_b_x(x):
    return MB.bump_B * x ** 2


def cost_b_y(y):
    return MB.bump_B * (1.0 - np.exp(-y ** 2 / (2 * MB.bump_wy ** 2)))


def drift_m(x1, x2):
    s = x1 ** 2 + x2 ** 2
    f = np.tanh(1.0 - s)
    q = 1.0 / np.sqrt(1.0 + s)
    return (f * x1 - x2) * q, (f * x2 + x1) * q


def cost_m(x1, x2):
    return MM.bump_G_M * (1.0 - np.exp(-((x1 - MM.x_star) ** 2 + x2 ** 2) / (2 * MM.bump_w ** 2)))


def check_against_code():
    """Compare the closed forms above with the repository's model code."""
    x = np.linspace(-3, 3, 121)
    err = {
        "A drift": np.abs(MA.drift_fn(x) - drift_a(x)).max(),
        "A cost": np.abs(dc.bump_cost_derivs(MA, x)[0] - cost_a(x)).max(),
        "B drift": np.abs(MB.drift_fn(x) - drift_b(x)).max(),
        "B x-cost": np.abs(dc.bump_cost_derivs(MB, x)[0] - cost_b_x(x)).max(),
        "B y-cost": np.abs(dc.obs_cost_derivs(MB, x)[0] - cost_b_y(x)).max(),
    }
    g1, g2 = np.meshgrid(np.linspace(-2, 2, 41), np.linspace(-2, 2, 41))
    pts = np.stack([g1, g2], axis=-1)
    b = MM.drift_fn(pts)
    d1, d2 = drift_m(g1, g2)
    err["M drift"] = max(np.abs(b[..., 0] - d1).max(), np.abs(b[..., 1] - d2).max())
    err["M cost"] = np.abs(dc.carousel_g(MM, pts) - cost_m(g1, g2)).max()
    for k, v in err.items():
        print(f"  {k:9s} max |code - formula| = {v:.2e}")
        assert v < 1e-12, k
    # the regime-5 constants the caption and the paper's displays state
    assert dc.COST_REGIME == mt.COST_REGIME == 5
    assert (MA.bump_G, MA.bump_asym, MA.bump_w, MA.mu_a, MA.x_star) == (1.0, 3.0, 0.35, 4.0, 1.0)
    assert (MB.bump_B, MB.bump_wy, MB.mu_b, MB.b_amp) == (1.0, 1.0, 1.0, 1.0 / 3.0)
    assert (MM.bump_G_M, MM.bump_w, MM.x_star) == (4.0, 0.5, 1.0)


def amp(a, term):
    """'term' with a coefficient unless it is one: amp(1, 'x^2') = 'x^2'."""
    return term if a == 1 else f"{a:g}{term}"


def main():
    check_against_code()
    plt = figstyle.apply()
    from matplotlib import gridspec
    from matplotlib.colors import LinearSegmentedColormap

    ink = "0.15"
    c_drift = "#2a78d6"
    c_cost = "#eb6834"

    fig = plt.figure(figsize=(6.5, 2.35))
    gs = gridspec.GridSpec(2, 3, figure=fig, width_ratios=[1.0, 1.0, 1.04],
                           height_ratios=[1.0, 1.25], hspace=0.12, wspace=0.42,
                           left=0.075, right=0.925, bottom=0.17, top=0.9)
    x = np.linspace(-2.5, 2.5, 501)

    def drift_axis(ax, f, eq_stable, eq_unstable, title, ylim):
        ax.axhline(0, color="0.75", lw=0.5, zorder=0)
        ax.plot(x, f(x), color=c_drift, lw=1.3)
        for e in eq_unstable:
            ax.plot([e], [0], "o", ms=4, mfc="white", mec=ink, mew=0.8, zorder=3)
        for e in eq_stable:
            ax.plot([e], [0], "o", ms=4, mfc=ink, mec=ink, mew=0.8, zorder=3)
        ax.set_ylim(*ylim)
        ax.set_xlim(x[0], x[-1])
        ax.tick_params(labelbottom=False)
        ax.set_title(title, loc="left", fontsize=9.5)

    # (a) asymmetric double well ---------------------------------------------
    xs = MA.x_star
    axd = fig.add_subplot(gs[0, 0])
    drift_axis(axd, drift_a, [-xs, xs], [0.0], r"(a) A: asymmetric double well", (-3.2, 3.2))
    axd.set_ylabel("drift", fontsize=9)
    axd.text(0.03, 0.1, r"$4\,\tanh x\,(1-\tanh^2 x/\tanh^2 1)$",
             transform=axd.transAxes, ha="left", va="bottom", color=c_drift, fontsize=7.5)
    axc = fig.add_subplot(gs[1, 0], sharex=axd)
    axc.plot(x, cost_a(x), color=c_cost, lw=1.3)
    top = MA.bump_G * (1 + MA.bump_asym)
    axc.set_ylim(0, 1.13 * top)
    axc.set_yticks(np.arange(0, top + 0.5, 1.0))
    axc.set_xlabel("$x$", labelpad=1)
    axc.set_ylabel("cost", fontsize=9)
    dl, dr = MA.bump_asym * MA.bump_G, MA.bump_G
    axc.annotate(f"depth {dl:g}", xy=(-xs - 0.05, cost_a(-xs) + 0.3), xytext=(-2.45, 0.52 * top),
                 fontsize=7, color=ink, arrowprops=dict(arrowstyle="-", lw=0.5, color="0.4"))
    axc.annotate(f"depth {dr:g}", xy=(xs + 0.05, cost_a(xs) + 0.1), xytext=(1.3, 0.42 * top),
                 fontsize=7, color=ink, arrowprops=dict(arrowstyle="-", lw=0.5, color="0.4"))

    # (b) unstable drift ------------------------------------------------------
    axd = fig.add_subplot(gs[0, 1])
    drift_axis(axd, drift_b, [], [0.0], r"(b) B: unstable drift", (-1.35, 1.35))
    axd.text(0.97, 0.1, r"$\frac{1}{3}\tanh x$", transform=axd.transAxes, ha="right",
             va="bottom", color=c_drift, fontsize=8.5)
    axc = fig.add_subplot(gs[1, 1], sharex=axd)
    axc.plot(x, cost_b_x(x), color=c_cost, lw=1.3)
    ymax = cost_b_x(x[-1])
    axc.set_ylim(-0.06 * ymax, 1.36 * ymax)
    axc.set_xlabel("$x$", labelpad=1)
    axc.text(0.97, 0.9, rf"${amp(MB.bump_B, 'x^2')}$", transform=axc.transAxes, ha="right",
             va="top", color=c_cost, fontsize=8.5)
    ins = axc.inset_axes([0.31, 0.47, 0.38, 0.46])
    yy = np.linspace(-3, 3, 301)
    ins.plot(yy, cost_b_y(yy), color=c_cost, lw=1.0, ls=(0, (3, 1.2)))
    ins.set_xlim(-3, 3)
    ins.set_ylim(-0.08 * MB.bump_B, 1.68 * MB.bump_B)
    ins.set_xticks([-2, 0, 2])
    ins.set_yticks([0, MB.bump_B])
    ins.tick_params(labelsize=6, length=1.5, pad=1)
    for s in ins.spines.values():
        s.set_linewidth(0.4)
    ins.set_xlabel("$y$", fontsize=6.5, labelpad=0)
    ylab = (r"$1-e^{-y^2/2}$" if MB.bump_B == 1 else rf"${MB.bump_B:g}(1-e^{{-y^2/2}})$")
    ins.text(0.5, 0.93, ylab, transform=ins.transAxes, ha="center", va="top", fontsize=6.5, color=c_cost)

    # (c) ring oscillator -----------------------------------------------------
    ax = fig.add_subplot(gs[:, 2])
    L = 2.2
    g = np.linspace(-L, L, 401)
    X1, X2 = np.meshgrid(g, g)
    # darker = higher cost
    cmap = LinearSegmentedColormap.from_list("cost", ["#ffffff", "#fbdccb", "#f2a37f"])
    im = ax.pcolormesh(g, g, cost_m(X1, X2), cmap=cmap, vmin=0, vmax=MM.bump_G_M,
                       shading="gouraud", rasterized=True)
    gs_ = np.linspace(-L, L, 41)
    S1, S2 = np.meshgrid(gs_, gs_)
    U, V = drift_m(S1, S2)
    ax.streamplot(gs_, gs_, U, V, color=c_drift, linewidth=0.6, density=0.75,
                  arrowsize=0.55, arrowstyle="-|>")
    th = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(th), np.sin(th), color="white", lw=1.4)
    ax.plot(np.cos(th), np.sin(th), color=ink, lw=0.7, ls=(0, (3, 2)))
    ax.plot([MM.x_star], [0], "o", ms=3.5, mfc="white", mec=ink, mew=0.7)
    ax.set_xlim(-L, L)
    ax.set_ylim(-L, L)
    ax.set_aspect("equal")
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_yticks([-2, -1, 0, 1, 2])
    ax.set_xlabel("$x_1$", labelpad=1)
    ax.set_ylabel("$x_2$", labelpad=0)
    ax.set_title(r"(c) M: ring oscillator", loc="left", fontsize=9.5)
    cax = ax.inset_axes([1.05, 0.0, 0.05, 1.0])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks(np.linspace(0, MM.bump_G_M, 3))
    cb.ax.tick_params(labelsize=7, length=2)
    cb.set_label("cost", fontsize=8, labelpad=1)
    cb.outline.set_linewidth(0.5)

    od = mt.PAPER / "figures"
    od.mkdir(exist_ok=True)
    fig.savefig(od / "benchmarks.pdf")
    print("wrote", od / "benchmarks.pdf")


if __name__ == "__main__":
    main()
