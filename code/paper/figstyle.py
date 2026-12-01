"""Shared matplotlib style for the paper's figures."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
from matplotlib import font_manager                       # noqa: E402


def apply():
    names = {f.name for f in font_manager.fontManager.ttflist}
    serif = ["CMU Serif"] if "CMU Serif" in names else ["DejaVu Serif"]
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": serif,
        "mathtext.fontset": "cm",
        "axes.unicode_minus": True,
        "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.fontsize": 8,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 200,
    })
    return plt
