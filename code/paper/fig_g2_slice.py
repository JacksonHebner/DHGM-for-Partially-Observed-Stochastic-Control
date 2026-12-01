#!/usr/bin/env python3
r"""Figure: the G2 reference solution on the Gaussian slice.

Panels at t = 0, y = 0 over unit-mass beliefs N(m, v):
  (a) the finite-difference reference V^ref = V_A + w;
  (b) the relative value of control (V_A - V^ref) / V_A, V_A the analytic
      uncontrolled (G1-type) value;
  (c) the reference control u_{h1} (RefControl), dashed where it saturates
      at -1; all five channels are printed in the summary;
  (d) the relative error of the Hermite greedy critic results_g2/ckpt_hermite.pt
      (colour range from the data); hatched: outside the component-mean range
      of the G2 TRAINING (collocation) measure (dc.collocation_scfg("G2"),
      stored in the fields file as mean_range).  The evaluation measure's
      mean range (dc.evaluation_scfg("G2"), U[-2, 2]) is stored as
      eval_mean_range: make_tables.py checks that the hatched bands lie
      outside it too, as the caption states.

At t = 0 WInterp uses only the last three stored time slices and
RefControl differentiates slice by slice, so only those slices are
extracted from results_g2/fd_reference_G2.npz (cached under $FIGCACHE).
The fields go to results_g2/g2_slice_fields.npz with the checkpoint's
SHA-256, read by --replot and make_tables.py (which refuses fields of
another checkpoint).  --verify-full checks bitwise agreement with the
full-payload path and reproduces the K = 1 held-out error of
results_g2/compare_g2.json (evaluation measure, seed 1234).
The reference payload (4.4 GB, results_g2/fd_reference_G2.npz) is not
tracked; dhgm_fd_baseline.py --benchmark G2 rebuilds it.  CPU, about a
minute when the slice cache exists.

Usage:
  TORCHDYNAMO_DISABLE=1 python fig_g2_slice.py [--verify-full] [--replot]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zipfile

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_tables as mt                                # noqa: E402

CODE = str(mt.CODE)
FIGDIR = str(mt.PAPER / "figures")
sys.path.insert(0, CODE)

import numpy as np                                      # noqa: E402
import torch                                            # noqa: E402
from numpy.lib import format as npf                     # noqa: E402

from dhgm_common import (AnalyticSolution, Model,       # noqa: E402
                         batch_from_params, collocation_scfg,
                         evaluation_scfg, load_net, sample_mixtures)
from dhgm_fd_baseline import (RefControl, WInterp,      # noqa: E402
                              analytic_W, load_reference, reference_value)
from dhgm_compare import SPECS, net_value, terminal_pairing  # noqa: E402

torch.set_default_dtype(torch.float64)

REF_PATH = os.path.join(CODE, "results_g2", "fd_reference_G2.npz")
CKPT_PATH = os.path.join(CODE, "results_g2", "ckpt_hermite.pt")
CACHE_DIR = os.environ.get("FIGCACHE", "/scratch/hebner/tmp/figcache")
FIELDS_PATH = os.path.join(CODE, mt.G2_SLICE)

# plotting window, inside the stored FD crop
M_LIM = (-3.0, 3.0)
V_LIM = (0.04, 4.0)
N_M, N_V = 241, 199
CTRL_NAMES = ("u_th", "u_ka", "u_h1", "u_h2", "u_s")


# reading the reference payload

def _read_exact(fh, n):
    out = bytearray()
    while len(out) < n:
        chunk = fh.read(min(n - len(out), 1 << 28))
        if not chunk:
            raise EOFError("truncated w.npy member")
        out += chunk
    return bytes(out)


def load_last_slices(path, n_last=3):
    """Stream the w.npy member of the payload and keep the last n_last time
    slices.  Returns dict(m, v, y, taus, T, w) with taus / w restricted to
    those slices."""
    st = os.stat(path)
    key = f"g2ref_last{n_last}_{st.st_size}_{int(st.st_mtime)}.npz"
    cpath = os.path.join(CACHE_DIR, key)
    if os.path.exists(cpath):
        z = np.load(cpath)
        return {k: z[k] for k in z.files}
    t0 = time.time()
    with zipfile.ZipFile(path) as zf:
        small = {k: np.load(zf.open(f"{k}.npy"))
                 for k in ("m", "v", "y", "taus", "T")}
        with zf.open("w.npy") as fh:
            version = npf.read_magic(fh)
            if version == (1, 0):
                shape, fortran, dtype = npf.read_array_header_1_0(fh)
            else:
                shape, fortran, dtype = npf.read_array_header_2_0(fh)
            assert not fortran and len(shape) == 4, (shape, fortran)
            per = int(np.prod(shape[1:])) * dtype.itemsize
            skip = (shape[0] - n_last) * per
            while skip > 0:
                got = len(fh.read(min(skip, 1 << 28)))
                if got == 0:
                    raise EOFError("truncated w.npy member")
                skip -= got
            buf = _read_exact(fh, n_last * per)
    w = np.frombuffer(buf, dtype=dtype).reshape((n_last,) + tuple(shape[1:]))
    out = dict(small, taus=small["taus"][-n_last:], w=np.array(w))
    assert len(small["taus"]) == shape[0]
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez(cpath, **out)
    print(f"  extracted last {n_last} of {shape[0]} slices "
          f"({time.time() - t0:.0f}s) -> {cpath}", flush=True)
    return out


def ref_objects(z, mdl, ana):
    """(WInterp of w, RefControl) on the extracted slices: RefControl's
    __init__ replayed on arrays instead of a path."""
    m, v, y, taus, W, T = z["m"], z["v"], z["y"], z["taus"], z["w"], \
        float(z["T"])
    interp = WInterp(m, v, y, taus, W, T, oob="raise")
    rc = RefControl.__new__(RefControl)
    rc.mdl, rc.ana, rc.oob_policy = mdl, ana, "raise"
    d = {"m": np.gradient(W, m, axis=1),
         "v": np.gradient(W, v, axis=2),
         "y": np.gradient(W, y, axis=3)}
    d["mm"] = np.gradient(d["m"], m, axis=1)
    d["my"] = np.gradient(d["m"], y, axis=3)
    rc.interp = {k: WInterp(m, v, y, taus, g, T, oob="raise")
                 for k, g in d.items()}
    return interp, rc


# computation

def compute(verify_full=False):
    mdl = Model(benchmark="G2")
    # dhgm_compare.py's analytic uncontrolled baseline
    ana = AnalyticSolution(Model(benchmark="G1", sigma12=mdl.sigma12,
                                 gamma=mdl.gamma))
    mg = np.linspace(*M_LIM, N_M)
    vg = np.linspace(*V_LIM, N_V)
    MM, VV = np.meshgrid(mg, vg, indexing="xy")          # (N_V, N_M)
    mq, vq = MM.ravel(), VV.ravel()
    yq = np.zeros_like(mq)
    tq = np.zeros_like(mq)
    cq = np.ones_like(mq)

    z = load_last_slices(REF_PATH)
    interp, rc = ref_objects(z, mdl, ana)
    v_ref = reference_value(interp, ana, cq, mq, vq, yq, tq)
    v_a = analytic_W(ana, mq, vq, yq, tq)
    u_ref = rc(mq, vq, yq, tq)                            # (5, n)

    if verify_full:
        t0 = time.time()
        wi_full = load_reference(REF_PATH, oob="raise")
        rc_full = RefControl(REF_PATH, mdl, ana, oob="raise")
        v_full = reference_value(wi_full, ana, cq, mq, vq, yq, tq)
        u_full = rc_full(mq, vq, yq, tq)
        print(f"  verify-full ({time.time() - t0:.0f}s): max|dV| "
              f"{np.abs(v_full - v_ref).max():.3e}, max|du| "
              f"{np.abs(u_full - u_ref).max():.3e}", flush=True)
        assert np.array_equal(v_full, v_ref) and np.array_equal(u_full, u_ref)

    # the network on the same beliefs (dhgm_compare's K = 1 path)
    lift, net, mdl_ck = load_net(CKPT_PATH, "cpu")
    assert mdl_ck == mdl, (mdl_ck, mdl)
    spec = SPECS["G2"]
    v_net = np.empty_like(v_ref)
    for i in range(0, len(mq), 8192):
        sl = slice(i, i + 8192)
        params = (cq[sl, None], mq[sl, None], vq[sl, None], yq[sl], tq[sl])
        bn = batch_from_params(lift, mdl_ck, *params)
        v_net[sl] = net_value(net, mdl_ck, bn, "cpu",
                              terminal_pairing(spec, mdl_ck, bn, params))

    if verify_full:
        # reproduce dhgm_compare.py's K = 1 score (seed-1234 stream of the
        # evaluation measure)
        rng_g = np.random.default_rng(1234)
        gauss = sample_mixtures(rng_g, 16384, evaluation_scfg("G2", K_max=1), mdl.T)
        rg, mgs, vgs, ygs, tgs = gauss
        vr = reference_value(wi_full, ana, rg[:, 0], mgs[:, 0], vgs[:, 0],
                             ygs, tgs)
        bn = batch_from_params(lift, mdl_ck, *gauss)
        vn = net_value(net, mdl_ck, bn, "cpu",
                       terminal_pairing(spec, mdl_ck, bn, gauss))
        e = float(np.abs(vn - vr).mean() / np.abs(vr).mean())
        e_rep = mt.ctl_acc("G2", "exact", "hermite")["err"]
        print(f"  K=1 stream mean rel. err. {e:.6e} (compare_g2.json "
              f"{e_rep:.6e})", flush=True)
        assert abs(e - e_rep) <= 1e-9 * e_rep

    shp = MM.shape
    return {"m": mg, "v": vg, "V_ref": v_ref.reshape(shp),
            "V_A": v_a.reshape(shp), "u_ref": u_ref.reshape((5,) + shp),
            "V_net": v_net.reshape(shp),
            # component means sampled in training (panel (d) hatches beyond)
            "mean_range": np.array([collocation_scfg("G2").mean_lo,
                                    collocation_scfg("G2").mean_hi]),
            # the evaluation measure's means (held-out comparisons)
            "eval_mean_range": np.array([evaluation_scfg("G2").mean_lo,
                                         evaluation_scfg("G2").mean_hi]),
            "ckpt_sha256": np.array(mt.sha256(CKPT_PATH))}


def summarize(F):
    out = {}
    rel_ctrl = (F["V_A"] - F["V_ref"]) / F["V_A"]
    rel_err = np.abs(F["V_net"] - F["V_ref"]) / np.abs(F["V_ref"])
    for k, a in (("V_ref", F["V_ref"]), ("V_A", F["V_A"]),
                 ("V_A_minus_V_ref", F["V_A"] - F["V_ref"]),
                 ("rel_value_of_control", rel_ctrl),
                 ("net_rel_err", rel_err)):
        out[k] = {"min": float(a.min()), "max": float(a.max()),
                  "mean": float(a.mean())}
    for j, n in enumerate(CTRL_NAMES):
        a = F["u_ref"][j]
        out[n] = {"min": float(a.min()), "max": float(a.max()),
                  "mean": float(a.mean()),
                  "frac_saturated": float((np.abs(a) > 1 - 1e-9).mean())}
    return out


# plotting

def plot(F, out_base):
    import figstyle
    plt = figstyle.apply()

    m, v = F["m"], F["v"]
    ext = dict(shading="gouraud", rasterized=True)
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.3), sharey=True,
                             constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.03)
    lw = 0.45

    def cbar(im, ax, label, ticks=None, **kw):
        cb = fig.colorbar(im, ax=ax, location="top", shrink=0.92,
                          aspect=16, pad=0.025, ticks=ticks, **kw)
        cb.set_label(label, labelpad=3, fontsize=9.5)
        cb.ax.tick_params(labelsize=7.5, length=2, pad=1, width=0.5)
        cb.outline.set_linewidth(0.5)
        return cb

    def clab(ax, cs, field, spots, fmt="%g"):
        """Contour labels where each level crosses row v on the given side
        of m = 0."""
        pos = []
        for lev, vt, side in spots:
            j = int(np.argmin(np.abs(v - vt)))
            row = field[j]
            sel = (m * side) >= 0
            mm, rr = m[sel], row[sel]
            d = rr - lev
            k = np.nonzero(d[:-1] * d[1:] < 0)[0]      # NaN-safe
            if len(k):
                i = k[0]
                f = (lev - rr[i]) / (rr[i + 1] - rr[i])
                pos.append((mm[i] + f * (mm[i + 1] - mm[i]), v[j]))
        if pos:
            ax.clabel(cs, cs.levels, inline=True,
                      inline_spacing=2, fontsize=8, fmt=fmt, manual=pos)

    # (a) reference value
    ax = axes[0]
    im = ax.pcolormesh(m, v, F["V_ref"], cmap="viridis", **ext)
    cbar(im, ax, r"$V^{\mathrm{ref}}(0,N(m,v),0)$", ticks=[2, 3, 4, 5])
    cs = ax.contour(m, v, F["V_ref"], levels=[1.5, 2, 2.5, 3, 3.5, 4, 4.5],
                    colors="w", linewidths=lw, alpha=0.8)
    clab(ax, cs, F["V_ref"], [(2, 0.9, 1), (3, 1.9, 1)])
    # (b) relative value of control
    ax = axes[1]
    rel = 100 * (F["V_A"] - F["V_ref"]) / F["V_A"]
    im = ax.pcolormesh(m, v, rel, cmap="magma", vmin=25, vmax=55, **ext)
    cbar(im, ax, r"$(\mathsf{V}_A-V^{\mathrm{ref}})/\mathsf{V}_A$  [%]",
         ticks=[30, 40, 50])
    cs = ax.contour(m, v, rel, levels=[30, 35, 40, 45, 50], colors="w",
                    linewidths=lw, alpha=0.8)
    clab(ax, cs, rel, [(30, 0.5, 1), (40, 1.9, 1)])
    # (c) reference control of the observation-gain channel u_{h1}
    ax = axes[2]
    uh1 = F["u_ref"][2]
    im = ax.pcolormesh(m, v, uh1, cmap="Blues_r", vmin=-1, vmax=0, **ext)
    cbar(im, ax, r"reference control $u_{h_1}^{\mathrm{ref}}$",
         ticks=[-1, -0.5, 0])
    cs = ax.contour(m, v, uh1, levels=[-0.75, -0.5, -0.25, -0.1],
                    colors="k", linewidths=lw, alpha=0.8,
                    negative_linestyles="solid")
    clab(ax, cs, uh1, [(-0.1, 0.3, -1), (-0.25, 0.9, 1), (-0.5, 1.9, 1),
                       (-0.75, 2.9, 1)])
    # saturation boundary u_{h1} = -1 (control box active)
    ax.contour(m, v, uh1, levels=[-1 + 1e-6], colors="w",
               linewidths=0.8, linestyles="--")
    # (d) network error; hatched: means outside the training range
    # (mean_range).  Colour range: the 99th percentile over the trained
    # means, rounded up to a nice value
    ax = axes[3]
    err = 100 * np.abs(F["V_net"] - F["V_ref"]) / np.abs(F["V_ref"])
    lo_m, hi_m = (float(x) for x in F["mean_range"])
    err_in = np.where((m >= lo_m)[None, :] & (m <= hi_m)[None, :], err, np.nan)
    q = float(np.nanquantile(err_in, 0.99))
    nice = [0.05, 0.1, 0.2, 0.5, 1, 2, 4, 5, 10, 20, 50, 100]
    vmax = next((x for x in nice if x >= q), q)
    im = ax.pcolormesh(m, v, err, cmap="Oranges", vmin=0, vmax=vmax, **ext)
    ticks = np.linspace(0, vmax, 5)
    cbar(im, ax, r"$|V^\theta-V^{\mathrm{ref}}|/V^{\mathrm{ref}}$  [%]",
         ticks=ticks, extend="max", format="%g")
    levels = [x * vmax for x in (0.125, 0.25, 0.5, 0.75)]
    cs = ax.contour(m, v, err_in, levels=levels, colors="k",
                    linewidths=lw, alpha=0.7)
    clab(ax, cs, err_in, [(levels[0], 3.4, 1), (levels[1], 1.6, 1),
                          (levels[2], 0.5, -1)])
    for edge, far in ((lo_m, -3.2), (hi_m, 3.2)):
        if abs(edge) < abs(far):
            ax.axvspan(edge, far, fc=(0.55, 0.55, 0.55, 0.45),
                       ec=(0.25, 0.25, 0.25, 0.5), hatch="////", lw=0)
            ax.axvline(edge, color="0.25", lw=0.6, ls="--")

    for i, ax in enumerate(axes):
        ax.set_xlabel(r"mean $m$")
        ax.text(0.04, 0.96, f"({'abcd'[i]})", transform=ax.transAxes,
                ha="left", va="top", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.15", fc="w", ec="none",
                          alpha=0.85))
        ax.set_xticks([-2, 0, 2])
        ax.set_xlim(*M_LIM)
        ax.set_ylim(*V_LIM)
        ax.set_yticks([1, 2, 3, 4])
    axes[0].set_ylabel(r"variance $v$")
    fig.savefig(out_base + ".pdf", dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-full", action="store_true")
    ap.add_argument("--out", default=os.path.join(FIGDIR,
                                                  "g2_reference_slice"))
    ap.add_argument("--replot", action="store_true",
                    help="reuse the saved computed fields (plot only)")
    args = ap.parse_args()
    t0 = time.time()
    if args.replot:
        with np.load(FIELDS_PATH) as z:
            F = {k: z[k] for k in z.files}
        assert "mean_range" in F and "eval_mean_range" in F, \
            "fields predate mean_range/eval_mean_range; rerun without --replot"
        assert str(F.get("ckpt_sha256")) == mt.sha256(CKPT_PATH), \
            f"{CKPT_PATH} changed since {FIELDS_PATH}; rerun without --replot"
    else:
        F = compute(verify_full=args.verify_full)
        np.savez(FIELDS_PATH, **F)
    S = summarize(F)
    print(json.dumps(S, indent=1))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    plot(F, args.out)
    print(f"written {args.out}.pdf ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
