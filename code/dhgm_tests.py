"""
Verification suite for dhgm_common and the reference solvers.

Run from code/:  python3 dhgm_tests.py [--smoke] [--mc] [--mc-hp]
  --smoke   also run short training smokes (exact and actor-dsgnar); run
            them eagerly: TORCHDYNAMO_DISABLE=1 python3 dhgm_tests.py --smoke
  --mc      also run the CPU Monte Carlo check of the G1 analytic value
  --mc-hp   also run the high-precision GPU Monte Carlo check

The default suite covers analytic references, pairing quadratures against
closed forms, autodiff vs hand-computed residuals, the nonlinear charts,
controlled Hamiltonians and inner minimisers, the FD / kernel / fully
observed reference solvers and the DSGNAR interface.  Checks that cannot
run here (no CUDA, reference payload not built) are reported as skips.
"""

import contextlib
import sys

import numpy as np
import torch

from dhgm_common import (AnalyticSolution, CDFLifting, EntropicLifting,
                         FourierLifting, GaussianMomentLifting,
                         HellingerLifting, HermiteLifting,
                         MixtureLifting,
                         Model, MomentLifting, SamplerConfig,
                         WindowedQuantileLifting, _legendre_windows_np,
                         collocation_scfg, hjb_residual, lifting_for,
                         make_batch_np, model_pairings,
                         resolved_lift_kwargs, residual_at_truth,
                         sample_mixtures, sample_mixtures2, to_torch)

torch.set_default_dtype(torch.float64)


def check(name, value, tol):
    status = "ok " if value < tol else "FAIL"
    print(f"[{status}] {name:55s} {value:.3e}  (tol {tol:.0e})")
    return value < tol


# Checks that could not run here; any skip turns the final verdict into
# "ALL RUN TESTS PASSED (N SKIPPED)" instead of "ALL TESTS PASSED".
SKIPS = []


def skip(name, reason):
    SKIPS.append(f"{name} ({reason})")
    print(f"[skip] {name:55s} -- {reason}")
    return True


def test_ode_vs_expm():
    """G1 Lyapunov-ODE solution vs the matrix exponential."""
    mdl = Model()
    ana = AnalyticSolution(mdl)
    errs = [ana.matrix_exponential_check(tau)
            for tau in (0.05, 0.17, 0.31, mdl.T)]
    return check("Lyapunov ODE vs matrix exponential", max(errs), 1e-9)


def _gauss_product_int(a, s, m, v, k):
    """closed form  int x^k exp(-(x-a)^2/(2 s^2)) N(x; m, v) dx."""
    I0 = s / np.sqrt(v + s ** 2) * np.exp(-(m - a) ** 2 / (2 * (v + s ** 2)))
    vt = 1.0 / (1.0 / v + 1.0 / s ** 2)
    mt = vt * (m / v + a / s ** 2)
    if k == 0:
        return I0
    if k == 1:
        return I0 * mt
    if k == 2:
        return I0 * (mt ** 2 + vt)
    raise ValueError


def test_pairings():
    """Exact moments (hermite, mixture), mixture features vs closed forms,
    and moment agreement across liftings on random beliefs."""
    ok = True

    r = np.array([[1.3, 0.0, 0.0]])
    m = np.array([[0.7, 0.0, 0.0]])
    v = np.array([[0.45 ** 2, 1.0, 1.0]])
    M0e, M1e = 1.3, 1.3 * 0.7
    M2e = 1.3 * (0.7 ** 2 + 0.45 ** 2)
    for lift in (HermiteLifting(), MixtureLifting()):
        d = lift.pairings(r, m, v)
        err = max(abs(d["M0"][0] - M0e), abs(d["M1"][0] - M1e),
                  abs(d["M2"][0] - M2e))
        ok &= check(f"moments ({lift.name})", err, 1e-10)

    lift = MixtureLifting()
    d = lift.pairings(r, m, v)
    cexact = np.array([1.3 * _gauss_product_int(a, lift.s, 0.7, 0.45 ** 2, 0)
                       for a in lift.centers])
    B1exact = np.array([1.3 * _gauss_product_int(a, lift.s, 0.7, 0.45 ** 2, 1)
                        for a in lift.centers])
    ok &= check("mixture features vs closed form",
                np.abs(d["c"][0] - cexact).max(), 1e-12)
    ok &= check("mixture x-features vs closed form",
                np.abs(d["B1"][0] - B1exact).max(), 1e-12)

    bm = MixtureLifting().pairings(*_sample(np.random.default_rng(7), 64))
    for other in (HermiteLifting(), FourierLifting(), CDFLifting()):
        bo = other.pairings(*_sample(np.random.default_rng(7), 64))
        err = max(np.abs(bo["M0"] - bm["M0"]).max(),
                  np.abs(bo["M2"] - bm["M2"]).max())
        ok &= check(f"moment agreement across liftings ({other.name})",
                    err, 1e-8)   # ~100x the grid-lifting tail truncation

    return ok


def test_fourier_pairings():
    """Fourier pairings, incl. all derivative pairings, vs the closed forms
    int cos(w x) N(m,v) = E cos(wm),  int x cos(w x) N = E (m cos(wm)
    - w v sin(wm)),  E = exp(-w^2 v / 2)  (and sin analogues), at sd = 1.6.
    The oscillatory kernels sit a few times above the float64 floor, so
    1e-12 is not slack; the node count itself is pinned by
    test_gh_af_pairing_accuracy."""
    lift = FourierLifting()
    rr, mm, vv = 1.3, 0.7, 1.6 ** 2
    r = np.array([[rr, 0.0, 0.0]])
    m = np.array([[mm, 0.0, 0.0]])
    v = np.array([[vv, 1.0, 1.0]])
    d = lift.pairings(r, m, v)
    w = lift.omegas
    E = np.exp(-w ** 2 * vv / 2.0)
    cw, sw = np.cos(w * mm), np.sin(w * mm)
    ex = {
        "c":  rr * np.concatenate([E * cw, E * sw]),
        "B1": rr * np.concatenate([E * (mm * cw - w * vv * sw),
                                   E * (mm * sw + w * vv * cw)]),
        "A2": rr * np.concatenate([-w * E * sw, w * E * cw]),
        "A1": rr * np.concatenate([-w * E * (mm * sw + w * vv * cw),
                                   w * E * (mm * cw - w * vv * sw)]),
    }
    ok = True
    for k, e in ex.items():
        ok &= check(f"fourier {k} vs closed form",
                    np.abs(d[k][0] - e).max(), 1e-12)
    # psi'' = -w^2 psi: the A3 pairing must equal -w^2 c featurewise
    w2 = np.concatenate([w ** 2, w ** 2])
    ok &= check("fourier A3 = -w^2 c identity",
                np.abs(d["A3"][0] + w2 * d["c"][0]).max(), 1e-12)
    return ok


def test_mixture_hermite_deriv_pairings():
    """Derivative pairings A1/A2/A3 of the mixture and Hermite
    dictionaries against independent closed forms.

    Mixture: for psi(x) = exp(-(x-a)^2/(2 s^2)) against N(m, v), with
    S2 = s^2 + v, g = s/sqrt(S2) exp(-(m-a)^2/(2 S2)) and posterior mean
    mu = (v a + s^2 m)/S2 (psi' = -d psi/d a):
        <psi, phi>    = g,          <x psi, phi>  = g mu,
        <psi', phi>   = -g (m-a)/S2,
        <psi'', phi>  = g [((m-a)/S2)^2 - 1/S2],
        <x psi', phi> = -g [ (m-a) mu / S2 + v / S2 ].
    Checked at sd = 2 (SamplerConfig.sd_hi) and sd = 1, to roundoff (the
    s = 0.5 frame's psi'' ~ 1/s^2 = 4 puts A3 at ~1.6e-13 absolute,
    independent of n_gh: 2400 and 4000 nodes agree).

    Hermite: integration by parts against an analytic Gaussian density on
    the grid:
        A2 = <psi', pi> = -<psi, pi'>,   A3 = <psi'', pi> = <psi, pi''>,
        A1 = <x psi', pi> = -<psi, pi + x pi'>."""
    from dhgm_common import MixtureLifting, HermiteLifting
    ok = True
    lift = MixtureLifting()
    aa, s = lift.centers, lift.s
    for sd, tol in ((2.0, 3e-13), (1.0, 3e-13)):
        mm, vv = -0.4, sd ** 2
        r = np.array([[1.0, 0.0, 0.0]])
        m = np.array([[mm, 0.0, 0.0]])
        v = np.array([[vv, 1.0, 1.0]])
        d = lift.pairings(r, m, v)
        S2 = s ** 2 + vv
        g = s / np.sqrt(S2) * np.exp(-(mm - aa) ** 2 / (2 * S2))
        mu = (vv * aa + s ** 2 * mm) / S2
        ex = {"c": g, "B1": g * mu,
              "A2": -g * (mm - aa) / S2,
              "A3": g * (((mm - aa) / S2) ** 2 - 1 / S2),
              "A1": -g * ((mm - aa) * mu / S2 + vv / S2)}
        err = max(np.abs(d[k][0] - e).max() for k, e in ex.items())
        ok &= check(f"mixture pairings vs closed form (sd={sd})", err, tol)

    hl = HermiteLifting()
    mm, vv = 0.6, 4.0
    r = np.array([[1.0, 0.0, 0.0]])
    m = np.array([[mm, 0.0, 0.0]])
    v = np.array([[vv, 1.0, 1.0]])
    d = hl.pairings(r, m, v)
    z, w = hl.xgrid, hl.wgrid
    phi = np.exp(-(z - mm) ** 2 / (2 * vv)) / np.sqrt(2 * np.pi * vv)
    dphi = -(z - mm) / vv * phi
    ddphi = ((z - mm) ** 2 / vv ** 2 - 1 / vv) * phi
    Psi = hl.Psi                                     # (p, g) basis values
    ex = {"A2": -(Psi * (w * dphi)[None, :]).sum(1),
          "A3": (Psi * (w * ddphi)[None, :]).sum(1),
          "A1": -(Psi * (w * (phi + z * dphi))[None, :]).sum(1)}
    err = max(np.abs(d[k][0] - e).max() for k, e in ex.items())
    ok &= check("hermite derivative pairings vs parts identity", err, 1e-8)
    return ok


def test_cdf_pairings():
    """Smoothed-CDF pairings vs closed forms: with u = (m-a)/sqrt(s^2+v),
    int Phi((x-a)/s) N(m,v) = Phi(u);  psi' = N(x; a, s^2), so
    A2 = N(a; m, s^2+v);  Stein/Gaussian-product identities give B1, A1,
    A3."""
    from scipy.stats import norm
    lift = CDFLifting()
    rr, mm, vv = 1.3, 0.7, 1.6 ** 2
    r = np.array([[rr, 0.0, 0.0]])
    m = np.array([[mm, 0.0, 0.0]])
    v = np.array([[vv, 1.0, 1.0]])
    d = lift.pairings(r, m, v)
    a, s2 = lift.centers, lift.s ** 2
    tv = s2 + vv
    u = (mm - a) / np.sqrt(tv)
    dens = norm.pdf(u) / np.sqrt(tv)             # N(a; m, s^2+v)
    mt = (mm * s2 + a * vv) / tv                 # Gaussian-product mean
    ex = {
        "c":  rr * norm.cdf(u),
        "B1": rr * (mm * norm.cdf(u) + vv * dens),
        "A2": rr * dens,
        "A1": rr * mt * dens,
        "A3": rr * (-(mt - a) / s2) * dens,
    }
    ok = True
    for k, e in ex.items():
        ok &= check(f"cdf {k} vs closed form",
                    np.abs(d[k][0] - e).max(), 1e-12)
    return ok


def test_moment_pairings():
    """Raw-moment dictionary pairings against closed Gaussian moments."""
    lift = MomentLifting(p=4)
    rr, mm, vv = 1.3, 0.7, 0.45 ** 2
    r = np.array([[rr, 0.0, 0.0]])
    m = np.array([[mm, 0.0, 0.0]])
    v = np.array([[vv, 1.0, 1.0]])
    d = lift.pairings(r, m, v)
    M = np.array([
        rr,
        rr * mm,
        rr * (mm ** 2 + vv),
        rr * (mm ** 3 + 3 * mm * vv),
        rr * (mm ** 4 + 6 * mm ** 2 * vv + 3 * vv ** 2),
        rr * (mm ** 5 + 10 * mm ** 3 * vv + 15 * mm * vv ** 2),
    ])
    j = np.arange(1, 5, dtype=float)
    ex = {
        "c": M[1:5],
        "B1": M[2:6],
        "A1": j * M[1:5],
        "A2": j * M[0:4],
        "A3": j * (j - 1) * np.array([0.0, M[0], M[1], M[2]]),
    }
    err = max(np.abs(d[k][0] - val).max() for k, val in ex.items())
    ok = check("moment dictionary pairings vs closed form", err, 1e-12)
    from dhgm_common import _StandardMomentMap, make_lifting
    gm = make_lifting("gaussmom")
    reg = isinstance(gm, GaussianMomentLifting) \
        and not isinstance(gm, MomentLifting) \
        and isinstance(gm.feature_map, _StandardMomentMap)
    ok &= reg
    print(f"[{'ok ' if reg else 'FAIL'}] "
          f"{'gaussmom = standardized dictionary + _StandardMomentMap':55s} "
          f"{'registered' if reg else 'missing'}")
    return ok



def _sample(rng, n, bench="G1"):
    """Mixture parameters from `bench`'s collocation measure."""
    from dhgm_common import sample_mixtures
    r, m, v, _, _ = sample_mixtures(rng, n, collocation_scfg(bench), 0.5)
    return r, m, v


def test_hermite_orthonormality():
    """Hermite basis is orthonormal under the grid quadrature."""
    lift = HermiteLifting()
    Gram = (lift.Psi * lift.wgrid[None, :]) @ lift.Psi.T
    return check("Hermite basis orthonormality (grid quadrature)",
                 np.abs(Gram - np.eye(lift.p)).max(), 1e-10)


def _all_liftings():
    return (HermiteLifting(), MixtureLifting(),
            CDFLifting(), GaussianMomentLifting())


def test_residual_at_truth():
    """The G1 analytic value has ~zero HJB residual through each linear
    lifting's pairings, and a nonzero one if the sigma12 terms are dropped."""
    ok = True
    for bench in ("G1",):
        mdl = Model(benchmark=bench)
        ana = AnalyticSolution(mdl)
        rng = np.random.default_rng(11)
        for lift in _all_liftings():
            b = make_batch_np(lift, rng, 512, collocation_scfg(mdl), mdl)
            rms = float(np.sqrt((residual_at_truth(mdl, ana, b) ** 2).mean()))
            ok &= check(f"residual at truth ({lift.name}, bench {bench})",
                        rms, 1e-9)
    # with the sigma12 terms dropped the same target must fail
    mdl = Model(benchmark="G1")
    mdl0 = Model(benchmark="G1", sigma12=0.0)   # wrong model, right target
    ana = AnalyticSolution(mdl)
    b = make_batch_np(MixtureLifting(), np.random.default_rng(11), 512,
                      collocation_scfg(mdl), mdl)
    rms_wrong = float(np.sqrt((residual_at_truth(mdl0, ana, b) ** 2).mean()))
    okk = rms_wrong > 1e-2
    print(f"[{'ok ' if okk else 'FAIL'}] "
          f"{'dropping sigma12 breaks the identity (sanity)':55s} "
          f"{rms_wrong:.3e}  (must be > 1e-02)")
    return ok and okk


class _HandNet(torch.nn.Module):
    """N(c, c0, y, t) = 0.5 (w.(c,c0))^2 + (w.(c,c0)) y -- residual
    computable by hand (includes the mass feature c0 = <1,pi>)."""

    def __init__(self, w):
        super().__init__()
        self.register_buffer("w", torch.as_tensor(w))

    def forward(self, x):
        c, y = x[:, :-2], x[:, -2]      # c includes the mass channel
        wc = c @ self.w
        return 0.5 * wc ** 2 + wc * y


def test_residual_assembly():
    """Autodiff hjb_residual vs a hand-computed residual for _HandNet."""
    ok = True
    for lift in _all_liftings():
        ok &= _residual_assembly_one(lift)
    return ok


def test_supervised_ansatz_residual():
    """The supervised DSGNAR residual compares the complete hard Ansatz
    G+(T-t)N with V_ref, including exactly at terminal time."""
    from dhgm_common import (assemble_x, make_supervised_residual, pack_batch,
                             terminal_G)
    mdl = Model(benchmark="G1")
    # p = 4: at p = 20 raw-moment roundoff exceeds the 1e-12 tolerance
    lift = MomentLifting(p=4)
    bn = make_batch_np(lift, np.random.default_rng(41), 16,
                       collocation_scfg(mdl), mdl)
    bn["t"][0] = mdl.T
    bt = to_torch(bn)
    net = _HandNet(np.random.default_rng(42).normal(size=lift.p + 1))
    with torch.no_grad():
        N = net(assemble_x(bt))
        G = terminal_G(mdl, bt["M0"], bt["M1"], bt["M2"], bt["y"],
                       bt["M3"], bt["M4"])
        V = G + (mdl.T - bt["t"]) * N
    delta = torch.linspace(-0.3, 0.4, len(V))
    bt["_target"] = V + delta
    pts, layout = pack_batch(bt)
    rfn = make_supervised_residual(mdl, layout)
    got = torch.cat([rfn(net, row) for row in pts])
    return check("supervised residual fits full hard Ansatz",
                 float((got + delta).abs().max()), 1e-12)


def test_torch_pairings():
    """Torch pairings agree with the numpy pairings key by key on a batch
    from the broad training sampler, incl. the bounded B1/A1 drift and
    observation fields (each benchmark's collocation measure)."""
    from dhgm_common import sample_mixtures
    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
    else:
        dev = torch.device("cpu")
        skip("torch pairing parity on GPU", "CUDA unavailable; CPU-only run")
    rng = np.random.default_rng(17)
    r, m, v, y, _ = sample_mixtures(rng, 256, collocation_scfg("G1"), 0.5)
    draws = {b: sample_mixtures(np.random.default_rng(18), 64,
                                collocation_scfg(b), 0.5)
             for b in ("B1", "A1")}
    ok = True
    # CPU reduction order varies run to run, hence the looser tolerance
    tol = 1e-12 if dev.type == "cuda" else 1e-9
    for lift in _all_liftings():
        dn = lift.pairings(r, m, v)
        dt = lift.pairings_torch(r, m, v, dev)
        # relative per key: pairing magnitudes range far above O(1)
        err = max(np.abs(dt[k].cpu().numpy() - dn[k]).max()
                  / max(1.0, np.abs(dn[k]).max()) for k in dn)
        ok &= check(f"torch ({dev.type}) vs numpy pairings ({lift.name})",
                    err, tol)
        # model-dependent drift/observation fields (B1, A1)
        for bench_b in ("B1", "A1"):
            mdl_b = Model(benchmark=bench_b)
            lb = lifting_for(mdl_b, lift.name)
            rb, mb, vb, yb, _ = draws[bench_b]
            dnb = lb.pairings(rb, mb, vb, mdl=mdl_b, y=yb)
            dtb = lb.pairings_torch(rb, mb, vb, dev, mdl=mdl_b, y=yb)
            keys = ("AF", "OB", "OM0")
            err_b = max(np.abs(dtb[k].cpu().numpy() - dnb[k]).max()
                        / max(1.0, np.abs(dnb[k]).max()) for k in keys)
            ok &= check(f"torch ({dev.type}) vs numpy bounded-observation "
                        f"pairings ({lift.name}, {bench_b})", err_b, tol)
    return ok


def test_atomic_pairings():
    """Atomic (v = 0) beliefs, as used for closed-loop particle clouds:
    (i) the pointwise hermite/hermite2 basis equals its grid tabulation;
    (ii) atomic pairings equal direct weighted feature sums at the atoms;
    (iii) numpy and torch batch_from_params agree at v = 0 (costs
    included) for the 1-d liftings on B2 and the 2-d liftings on M2."""
    from scipy.special import ndtr
    from dhgm_common import (CDF2Lifting, Hermite2Lifting, Mixture2Lifting,
                             batch_from_params, batch_from_params_torch)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tol = 1e-12 if dev.type == "cuda" else 1e-9
    ok = True

    # (i) pointwise basis == grid tabulation at the grid nodes
    he = HermiteLifting()
    idx = np.random.default_rng(2).choice(len(he.xgrid), 48, replace=False)
    for got, tab, nm in zip(he._basis(he.xgrid[idx][None, :]),
                            (he.Psi, he.dPsi, he.ddPsi),
                            ("psi", "dpsi", "ddpsi")):
        ok &= check(f"hermite pointwise basis == grid ({nm})",
                    float(np.abs(got[0].T - tab[:, idx]).max()), 1e-12)
    h2 = Hermite2Lifting()
    idx2 = np.random.default_rng(3).choice(len(h2.xgrid), 48, replace=False)
    for got, tab, nm in zip(h2._basis1d(h2.xgrid[idx2][None, :]),
                            (h2.Psi, h2.dPsi, h2.ddPsi),
                            ("psi", "dpsi", "ddpsi")):
        ok &= check(f"hermite2 pointwise basis == grid ({nm})",
                    float(np.abs(got[0].T - tab[:, idx2]).max()), 1e-12)

    # a cloud of weighted atoms (normalised weights, as deployed)
    rng = np.random.default_rng(29)
    n, N = 8, 64
    x = rng.normal(0.0, 1.2, size=(n, N))
    w = rng.uniform(0.3, 1.0, size=(n, N))
    r = w / w.sum(axis=1, keepdims=True)
    v0 = np.zeros_like(x)
    y = rng.normal(0.0, 0.5, size=n)
    t = np.full(n, 0.3)

    # (ii) atomic pairings == direct weighted feature sums
    cl = CDFLifting()
    dc = cl.pairings(r, x, v0)
    z = (x[:, :, None] - cl.centers) / cl.s
    ok &= check("cdf atomic c == direct sum",
                float(np.abs(dc["c"] - np.einsum(
                    "nk,nkp->np", r, ndtr(z))).max()), 5e-13)
    phi = np.exp(-z ** 2 / 2.0) / np.sqrt(2.0 * np.pi)
    ok &= check("cdf atomic A2 == direct sum",
                float(np.abs(dc["A2"] - np.einsum(
                    "nk,nkp->np", r, phi / cl.s)).max()), 5e-13)
    ml = MixtureLifting()
    dm = ml.pairings(r, x, v0)
    frame = np.exp(-(x[:, :, None] - ml.centers) ** 2 / (2 * ml.s ** 2))
    ok &= check("mixture atomic c == direct sum",
                float(np.abs(dm["c"] - np.einsum(
                    "nk,nkp->np", r, frame)).max()), 5e-13)
    from dhgm_common import _gm_frame
    gm = GaussianMomentLifting()
    dg = gm.pairings(r, x, v0)
    a_, b_ = _gm_frame(r.sum(1), (r * x).sum(1), (r * x * x).sum(1))
    zz = (x - a_[:, None]) / b_[:, None]
    pows = np.stack([x, x ** 2] + [zz ** j for j in range(3, gm.p + 1)],
                    axis=-1)
    cd = np.einsum("nk,nkp->np", r, pows)
    ok &= check("gaussmom atomic c == direct sum",
                float(np.abs(dg["c"] - cd).max()
                      / max(1.0, np.abs(cd).max())), 1e-13)
    hd = he.pairings(r, x, v0)
    ok &= check("hermite atomic c == direct sum",
                float(np.abs(hd["c"] - np.einsum(
                    "nk,nkp->np", r, he._basis(x)[0])).max()), 5e-13)

    # (iii) numpy == torch on the full atomic batch, costs included
    mdl = Model(benchmark="B2")
    for nm in ("hermite", "mixture", "fourier", "cdf", "gaussmom",
               "wquant", "hell", "entropic"):
        lift = lifting_for(mdl, nm)               # table grids (COLLOC_LIFT_GRID)
        bn = batch_from_params(lift, mdl, r, x, v0, y, t)
        bt = batch_from_params_torch(lift, mdl, r, x, v0, y, t, dev)
        err = max(np.abs(bt[k].cpu().numpy() - bn[k]).max()
                  / max(1.0, np.abs(bn[k]).max()) for k in bn)
        ok &= check(f"atomic torch vs numpy batch ({lift.name})", err, tol)
    m2 = Model(benchmark="M2")
    x2 = rng.normal(0.0, 1.0, size=(n, N, 2))
    v02 = np.zeros_like(x2)
    for lift in (Hermite2Lifting(), Mixture2Lifting(), CDF2Lifting()):
        bn = batch_from_params(lift, m2, r, x2, v02, y, t)
        bt = batch_from_params_torch(lift, m2, r, x2, v02, y, t, dev)
        err = max(np.abs(bt[k].cpu().numpy() - bn[k]).max()
                  / max(1.0, np.abs(bn[k]).max()) for k in bn)
        ok &= check(f"atomic torch vs numpy batch ({lift.name}, M2)",
                    err, tol)
    return ok


def _residual_assembly_one(lift):
    mdl = Model(benchmark="G1")
    rng = np.random.default_rng(3)
    bn = make_batch_np(lift, rng, 256, collocation_scfg(mdl), mdl)
    w = np.random.default_rng(5).normal(size=lift.p + 1)
    net = _HandNet(w)
    res_auto = hjb_residual(mdl, net, to_torch(bn)).detach().numpy()

    # hand computation with the same pairing data (augmented layout:
    # features (psi_1..psi_p, psi_0=1) with alpha_0 = 0,
    # beta_j = <h psi_j + sigma12 psi_j', pi>, beta_0 = <h, pi>)
    c, B1 = bn["c"], bn["B1"]
    A1, A2, A3 = bn["A1"], bn["A2"], bn["A3"]
    M0, M1, M2, y, t = bn["M0"], bn["M1"], bn["M2"], bn["y"], bn["t"]
    tau = mdl.T - t
    wc = np.concatenate([c, M0[:, None]], axis=1) @ w
    a2tot = mdl.sigma1 ** 2 + mdl.sigma12 ** 2
    alpha = mdl.theta * A1 + mdl.kappa * y[:, None] * A2 \
        + 0.5 * a2tot * A3
    alpha = np.concatenate([alpha, np.zeros_like(M0[:, None])], axis=1)
    beta = (mdl.h1 * B1 + mdl.h2 * y[:, None] * c) / mdl.sigma2 \
        + mdl.sigma12 * A2
    beta = np.concatenate(
        [beta, ((mdl.h1 * M1 + mdl.h2 * y * M0)
                / mdl.sigma2)[:, None]], axis=1)
    wbeta = beta @ w
    N = 0.5 * wc ** 2 + wc * y
    drift_g = (2 * mdl.theta * mdl.qTx) * M2 \
        + 2 * y * (mdl.kappa * mdl.qTx + mdl.theta * mdl.qTxy) * M1 \
        + (2 * mdl.kappa * mdl.qTxy * y ** 2 + a2tot * mdl.qTx) * M0
    gy_B = (2 * mdl.qTxy * mdl.h1 * M2
            + (2 * mdl.qTxy * mdl.h2 + 2 * mdl.qTy * mdl.h1) * y * M1
            + 2 * mdl.qTy * mdl.h2 * y ** 2 * M0) / mdl.sigma2 \
        + mdl.sigma12 * 2 * mdl.qTxy * M0
    gyy = 2 * mdl.qTy * M0
    F0 = mdl.qx * M2 + 2 * mdl.qxy * y * M1 + mdl.qy * y ** 2 * M0
    Gval = mdl.qTx * M2 + 2 * mdl.qTxy * M1 * y + mdl.qTy * y ** 2 * M0
    res_hand = (-N
                + drift_g + tau * (wc + y) * (alpha @ w)
                + 0.5 * tau * wbeta ** 2
                + mdl.sigma2 * (gy_B + tau * wbeta)
                + 0.5 * mdl.sigma2 ** 2 * gyy
                + F0
                - mdl.gamma * (tau * N + Gval))
    # relative: at p = 20 the squared moment pairings are huge
    scale = max(1.0, float(np.abs(res_hand).max()))
    return check(f"autodiff vs hand-computed residual ({lift.name})",
                 np.abs(res_auto - res_hand).max() / scale, 1e-10)


# ===========================================================================
# Nonlinear chart liftings: wquant (L-moment), hell, entropic.
# ===========================================================================

_WQ = _HE = _EN = None


def _charts():
    global _WQ, _HE, _EN
    if _WQ is None:
        _WQ = WindowedQuantileLifting()
        _HE = HellingerLifting()
        _EN = EntropicLifting()
    return _WQ, _HE, _EN


def _kernel_charts():
    """The three chart liftings (wquant, hell, entropic)."""
    return _charts()


def _test_mixture():
    """A fixed 3-component test belief (n = 1)."""
    r = np.array([[0.5, 0.3, 0.4]])
    m = np.array([[-1.2, 0.3, 1.5]])
    v = np.array([[0.36, 0.80, 0.25]])
    return r, m, v


def _dir_mixture():
    """A fixed signed direction chi (mixture combination)."""
    r = np.array([[0.3, -0.2]])
    m = np.array([[-0.5, 0.9]])
    v = np.array([[0.50, 0.30]])
    return r, m, v


def test_wquant_fields():
    """wquant mollified grid fields vs brute-force trapezoid convolutions:
      F  = <K_x, pi>, K_x(z) = Phi((x-z)/eps);   P0 = pi^eps(x);
      dP0 = (pi^eps)'(x);  P1 = (z pi)^eps(x);   T1 = <K_x, z pi>."""
    from scipy.special import ndtr
    lift = WindowedQuantileLifting()
    test = WindowedQuantileLifting()
    xs = np.array([-1.3, 0.4, 2.2])
    test.xgrid = xs                       # _fields only uses xgrid and eps
    r, m, v = _test_mixture()
    F, P0, dP0, P1, T1 = test._fields(r, m, v)
    z = np.linspace(-25.0, 25.0, 200_001)
    dz = z[1] - z[0]
    pi_z = sum(r[0, i] * np.exp(-(z - m[0, i]) ** 2 / (2 * v[0, i]))
               / np.sqrt(2 * np.pi * v[0, i]) for i in range(3))
    eps = lift.eps
    err = 0.0
    trapz = getattr(np, "trapezoid", None) or np.trapz   # np.trapz removed in numpy 2
    for k, xx in enumerate(xs):
        K = ndtr((xx - z) / eps)
        ph = np.exp(-(xx - z) ** 2 / (2 * eps ** 2)) / (eps * np.sqrt(2 * np.pi))
        err = max(err,
                  abs(trapz(K * pi_z, dx=dz) - F[0, k]),
                  abs(trapz(ph * pi_z, dx=dz) - P0[0, k]),
                  abs(trapz(-(xx - z) / eps ** 2 * ph * pi_z, dx=dz) - dP0[0, k]),
                  abs(trapz(ph * z * pi_z, dx=dz) - P1[0, k]),
                  abs(trapz(K * z * pi_z, dx=dz) - T1[0, k]))
    return check("wquant mollified fields vs brute-force convolution",
                 err, 1e-10)


def test_wquant_gaussian_closed_form():
    """For a single Gaussian belief N(m, v) the mollified quantile function
    is exactly Q(tau) = m + sqrt(v + eps^2) Phi^{-1}(tau), so the windowed
    coordinates are x_0 = m and x_j = sqrt(v+eps^2) kappa_j with
    kappa_j = int om_j(Phi(z)) z phi(z) dz (computed here by an independent
    4000-node Gauss--Legendre rule)."""
    from scipy.special import ndtr
    lift = _charts()[0]
    mm, vv = 0.4, 0.6 ** 2
    r = np.array([[1.7, 0.0, 0.0]])
    m = np.array([[mm, 0.0, 0.0]])
    v = np.array([[vv, 1.0, 1.0]])
    coords = lift.coords(r, m, v)[0]
    zn, zw = np.polynomial.legendre.leggauss(4000)
    z = 9.0 * zn
    w = 9.0 * zw
    om, _ = _legendre_windows_np(ndtr(z), lift.p)
    phi = np.exp(-z ** 2 / 2) / np.sqrt(2 * np.pi)
    kappa = (w * z * phi) @ om
    exact = np.sqrt(vv + lift.eps ** 2) * kappa
    exact[0] += mm
    return check("wquant single-Gaussian coordinates vs closed form",
                 np.abs(coords - exact).max(), 1e-10)


def test_hell_gaussian_closed_form():
    """For a single Gaussian belief, sqrt(pi^delta) is again Gaussian:
    sqrt(r N(m, V)) = sqrt(r) sqrt(2) (2 pi V)^{1/4} N(m, 2V), V = v+delta^2,
    so the frame coordinates have the closed form
    x_j = sqrt(2 r) (2 pi V)^{1/4} sqrt(s^2/(s^2+2V)) exp(-(a_j-m)^2/(2(s^2+2V))).
    The closed form is that of the unfloored chart, so it is checked at
    eta = 1e-28; the default eta = 1e-12 adds the ~2e-6 floor offset
    pinned by test_hell_floor_sensitivity."""
    lift = HellingerLifting(eta=1e-28)
    rr, mm, vv = 1.7, 0.4, 0.6 ** 2
    r = np.array([[rr, 0.0, 0.0]])
    m = np.array([[mm, 0.0, 0.0]])
    v = np.array([[vv, 1.0, 1.0]])
    coords = lift.coords(r, m, v)[0]
    V = vv + lift.delta ** 2
    s2 = lift.s ** 2
    exact = np.sqrt(2 * rr) * (2 * np.pi * V) ** 0.25 \
        * np.sqrt(s2 / (s2 + 2 * V)) \
        * np.exp(-(lift.centers - mm) ** 2 / (2 * (s2 + 2 * V)))
    return check("hell single-Gaussian coordinates vs closed form",
                 np.abs(coords - exact).max(), 1e-10)


def test_entropic_gaussian_closed_form():
    """Entropic coordinates of a single Gaussian vs closed form: ubar =
    N(.; m, V), V = v + delta^2, and with psi_j = sqrt(2 pi) s N(.; a_j, s^2)
    the Gaussian product rule gives
        x_j = sqrt(2 pi) s N(a_j; m, s^2+V)
              ( -log(2 pi V)/2 - (tau^2 + ((a_j-m) V/(s^2+V))^2)/(2V) ),
        tau^2 = s^2 V / (s^2 + V).
    Also checks mass invariance (0-homogeneous coordinates)."""
    lift = _charts()[2]
    rr, mm, vv = 1.7, 0.4, 0.6 ** 2
    r = np.array([[rr, 0.0, 0.0]])
    m = np.array([[mm, 0.0, 0.0]])
    v = np.array([[vv, 1.0, 1.0]])
    coords = lift.coords(r, m, v)[0]
    V = vv + lift.delta ** 2
    s2 = lift.s ** 2
    tau2 = s2 * V / (s2 + V)
    dev = (lift.centers - mm) * V / (s2 + V)
    amp = np.sqrt(2 * np.pi) * lift.s \
        * np.exp(-(lift.centers - mm) ** 2 / (2 * (s2 + V))) \
        / np.sqrt(2 * np.pi * (s2 + V))
    exact = amp * (-0.5 * np.log(2 * np.pi * V) - (tau2 + dev ** 2) / (2 * V))
    ok = check("entropic single-Gaussian coordinates vs closed form",
               np.abs(coords - exact).max(), 1e-10)
    coords3 = lift.coords(3.0 * r, m, v)[0]
    ok &= check("entropic mass invariance x(3 pi) = x(pi)",
                np.abs(coords3 - coords).max(), 1e-13)
    return ok


def test_chart_frechet_fd():
    """First and second Frechet derivatives of each chart (plus hell with
    an active floor) vs central finite differences along a signed mixture
    direction chi:
      Dx[chi]      vs  (x(pi + d chi) - x(pi - d chi)) / (2 d),
      D2x[chi,chi] vs  (Dx[chi](pi + d chi) - Dx[chi](pi - d chi)) / (2 d)."""
    ok = True
    r, m, v = _test_mixture()
    rd, md, vd = _dir_mixture()
    d = 1e-6
    active_floor = HellingerLifting(eta=1e-4)
    active_floor.name = "hell-active-floor"
    for lift in (*_kernel_charts(), active_floor):
        # pi +- d*chi as a single padded mixture
        rp = np.concatenate([r, d * rd], axis=1)
        rm = np.concatenate([r, -d * rd], axis=1)
        mm = np.concatenate([m, md], axis=1)
        vv = np.concatenate([v, vd], axis=1)
        fd1 = (lift.coords(rp, mm, vv) - lift.coords(rm, mm, vv)) / (2 * d)
        an1 = lift.dcoords(r, m, v, rd, md, vd)
        ok &= check(f"{lift.name} Frechet derivative vs finite difference",
                    np.abs(fd1 - an1).max(), 3e-7)
        fd2 = (lift.dcoords(rp, mm, vv, rd, md, vd)
               - lift.dcoords(rm, mm, vv, rd, md, vd)) / (2 * d)
        an2 = lift.d2coords(r, m, v, rd, md, vd, rd, md, vd)
        ok &= check(f"{lift.name} second Frechet derivative vs FD",
                    np.abs(fd2 - an2).max(), 3e-6)
    return ok


def test_chart_euler_identities():
    """Euler (homogeneity) identities for both derivative orders:
      wquant, entropic (degree 0):  Dx[pi] = 0,   D2x[pi, chi] = -Dx[chi],
      hell (degree 1/2):            Dx[pi] = x/2, D2x[pi, chi] = -Dx[chi]/2."""
    wq, he = _charts()[0], HellingerLifting(eta=1e-4)
    r, m, v = _test_mixture()
    rd, md, vd = _dir_mixture()
    ok = True
    e1 = np.abs(wq.dcoords(r, m, v, r, m, v)).max()
    ok &= check("wquant Euler: Dx[pi] = 0", e1, 1e-12)
    lhs = wq.d2coords(r, m, v, r, m, v, rd, md, vd)
    rhs = -wq.dcoords(r, m, v, rd, md, vd)
    ok &= check("wquant Euler: D2x[pi,chi] = -Dx[chi]",
                np.abs(lhs - rhs).max(), 1e-12)
    x = he.coords(r, m, v)
    e2 = np.abs(he.dcoords(r, m, v, r, m, v) - 0.5 * x).max()
    ok &= check("hell Euler: Dx[pi] = x/2", e2, 1e-10)
    e3 = np.abs(he.d2coords(r, m, v, r, m, v, r, m, v) + 0.25 * x).max()
    ok &= check("hell Euler: D2x[pi,pi] = -x/4", e3, 1e-10)
    lhs = he.d2coords(r, m, v, r, m, v, rd, md, vd)
    rhs = -0.5 * he.dcoords(r, m, v, rd, md, vd)
    ok &= check("hell Euler: D2x[pi,chi] = -Dx[chi]/2",
                np.abs(lhs - rhs).max(), 1e-10)
    en = _charts()[2]
    e4 = np.abs(en.dcoords(r, m, v, r, m, v)).max()
    ok &= check("entropic Euler: Dx[pi] = 0", e4, 1e-12)
    lhs = en.d2coords(r, m, v, r, m, v, rd, md, vd)
    rhs = -en.dcoords(r, m, v, rd, md, vd)
    ok &= check("entropic Euler: D2x[pi,chi] = -Dx[chi]",
                np.abs(lhs - rhs).max(), 1e-12)
    return ok


def _dir_mixtures(r, m, v, h=1e-4):
    """Signed-mixture finite-difference representations of the direction
    fields x pi, -d_x pi, d^2_x pi, -d_x(x pi) (exact Gaussian identities +
    central differences in the component means; independent of the charts'
    closed-form kernel fields)."""
    def comps(w_c, w_p, w_m):
        return (np.concatenate([w_c, w_p, w_m], axis=1),
                np.concatenate([m, m + h, m - h], axis=1),
                np.concatenate([v, v, v], axis=1))
    zero = np.zeros_like(r)
    dpi = comps(zero, -r / (2 * h), r / (2 * h))            # pi'
    ddpi = comps(-2 * r / h ** 2, r / h ** 2, r / h ** 2)   # pi''
    zpi = comps(r * m, r * v / (2 * h), -r * v / (2 * h))   # x pi
    dzpi = comps(2 * r * v / h ** 2,
                 -(r * m) / (2 * h) - r * v / h ** 2,
                 (r * m) / (2 * h) - r * v / h ** 2)        # (x pi)'
    def neg(t):
        return (-t[0], t[1], t[2])
    return dict(H1=zpi, P=neg(dpi), DD=ddpi, TH=neg(dzpi), dpi=dpi)


def test_chart_model_directions():
    """chart() Ito data on G2 (base loadings aG, b0, g00, control loadings
    dH1, dP, dDD, dTH and curvature pairs) vs the same directions built as
    signed-mixture finite differences and pushed through dcoords/d2coords;
    plus the Euler reading of the h2 channel, Dx[pi] = q x."""
    ok = True
    mdl = Model(benchmark="G2")
    r, m, v = _test_mixture()
    yv = 0.7
    y = np.array([yv])
    D = _dir_mixtures(r, m, v)
    z0 = (np.concatenate([mdl.h1 / mdl.sigma2 * D["H1"][0],
                          mdl.h2 / mdl.sigma2 * yv * r,
                          -mdl.sigma12 * D["dpi"][0]], axis=1),
          np.concatenate([D["H1"][1], m, D["dpi"][1]], axis=1),
          np.concatenate([D["H1"][2], v, D["dpi"][2]], axis=1))
    for lift in _kernel_charts():
        name = lift.name
        tol1, tol2 = 1e-6, 1e-5
        ch = lift.chart(mdl, r, m, v, y)
        sc = lambda k: max(1.0, np.abs(ch[k]).max())
        # aG = Dx[G* pi] with the full Fokker-Planck direction
        # G* pi = theta (-(x pi)') + kappa y (-pi') + (a_tot/2) pi''
        zG = (np.concatenate([mdl.theta * D["TH"][0],
                              mdl.kappa * yv * D["P"][0],
                              0.5 * mdl.a_tot() * D["DD"][0]], axis=1),
              np.concatenate([D["TH"][1], D["P"][1], D["DD"][1]], axis=1),
              np.concatenate([D["TH"][2], D["P"][2], D["DD"][2]], axis=1))
        ok &= check(f"{name} chart aG vs FD-mixture direction",
                    np.abs(lift.dcoords(r, m, v, *zG) - ch["aG"]).max()
                    / sc("aG"), tol1)
        ok &= check(f"{name} chart b0 vs FD-mixture direction",
                    np.abs(lift.dcoords(r, m, v, *z0) - ch["b0"]).max()
                    / sc("b0"), tol1)
        for key, dm in (("dH1", D["H1"]), ("dP", D["P"]),
                        ("dDD", D["DD"]), ("dTH", D["TH"])):
            ok &= check(f"{name} {key} vs FD-mixture direction",
                        np.abs(lift.dcoords(r, m, v, *dm) - ch[key]).max()
                        / sc(key), tol1)
        pairs = {"g00": (z0, z0), "g0H1": (z0, D["H1"]),
                 "g0P": (z0, D["P"]), "gH1H1": (D["H1"], D["H1"]),
                 "gH1P": (D["H1"], D["P"]), "gPP": (D["P"], D["P"])}
        for key, (da, db) in pairs.items():
            ok &= check(f"{name} {key} vs FD-mixture d2",
                        np.abs(lift.d2coords(r, m, v, *da, *db)
                               - ch[key]).max() / sc(key), tol2)
        q = float(ch["homq"][0])
        ok &= check(f"{name} Euler h2 reading Dx[pi] = q x (q={q})",
                    np.abs(lift.dcoords(r, m, v, r, m, v)
                           - q * ch["c"]).max(), 1e-9)
        ok &= check(f"{name} dPI key = q x",
                    np.abs(ch["dPI"] - q * ch["c"]).max(), 1e-9)
    return ok


def test_chart_torch_parity():
    """chart_torch agrees with the numpy chart on a broad training batch
    (G2, B1, B2, G3, A1, A2, and hell with an active floor); gaussmom
    feature map GPU vs CPU."""
    from dhgm_common import sample_mixtures
    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
    else:
        dev = torch.device("cpu")
        skip("torch chart parity on GPU", "CUDA unavailable; CPU-only run")
    ok = True
    # CUDA: the wquant bounded-observation cumsum differs by just over 1e-13
    tol = 2e-13 if dev.type == "cuda" else 1e-9
    for bench in ("G2", "B1", "B2", "G3", "A1", "A2"):
        mdl = Model(benchmark=bench)
        r, m, v, y, _ = sample_mixtures(np.random.default_rng(23), 256,
                                        collocation_scfg(mdl), 0.5)
        charts = tuple(lifting_for(bench, nm)
                       for nm in ("wquant", "hell", "entropic"))
        for lift in charts:
            dn = lift.chart(mdl, r, m, v, y)
            dt = lift.chart_torch(mdl, r, m, v, y, dev)
            err = max(np.abs(dt[k].cpu().numpy() - dn[k]).max()
                      / max(1.0, np.abs(dn[k]).max()) for k in dn)
            ok &= check(f"torch ({dev.type}) vs numpy chart "
                        f"({lift.name}, bench {bench})", err, tol)
    mdl = Model(benchmark="G2")
    lift = HellingerLifting(eta=1e-4)
    dn = lift.chart(mdl, r, m, v, y)
    dt = lift.chart_torch(mdl, r, m, v, y, dev)
    err = max(np.abs(dt[k].cpu().numpy() - dn[k]).max()
              / max(1.0, np.abs(dn[k]).max()) for k in dn)
    ok &= check(f"torch ({dev.type}) vs numpy chart "
                "(hell active floor, bench G2)", err, tol)
    gm = GaussianMomentLifting()
    bn = gm.pairings(r, m, v)
    cb = torch.as_tensor(bn["c"] / bn["M0"][:, None])
    out_cpu = gm.feature_map(cb).numpy()
    if torch.cuda.is_available():
        fm_gpu = GaussianMomentLifting().feature_map.to(dev)
        out_gpu = fm_gpu(cb.to(dev)).cpu().numpy()
        # no cancellation in the standardized map: GPU == CPU to roundoff
        ok &= check("gaussmom feature map GPU vs CPU",
                    np.abs(out_gpu - out_cpu).max()
                    / max(1.0, np.abs(out_cpu).max()), 1e-12)
    else:
        skip("gaussmom feature map GPU vs CPU", "CUDA unavailable")
    return ok


def test_chart_residual_plumbing():
    """The chart branch of hjb_residual equals the linear branch when the
    mixture pairings are repackaged as chart Ito data (D^2 x = 0, q = 1):
    alpha/beta routing, mass channel, control loadings and bounded drift,
    on G1, G2, B1, B2, G3, A1, A2."""
    ok = True
    lift = MixtureLifting()
    rng = np.random.default_rng(31)
    for bench in ("G1", "G2", "B1", "B2", "G3", "A1", "A2"):
        mdl = Model(benchmark=bench)
        bn = make_batch_np(lift, rng, 128, collocation_scfg(mdl), mdl)
        w = np.random.default_rng(5).normal(size=lift.p + 1)
        net = _HandNet(w)
        res_lin = hjb_residual(mdl, net, to_torch(bn)).detach().numpy()
        y = bn["y"]
        if mdl.is_bimodal():
            alpha = bn["AF"] + 0.5 * mdl.a_tot() * bn["A3"]
        else:
            alpha = mdl.theta * bn["A1"] + mdl.kappa * y[:, None] * bn["A2"] \
                + 0.5 * mdl.a_tot() * bn["A3"]
        if mdl.is_bimodal():
            b0 = bn["OB"] + mdl.sigma12 * bn["A2"]
        else:
            b0 = (mdl.h1 * bn["B1"]
                  + mdl.h2 * y[:, None] * bn["c"]) / mdl.sigma2 \
                + mdl.sigma12 * bn["A2"]
        zeros = np.zeros_like(bn["c"])
        cb = dict(c=bn["c"], aG=alpha, b0=b0, g00=zeros,
                  M0=bn["M0"], M1=bn["M1"], M2=bn["M2"],
                  y=bn["y"], t=bn["t"], M3=bn["M3"], M4=bn["M4"])
        if mdl.is_bimodal():
            cb["OM0"] = bn["OM0"]
        if mdl.has_bump_costs():
            for k in ("GB0", "GB1", "GB2", "GBF"):
                cb[k] = bn[k]
        if mdl.has_control():
            cb.update(dP=bn["A2"], dDD=bn["A3"], dH1=bn["B1"],
                      dPI=bn["c"], homq=np.ones_like(bn["M0"]),
                      g0H1=zeros, g0P=zeros, gH1H1=zeros, gH1P=zeros,
                      gPP=zeros)
            if bench == "G2":
                cb["dTH"] = bn["A1"]
        res_chart = hjb_residual(mdl, net, to_torch(cb)).detach().numpy()
        ok &= check(f"chart-vs-linear residual plumbing (bench {bench})",
                    np.abs(res_chart - res_lin).max(), 1e-12)
    return ok


def test_chart_residual_assembly():
    """Autodiff vs hand-computed residual on chart batches (G1, incl. the
    curvature term) for the three charts; then, on G2, B2, G3, A2, the
    residual at argmin_control equals the minimised residual, which
    lower-bounds the residual at random admissible controls."""
    ok = True
    rng = np.random.default_rng(3)
    for nm in ("wquant", "hell", "entropic"):
        mdl = Model(benchmark="G1")
        lift = lifting_for(mdl, nm)       # table grid ([-20, 20])
        bn = make_batch_np(lift, rng, 256, collocation_scfg(mdl), mdl)
        w = np.random.default_rng(5).normal(size=lift.p + 1)
        net = _HandNet(w)
        res_auto = hjb_residual(mdl, net, to_torch(bn)).detach().numpy()
        M0, M1, M2 = bn["M0"], bn["M1"], bn["M2"]
        y, t = bn["y"], bn["t"]
        tau = mdl.T - t
        wc = np.concatenate([bn["c"], M0[:, None]], axis=1) @ w
        N = 0.5 * wc ** 2 + wc * y
        alpha = np.concatenate([bn["aG"], np.zeros_like(M0[:, None])], axis=1)
        beta = np.concatenate(
            [bn["b0"], ((mdl.h1 * M1 + mdl.h2 * y * M0)
                        / mdl.sigma2)[:, None]], axis=1)
        wbeta = beta @ w
        wg00 = bn["g00"] @ w[:-1]
        a2tot = mdl.a_tot()
        drift_g = (2 * mdl.theta * mdl.qTx) * M2 \
            + 2 * y * (mdl.kappa * mdl.qTx + mdl.theta * mdl.qTxy) * M1 \
            + (2 * mdl.kappa * mdl.qTxy * y ** 2 + a2tot * mdl.qTx) * M0
        gy_B = (2 * mdl.qTxy * mdl.h1 * M2
                + (2 * mdl.qTxy * mdl.h2 + 2 * mdl.qTy * mdl.h1) * y * M1
                + 2 * mdl.qTy * mdl.h2 * y ** 2 * M0) / mdl.sigma2 \
            + mdl.sigma12 * 2 * mdl.qTxy * M0
        gyy = 2 * mdl.qTy * M0
        F0 = mdl.qx * M2 + 2 * mdl.qxy * y * M1 + mdl.qy * y ** 2 * M0
        Gval = mdl.qTx * M2 + 2 * mdl.qTxy * M1 * y + mdl.qTy * y ** 2 * M0
        res_hand = (-N
                    + drift_g + tau * (wc + y) * (alpha @ w)
                    + 0.5 * tau * wbeta ** 2
                    + 0.5 * tau * (wc + y) * wg00
                    + mdl.sigma2 * (gy_B + tau * wbeta)
                    + 0.5 * mdl.sigma2 ** 2 * gyy
                    + F0
                    - mdl.gamma * (tau * N + Gval))
        ok &= check(f"autodiff vs hand chart residual ({lift.name}, bench G1)",
                    np.abs(res_auto - res_hand).max(), 1e-10)
    from dhgm_common import argmin_control
    for bench in ("G2", "B2", "G3", "A2"):
        mdl = Model(benchmark=bench)
        for lift in (MixtureLifting(), lifting_for(mdl, "hell")):
            bn = make_batch_np(lift, rng, 128, collocation_scfg(mdl), mdl)
            bt = to_torch(bn)
            w = np.random.default_rng(7).normal(size=lift.p + 1)
            net = _HandNet(w)
            r_min = hjb_residual(mdl, net, bt).detach()
            u_star = argmin_control(mdl, net, bt)
            r_at = hjb_residual(mdl, net, bt, u=u_star).detach()
            ok &= check(f"residual@argmin == min ({lift.name}, {bench})",
                        (r_at - r_min).abs().max().item(), 1e-10)
            worst = 0.0
            gen = torch.Generator().manual_seed(11)
            lo, hi = (torch.as_tensor(b) for b in mdl.u_bounds())
            for _ in range(8):
                uu = lo + (hi - lo) * torch.rand(
                    r_min.shape[0], mdl.n_ctrl(), generator=gen,
                    dtype=r_min.dtype)
                r_u = hjb_residual(mdl, net, bt, u=uu).detach()
                worst = min(worst, (r_u - r_min).min().item())
            okk = worst > -1e-10
            print(f"[{'ok ' if okk else 'FAIL'}] "
                  f"{'min-residual lower-bounds random-u (%s, %s)' % (lift.name, bench):55s} "
                  f"{worst:.3e}  (must be > -1e-10)")
            ok &= okk
    return ok


def test_chart_residual_at_truth():
    """residual_at_truth ~ 0 on G1 through the charts' moments (mollified
    grid quadrature with the exact eps^2/delta^2 variance corrections)."""
    ok = True
    for bench in ("G1",):
        mdl = Model(benchmark=bench)
        ana = AnalyticSolution(mdl)
        rng = np.random.default_rng(11)
        for nm in ("wquant", "hell", "entropic"):
            lift = lifting_for(mdl, nm)   # table grid covers the measure
            b = make_batch_np(lift, rng, 512, collocation_scfg(mdl), mdl)
            rms = float(np.sqrt((residual_at_truth(mdl, ana, b) ** 2).mean()))
            ok &= check(f"residual at truth ({lift.name}, bench {bench})",
                        rms, 1e-9)
    return ok


def test_dsgnar_residual_parity():
    """DSGNAR per-point residual (torch.func under vmap) equals the batched
    autograd hjb_residual across benchmarks, linear and chart liftings,
    with and without frozen actor controls."""
    from dhgm_common import (ValueNet, make_lifting,
                             make_dsgnar_residual, pack_batch)
    from dsgnar.functional import FlatParams
    torch.manual_seed(0)
    n = 8
    ok = True
    cases = [("G1", "mixture", False), ("Q", "mixture", False),
             ("B1", "mixture", False), ("G2", "mixture", False),
             ("B2", "mixture", False), ("G2", "mixture", True),
             ("B2", "mixture", True), ("G1", "hell", False),
             ("G2", "hell", True), ("G1", "wquant", False),
             ("B2", "entropic", False), ("G3", "mixture", False),
             ("G3", "mixture", True), ("G3", "hell", True),
             ("A1", "mixture", False), ("A1", "hell", False),
             ("A2", "mixture", False), ("A2", "mixture", True),
             ("A2", "hell", False), ("A2", "wquant", True),
             ("G1", "gaussmom", False), ("G2", "gaussmom", True),
             ("A2", "gaussmom", False), ("B1", "hermite", False)]
    for bench, name, actor_u in cases:
        kw = {"g3": 0.1, "g4": 0.06} if bench == "Q" else {}
        mdl = Model(benchmark=bench, **kw)
        lift = lifting_for(mdl, name)
        rng = np.random.default_rng(0)
        bt = to_torch(make_batch_np(lift, rng, n, collocation_scfg(mdl), mdl))
        net = ValueNet(lift.p, width=32, depth=2, homogeneous=True,
                       head=getattr(lift, "head", "linear"),
                       feature_map=getattr(lift, "feature_map", None))
        u_ctrl = None
        if actor_u:
            gen = torch.Generator().manual_seed(1)
            lo, hi = (torch.as_tensor(b) for b in mdl.u_bounds())
            u_ctrl = lo + (hi - lo) * torch.rand(
                n, mdl.n_ctrl(), generator=gen, dtype=torch.float64)
        ref = hjb_residual(mdl, net, bt, u=u_ctrl).detach()
        packed = dict(bt)
        if u_ctrl is not None:
            packed["_u"] = u_ctrl
        pts, layout = pack_batch(packed)
        rfn = make_dsgnar_residual(mdl, layout)
        flat = FlatParams(net)
        got = torch.func.vmap(flat.point_fn(rfn), in_dims=(None, 0)
                              )(flat.flatten(), pts).reshape(-1)
        err = float((got - ref).abs().max())
        tol = 1e-10 * max(float(ref.abs().max()), 1.0)
        tag = bench + "/" + name + ("/actor-u" if actor_u else "")
        okk = err <= tol
        print(f"[{'ok ' if okk else 'FAIL'}] "
              f"{'dsgnar per-point residual parity (%s)' % tag:55s} "
              f"{err:.3e}")
        ok &= okk
    return ok


def test_actor_dsgnar_residual():
    """Actor DSGNAR residual parity, exact targets on the box boundary, raw
    actor output clamped only by actor_control, and schedule defaults."""
    from dhgm_common import (ActorNet, TrainConfig, ValueNet, actor_control,
                             argmin_control, assemble_x,
                             make_actor_supervised_residual, make_lifting,
                             pack_batch)
    from dsgnar.functional import FlatParams
    torch.manual_seed(31)
    mdl = Model(benchmark="B2")
    lift = make_lifting("mixture")
    bt = to_torch(make_batch_np(
        lift, np.random.default_rng(31), 8, collocation_scfg(mdl), mdl))
    critic = ValueNet(lift.p, width=8, depth=1, homogeneous=True)

    # amplify the critic so the Hamiltonian's linear terms dominate the
    # kappa_u quadratic and some exact targets saturate at the box
    class _Scaled(torch.nn.Module):
        def __init__(self, base, s):
            super().__init__()
            self.base, self.s = base, s

        def forward(self, x):
            return self.s * self.base(x)

    target = argmin_control(mdl, _Scaled(critic, 300.0), bt).detach()
    actor = ActorNet(lift.p, mdl.n_ctrl(), width=8, depth=1,
                     u_lo=mdl.u_bounds()[0], u_hi=mdl.u_bounds()[1])
    rows = {k: bt[k] for k in ("c", "M0", "y", "t")}
    pts, layout = pack_batch({**rows, "_target": target})
    rfn = make_actor_supervised_residual(layout, actor.u_rad)
    flat = FlatParams(actor)
    got = torch.func.vmap(flat.point_fn(rfn), in_dims=(None, 0))(
        flat.flatten(), pts)
    ref = (actor(assemble_x(rows)) - target) / actor.u_rad
    ok = check("actor DSGNAR vector residual parity",
               float((got - ref).abs().max()), 1e-12)
    boundary = float((target.abs() > 1.0 - 1e-12).sum())
    ok &= check("actor exact targets include box boundary",
                0.5 if boundary else 2.0, 1.0)
    with torch.no_grad():
        for par in actor.parameters():
            par.zero_()
        actor.net[-1].bias.fill_(2.0)
        raw = actor(assemble_x(rows))
        deployed = actor_control(actor, assemble_x(rows))
    ok &= check("raw actor is unsquashed", float((raw - 2.0).abs().max()),
                1e-12)
    ok &= check("raw actor is clamped only at deployment",
                float((deployed - torch.as_tensor(mdl.u_bounds()[1])
                       ).abs().max()), 1e-12)
    # A2: per-control box, u_nu clamps to [0, 1]
    a2 = Model(benchmark="A2")
    act2 = ActorNet(lift.p, 3, width=8, depth=1, u_lo=a2.u_bounds()[0],
                    u_hi=a2.u_bounds()[1])
    with torch.no_grad():
        for par in act2.parameters():
            par.zero_()
        act2.net[-1].bias.copy_(torch.tensor([-2.0, 0.4, -0.3]))
        dep2 = actor_control(act2, assemble_x(rows))
    ok &= check("A2 actor clamp per control (u_nu -> 0)",
                float((dep2 - torch.tensor([-1.0, 0.4, 0.0])).abs().max()),
                1e-15)
    ok &= check("actor residual scale u_rad = 1 (A2 too)",
                abs(act2.u_rad - 1.0) + abs(actor.u_rad - 1.0), 1e-15)
    cfg = TrainConfig()
    schedule_ok = (cfg.n_colloc == 75_000
                   and cfg.dsgnar_batch == 7_500
                   and cfg.dsgnar_probe_batch == 7_500
                   and cfg.n_colloc % cfg.dsgnar_batch == 0
                   and cfg.n_colloc % cfg.dsgnar_probe_batch == 0
                   and cfg.dsgnar_residual_sketch == 7_000
                   and cfg.dsgnar_parameter_sketch == 7_000
                   and cfg.actor_dsgnar_rounds == 8
                   and cfg.actor_dsgnar_small_rounds == 6
                   and cfg.actor_dsgnar_small_sketch == 3_500
                   and cfg.actor_dsgnar_full_sketch == 7_000)
    ok &= check("DSGNAR production defaults (75,000 points, batches of "
                "7,500 dividing it; double-DSGNAR schedule)",
                0.0 if schedule_ok else 1.0, 0.5)
    return ok


def test_regime5_model():
    """Regime-5 model contract: COST_REGIME, horizons (T = 5 on
    A, 3 on B and M, 1 on G/Q: HORIZON), the B drift (1/3) tanh x, cost
    amplitudes (A between 1 and 4, B x^2 + (1 - e), M 4 (1 - e)),
    per-control boxes (u_nu in [0, 1] on A2/M2), and the collocation
    (training) measure: unit mass everywhere (NONHOMOG_SCFG the only mass
    range), component means U[-4, 4] on B, U[-3, 3] on A and M and U[-2, 2]
    on G and Q (COLLOC_MEAN_HALFWIDTH via collocation_scfg).  The evaluation measure
    is test_evaluation_measure's."""
    import dataclasses
    from dhgm_common import (COLLOC_MEAN_HALFWIDTH, COST_REGIME, HORIZON,
                             NONHOMOG_SCFG, bump_cost_derivs, carousel_g,
                             obs_cost_derivs, sample_beliefs)
    ok = check("COST_REGIME == 5", abs(COST_REGIME - 5), 0.5)
    want_T = {"G": 1.0, "Q": 1.0, "A": 5.0, "B": 3.0, "M": 3.0}
    ok &= check("HORIZON = {G: 1, Q: 1, A: 5, B: 3, M: 3}",
                0.0 if HORIZON == want_T else 1.0, 0.5)
    for b in ("G1", "G2", "G3", "Q", "A1", "A2", "B1", "B2", "M1", "M2"):
        T = Model(benchmark=b).T
        ok &= check(f"default horizon T ({b} = {T:g})",
                    abs(T - want_T[b[0]]), 1e-15)
    b2 = Model(benchmark="B2")
    ok &= check("B drift (1/3) tanh(x) (b_amp = 1/3, mu_b = 1)",
                abs(b2.b_amp - 1.0 / 3.0)
                + abs(float(b2.drift_fn(np.array([0.7]))[0])
                      - np.tanh(0.7) / 3.0), 1e-15)
    ok &= check("explicit T overrides", abs(Model(benchmark="A1", T=2.0).T
                                            - 2.0), 1e-15)
    a1 = Model(benchmark="A1")
    xs = np.linspace(-6, 6, 24001)
    g = bump_cost_derivs(a1, xs)[0]
    # ambient 4, wells at 4 - 3 = 1 (left) and 4 - 1 = 3 (right)
    ok &= check("A cost range [1, 4] (ambient 4, left well 1)",
                max(abs(g.max() - 4.0), abs(g.min() - 1.0)), 1e-6)
    b1 = Model(benchmark="B1")
    ok &= check("B cost x^2 + (1 - e^{-y^2/2})",
                abs(bump_cost_derivs(b1, np.array([1.5]))[0][0] - 2.25)
                + abs(obs_cost_derivs(b1, np.array([2.0]))[0][0]
                      - (1 - np.exp(-2.0))), 1e-14)
    m1 = Model(benchmark="M1")
    ok &= check("M cost 4 (1 - e^{-|x - e1|^2 / 2w^2})",
                abs(carousel_g(m1, np.array([[1.0, 0.0]]))[0])
                + abs(carousel_g(m1, np.array([[1.0, 0.5]]))[0]
                      - 4 * (1 - np.exp(-0.25 / (2 * 0.25)))), 1e-14)
    boxes = {"G2": ([-1] * 5, [1] * 5), "G3": ([-1] * 3, [1] * 3),
             "B2": ([-1] * 3, [1] * 3), "A2": ([-1, -1, 0], [1, 1, 1]),
             "M2": ([-1, -1, -1, 0], [1, 1, 1, 1])}
    for b, (lo, hi) in boxes.items():
        l_, h_ = Model(benchmark=b).u_bounds()
        ok &= check(f"u_bounds {b}", float(np.abs(l_ - lo).max()
                                           + np.abs(h_ - hi).max()), 1e-15)
    want_h = {"G": 2.0, "Q": 2.0, "M": 3.0, "A": 3.0, "B": 4.0}
    ok &= check("collocation half-widths {B: 4; A, M: 3; G, Q: 2}",
                0.0 if COLLOC_MEAN_HALFWIDTH == want_h else 1.0, 0.5)
    for b in ("G1", "G2", "G3", "Q", "A1", "A2", "B1", "B2", "M1", "M2"):
        sc = collocation_scfg(b)
        h = want_h[b[0]]
        md = Model(benchmark=b)
        _, mm, _, _, tt = sample_beliefs(md, np.random.default_rng(1),
                                         4096, sc)
        ok &= check(f"collocation measure {b}: unit mass, means U[-{h:g},"
                    f" {h:g}], t in [0, T]",
                    abs(sc.mass_lo - 1) + abs(sc.mass_hi - 1)
                    + abs(sc.mean_lo + h) + abs(sc.mean_hi - h)
                    + max(np.abs(mm).max() - h, 0.0)
                    + (0.0 if np.abs(mm).max() > 0.95 * h else 1.0)
                    + max(tt.max() - md.T, 0.0)
                    + (0.0 if collocation_scfg(md) == sc else 1.0), 1e-15)
    ok &= check("collocation measure == SamplerConfig() up to the means",
                0.0 if all(collocation_scfg(b) == dataclasses.replace(
                    SamplerConfig(), mean_lo=-want_h[b[0]],
                    mean_hi=want_h[b[0]])
                           for b in ("G1", "B1", "A2", "M2")) else 1.0,
                0.5)
    ok &= check("non-homogeneous ablation mass range U[0.25, 4], G1 means",
                abs(NONHOMOG_SCFG.mass_lo - 0.25)
                + abs(NONHOMOG_SCFG.mass_hi - 4.0)
                + abs(NONHOMOG_SCFG.mean_hi
                      - collocation_scfg("G1").mean_hi), 1e-15)
    return ok


def test_make_tables_constants():
    """paper/make_tables.py is stdlib-only and repeats the cost regime and
    the training/evaluation mean half-widths of dhgm_common; they must agree
    and the training-seed exceptions of the job generator (its
    stale-training-record check reads TRAIN_MEAN_HALFWIDTH and TRAIN_SEED)."""
    import importlib.util
    from pathlib import Path
    from dhgm_common import (COLLOC_MEAN_HALFWIDTH, COST_REGIME,
                             EVAL_MEAN_HALFWIDTH)
    spec = importlib.util.spec_from_file_location(
        "make_tables", Path(__file__).resolve().parent / "paper" / "make_tables.py")
    mt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mt)
    want = {k: v for k, v in COLLOC_MEAN_HALFWIDTH.items() if k != "Q"}
    spec = importlib.util.spec_from_file_location(
        "rework_jobs", Path(__file__).resolve().parent / "campaign" / "rework_jobs.py")
    rj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rj)
    return check("make_tables constants == dhgm_common / rework_jobs (cost "
                 "regime, training and evaluation half-widths, training seeds)",
                 abs(mt.COST_REGIME - COST_REGIME)
                 + abs(mt.EVAL_MEAN_HALFWIDTH - EVAL_MEAN_HALFWIDTH)
                 + (0.0 if mt.TRAIN_MEAN_HALFWIDTH == want else 1.0)
                 + (0.0 if mt.TRAIN_SEED == rj.TRAIN_SEED else 1.0), 1e-15)


def test_evaluation_measure():
    """The evaluation measure (every held-out accuracy number):
    evaluation_scfg(b) is collocation_scfg(b) with the component means
    narrowed to U[-2, 2] (EVAL_MEAN_HALFWIDTH, every benchmark), unit
    mass, overrides (K_max=1) applied; EVAL_SCFG is it; evaluate()
    defaults to it; the scoring helpers of dhgm_b1_reference delegate to
    it (validation_scfg to the collocation measure); the G1 floor setup
    fits on the collocation measure and holds out the evaluation one; the
    FD probe box follows the K = 1 evaluation measure; floor checkpoints
    sit next to their JSON."""
    import dataclasses
    from dhgm_common import (COLLOC_MEAN_HALFWIDTH, EVAL_MEAN_HALFWIDTH,
                             EVAL_SCFG, NONHOMOG_SCFG, ValueNet, evaluate,
                             evaluation_scfg, sample_beliefs)
    import dhgm_b1_reference as br
    import dhgm_fd_baseline as fdb
    import dhgm_supervised as sup
    ok = check("EVAL_MEAN_HALFWIDTH == 2 (<= every collocation half-width; "
               "= on G)",
               abs(EVAL_MEAN_HALFWIDTH - 2.0)
               + (0.0 if EVAL_MEAN_HALFWIDTH
                  <= min(COLLOC_MEAN_HALFWIDTH.values()) else 1.0), 1e-15)
    for b in ("G1", "G2", "G3", "Q", "A1", "A2", "B1", "B2", "M1", "M2"):
        ev, co = evaluation_scfg(b), collocation_scfg(b)
        md = Model(benchmark=b)
        _, mm, _, _, tt = sample_beliefs(md, np.random.default_rng(2),
                                         4096, ev)
        same = dataclasses.replace(ev, mean_lo=co.mean_lo,
                                   mean_hi=co.mean_hi) == co
        ok &= check(f"evaluation measure {b}: means U[-2, 2], unit mass, "
                    f"rest = collocation",
                    abs(ev.mean_lo + 2) + abs(ev.mean_hi - 2)
                    + abs(ev.mass_lo - 1) + abs(ev.mass_hi - 1)
                    + max(np.abs(mm).max() - 2.0, 0.0)
                    + (0.0 if np.abs(mm).max() > 1.9 else 1.0)
                    + max(tt.max() - md.T, 0.0)
                    + (0.0 if same else 1.0)
                    + (0.0 if EVAL_SCFG == ev else 1.0)
                    + (0.0 if evaluation_scfg(md) == ev else 1.0)
                    + (0.0 if br.eval_scfg(b) == ev else 1.0)
                    + (0.0 if br.validation_scfg(b) == co else 1.0)
                    + abs(evaluation_scfg(b, K_max=1).K_max - 1)
                    + abs(br.eval_scfg(b, K_max=1).mean_hi - 2), 1e-15)
    ok &= check("non-homogeneous head: trains on U[0.25, 4], the "
                "evaluation measure has unit mass",
                abs(NONHOMOG_SCFG.mass_lo - 0.25)
                + abs(evaluation_scfg("G1").mass_hi - 1.0), 1e-15)
    # evaluate() defaults to the evaluation measure (seed 123)
    mdl = Model(benchmark="G1")
    lift = lifting_for(mdl, "hermite")
    torch.manual_seed(0)
    net = ValueNet(lift.p, width=8, depth=1)
    d0 = evaluate(mdl, lift, net, n_val=256)
    d1 = evaluate(mdl, lift, net, n_val=256, scfg=evaluation_scfg("G1"))
    # a wider measure as the witness that the default is not just any
    # stream (G1's collocation measure equals its evaluation range)
    d2 = evaluate(mdl, lift, net, n_val=256,
                  scfg=dataclasses.replace(evaluation_scfg("G1"),
                                           mean_lo=-4.0, mean_hi=4.0))
    ok &= check("evaluate() default stream = evaluation measure",
                abs(d0["value_mean_rel_err"] - d1["value_mean_rel_err"])
                + abs(d0["residual_rms"] - d1["residual_rms"])
                + (0.0 if d0["value_mean_abs"] != d2["value_mean_abs"]
                   else 1.0), 1e-15)
    # G1 floor streams: fit on collocation (seed 0), held out on evaluation
    _, _, tr, he, seed, _, _ = sup.make_setup("G1")
    ok &= check("G1 floor: fit on collocation, held out on evaluation",
                (0.0 if tr == collocation_scfg("G1") else 1.0)
                + (0.0 if he == evaluation_scfg("G1") else 1.0)
                + abs(seed - 123), 0.5)
    ok &= check("FD probe box = K = 1 evaluation measure (m in [-2, 2])",
                abs(fdb.EVAL_BOX["m"][0] + 2) + abs(fdb.EVAL_BOX["m"][1] - 2)
                + abs(fdb.EVAL_BOX["v"][1] - 4.0), 1e-12)
    names = {"results_b1/floor_hermite.json": "results_b1/floor_ckpt_hermite.pt",
             "results_g1/g1_floor_hermite_p8.json":
                 "results_g1/g1_floor_ckpt_hermite_p8.pt",
             "results_m1/floor_cdf2.json": "results_m1/floor_ckpt_cdf2.pt",
             "x/other.json": "x/other_ckpt.pt"}
    ok &= check("floor checkpoint next to the floor JSON",
                float(sum(sup.floor_ckpt_path(k) != v
                          for k, v in names.items())), 0.5)
    # every regression cell has a warm and a cold fit, in separate files
    import importlib.util
    import os
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "rework_jobs", Path(__file__).resolve().parent / "campaign" / "rework_jobs.py")
    rj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rj)
    paths = {}
    for b, n, pp in (("G1", "hermite", 8), ("A1", "cdf", None),
                     ("M1", "mixture2", None)):
        for cold in (False, True):
            got = os.path.relpath(sup.out_path(b, n, pp, cold=cold), sup.CODE)
            paths[(b, n, pp, cold)] = (got, sup.floor_ckpt_path(got),
                                       rj.floor_path(b, n, pp, cold),
                                       rj.floor_ckpt_path(b, n, pp, cold))
    ok &= check("cold fit: [g1_]floor_cold_<tag>.json, checkpoint "
                "floor_ckpt_cold_<tag>.pt; job generator agrees",
                float(sum(g != j or c != jc for g, c, j, jc in paths.values()))
                + (0.0 if paths[("A1", "cdf", None, True)][0]
                   == "results_a1/floor_cold_cdf.json" else 1.0)
                + (0.0 if paths[("G1", "hermite", 8, True)][1]
                   == "results_g1/g1_floor_ckpt_cold_hermite_p8.pt" else 1.0),
                0.5)
    return ok


def test_floor_checkpoint_smoke(device=None):
    """A tiny G1 floor (dhgm_supervised.floor_job): the record carries the
    training measure (G1: means U[-2, 2], equal to the evaluation range)
    and the evaluation measure (U[-2, 2]) and names its checkpoint;
    dc.load_net rebuilds the fitted network, which reproduces the recorded
    held-out error on the evaluation stream."""
    import json
    import os
    import tempfile
    from dhgm_common import (TrainConfig, assemble_x, batch_from_params,
                             evaluation_scfg, load_net, sample_beliefs,
                             terminal_G_params)
    import dhgm_supervised as sup
    dev = device or ("cuda:0" if torch.cuda.is_available() else "")
    tcfg = TrainConfig(width=8, depth=1, norm_sample=128, n_val=256,
                       n_colloc=256, dsgnar_residual_sketch=32,
                       dsgnar_parameter_sketch=32, dsgnar_max_steps=3,
                       dsgnar_batch=256, dsgnar_probe_batch=256)
    ok = True
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "g1_floor_hermite.json")
        rec = sup.floor_job("G1", "hermite", device=dev, seed=0, out=out,
                            verbose=False, tcfg=tcfg)
        ck = sup.floor_ckpt_path(out)
        recs = json.load(open(out))
        ok &= check("floor record: training and evaluation measures, "
                    "checkpoint named",
                    abs(rec["mean_range"][1] - 2.0)
                    + abs(rec["mean_range"][0] + 2.0)
                    + abs(rec["eval_mean_range"][1] - 2.0)
                    + abs(rec["eval_mass_range"][0] - 1.0)
                    + (0.0 if rec["floor_ckpt"] == ck
                       and os.path.exists(ck) and len(recs) == 1 else 1.0),
                    1e-15)
        lift, net, mdl = load_net(ck, "cpu")
        rng = np.random.default_rng(rec["eval_seed"])
        r, m, v, y, t = sample_beliefs(mdl, rng, tcfg.n_val,
                                       evaluation_scfg("G1"))
        bt = to_torch(batch_from_params(lift, mdl, r, m, v, y, t))
        with torch.no_grad():
            N = net(assemble_x(bt)).numpy()
        ana = AnalyticSolution(mdl)
        vt = ana.value(r.sum(1), (r * m).sum(1), (r * (m ** 2 + v)).sum(1),
                       y, t)
        vn = terminal_G_params(mdl, r, m, v, y) + (mdl.T - t) * N
        e = float(np.abs(vn - vt).mean() / np.abs(vt).mean())
        ok &= check("floor checkpoint reproduces the held-out error",
                    abs(e - rec["floor_mean_rel_err"])
                    / rec["floor_mean_rel_err"], 1e-8)
    return ok


def test_lift_defaults():
    """The default lift hyperparameters: p = 40 for every 1-d map except
    gaussmom (p = 20), windows/centres on [-10, 10],
    Fourier frequencies j pi/10 (j = 1..20), the [-20, 20] grids of
    COLLOC_LIFT_GRID; tensor maps keep their feature counts."""
    from dhgm_common import (CDF2Lifting, Hermite2Lifting, Mixture2Lifting,
                             make_lifting, resolved_lift_kwargs)
    want = {
        "hermite": dict(p=40, delta=1.0, L=20.0, n_grid=3000),
        "mixture": dict(p=40, a_lo=-10.0, a_hi=10.0, s=0.5, n_gh=2400),
        "fourier": dict(n_freq=20, w_lo=0.1 * np.pi, w_hi=2.0 * np.pi,
                        n_gh=2400),
        "cdf": dict(p=40, a_lo=-10.0, a_hi=10.0, s=0.5, n_gh=2400),
        "gaussmom": dict(p=20, zmax=13.0),
        "wquant": dict(p=40, eps=0.2, L=20.0, n_grid=4000),
        "hell": dict(p=40, a_lo=-10.0, a_hi=10.0, s=0.75, delta=0.05,
                     eta=1e-12, L=20.0, n_grid=4000),
        "entropic": dict(p=40, a_lo=-10.0, a_hi=10.0, s=0.75, delta=0.05,
                         eta=1e-12, L=20.0, n_grid=4000),
        "hermite2": dict(deg=19, delta=1.0, L=20.0, n_grid=1000),
        "mixture2": dict(n_axis=14, a_lo=-5.0, a_hi=5.0, s=1.0, n_gh=800),
        "cdf2": dict(n_axis=14, a_lo=-5.0, a_hi=5.0, s=1.0, n_gh=800),
    }
    ok = True
    for name in ("hermite", "mixture", "fourier", "cdf", "gaussmom",
                 "wquant", "hell", "entropic"):
        p_want = 20 if name == "gaussmom" else 40
        ok &= check(f"p = {p_want} ({name})",
                    abs(make_lifting(name).p - p_want), 0.5)
    om = make_lifting("fourier").omegas
    ok &= check("fourier frequencies j pi/10, j = 1..20",
                float(np.abs(om - np.pi / 10 * np.arange(1, 21)).max()),
                1e-14)
    for name in ("mixture", "cdf", "hell"):
        c = make_lifting(name).centers
        ok &= check(f"{name} centres: 40 on [-10, 10] (spacing 20/39)",
                    float(np.abs(c - np.linspace(-10, 10, 40)).max()), 1e-15)
    for name, kw in want.items():
        got = resolved_lift_kwargs(name)
        bad = {k: (got.get(k), v) for k, v in kw.items() if got.get(k) != v}
        ok &= check(f"lift defaults ({name})", float(len(bad)), 0.5)
        if bad:
            print("      mismatches:", bad)
    ok &= check("hermite2 p = 210", abs(Hermite2Lifting().p - 210), 0.5)
    ok &= check("mixture2/cdf2 p = 196",
                abs(Mixture2Lifting().p - 196) + abs(CDF2Lifting().p - 196),
                0.5)
    return ok


def test_actor_box_checkpoint():
    """Per-control actor box through a dhgm_run-style checkpoint: load_net
    rebuilds the lifting from lift_kwargs_resolved and the A2 box
    ([-1,1]^2 x [0,1]) from the saved buffers; a saved box that differs
    from Model.u_bounds() is refused; a legacy actor without box buffers
    falls back to Model.u_bounds()."""
    import dataclasses
    import os
    import tempfile
    from dhgm_common import (COST_REGIME, ActorNet, TrainConfig, ValueNet,
                             load_net, make_lifting, resolved_lift_kwargs)
    mdl = Model(benchmark="A2")
    lift = make_lifting("hermite", p=8)
    lo, hi = mdl.u_bounds()
    torch.manual_seed(3)
    net = ValueNet(lift.p, width=8, depth=1)
    act = ActorNet(lift.p, 3, width=8, depth=1, u_lo=lo, u_hi=hi)
    tc = dataclasses.asdict(TrainConfig(width=8, depth=1))
    payload = {"state_dict": net.state_dict(), "lifting": "hermite",
               "benchmark": "A2", "lift_kwargs": {"p": 8},
               "lift_kwargs_resolved": resolved_lift_kwargs("hermite", p=8),
               "model_kwargs": {"gamma": mdl.gamma}, "T": mdl.T,
               "cost_regime": COST_REGIME, "tcfg": tc,
               "actor_state_dict": act.state_dict()}
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ck.pt")
        torch.save(payload, path)
        lift2, net2, mdl2 = load_net(path)
        a2 = net2.__dict__["_actor"]
        ok &= check("load_net actor box == Model.u_bounds() (A2)",
                    float(np.abs(a2.u_lo.numpy() - lo).max()
                          + np.abs(a2.u_hi.numpy() - hi).max()), 1e-15)
        ok &= check("load_net lifting from lift_kwargs_resolved",
                    abs(lift2.p - 8) + abs(lift2.delta - 1.0)
                    + abs(mdl2.T - 5.0), 1e-15)
        bad = dict(payload)
        sd = {k: v.clone() for k, v in act.state_dict().items()}
        sd["u_lo"] = torch.full((3,), -1.0)          # old symmetric box
        bad["actor_state_dict"] = sd
        torch.save(bad, path)
        try:
            load_net(path)
            refused = False
        except ValueError:
            refused = True
        ok &= check("load_net refuses a mismatched actor box",
                    0.0 if refused else 1.0, 0.5)
        legacy = dict(payload)
        legacy["actor_state_dict"] = {k: v for k, v in sd.items()
                                      if k not in ("u_lo", "u_hi")}
        torch.save(legacy, path)
        a3 = load_net(path)[1].__dict__["_actor"]
        ok &= check("legacy actor without box -> Model.u_bounds()",
                    float(np.abs(a3.u_lo.numpy() - lo).max()), 1e-15)
    return ok


def test_nonhomog_normalisation():
    """Input scaling (November 2026): every lifting but wquant and gaussmom
    reads raw inputs (input_norm = identity, input_standardization
    "none"); wquant keeps its pooled feature scale, gaussmom its
    coordinatewise standardisation; the non-homogeneous ablation samples
    mass U[0.25, 4] (NONHOMOG_SCFG); homogeneous heads at unit mass and
    normalised-weight particle clouds give finite inputs and
    c0-equivariant values."""
    from dhgm_common import (NONHOMOG_SCFG, ValueNet,
                             _norm_presample, assemble_x, head_features_np,
                             input_norm, input_standardization, make_lifting)
    mdl = Model(benchmark="G1")
    lift = make_lifting("hermite")
    ok = True
    pre = _norm_presample(lift, mdl, np.random.default_rng(0), 2048,
                          NONHOMOG_SCFG)
    M0 = pre["M0"]
    ok &= check("NONHOMOG_SCFG presample mass within [0.25, 4], spread",
                max(0.25 - M0.min(), M0.max() - 4.0, 0.0)
                + (0.0 if M0.std() > 0.5 else 1.0), 1e-9)
    X = np.concatenate([pre["c"], M0[:, None], pre["y"][:, None],
                        pre["t"][:, None]], axis=1)
    im, isd = input_norm(lift, X)
    ok &= check("hermite: no input standardisation (identity)",
                float(np.abs(im).max() + np.abs(isd - 1.0).max())
                + (0.0 if input_standardization(lift) == "none" else 1.0)
                + (0.0 if im.shape == (X.shape[1],) else 1.0), 1e-300)
    pre1 = _norm_presample(lift, mdl, np.random.default_rng(0), 2048,
                           collocation_scfg("G1"))
    Xh = np.concatenate([head_features_np(lift, pre1),
                         pre1["y"][:, None], pre1["t"][:, None]], axis=1)
    imh, isdh = input_norm(lift, Xh)
    ok &= check("homogeneous head inputs finite, scales > 0",
                0.0 if np.isfinite(Xh).all() and (isdh > 0).all() else 1.0,
                0.5)
    # wquant: centred columns, one pooled scale over the feature block
    lw = make_lifting("wquant", p=8)
    prew = _norm_presample(lw, mdl, np.random.default_rng(0), 1024,
                           collocation_scfg("G1"))
    Xw = np.concatenate([head_features_np(lw, prew),
                         prew["y"][:, None], prew["t"][:, None]], axis=1)
    imw, isdw = input_norm(lw, Xw)
    pooled = np.sqrt((Xw[:, :lw.p].std(axis=0) ** 2).mean()) + 1e-8
    ok &= check("wquant: pooled feature scale, centred columns",
                float(np.abs(isdw[:lw.p] - pooled).max()
                      + np.abs(imw - Xw.mean(axis=0)).max())
                + (0.0 if input_standardization(lw) == "pooled" else 1.0),
                1e-12)
    # gaussmom: every column centred and divided by its own std
    lg = make_lifting("gaussmom")
    preg = _norm_presample(lg, mdl, np.random.default_rng(0), 1024,
                           collocation_scfg("G1"))
    Xg = np.concatenate([head_features_np(lg, preg),
                         preg["y"][:, None], preg["t"][:, None]], axis=1)
    img, isdg = input_norm(lg, Xg)
    sdg = Xg.std(axis=0)
    want = np.where(sdg <= 1e-12 * np.maximum(1.0, np.abs(Xg.mean(axis=0))),
                    1.0, sdg + 1e-8)
    ok &= check("gaussmom: coordinatewise scale, centred columns",
                float(np.abs(isdg - want).max()
                      + np.abs(img - Xg.mean(axis=0)).max())
                + (0.0 if input_standardization(lg) == "coordinatewise"
                   else 1.0), 1e-12)
    # particle cloud (normalised weights) vs the same cloud at mass 2.5
    rng = np.random.default_rng(4)
    x = rng.normal(0.3, 0.9, size=(16, 256))
    w = rng.uniform(0.2, 1.0, size=x.shape)
    r = w / w.sum(1, keepdims=True)
    y = rng.normal(size=16)
    t = np.full(16, 0.4)
    torch.manual_seed(0)
    net = ValueNet(lift.p, width=16, depth=2, in_mean=imh, in_std=isdh)
    vals = []
    for scale in (1.0, 2.5):
        d = lift.pairings(scale * r, x, np.zeros_like(x))
        d["y"], d["t"] = y, t
        with torch.no_grad():
            vals.append(net(assemble_x(to_torch(d))).numpy())
    ok &= check("particle cloud: V(2.5 pi) = 2.5 V(pi), finite",
                float(np.abs(vals[1] - 2.5 * vals[0]).max()
                      / np.abs(vals[0]).max())
                + (0.0 if np.isfinite(vals[0]).all() else 1.0), 1e-12)
    return ok


def test_collocation_records_smoke(device=None):
    """run_experiment records its measures: B1 trains on means U[-4, 4]
    and G1 on U[-2, 2] (COLLOC_MEAN_HALFWIDTH), both with p = 40 Hermite
    features on the same [-20, 20] grid, both are
    evaluated on the evaluation measure (unit mass, means U[-2, 2]); the
    non-homogeneous head trains on masses U[0.25, 4] and is evaluated on
    unit mass (tiny DSGNAR runs)."""
    from dhgm_common import NONHOMOG_SCFG, TrainConfig, run_experiment
    dev = device or ("cuda:0" if torch.cuda.is_available() else "")
    ok = True
    for bench, h in (("B1", 4.0), ("G1", 2.0)):
        tcfg = TrainConfig(width=8, depth=1, seed=3, device=dev,
                           norm_sample=64, n_val=64, n_colloc=64,
                           dsgnar_residual_sketch=16,
                           dsgnar_parameter_sketch=16, dsgnar_max_steps=2,
                           dsgnar_batch=64, dsgnar_probe_batch=64)
        out, _ = run_experiment("hermite", bench, tcfg, verbose=False)
        Lw = 20.0
        ok &= check(f"job record lift grid L = {Lw:g}, p = 40 ({bench})",
                    abs(out["lift_kwargs_resolved"]["L"] - Lw)
                    + abs(out["lift_kwargs"].get("L", 0.0) - Lw)
                    + abs(out["p"] - 40)
                    + abs(out["lift_kwargs_resolved"]["n_grid"] - 3000),
                    1e-15)
        ok &= check(f"job record mean_range/mass_range ({bench})",
                    abs(out["mean_range"][0] + h)
                    + abs(out["mean_range"][1] - h)
                    + abs(out["mass_range"][0] - 1)
                    + abs(out["mass_range"][1] - 1)
                    + (0.0 if np.isfinite(out["residual_rms"]) else 1.0),
                    1e-15)
        ok &= check(f"job record eval_mean_range U[-2, 2], unit mass "
                    f"({bench})",
                    abs(out["eval_mean_range"][0] + 2)
                    + abs(out["eval_mean_range"][1] - 2)
                    + abs(out["eval_mass_range"][0] - 1)
                    + abs(out["eval_mass_range"][1] - 1)
                    + abs(out["eval_K_max"] - 10), 1e-15)
    import dataclasses
    tcfg_n = dataclasses.replace(tcfg, homogeneous=False)
    out, _ = run_experiment("hermite", "G1", tcfg_n, verbose=False,
                            scfg=NONHOMOG_SCFG)
    ok &= check("non-homogeneous record: trains on U[0.25, 4], evaluated "
                "on unit mass",
                abs(out["mass_range"][0] - 0.25) + abs(out["mass_range"][1]
                                                       - 4.0)
                + abs(out["eval_mass_range"][0] - 1)
                + abs(out["eval_mass_range"][1] - 1)
                + abs(out["eval_mean_range"][1] - 2)
                + (0.0 if not any(k.endswith("_unit_mass") for k in out)
                   else 1.0)
                + (0.0 if np.isfinite(out["value_mean_rel_err"]) else 1.0),
                1e-15)
    return ok


def test_family_grids():
    """The quadrature grid table COLLOC_LIFT_GRID (round 3): ONE table for
    every benchmark (sized for the widest collocation measure, means
    U[-4, 4] on B, which contains every other family's),
    equal to the class defaults; lifting_for builds every benchmark's map
    on it; contradicting grid arguments raise.  On 512 beliefs of the
    measure the table's grids keep mass at roundoff where the round-2
    grids ([-16, 16]; hermite2 [-16, 16]^2) lose ~1e-9; load_net refuses a
    checkpoint on a round-2 grid and accepts the table's."""
    import dataclasses
    import os
    import tempfile
    from dhgm_common import (COLLOC_LIFT_GRID, COST_REGIME, TrainConfig,
                             ValueNet, lift_grid_kwargs, lifting_kwargs_for,
                             load_net, make_lifting, resolved_lift_kwargs,
                             sample_mixtures, sample_mixtures2,
                             batch_from_params_torch)
    ok = True
    want = {"hermite": (20.0, 3000), "wquant": (20.0, 4000),
            "hell": (20.0, 4000), "entropic": (20.0, 4000),
            "hermite2": (20.0, 1000)}
    ok &= check("COLLOC_LIFT_GRID: one table, hermite/wquant/hell/entropic/"
                "hermite2", 0.0 if set(COLLOC_LIFT_GRID) == set(want)
                and all(isinstance(v, dict) and set(v) == {"L", "n_grid"}
                        for v in COLLOC_LIFT_GRID.values()) else 1.0, 0.5)
    for nm, (L, ng) in want.items():
        dflt = resolved_lift_kwargs(nm)
        ok &= check(f"grid table {nm}: [-{L:g},{L:g}] x {ng} == class "
                    f"default", abs(COLLOC_LIFT_GRID[nm]["L"] - L)
                    + abs(COLLOC_LIFT_GRID[nm]["n_grid"] - ng)
                    + abs(dflt["L"] - L) + abs(dflt["n_grid"] - ng), 0.5)
        for bench in ("G1", "B2", "A1", "M1"):
            if (nm == "hermite2") != (bench[0] == "M"):
                continue
            lf = lifting_for(bench, nm)
            ok &= check(f"lifting_for({bench}, {nm}) on the table grid",
                        abs(len(lf.xgrid) - ng)
                        + abs(float(lf.xgrid.max()) - L * float(
                            np.polynomial.legendre.leggauss(ng)[0].max()))
                        + (0.0 if lift_grid_kwargs(bench, nm)
                           == COLLOC_LIFT_GRID[nm] else 1.0), 1e-12)
    ok &= check("GH/closed-form maps have no grid entry",
                float(sum(len(lift_grid_kwargs("G1", n)) for n in
                          ("mixture", "fourier", "cdf", "gaussmom",
                           "mixture2", "cdf2"))), 0.5)
    try:
        lifting_kwargs_for("B1", "hermite", L=16.0)
        raised = False
    except ValueError:
        raised = True
    ok &= check("contradicting grid argument raises", 0.0 if raised else 1.0,
                0.5)
    # mass coverage on the collocation measure
    old = {"hermite": dict(L=16.0, n_grid=2400),
           "wquant": dict(L=16.0, n_grid=3200),
           "hell": dict(L=16.0, n_grid=3200),
           "entropic": dict(L=16.0, n_grid=3200)}
    for bench in ("B1", "G1"):
        mdl = Model(benchmark=bench)
        r, m, v, y, t = sample_mixtures(np.random.default_rng(0), 512,
                                        collocation_scfg(mdl), mdl.T)
        M0 = r.sum(1)
        for nm in ("hermite", "wquant", "hell", "entropic"):
            def mass_err(lf):
                if torch.cuda.is_available():
                    d = batch_from_params_torch(lf, mdl, r, m, v, y, t,
                                                torch.device("cuda:0"))
                    d = {"M0": d["M0"].cpu().numpy()}
                else:
                    d = lf.pairings(r, m, v) if nm == "hermite" \
                        else lf.chart(mdl, r, m, v, y)
                return float(np.abs(d["M0"] - M0).max())
            eb = mass_err(lifting_for(mdl, nm))
            ed = mass_err(make_lifting(nm, **old[nm]))
            print(f"[diag] {bench} measure mass error {nm}: table grid "
                  f"{eb:.2e}, round-2 grid {ed:.2e}")
            ok &= check(f"{bench} measure: mass at roundoff on the table "
                        f"grid ({nm})", eb, 1e-12)
    m1 = Model(benchmark="M1")
    r, m, v, y, t = sample_mixtures2(np.random.default_rng(0), 256,
                                     collocation_scfg(m1), m1.T)
    dev2 = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def mass2(lf):
        d = lf.pairings_torch(r, m, v, dev2, mdl=m1, y=y)
        M2 = (r * (m ** 2 + v).sum(-1)).sum(1)
        return (float(np.abs(d["M0"].cpu().numpy() - r.sum(1)).max()),
                float((np.abs(d["M2"].cpu().numpy() - M2) / M2).max()))

    e2 = mass2(lifting_for(m1, "hermite2"))
    e2d = mass2(make_lifting("hermite2", L=16.0, n_grid=800))
    print(f"[diag] M1 measure hermite2 mass/M2 error: table grid "
          f"{e2[0]:.2e}/{e2[1]:.2e}, round-2 grid {e2d[0]:.2e}/{e2d[1]:.2e}")
    ok &= check("M1 measure: mass and M2 at roundoff on the table grid "
                "(hermite2)", max(e2), 1e-12)
    # load_net grid check
    lo_net = ValueNet(40, width=8, depth=1)
    tc = dataclasses.asdict(TrainConfig(width=8, depth=1))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ck.pt")
        for lkw, should_load in ((dict(L=24.0, n_grid=3600), False),
                                 (dict(L=16.0, n_grid=2400), False),
                                 (lift_grid_kwargs("B1", "hermite"), True)):
            torch.save({"state_dict": lo_net.state_dict(),
                        "lifting": "hermite", "benchmark": "B1",
                        "lift_kwargs": lkw,
                        "lift_kwargs_resolved": resolved_lift_kwargs(
                            "hermite", **lkw),
                        "model_kwargs": {"gamma": 0.1},
                        "cost_regime": COST_REGIME, "tcfg": tc}, path)
            try:
                lift_l = load_net(path)[0]
                loaded = True
            except ValueError:
                loaded = False
            ok &= check(f"load_net B1 hermite grid L="
                        f"{resolved_lift_kwargs('hermite', **lkw)['L']:g}: "
                        f"{'accepted' if should_load else 'refused'}",
                        0.0 if loaded == should_load else 1.0, 0.5)
            if loaded:
                ok &= check("load_net rebuilds the table grid",
                            abs(len(lift_l.xgrid) - 3000), 0.5)
    return ok


@contextlib.contextmanager
def _trapezoid_leggauss():
    """Construct liftings on the uniform trapezoid rule of [-L, L] instead
    of Gauss--Legendre (a reference free of the ~1e-13 weight roundoff of
    numpy's leggauss; spectrally accurate for integrands negligible at
    the ends)."""
    orig = np.polynomial.legendre.leggauss

    def trap(n):
        x = np.linspace(-1.0, 1.0, n)
        w = np.full(n, 2.0 / (n - 1))
        w[0] = w[-1] = 1.0 / (n - 1)
        return x, w
    np.polynomial.legendre.leggauss = trap
    try:
        yield
    finally:
        np.polynomial.legendre.leggauss = orig


def _fft_cumulative_matrix(L, n, device):
    """int_{-L}^{x_k} on the uniform grid linspace(-L, L, n) as an (n, n)
    matrix: the FFT antiderivative of f - mu0 g plus mu0 Phi (g, Phi the
    standard normal density and cdf), spectral for decaying f."""
    x = torch.linspace(-L, L, n, device=device, dtype=torch.float64)
    h = 2 * L / (n - 1)
    w = torch.full((n,), h, device=device, dtype=torch.float64)
    w[0] = w[-1] = h / 2
    g = torch.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi)
    eye = torch.eye(n, device=device, dtype=torch.float64)
    mu0 = w                                      # mass of the unit vector e_j
    F = eye - mu0[:, None] * g[None, :]
    om = 2 * np.pi * torch.fft.fftfreq(n, d=h, device=device).to(
        torch.float64)
    inv = torch.zeros(n, dtype=torch.complex128, device=device)
    inv[1:] = 1.0 / (1j * om[1:])
    A = torch.fft.ifft(torch.fft.fft(F.to(torch.complex128), dim=1)
                       * inv[None, :], dim=1).real
    A = A - A[:, :1]
    return (A + mu0[:, None] * torch.special.ndtr(x)[None, :]).T.contiguous()


def _r3_beliefs(n=512, seed=0):
    """n beliefs of the widest collocation measure (B since round 5:
    means U[-4, 4], which contains the U[-3, 3] of A and M and the
    U[-2, 2] of G; the 1-d maps serve all
    families on one grid table) plus the worst single components (sd 2
    and 0.2 at means -4..4), padded to K_max."""
    scfg = collocation_scfg("B1")
    r, m, v, y, _ = sample_mixtures(np.random.default_rng(seed), n, scfg,
                                    1.0)
    K = scfg.K_max
    ext = [(mu, sd) for mu in np.linspace(-4, 4, 9) for sd in (2.0, 0.2)]
    re = np.zeros((len(ext), K))
    me = np.zeros((len(ext), K))
    ve = np.ones((len(ext), K))
    for i, (mu, sd) in enumerate(ext):
        re[i, 0], me[i, 0], ve[i, 0] = 1.0, mu, sd ** 2
    ye = np.random.default_rng(seed + 1).normal(0, 2.5, len(ext))
    return (np.concatenate([r, re]), np.concatenate([m, me]),
            np.concatenate([v, ve]), np.concatenate([y, ye]))


def test_r3_pairing_accuracy():
    """The p = 40 maps (gaussmom p = 20): every pairing/chart key the
    residual reads (incl. the bounded-drift AF/OB/OM0 of A/B and the
    control loadings of the charts) on 512 beliefs of the means-U[-4, 4]
    collocation measure (B's, the widest; tensor maps on
    U[-4, 4]^2, which contains M's U[-3, 3]^2)
    plus single components (sd 2 and 0.2 at |m| <= 4) vs much finer/wider
    references (grid maps: uniform trapezoid on [-28, 28] at spacing
    0.005, hermite on [-30, 30] at 0.0067, the wquant K_h by FFT;
    Gauss--Hermite maps: 4800 nodes;
    gaussmom: zmax 18), per belief relative to the key's row maximum,
    and the mass vs the exact moments.  Tolerances are the measured
    roundoff floors with margin (the GH A3 of a wide belief's own
    exponentially small pairings: 1.5e-11, and wquant's A/B observation
    keys: 4e-11, are documented at the classes)."""
    from dhgm_common import (_GaussHermiteLifting, make_lifting)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    r, m, v, y = _r3_beliefs()
    M0 = r.sum(1)
    M2 = (r * (m * m + v)).sum(1)
    refs = {"hermite": dict(L=30.0, n_grid=9000),
            "mixture": dict(n_gh=4800), "fourier": dict(n_gh=4800),
            "cdf": dict(n_gh=4800), "gaussmom": dict(zmax=18.0),
            "wquant": dict(L=28.0, n_grid=11200),
            "hell": dict(L=28.0, n_grid=11200),
            "entropic": dict(L=28.0, n_grid=11200)}
    tol = {"hermite": 2e-12, "mixture": 1e-11, "fourier": 5e-11,
           "cdf": 2e-12, "gaussmom": 1e-13, "wquant": 1e-10,
           "hell": 5e-12, "entropic": 1e-11}

    def keys(lf, mdl, chunk=128):
        outs = []
        for i in range(0, len(r), chunk):
            sl = slice(i, i + chunk)
            if getattr(lf, "kind", "linear") == "chart":
                d = lf.chart_torch(mdl, r[sl], m[sl], v[sl], y[sl], dev)
            else:
                d = lf.pairings_torch(r[sl], m[sl], v[sl], dev, mdl=mdl,
                                      y=y[sl])
            outs.append({k: t.detach().cpu().numpy() for k, t in d.items()})
        return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}

    ok = True
    for name, rkw in refs.items():
        dflt = resolved_lift_kwargs(name)
        if "n_grid" in rkw:
            with _trapezoid_leggauss():
                lr = make_lifting(name, **{**dflt, **rkw})
            if name == "wquant":
                lr._torch_cache = {("khmat", str(dev)):
                                   _fft_cumulative_matrix(rkw["L"],
                                                          rkw["n_grid"],
                                                          dev)}
        else:
            lr = make_lifting(name, **{**dflt, **rkw})
        lc = lifting_for("G1", name)
        chart = getattr(lc, "kind", "linear") == "chart"
        worst, wkey, mass = 0.0, "", 0.0
        for bench in (("G2", "B2", "A2") if chart else ("G1", "B1", "A1")):
            mdl = Model(benchmark=bench)
            kc, kr = keys(lc, mdl), keys(lr, mdl)
            for k in kr:
                a, b = kc[k], kr[k]
                if a.ndim == 2:
                    e = float((np.abs(a - b).max(1)
                               / np.maximum(np.abs(b).max(1), 1e-300)).max())
                else:
                    sc = M2 if k == "M2" else (np.sqrt(M0 * M2) if k == "M1"
                                               else M0)
                    e = float((np.abs(a - b) / sc).max())
                if e > worst:
                    worst, wkey = e, f"{bench}/{k}"
            mass = max(mass, float(np.abs(kc["M0"] - M0).max()),
                       float((np.abs(kc["M2"] - M2) / M2).max()))
        print(f"[diag] {name}: worst key {wkey} {worst:.2e} vs reference; "
              f"mass/M2 vs exact {mass:.1e}")
        ok &= check(f"r3 {name} (p = {lc.p}) keys vs fine reference",
                    worst, tol[name])
        ok &= check(f"r3 {name}: mass and M2 vs exact moments", mass, 1e-12)
        if isinstance(lc, _GaussHermiteLifting):
            ok &= check(f"r3 {name}: 2400 Gauss--Hermite nodes",
                        abs(len(lc.xi) - 2400), 0.5)
    # tensor maps on the 2-d measure: hermite2 grid vs a wide trapezoid,
    # mixture2/cdf2 vs finer Gauss--Hermite and dense rules
    m1 = Model(benchmark="M2")
    # the widest training measure (SamplerConfig(): means U[-4, 4]^2),
    # which contains M's U[-3, 3]^2 (conservative for the tails)
    r2, m2, v2, y2, _ = sample_mixtures2(np.random.default_rng(3), 96,
                                         SamplerConfig(), m1.T)
    with _trapezoid_leggauss():
        h2r = make_lifting("hermite2", L=28.0, n_grid=2800)
    pairs = [(lifting_for(m1, "hermite2"), h2r, 1e-12),
             (lifting_for(m1, "mixture2"),
              make_lifting("mixture2", n_gh=1600, dense_h=0.06), 2e-12),
             (lifting_for(m1, "cdf2"),
              make_lifting("cdf2", n_gh=1600, dense_h=0.06), 2e-12)]
    for lc, lr, tl in pairs:
        kc = lc.pairings_torch(r2, m2, v2, dev, mdl=m1, y=y2)
        kr = lr.pairings_torch(r2, m2, v2, dev, mdl=m1, y=y2)
        worst = 0.0
        for k in kr:
            a, b = kc[k].cpu().numpy(), kr[k].cpu().numpy()
            if a.ndim == 2 and k != "M1":
                e = float((np.abs(a - b).max(1) / np.abs(b).max(1)).max())
            else:
                e = float(np.abs(a - b).max() / max(np.abs(b).max(), 1.0))
            worst = max(worst, e)
        ok &= check(f"r3 {lc.name} keys on the U[-4, 4]^2 measure vs fine "
                    f"reference", worst, tl)
    return ok


def test_r3_lmoment_mpmath():
    """L-moment coordinates at p = 40 (windows to order 39) vs 30-digit
    mpmath on adversarial beliefs: x_j = int x om_j(Fbar(x)) pibar^eps(x)
    dx by composite 30-point Gauss--Legendre on 0.2-wide panels over
    [-20, 20], every quantity (normal cdf, Legendre recurrence) in mpmath.
    The float64 chart (4000-node grid) agrees to ~2e-12 absolute (5e-13
    of the coordinates' scale |x_0| = |mean| <= 4; 5e-12 on 3000 nodes),
    the roundoff of the Gauss--Legendre weights; the mpmath reference
    itself moves by < 4e-14 under panel refinement."""
    import mpmath as mp
    lift = WindowedQuantileLifting()
    beliefs = {"3-comp": ([0.5, 0.3, 0.4], [-1.2, 0.3, 1.5],
                          [0.36, 0.80, 0.25]),
               "main + far small (+-4)": ([0.97, 0.03], [-4.0, 4.0],
                                          [0.04, 0.04]),
               "wide + narrow far": ([0.9, 0.1], [-3.0, 4.0], [4.0, 0.04]),
               "narrow, measure edge": ([1.0], [4.0], [0.04])}
    ok = True
    # 30-point Gauss--Legendre panels (float64 nodes/weights: rule error
    # ~1e-16; the integrand -- normal cdf/pdf, the order-39 Legendre
    # recurrence near F = 0, 1 -- is evaluated in 30-digit arithmetic)
    xg, wg = np.polynomial.legendre.leggauss(30)
    with mp.workdps(30):
        gx = [mp.mpf(float(t)) for t in xg]
        gw = [mp.mpf(float(t)) for t in wg]
        eps = mp.mpf(lift.eps)
        L = mp.mpf(lift.L)
        panels = [(-L + k * mp.mpf("0.2"), -L + (k + 1) * mp.mpf("0.2"))
                  for k in range(int(2 * lift.L / 0.2))]
        for name, (r, m, v) in beliefs.items():
            R = [mp.mpf(t) for t in r]
            Mm = [mp.mpf(t) for t in m]
            S = [mp.sqrt(mp.mpf(t) + eps ** 2) for t in v]
            c0 = sum(R)
            acc = [mp.mpf(0)] * lift.p
            for a, b in panels:
                half, mid = (b - a) / 2, (a + b) / 2
                for t, wt in zip(gx, gw):
                    x = mid + half * t
                    pdf = sum(ri * mp.npdf(x, mi, si)
                              for ri, mi, si in zip(R, Mm, S)) / c0
                    if pdf < mp.mpf("1e-40"):
                        continue
                    F = sum(ri * mp.ncdf(x, mi, si)
                            for ri, mi, si in zip(R, Mm, S)) / c0
                    u = 2 * F - 1
                    P0, P1 = mp.mpf(1), u
                    base = wt * half * x * pdf
                    acc[0] += base
                    acc[1] += base * mp.sqrt(3) * P1
                    for k in range(1, lift.p - 1):
                        P0, P1 = P1, ((2 * k + 1) * u * P1 - k * P0) / (k + 1)
                        acc[k + 1] += base * mp.sqrt(2 * k + 3) * P1
            ref = np.array([float(t) for t in acc])
            got = lift.coords(np.array([r], float), np.array([m], float),
                              np.array([v], float))[0]
            ok &= check(f"L-moment p=40 coords vs mpmath ({name})",
                        float(np.abs(got - ref).max()), 3e-12)
    return ok


def test_kernel_field_checks():
    """Family-specific kernel-field checks (round 3: b_amp moved 1 -> 1/3
    and is read by the B family only): dhgm_compare.check_ckpt_model
    refuses a B checkpoint of another b_amp or horizon and accepts an A
    checkpoint whose b_amp differs; the rollout merge's kernel_refs and
    the RL gate's _kernel_value load the kernels with the benchmark's
    Model, so a B kernel is refused for another b_amp (skips when the
    payloads are absent)."""
    import os
    from dhgm_compare import check_ckpt_model
    from dhgm_b1_reference import kernel_fields
    ok = check("kernel_fields: b_amp on B only",
               (0.0 if "b_amp" in kernel_fields("B1") else 1.0)
               + (0.0 if "b_amp" not in kernel_fields("A1") else 1.0)
               + (0.0 if "b_amp" not in kernel_fields("M2") else 1.0)
               + (0.0 if "T" in kernel_fields("A2") else 1.0), 0.5)

    def refused(mdl_ck, mdl):
        try:
            check_ckpt_model("ck", mdl_ck, mdl, kernel_ref=True)
            return False
        except AssertionError:
            return True
    ok &= check("check_ckpt_model: B1 b_amp 1 refused, T 5 refused, "
                "A1 b_amp 1 accepted",
                (0.0 if refused(Model(benchmark="B1", b_amp=1.0),
                                Model(benchmark="B1")) else 1.0)
                + (0.0 if refused(Model(benchmark="B2", T=5.0),
                                  Model(benchmark="B2")) else 1.0)
                + (0.0 if not refused(Model(benchmark="A1", b_amp=1.0),
                                      Model(benchmark="A1")) else 1.0),
                0.5)
    path = "results_b1/b1_reference.npz"
    if not os.path.exists(path):
        return ok & skip("kernel_refs Model check", f"{path} absent")
    import dhgm_rollout_lib as rl
    from dhgm_rl_env import _kernel_value
    anc = rl.train_anchors("B2")
    good = rl.kernel_refs(path, "B2", Model(benchmark="B2"), anc)
    bad = rl.kernel_refs(path, "B2", Model(benchmark="B2", b_amp=1.0), anc)
    kv = _kernel_value("B2", path, Model(benchmark="B2", b_amp=1.0), anc[0])
    ok &= check("kernel_refs/_kernel_value load with the Model: current "
                "accepted, b_amp = 1 refused",
                (0.0 if all(r["V_kernel"] is not None for r in good)
                 else 1.0)
                + (0.0 if all(r["V_kernel"] is None for r in bad) else 1.0)
                + (0.0 if kv is None else 1.0), 0.5)
    return ok


def test_actor_dsgnar_train_smoke(device=None):
    """Tiny actor-dsgnar training run: solve counts/schedule structure and
    finite diagnostics."""
    from dhgm_common import TrainConfig, evaluate, make_lifting, train
    dev = device or ("cuda:0" if torch.cuda.is_available() else "")
    mdl = Model(benchmark="B2")
    lift = make_lifting("mixture")
    tcfg = TrainConfig(width=8, depth=1, seed=37, device=dev,
                       norm_sample=32, n_val=16, inner="actor-dsgnar",
                       n_colloc=16, dsgnar_residual_sketch=8,
                       dsgnar_parameter_sketch=8, dsgnar_max_steps=1,
                       dsgnar_batch=16, dsgnar_probe_batch=16,
                       actor_dsgnar_rounds=2,
                       actor_dsgnar_small_rounds=1,
                       actor_dsgnar_small_sketch=8,
                       actor_dsgnar_full_sketch=9,
                       actor_target_batch=8, actor_diag_points=8)
    net, hist = train(mdl, lift, tcfg, verbose=False)
    out = evaluate(mdl, lift, net, n_val=16, actor_target_batch=8)
    diag = net.__dict__.get("_actor_round_diagnostics")
    structural = (len(hist) == 5
                  and net.__dict__.get("_critic_solve_count") == 3
                  and net.__dict__.get("_actor_solve_count") == 2
                  and net.__dict__.get("_actor_sketch_schedule") == [8, 9]
                  and net.__dict__.get("_critic_dsgnar_steps") == 3
                  and net.__dict__.get("_actor_dsgnar_steps") == 2
                  and len(diag or []) == 2
                  and net.__dict__["_actor"].output == "raw")
    ok = check("double DSGNAR train smoke structure",
               0.0 if structural else 1.0, 0.5)
    finite = np.isfinite(out["residual_rms"]) \
        and np.isfinite(out["actor_gap_mean"]) \
        and np.isfinite(out["actor_target_mae"])
    ok &= check("double DSGNAR train smoke diagnostics finite",
                0.0 if finite else 1.0, 0.5)
    return ok


def test_train_smoke(device=None):
    """Short DSGNAR training runs (G1 per chart/gaussmom lifting, plus
    G2/B1/B2/A2 exact): catches wiring errors, not a precision benchmark.
    Small enough to run on CPU."""
    from dhgm_common import TrainConfig, train, evaluate
    dev = device or ("cuda:0" if torch.cuda.is_available() else "")
    small = dict(n_colloc=4096, dsgnar_residual_sketch=768,
                 dsgnar_parameter_sketch=768, dsgnar_max_steps=150,
                 dsgnar_batch=4096, dsgnar_probe_batch=4096)
    ok = True
    for name in ("wquant", "hell", "gaussmom", "entropic"):
        mdl = Model(benchmark="G1")
        lift = lifting_for(mdl, name)
        tcfg = TrainConfig(n_val=4096, norm_sample=4096, device=dev, seed=0,
                           **small)
        net, _ = train(mdl, lift, tcfg, verbose=False)
        out = evaluate(mdl, lift, net, n_val=4096)
        err = out["value_mean_rel_err"]
        okk = err < 0.08
        print(f"[{'ok ' if okk else 'FAIL'}] "
              f"{'train smoke (' + name + ', dsgnar) rel err':55s} "
              f"{err:.3e}  (must be < 8e-02)")
        ok &= okk
    # controlled / nonlinear: finite residual, actor gap >= 0
    from dhgm_common import make_lifting
    from dhgm_common import argmin_control, make_batch_torch
    for bench, name, inner in (("G2", "mixture", "exact"),
                               ("B1", "hell", "exact"),
                               ("B2", "mixture", "exact"),
                               ("A2", "hermite", "exact")):
        mdl = Model(benchmark=bench)
        lift = lifting_for(mdl, name)
        tcfg = TrainConfig(n_val=2048, norm_sample=2048, device=dev, seed=0,
                           inner=inner,
                           **{**small, "n_colloc": 2048,
                              "dsgnar_max_steps": 60})
        net, _ = train(mdl, lift, tcfg, verbose=False)
        out = evaluate(mdl, lift, net, n_val=2048)
        gap = out.get("actor_gap_mean", 0.0)
        okk = np.isfinite(out["residual_rms"]) and gap > -1e-8
        if mdl.has_control():
            # greedy controls inside the per-control box (A2: u_nu in [0,1])
            bt = make_batch_torch(lift, np.random.default_rng(9), 256,
                                  collocation_scfg(mdl), mdl,
                                  next(net.parameters()).device)
            u = argmin_control(mdl, net, bt).cpu().numpy()
            lo, hi = mdl.u_bounds()
            okk = okk and bool(((u >= lo - 1e-12) & (u <= hi + 1e-12)).all())
        print(f"[{'ok ' if okk else 'FAIL'}] "
              f"{'train smoke (%s/%s/%s) resid,gap' % (bench, name, inner):55s} "
              f"{out['residual_rms']:.3f},{gap:.3f}")
        ok &= okk
    return ok


def test_monte_carlo(n_paths=400_000, n_steps=500):
    """Euler Monte Carlo estimate of the G1 cost under the physical measure
    (the same dW drives the signal via sigma12 and the observation) for a
    mixture prior, vs the analytic value."""
    mdl = Model()
    ana = AnalyticSolution(mdl)
    rng = np.random.default_rng(2024)
    # prior: 2-component mixture, mass 1 (normalised so J is an expectation)
    r = np.array([0.6, 0.4])
    m = np.array([-0.8, 1.1])
    sd = np.array([0.5, 0.9])
    y0, t0 = 0.4, 0.0
    comp = rng.choice(2, size=n_paths, p=r)
    X = m[comp] + sd[comp] * rng.normal(size=n_paths)
    Y = np.full(n_paths, y0)
    dt = (mdl.T - t0) / n_steps
    cost = np.zeros(n_paths)
    for i in range(n_steps):
        disc = np.exp(-mdl.gamma * i * dt)            # e^{-gamma(s-t0)}
        f = mdl.qx * X ** 2 + 2 * mdl.qxy * X * Y + mdl.qy * Y ** 2
        cost += disc * f * dt
        dB = rng.normal(size=n_paths) * np.sqrt(dt)
        dW = rng.normal(size=n_paths) * np.sqrt(dt)
        Xnew = X + (mdl.theta * X + mdl.kappa * Y) * dt \
            + mdl.sigma1 * dB + mdl.sigma12 * dW
        Y = Y + (mdl.h1 * X + mdl.h2 * Y) * dt + mdl.sigma2 * dW
        X = Xnew
    cost += np.exp(-mdl.gamma * (mdl.T - t0)) * (
        mdl.qTx * X ** 2 + 2 * mdl.qTxy * X * Y + mdl.qTy * Y ** 2)
    mc, se = cost.mean(), cost.std() / np.sqrt(n_paths)
    M0 = 1.0
    M1 = (r * m).sum()
    M2 = (r * (m ** 2 + sd ** 2)).sum()
    v_true = float(np.asarray(ana.value(M0, M1, M2, y0, t0)).item())
    err = abs(mc - v_true)
    print(f"      MC {mc:.5f} +- {se:.5f}   analytic {v_true:.5f}")
    return check("Monte Carlo vs analytic value (correlated)", err,
                 4 * se + 2e-3)


def test_monte_carlo_hp(n_paths=8_000_000, n_steps=2000, device="cuda:0"):
    """test_monte_carlo in float64 on the GPU with 20x the paths and 4x
    the steps; tolerance 4 standard errors plus 1e-3 for the O(dt) Euler
    bias."""
    if not torch.cuda.is_available():
        return skip("HP Monte Carlo vs analytic value",
                    "CUDA unavailable")
    mdl = Model()
    ana = AnalyticSolution(mdl)
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(2024)
    r = np.array([0.6, 0.4])
    m = np.array([-0.8, 1.1])
    sd = np.array([0.5, 0.9])
    y0, t0 = 0.4, 0.0
    comp = torch.multinomial(torch.tensor(r, device=dev), n_paths,
                             replacement=True, generator=gen)
    m_t = torch.tensor(m, device=dev)[comp]
    sd_t = torch.tensor(sd, device=dev)[comp]
    X = m_t + sd_t * torch.randn(n_paths, generator=gen, device=dev)
    Y = torch.full((n_paths,), y0, device=dev)
    dt = (mdl.T - t0) / n_steps
    sq = float(np.sqrt(dt))
    cost = torch.zeros(n_paths, device=dev)
    for i in range(n_steps):
        disc = float(np.exp(-mdl.gamma * i * dt))
        cost += disc * (mdl.qx * X ** 2 + 2 * mdl.qxy * X * Y
                        + mdl.qy * Y ** 2) * dt
        dB = torch.randn(n_paths, generator=gen, device=dev) * sq
        dW = torch.randn(n_paths, generator=gen, device=dev) * sq
        Xnew = X + (mdl.theta * X + mdl.kappa * Y) * dt \
            + mdl.sigma1 * dB + mdl.sigma12 * dW
        Y = Y + (mdl.h1 * X + mdl.h2 * Y) * dt + mdl.sigma2 * dW
        X = Xnew
    cost += float(np.exp(-mdl.gamma * (mdl.T - t0))) * (
        mdl.qTx * X ** 2 + 2 * mdl.qTxy * X * Y + mdl.qTy * Y ** 2)
    mc = float(cost.mean())
    se = float(cost.std() / np.sqrt(n_paths))
    M0 = 1.0
    M1 = (r * m).sum()
    M2 = (r * (m ** 2 + sd ** 2)).sum()
    v_true = float(np.asarray(ana.value(M0, M1, M2, y0, t0)).item())
    err = abs(mc - v_true)
    print(f"      MC-HP {mc:.6f} +- {se:.6f}   analytic {v_true:.6f}")
    return check("HP Monte Carlo vs analytic value (GPU, float64)", err,
                 4 * se + 1e-3)


def test_gaussian_closure():
    """G2 conditionally Gaussian reduction (basis of the FD reference): one
    weak Euler step of the closed (c, m, v) dynamics under a frozen random
    u in [-1,1]^5 vs the moment dynamics from model_pairings plus the five
    control-channel loadings on psi = (x, x^2), at two step sizes.
    Averaging over dO = +-sqrt(dt) isolates the drift (defect ~ dt^2); the
    half-difference isolates the noise map (defect ~ dt)."""
    mdl = Model(benchmark="G2")
    rng = np.random.default_rng(5)
    n = 256
    c = rng.uniform(0.4, 2.2, n)
    m = rng.uniform(-2.0, 2.0, n)        # arbitrary reduced states
    v = rng.uniform(0.15, 1.5, n)
    y = rng.uniform(-2.0, 2.0, n)
    u = rng.uniform(-1.0, 1.0, (n, 5))
    th = mdl.theta + u[:, 0]
    ka = mdl.kappa + u[:, 1]
    h1 = mdl.h1 + u[:, 2]
    h2 = mdl.h2 + u[:, 3]
    s12 = mdl.sigma12 + u[:, 4]
    atot = mdl.sigma1 ** 2 + s12 ** 2

    M0, M1 = c, c * m
    M2 = c * (m ** 2 + v)
    M3 = c * (m ** 3 + 3 * m * v)
    batch = {"c": np.stack([M1, M2], 1), "B1": np.stack([M2, M3], 1),
             "A1": np.stack([M1, 2 * M2], 1), "A2": np.stack([M0, 2 * M1], 1),
             "A3": np.stack([np.zeros(n), 2 * M0], 1),
             "M0": M0, "M1": M1, "M2": M2, "y": y}
    alpha, beta = model_pairings(mdl, batch)       # base loadings at u = 0
    # controlled loadings, columns (x, x^2):
    alpha_u = alpha[:, :2] + u[:, 0:1] * batch["A1"] \
        + u[:, 1:2] * y[:, None] * batch["A2"] \
        + (2 * mdl.sigma12 * u[:, 4:5] + u[:, 4:5] ** 2) * 0.5 * batch["A3"]
    beta_u = beta[:, :2] + (u[:, 2:3] * batch["B1"]
                            + u[:, 3:4] * y[:, None] * batch["c"]) \
        / mdl.sigma2 + u[:, 4:5] * batch["A2"]
    beta_mass = beta[:, 2] + (u[:, 2] * M1 + u[:, 3] * y * M0) / mdl.sigma2

    G = (h1 * v + s12 * mdl.sigma2) / mdl.sigma2
    h_u = (h1 * m + h2 * y) / mdl.sigma2
    drift_m = (th * m + ka * y) - h_u * G
    drift_v = 2 * th * v + atot - G ** 2
    noise_c = c * h_u

    def defect(dt):
        sq = np.sqrt(dt)
        outs = []
        for sgn in (1.0, -1.0):
            dO = sgn * sq
            M0n = M0 + beta_mass * dO
            M1n = M1 + alpha_u[:, 0] * dt + beta_u[:, 0] * dO
            M2n = M2 + alpha_u[:, 1] * dt + beta_u[:, 1] * dO
            mn = M1n / M0n
            outs.append((M0n, mn, M2n / M0n - mn ** 2))
        d_drift = max(
            np.abs(0.5 * (outs[0][0] + outs[1][0]) - c).max(),
            np.abs(0.5 * (outs[0][1] + outs[1][1]) - (m + drift_m * dt)).max(),
            np.abs(0.5 * (outs[0][2] + outs[1][2]) - (v + drift_v * dt)).max())
        d_noise = max(
            np.abs(0.5 * (outs[0][0] - outs[1][0]) / sq - noise_c).max(),
            np.abs(0.5 * (outs[0][1] - outs[1][1]) / sq - G).max(),
            np.abs(0.5 * (outs[0][2] - outs[1][2]) / sq).max())
        return d_drift, d_noise

    dd1, dn1 = defect(1e-3)
    dd2, dn2 = defect(2.5e-4)
    ok = check("G2 closure: drift defect is O(dt^2) (ratio)",
               (dd2 + 1e-15) / (dd1 + 1e-15), 0.1)     # expect ~1/16
    ok &= check("G2 closure: noise defect is O(dt) (ratio)",
                (dn2 + 1e-15) / (dn1 + 1e-15), 0.34)   # expect ~1/4
    ok &= check("G2 closure: drift map vs channel loadings", dd2, 2e-4)
    ok &= check("G2 closure: noise map vs channel loadings", dn2, 6e-2)
    return ok


def test_gaussian_closure_g3():
    """As test_gaussian_closure, for G3 with u = (u_1, u_2, u_3): u_1 enters
    alpha through <psi', pi> (signal drift shift), u_2 enters beta through
    <psi, pi>/sigma2 and the mass loading M0/sigma2 (observation drift
    shift), u_3 enters beta through <psi', pi> and alpha quadratically
    through a_tot(u_3), as G2's u_s.  Also re-checks the drift map with
    u_3 = 0 (the restricted reference solve)."""
    mdl = Model(benchmark="G3")
    rng = np.random.default_rng(6)
    n = 256
    c = rng.uniform(0.4, 2.2, n)
    m = rng.uniform(-2.0, 2.0, n)        # arbitrary reduced states
    v = rng.uniform(0.15, 1.5, n)
    y = rng.uniform(-2.0, 2.0, n)
    u = rng.uniform(-1.0, 1.0, (n, 3))
    u1, u2, u3 = u[:, 0], u[:, 1], u[:, 2]
    s12 = mdl.sigma12 + u3
    atot = mdl.sigma1 ** 2 + s12 ** 2

    M0, M1 = c, c * m
    M2 = c * (m ** 2 + v)
    M3 = c * (m ** 3 + 3 * m * v)
    batch = {"c": np.stack([M1, M2], 1), "B1": np.stack([M2, M3], 1),
             "A1": np.stack([M1, 2 * M2], 1), "A2": np.stack([M0, 2 * M1], 1),
             "A3": np.stack([np.zeros(n), 2 * M0], 1),
             "M0": M0, "M1": M1, "M2": M2, "y": y}
    alpha, beta = model_pairings(mdl, batch)       # base loadings at u = 0
    # controlled loadings, columns (x, x^2):
    alpha_u = alpha[:, :2] + u[:, 0:1] * batch["A2"] \
        + (2 * mdl.sigma12 * u[:, 2:3] + u[:, 2:3] ** 2) * 0.5 * batch["A3"]
    beta_u = beta[:, :2] + (u[:, 1:2] / mdl.sigma2) * batch["c"] \
        + u[:, 2:3] * batch["A2"]
    beta_mass = beta[:, 2] + (u2 / mdl.sigma2) * M0

    G = (mdl.h1 * v + s12 * mdl.sigma2) / mdl.sigma2
    h_u = (mdl.h1 * m + mdl.h2 * y + u2) / mdl.sigma2
    drift_m = (mdl.theta * m + mdl.kappa * y + u1) - h_u * G
    drift_v = 2 * mdl.theta * v + atot - G ** 2
    noise_c = c * h_u

    def defect(dt):
        sq = np.sqrt(dt)
        outs = []
        for sgn in (1.0, -1.0):
            dO = sgn * sq
            M0n = M0 + beta_mass * dO
            M1n = M1 + alpha_u[:, 0] * dt + beta_u[:, 0] * dO
            M2n = M2 + alpha_u[:, 1] * dt + beta_u[:, 1] * dO
            mn = M1n / M0n
            outs.append((M0n, mn, M2n / M0n - mn ** 2))
        d_drift = max(
            np.abs(0.5 * (outs[0][0] + outs[1][0]) - c).max(),
            np.abs(0.5 * (outs[0][1] + outs[1][1]) - (m + drift_m * dt)).max(),
            np.abs(0.5 * (outs[0][2] + outs[1][2]) - (v + drift_v * dt)).max())
        d_noise = max(
            np.abs(0.5 * (outs[0][0] - outs[1][0]) / sq - noise_c).max(),
            np.abs(0.5 * (outs[0][1] - outs[1][1]) / sq - G).max(),
            np.abs(0.5 * (outs[0][2] - outs[1][2]) / sq).max())
        return d_drift, d_noise

    dd1, dn1 = defect(1e-3)
    dd2, dn2 = defect(2.5e-4)
    ok = check("G3 closure: drift defect is O(dt^2) (ratio)",
               (dd2 + 1e-15) / (dd1 + 1e-15), 0.1)     # expect ~1/16
    ok &= check("G3 closure: noise defect is O(dt) (ratio)",
                (dn2 + 1e-15) / (dn1 + 1e-15), 0.34)   # expect ~1/4
    ok &= check("G3 closure: drift map vs channel loadings", dd2, 2e-4)
    ok &= check("G3 closure: noise map vs channel loadings", dn2, 6e-2)
    # restricted solve: same algebra at u_3 = 0
    u3[:] = 0.0
    s12 = mdl.sigma12 + u3
    atot = mdl.sigma1 ** 2 + s12 ** 2
    alpha_u = alpha[:, :2] + u[:, 0:1] * batch["A2"] \
        + (2 * mdl.sigma12 * u[:, 2:3] + u[:, 2:3] ** 2) * 0.5 * batch["A3"]
    beta_u = beta[:, :2] + (u[:, 1:2] / mdl.sigma2) * batch["c"] \
        + u[:, 2:3] * batch["A2"]
    G = (mdl.h1 * v + s12 * mdl.sigma2) / mdl.sigma2
    drift_m = (mdl.theta * m + mdl.kappa * y + u1) - h_u * G
    drift_v = 2 * mdl.theta * v + atot - G ** 2
    dd3, _ = defect(2.5e-4)
    ok &= check("G3 closure: drift map with correlation control fixed at zero", dd3, 2e-4)
    return ok


def test_box_qp():
    """min_box_quadratic vs brute-force grid search on random symmetric
    (indefinite, PSD and degenerate) quadratics, d = 1, 2, 3; argmin
    consistency and box feasibility."""
    from dhgm_common import min_box_quadratic
    torch.manual_seed(0)
    ok = True
    for d in (1, 2, 3):
        n = 400
        Mr = torch.randn(n, d, d)
        A = 0.5 * (Mr + Mr.transpose(1, 2))
        A[:80] = torch.matmul(Mr[:80], Mr[:80].transpose(1, 2))
        A[80:120] = 0.0
        b = torch.randn(n, d)
        b[120:130] = 0.0
        mv, ua = min_box_quadratic(A, b, -1.0, 1.0, need_arg=True)
        gs = torch.linspace(-1, 1, 41)
        grids = torch.meshgrid(*([gs] * d), indexing="ij")
        U = torch.stack([g.reshape(-1) for g in grids], dim=1)
        vals = torch.einsum("gd,nde,ge->ng", U, A, U) \
            + torch.einsum("gd,nd->ng", U, b)
        bf = vals.min(dim=1).values
        ok &= check(f"box-constrained QP d={d}: exact <= 41^d grid min",
                    float((mv - bf).max().clamp_min(0.0)), 1e-12)
        val_at = torch.einsum("nd,nde,ne->n", ua, A, ua) + (ua * b).sum(1)
        ok &= check(f"box-constrained QP d={d}: argmin consistency",
                    float((val_at - mv).abs().max()), 1e-9)
        okk = bool((ua.abs() <= 1.0 + 1e-12).all())
        print(f"[{'ok ' if okk else 'FAIL'}] "
              f"{'box-constrained QP d=%d: argmin in box' % d:55s} "
              f"{float(ua.abs().max()):.3f}  (must be <= 1)")
        ok &= okk
        # per-coordinate box (last coordinate in [0, 1], as u_nu)
        lo = [-1.0] * (d - 1) + [0.0]
        hi = [1.0] * d
        mv2, ua2 = min_box_quadratic(A, b, lo, hi, need_arg=True)
        gl = [torch.linspace(l_, h_, 41) for l_, h_ in zip(lo, hi)]
        U2 = torch.stack([g.reshape(-1) for g in
                          torch.meshgrid(*gl, indexing="ij")], dim=1)
        bf2 = (torch.einsum("gd,nde,ge->ng", U2, A, U2)
               + torch.einsum("gd,nd->ng", U2, b)).min(dim=1).values
        va2 = torch.einsum("nd,nde,ne->n", ua2, A, ua2) + (ua2 * b).sum(1)
        inb = bool(((ua2 >= torch.tensor(lo) - 1e-12)
                    & (ua2 <= torch.tensor(hi) + 1e-12)).all())
        ok &= check(f"box QP d={d}, per-coordinate box: exact <= grid, "
                    f"argmin consistent, in box",
                    max(float((mv2 - bf2).max().clamp_min(0.0)),
                        float((va2 - mv2).abs().max()),
                        0.0 if inb else 1.0), 1e-9)
    return ok


def test_box_qp_scaling():
    """Positive scaling must preserve the minimiser, even at tiny masses."""
    from dhgm_common import min_box_quadratic
    A = torch.tensor([[2.0, 0.2, 0.1], [0.2, 1.0, 0.1],
                      [0.1, 0.1, 0.5]])
    target = torch.tensor([0.2, -0.3, 0.4])
    b = -2 * A @ target
    scales = torch.tensor([1e-20, 1e-8, 1.0, 1e8, 1e20])
    values, controls = min_box_quadratic(
        scales[:, None, None] * A, scales[:, None] * b,
        -1.0, 1.0, need_arg=True)
    ok = check("box QP: minimiser independent of positive scale",
               float((controls - target).abs().max()), 1e-12)
    ok &= check("box QP: value scales with the quadratic",
                float((values / scales + target @ A @ target).abs().max()),
                1e-12)
    return ok


def test_g2_control_mass_invariance():
    """The actual G2 controller must ignore unnormalised belief mass."""
    from dhgm_common import argmin_control, batch_from_params

    class ZeroNet(torch.nn.Module):
        def forward(self, x):
            return 0.0 * (x * x).sum(dim=1)

    mdl = Model(benchmark="G2")
    mass = np.array([1e-8, 1e-4, 1.0, 1e4])
    batch = to_torch(batch_from_params(
        MixtureLifting(p=4), mdl, mass[:, None],
        np.zeros((4, 1)), np.full((4, 1), 0.5),
        np.zeros(4), np.full(4, mdl.T)))
    controls = argmin_control(mdl, ZeroNet(), batch)
    # Direct minimisation of the quadratic terminal-cost generator at
    # pi = mass * N(0, 0.5), y = 0, in (theta,kappa,h1,h2,sigma12) order.
    exact = torch.tensor([-0.5, 0.0, -0.125, 0.0, -0.375])
    return check("G2 control: same exact policy at every belief mass",
                 float((controls - exact).abs().max()), 1e-12)


def test_b2_control_hamiltonian_independent():
    """B2 evaluate-at-u residual minus its u = 0 value vs the same
    difference assembled directly from the Zakai equation (alpha(u),
    beta(u), terminal-cost generator terms, control price), for random
    admissible u; pins every linear, quadratic and cross coefficient."""
    from dhgm_common import obs_cost_derivs
    mdl = Model(benchmark="B2")
    lift = MixtureLifting()
    n = 96
    bn = make_batch_np(lift, np.random.default_rng(51), n,
                       collocation_scfg(mdl), mdl)
    bt = to_torch(bn)
    php = obs_cost_derivs(mdl, bn["y"])[1]
    w = np.random.default_rng(52).normal(size=lift.p + 1)
    net = _HandNet(w)
    u = np.random.default_rng(53).uniform(mdl.u_lo, mdl.u_hi, (n, 3))
    uz = np.zeros_like(u)
    with torch.enable_grad():
        r_u = hjb_residual(mdl, net, bt, u=torch.as_tensor(u)).detach().numpy()
        r_0 = hjb_residual(mdl, net, bt, u=torch.as_tensor(uz)).detach().numpy()

    caug = np.concatenate([bn["c"], bn["M0"][:, None]], axis=1)
    wc = caug @ w
    grad_c = (wc + bn["y"])[:, None] * w[None, :]
    tau = mdl.T - bn["t"]

    def direct_ham(uu):
        up, uo, us = uu[:, 0], uu[:, 1], uu[:, 2]
        s12 = mdl.sigma12 + mdl.g_s12 * us
        atot = mdl.sigma1 ** 2 + s12 ** 2
        alpha_core = bn["AF"] + 0.5 * atot[:, None] * bn["A3"] \
            + mdl.g_push * up[:, None] * bn["A2"]
        alpha = np.concatenate([alpha_core,
                                np.zeros_like(bn["M0"][:, None])], axis=1)
        aobs = mdl.g_obs / mdl.sigma2
        beta_core = bn["OB"] + aobs * uo[:, None] * bn["c"] \
            + s12[:, None] * bn["A2"]
        beta_mass = bn["OM0"] + aobs * uo * bn["M0"]
        beta = np.concatenate([beta_core, beta_mass[:, None]], axis=1)

        # <G(u) g, pi> = GBF + (a_tot(u_s)/2) GB2 + g_push u_p GB1 and
        # gy_B = phi'(y) <h(u), pi> (no d_x d_y g term: separable cost)
        drift_g = bn["GBF"] + 0.5 * atot * bn["GB2"] \
            + mdl.g_push * up * bn["GB1"]
        gy_B = php * (bn["OM0"] + aobs * uo * bn["M0"])
        wb = beta @ w
        return drift_g + tau * (grad_c * alpha).sum(axis=1) \
            + 0.5 * tau * wb ** 2 + mdl.sigma2 * (gy_B + tau * wb) \
            + mdl.kappa_u * bn["M0"] * (uu ** 2).sum(axis=1)

    defect = (r_u - r_0) - (direct_ham(u) - direct_ham(uz))
    return check("B2 random-u Hamiltonian coefficients vs direct assembly",
                 np.abs(defect).max(), 1e-10)


def test_bimodal_fields():
    """B1 bounded drift/observation machinery vs dense quadrature: the
    mollified (f pi)^nu and (h pi)^nu fields of the grid charts (B drift
    b_amp tanh x, b_amp = 1/3), the wquant K_h/b0 path (spectral
    cumulative integral on the chart grid),
    and the moment dictionary's drift and observation pairings."""
    import dhgm_common as dcm
    mdl = Model(benchmark="B1")
    r, m, v = _test_mixture()
    xs = np.array([-1.3, 0.4, 2.2])
    FP, dFP = dcm._mollified_drift_np(xs, r, m, v, 0.05, mdl)
    z = np.linspace(-25.0, 25.0, 400_001)
    dz = z[1] - z[0]
    pi_z = sum(r[0, i] * np.exp(-(z - m[0, i]) ** 2 / (2 * v[0, i]))
               / np.sqrt(2 * np.pi * v[0, i]) for i in range(3))
    f_z = mdl.drift_fn(z)                 # b_amp mu_b tanh(mu_b z)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    err = 0.0
    for k, xx in enumerate(xs):
        ph = np.exp(-(xx - z) ** 2 / (2 * 0.05 ** 2)) \
            / (0.05 * np.sqrt(2 * np.pi))
        dph = -(xx - z) / 0.05 ** 2 * ph
        err = max(err, abs(trapz(ph * f_z * pi_z, dx=dz) - FP[0, k]),
                  abs(trapz(dph * f_z * pi_z, dx=dz) - dFP[0, k]))
    ok = check("mollified (f pi)^nu fields vs brute-force convolution",
               err, 1e-9)
    y0 = np.array([0.37])
    HP, dHP = dcm._mollified_observation_np(
        xs, r, m, v, 0.05, y0, mdl)
    h_z = mdl.observation_fn(z, y0[0])
    err_h = 0.0
    for k, xx in enumerate(xs):
        ph = np.exp(-(xx - z) ** 2 / (2 * 0.05 ** 2)) \
            / (0.05 * np.sqrt(2 * np.pi))
        dph = -(xx - z) / 0.05 ** 2 * ph
        err_h = max(err_h,
                    abs(trapz(ph * h_z * pi_z, dx=dz) - HP[0, k]),
                    abs(trapz(dph * h_z * pi_z, dx=dz) - dHP[0, k]))
    ok &= check("mollified (h pi)^nu fields vs brute-force convolution",
                err_h, 1e-9)
    # wquant needs K_h(x) = <Phi((x-z)/eps), h pi>, the cumulative integral
    # of (h pi)^eps: the spectral cumulative matrix of the chart grid vs
    # adaptive quadrature of the same integrand at 25 grid nodes, and the
    # resulting b0 vs a fine uniform trapezoid reference
    from scipy.integrate import quad
    wql = WindowedQuantileLifting()
    F, P0, _, _, _ = wql._fields(r, m, v)
    M0 = wql._moments(P0)[0]
    Fbar = F / M0[:, None]
    om, _ = dcm._legendre_windows_np(Fbar, wql.p)
    HPg, _ = dcm._mollified_observation_np(
        wql.xgrid, r, m, v, wql.eps, y0, mdl)
    KH = HPg @ wql.khmat.T

    def hp_at(u):
        return float(dcm._mollified_observation_np(
            np.array([u]), r, m, v, wql.eps, y0, mdl)[0][0, 0])

    idx = np.linspace(0, len(wql.xgrid) - 1, 25).astype(int)
    brk = [float(t) for t in m[0]]
    kh_q = np.array([quad(hp_at, -wql.L, float(wql.xgrid[k]), limit=400,
                          epsabs=1e-15, epsrel=1e-14,
                          points=[b for b in brk
                                  if -wql.L < b < wql.xgrid[k]] or None)[0]
                     for k in idx])
    ok &= check("wquant spectral cumulative K_h vs adaptive quadrature "
                "(25 nodes)", float(np.abs(KH[0, idx] - kh_q).max()), 1e-13)
    xf = np.linspace(-15.0, 15.0, 60_001)
    HPf, _ = dcm._mollified_observation_np(xf, r, m, v, wql.eps, y0, mdl)
    KHf = np.concatenate([
        np.zeros_like(HPf[:, :1]),
        np.cumsum(0.5 * (HPf[:, 1:] + HPf[:, :-1]) * (xf[1] - xf[0]),
                  axis=1)], axis=1)
    KH_ref = np.interp(wql.xgrid, xf, KHf[0])[None, :]
    mu0 = HPg @ wql.wgrid
    S = KH - Fbar * mu0[:, None] - mdl.sigma12 * P0
    S_ref = KH_ref - Fbar * mu0[:, None] - mdl.sigma12 * P0
    b0 = wql._dcoord(om, S, M0)
    b0_ref = wql._dcoord(om, S_ref, M0)
    ok &= check("bounded-observation L-moment b0 vs O(h^2) trapezoid "
                "reference", np.abs(b0 - b0_ref).max(), 1e-6)
    # the cumulative matrix integrates Gaussians to ~1e-13 on the chart grid
    from scipy.special import ndtr
    gerr = 0.0
    for mu, sd in ((0.0, 0.2), (4.0, 0.2), (-4.0, 2.0), (9.0, 0.3)):
        f = np.exp(-(wql.xgrid - mu) ** 2 / (2 * sd * sd)) \
            / (np.sqrt(2 * np.pi) * sd)
        gerr = max(gerr, float(np.abs(wql.khmat @ f
                                      - ndtr((wql.xgrid - mu) / sd)).max()))
    ok &= check("spectral cumulative matrix on Gaussians (sd 0.2-2)", gerr,
                3e-13)
    ml = MomentLifting(p=4)
    mp = ml.pairings(r, m, v, mdl=mdl, y=y0)
    AF = mp["AF"][0]
    exact_AF = np.array([
        j * trapz(z ** (j - 1) * f_z * pi_z, dx=dz)
        for j in range(1, 5)
    ])
    ok &= check("moment drift pairings <f psi_j',pi> vs dense quadrature",
                np.abs(AF - exact_AF).max(), 1e-9)
    exact_om = np.array([trapz(z ** j * h_z * pi_z, dx=dz)
                         for j in range(5)])
    got_om = np.concatenate([[mp["OM0"][0]], mp["OB"][0]])
    ok &= check("moment observation pairings <h psi_j,pi> vs quadrature",
                np.abs(got_om - exact_om).max(), 1e-9)
    return ok


def test_fd_anchor():
    """ReducedFD on G1 vs the analytic solution over the full grid at
    tau = T.  The solution is quadratic in (m, y) and linear in v, so the
    spatial stencils are exact and only assembly/time-stepping errors
    remain, even on this coarse grid."""
    from dhgm_fd_baseline import FDConfig, ReducedFD
    cfg = FDConfig(n_m=41, n_v=21, n_y=41, device="")
    fd = ReducedFD(Model(benchmark="G1"), cfg)
    fd.solve(verbose=False)
    return check("reduced FD solver vs analytic value (bench G1)",
                 fd.anchor_error(), 1e-4)


def test_fd_custom_model():
    """ReducedFD with non-default model parameters and horizon: terminal
    cost, analytic baseline and evolved field are all consistent."""
    import dataclasses
    from dhgm_fd_baseline import FDConfig, ReducedFD
    mdl = Model(benchmark="G2", theta=-0.6, kappa=0.2,
                sigma1=0.7, sigma12=0.3, sigma2=1.4, h1=0.4, h2=-0.7,
                qx=1.3, qxy=0.1, qy=0.7, qTx=1.9, qTxy=-0.12,
                qTy=0.4, T=1.2)
    cfg = FDConfig(n_m=9, n_v=9, n_y=9, m_max=2, y_max=2,
                    v_hi=1, cfl=0.05, n_keep=10, device="cpu")
    fd = ReducedFD(mdl, cfg)
    terminal = (fd.P11[0] * (fd.M ** 2 + fd.V)
                + 2 * fd.P12[0] * fd.M * fd.Y + fd.P22[0] * fd.Y ** 2)
    ok = check("custom FD: zero correction has requested terminal cost",
               float((terminal - fd.gbar).abs().max()), 1e-12)
    baseline = dataclasses.replace(mdl, benchmark="G1")
    exact = AnalyticSolution(baseline)
    ok &= check("custom FD: analytic baseline retains full horizon",
                float(np.max(np.abs(np.array(fd.ana.P_r(mdl.T))
                                    - np.array(exact.P_r(mdl.T))))), 1e-12)
    uncontrolled = ReducedFD(baseline, cfg)
    uncontrolled.solve(verbose=False)
    ok &= check("custom FD: evolved field vs independent Lyapunov ODE",
                uncontrolled.anchor_error(), 1e-4)
    return ok


def test_fd_observation_noise():
    """G2/G3 FD policies at sigma2 != 1 satisfy the KKT conditions of an
    independently assembled Kalman Hamiltonian (polynomial correction, so
    stencil derivatives are exact), and RefControl returns the same policy
    from a saved field."""
    import tempfile
    from pathlib import Path
    from dhgm_fd_baseline import FDConfig, ReducedFD, RefControl
    cfg = FDConfig(n_m=9, n_v=7, n_y=9, m_max=2, y_max=2,
                    device="cpu")
    ok = True
    for bench in ("G2", "G3"):
        for sigma2 in (0.7, 2.0):
            md = Model(benchmark=bench, sigma2=sigma2)
            fd = ReducedFD(md, cfg)
            w = (0.2 * fd.M ** 2 + 0.1 * fd.M * fd.Y
                 - 0.15 * fd.V + 0.05 * fd.Y ** 2)
            k = fd.n_steps // 2
            _, policy = (fd._rhs_F(w, k) if bench == "G2"
                         else fd._rhs_G3(w, k))
            im, iv, iy = [4, 5, 3], [1, 2, 3], [4, 3, 5]
            m, v, y = fd.m[im], fd.v[iv], fd.y[iy]
            u = policy[:, im, iv, iy]
            p11, p12, p22 = fd.P11[k], fd.P12[k], fd.P22[k]
            Tm = (2 * p11 + 0.4) * m + (2 * p12 + 0.1) * y
            Tv = p11 - 0.15
            Ty = (2 * p12 + 0.1) * m + (2 * p22 + 0.1) * y
            Tmm, Tmy, Tyy = 2 * p11 + 0.4, 2 * p12 + 0.1, 2 * p22 + 0.1

            def hamiltonian(controls):
                if bench == "G2":
                    uth, uka, uh1, uh2, us = controls
                    theta = md.theta + md.g_th * uth
                    bm = theta * m + (md.kappa + md.g_ka * uka) * y
                    h1 = md.h1 + md.g_h1 * uh1
                    by = h1 * m + (md.h2 + md.g_h2 * uh2) * y
                else:
                    up, uobs, us = controls
                    theta, h1 = md.theta, md.h1
                    bm = theta * m + md.kappa * y + md.g_push * up
                    by = h1 * m + md.h2 * y + md.g_obs * uobs
                s12 = md.sigma12 + md.g_s12 * us
                gain = h1 * v / md.sigma2 + s12
                bv = 2 * theta * v + md.sigma1 ** 2 + s12 ** 2 - gain ** 2
                return (bm * Tm + bv * Tv + by * Ty
                        + 0.5 * gain ** 2 * Tmm + md.sigma2 * gain * Tmy
                        + 0.5 * md.sigma2 ** 2 * Tyy
                        + md.kappa_u * (controls ** 2).sum(dim=0))

            tracked_u = u.detach().requires_grad_(True)
            grad = torch.autograd.grad(hamiltonian(tracked_u).sum(), tracked_u)[0]
            violation = torch.where(u <= md.u_lo, (-grad).clamp_min(0),
                                   torch.where(u >= md.u_hi, grad.clamp_min(0),
                                               grad.abs()))
            tag = f"{bench} sigma2={sigma2:g}"
            ok &= check(f"FD {tag}: physical Hamiltonian KKT conditions",
                        float(violation.max()), 1e-10)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "correction.npz"
                np.savez(path, m=fd.m.numpy(), v=fd.v.numpy(), y=fd.y.numpy(),
                         taus=[0, md.T / 2, md.T], T=md.T,
                         w=np.stack([w.numpy()] * 3))
                ref = RefControl(str(path), md, fd.ana)
                got = ref(m.numpy(), v.numpy(), y.numpy(),
                          np.full(len(im), md.T - fd.taus[k]))
            ok &= check(f"RefControl {tag}: same independently checked policy",
                        float(np.max(np.abs(got - u.numpy()))), 1e-10)
    return ok


def test_kernel_interp_order():
    """Convergence order (nominal 4, signed deficit checked) of the B1/A1
    reference kernels' 4-point Lagrange space interpolation, from strides
    8, 4, 2 of the stored tau = T slice (both rules reproduce the terminal
    slice exactly); a bilinear control must stay near order 2.  The error
    is averaged over |x|, |y| <= 4 (the collocation measure's mean box):
    further out B1's x^2 growth (|a| ~ 330 at |x| = 16 on the round-3
    [-16, 16] grid) puts the stride-2 error at the float32 storage floor
    (order 3.7 over |x| <= 8, 2.9 over the whole grid).  Skips when the
    kernels (dhgm_b1_reference.py / dhgm_a1_reference.py) are absent or
    stale (cost-regime / Model stamp of check_kernel_stamp)."""
    import os
    from dhgm_b1_reference import KInterp, check_kernel_stamp

    class _Bilinear(KInterp):
        """Bilinear space interpolation (control only)."""

        def _space_at(self, A, xq, yq, j=None):
            ix, fx = self._frac(self.x, xq)
            iy, fy = self._frac(self.y, yq)
            g = (lambda a, b: A[a, b]) if j is None \
                else (lambda a, b: A[j, a, b])
            ix1 = ix + (ix < len(self.x) - 1)
            iy1 = iy + (iy < len(self.y) - 1)
            return ((1 - fx) * (1 - fy) * g(ix, iy)
                    + fx * (1 - fy) * g(ix1, iy)
                    + (1 - fx) * fy * g(ix, iy1)
                    + fx * fy * g(ix1, iy1))

    here = os.path.dirname(os.path.abspath(__file__))
    ok = True
    for tag, rel in (("B1", "results_b1/b1_reference.npz"),
                     ("A1", "results_a1/a1_reference.npz")):
        path = os.path.join(here, rel)
        if not os.path.exists(path):
            ok &= skip(f"{tag} kernel space-interpolation order",
                       f"{rel} not built on this box")
            continue
        z = np.load(path, allow_pickle=False)
        try:
            # regime/Model stamp: a stale (e.g. regime-4, T = 1) payload,
            # possibly symlinked in, must not pass silently
            check_kernel_stamp(z, path, Model(benchmark=tag))
        except (ValueError, AssertionError) as e:
            ok &= skip(f"{tag} kernel space-interpolation order",
                       f"stale payload {rel}: {str(e)[:70]}")
            continue
        x, y, taus, T = z["x"], z["y"], z["taus"], float(z["T"])
        A = z["a"][-1].astype(np.float64)     # tau = T slice
        del z
        e4, eb = [], []
        for s in (8, 4, 2):
            sub = A[::s][:, ::s]
            args = (x[::s], y[::s], taus[:1], sub[None], T)
            k4, kb = KInterp(*args), _Bilinear(*args)
            # query the full-grid nodes, two decimated cells clear of
            # every edge so the stencil is the centred one everywhere
            xi = np.arange(2 * s, len(x) - 2 * s)
            yi = np.arange(2 * s, len(y) - 2 * s)
            XQ, YQ = np.meshgrid(x[xi], y[yi], indexing="ij")
            tgt = A[np.ix_(xi, yi)]
            box = (np.abs(XQ) <= 4.0) & (np.abs(YQ) <= 4.0)
            e4.append(np.abs(k4._space(sub, XQ, YQ) - tgt)[box].mean())
            eb.append(np.abs(kb._space(sub, XQ, YQ) - tgt)[box].mean())
        o4 = float(np.mean(np.log2(np.array(e4[:-1]) / np.array(e4[1:]))))
        ob = float(np.mean(np.log2(np.array(eb[:-1]) / np.array(eb[1:]))))
        ok &= check(f"{tag} kernel space interp order deficit (nominal 4)",
                    4.0 - o4, 0.6)
        ok &= check(f"{tag} bilinear control stays at order 2", ob, 2.8)
    return ok


# ===========================================================================
# The homogeneous ValueNet head (c0 factorization and the head-specific
# scale-invariant inputs c/c0, c, c/sqrt(c0) that enforce V(a pi) = a V(pi))
# and the gaussmom feature-map residual.  _HandNet above has no head.
# ===========================================================================

def _batch_for(lift, mdl, r, m, v, y, t):
    """Lifting batch (pairings or chart Ito data) for an explicit belief."""
    if getattr(lift, "kind", "linear") == "chart":
        d = lift.chart(mdl, r, m, v, y)
    else:
        d = lift.pairings(r, m, v)
    d["y"], d["t"] = y, t
    return d


def test_value_net_head():
    """For each registered 1-d lifting: (1) the expected head string;
    (2) ValueNet.forward == c0 * MLP(standardized head_features_np);
    (3) positive homogeneity V(a pi) = a V(pi) at a large a, scaling the
    mixture weights through the lifting."""
    from dhgm_common import (make_lifting, ValueNet, head_features_np,
                             assemble_x, sample_mixtures)
    expect_head = dict(hermite="linear", mixture="linear",
                       fourier="linear", cdf="linear", gaussmom="linear",
                       wquant="invariant", hell="halfhom",
                       entropic="invariant")
    mdl = Model(benchmark="G1")
    a = 37.0                         # large scale: probes the mass direction
    ok = True
    for name in ("hermite", "mixture", "fourier", "cdf", "gaussmom",
                 "wquant", "hell", "entropic"):
        lift = lifting_for(mdl, name)
        got = getattr(lift, "head", "linear")
        ok &= check(f"head string ({name}={got})",
                    0.0 if got == expect_head[name] else 1.0, 0.5)
        rng = np.random.default_rng(7)
        bn = make_batch_np(lift, rng, 64, collocation_scfg(mdl), mdl)
        F = head_features_np(lift, bn)
        gen = np.random.default_rng(9)
        # random standardization scaled to the features: discriminating,
        # but keeps inputs O(1) so p = 20 raw-moment roundoff stays small
        fscale = np.concatenate([np.abs(F).mean(axis=0), np.ones(2)]) + 1.0
        in_mean = gen.normal(size=F.shape[1] + 2) * fscale
        in_std = (np.abs(gen.normal(size=F.shape[1] + 2)) + 0.5) * fscale
        torch.manual_seed(0)
        net = ValueNet(lift.p, width=32, depth=2, in_mean=in_mean,
                       in_std=in_std, homogeneous=True, head=got,
                       feature_map=getattr(lift, "feature_map", None))
        # (2) forward == c0 * MLP((head_features_np, y, t) standardized)
        feats = np.concatenate([F, bn["y"][:, None], bn["t"][:, None]], axis=1)
        with torch.no_grad():
            std = (torch.as_tensor(feats) - net.in_mean) / net.in_std
            out_expect = net.net(std).squeeze(-1) * torch.as_tensor(bn["M0"])
            out_actual = net(assemble_x(to_torch(bn)))
        ok &= check(f"forward == c0*MLP(head_features_np) ({name})",
                    float((out_actual - out_expect).abs().max()), 1e-10)
        # (3) homogeneity: pi -> a pi by scaling the weights
        r, m, v, y, t = sample_mixtures(np.random.default_rng(13), 64,
                                        collocation_scfg(mdl), mdl.T)
        b1 = _batch_for(lift, mdl, r, m, v, y, t)
        b2 = _batch_for(lift, mdl, a * r, m, v, y, t)
        with torch.no_grad():
            V1 = net(assemble_x(to_torch(b1)))
            V2 = net(assemble_x(to_torch(b2)))
        rel = float((V2 - a * V1).abs().max()
                    / (a * V1.abs().max() + 1e-30))
        ok &= check(f"homogeneity V(a*pi)=a*V(pi) ({name})", rel, 1e-9)
    return ok


# ===========================================================================
# gaussmom: per-belief standardized dictionary + _StandardMomentMap head.
# Input-space finite differences of the network do NOT check the residual
# here: the head recomputes its frame (a, b) from the perturbed row, while
# the residual needs derivatives at the frozen frame.  The checks below
# differentiate in belief space instead, against high-precision mpmath.
# ===========================================================================

def _mp_gm_features(r, m, v, p, dps=60):
    """(m, s, f_3..f_p) of the (signed) mixture sum r_i N(m_i, v_i) in
    mpmath arithmetic (exact Gaussian central moments), as mpf list."""
    import mpmath as mp
    with mp.workdps(dps):
        r = [mp.mpf(x) for x in r]
        m = [mp.mpf(x) for x in m]
        v = [mp.mpf(x) for x in v]
        c0 = sum(r)
        mu = sum(ri * mi for ri, mi in zip(r, m)) / c0
        var = sum(ri * (vi + (mi - mu) ** 2)
                  for ri, mi, vi in zip(r, m, v)) / c0
        s = mp.sqrt(var)
        out = [mu, s]
        for j in range(3, p + 1):
            tot = mp.mpf(0)
            for ri, mi, vi in zip(r, m, v):
                d = mi - mu
                e = mp.mpf(0)
                for i in range(0, j + 1, 2):
                    e += mp.binomial(j, i) * d ** (j - i) * vi ** (i // 2) \
                        * mp.fac2(i - 1)
                tot += ri * e
            out.append(tot / (c0 * s ** j) / mp.fac2(j - 1)
                       - (1 if j % 2 == 0 else 0))
        return out


def _gm_adversarial():
    """Adversarial single beliefs (r, m, v) lists: narrow components far
    from the origin (|m|/s = 10, 20 at the edge of the means-U[-4, 4]
    collocation measure of B, the widest; 30 beyond it), far small
    components (also
    across the whole measure, +-4), a 3-component narrow cluster, and
    broad sampler-like mixtures."""
    return {
        "narrow far (m/s=10)": ([1.0], [2.0], [0.04]),
        "narrow far (m/s=20, measure edge)": ([1.0], [4.0], [0.04]),
        "narrow far (m/s=30, beyond the measure)": ([1.0], [6.0], [0.04]),
        "main + far small (+-4)": ([0.97, 0.03], [4.0, -4.0],
                                   [0.04, 0.04]),
        "wide + narrow far small": ([0.9, 0.1], [-3.0, 4.0], [4.0, 0.04]),
        "narrow far, neg, mass .7": ([0.7], [-2.0], [0.04]),
        "main + far small": ([0.97, 0.03], [2.0, -2.0], [0.04, 0.04]),
        "main + tiny far": ([0.999, 0.001], [1.9, -1.5], [0.04, 0.09]),
        "narrow cluster": ([0.5, 0.3, 0.2], [1.6, 2.0, 1.8],
                           [0.04, 0.05, 0.04]),
        "broad 4-comp": ([0.4, 0.3, 0.2, 0.1], [-1.5, 0.2, 1.1, 1.9],
                         [1.2, 0.3, 2.5, 0.05]),
        "sampler-like 10-comp": (list(np.linspace(0.3, 1.0, 10) / 6.5),
                                 list(np.linspace(-2.0, 2.0, 10)),
                                 list(np.linspace(0.2, 2.0, 10) ** 2)),
        "sampler-like 10-comp on [-4, 4]": (
            list(np.linspace(1.0, 0.3, 10) / 6.5),
            list(np.linspace(-4.0, 4.0, 10)),
            list(np.linspace(2.0, 0.2, 10) ** 2)),
    }


def _gm_features(lift, r, m, v):
    d = lift.pairings(np.array([r], float), np.array([m], float),
                      np.array([v], float))
    with torch.no_grad():
        return lift.feature_map(torch.as_tensor(
            d["c"] / d["M0"][:, None])).numpy()[0]


def test_gaussmom_features_mpmath():
    """gaussmom features (m, s, f_3..f_p) of adversarial beliefs vs a
    60-digit mpmath evaluation (relative error, floor 1) at p = 20 and at
    the round-3 p = 40, and the legacy raw-moment map's error on the same
    beliefs for comparison.  The one cancellation left, s^2 = q_2 - q_1^2,
    bounds the error by ~(j/2)(m/s)^2 eps: ~1e-12 at j = 40 and |m|/s =
    20, the edge of the collocation measure (tolerance 2e-12 beyond it,
    |m|/s = 30)."""
    from dhgm_common import _RawMomentStandardMap
    ok = True
    for p in (20, 40):
        lift = GaussianMomentLifting(p)
        old_l, old_m = MomentLifting(p), _RawMomentStandardMap(p)
        worst_new = worst_old = 0.0
        for name, (r, m, v) in _gm_adversarial().items():
            ref = np.array([float(x) for x in _mp_gm_features(r, m, v, p)])
            f = _gm_features(lift, r, m, v)
            do = old_l.pairings(np.array([r], float), np.array([m], float),
                                np.array([v], float))
            with torch.no_grad():
                fo = old_m(torch.as_tensor(do["c"] / do["M0"][:, None])
                           ).numpy()[0]
            e = float((np.abs(f - ref) / np.maximum(1.0, np.abs(ref))).max())
            eo = float((np.abs(fo - ref)
                        / np.maximum(1.0, np.abs(ref))).max())
            worst_new, worst_old = max(worst_new, e), max(worst_old, eo)
            tol = 2e-12 if "beyond" in name else 1e-12
            ok &= check(f"gaussmom p={p} vs mpmath ({name})", e, tol)
            ok &= check(f"gaussmom p={p} features finite ({name}; "
                        f"max |f| {np.abs(f).max():.1e})",
                        0.0 if np.isfinite(f).all() else 1.0, 0.5)
        print(f"[diag] p={p}: legacy raw-moment map on the same beliefs: "
              f"worst {worst_old:.2e} (new {worst_new:.2e})")
    # scale on the collocation measure (a far component of weight w gives
    # f_j ~ w ((1-w)/w)^{j/2}/(j-1)!!: 3e20 for "main + tiny far", w = 1e-3,
    # but the sampler's weights are >= ~0.03): finite, no (j-1)!!-size
    # blow-up (39!! = 3e23)
    from dhgm_common import sample_mixtures
    r, m, v, _, _ = sample_mixtures(np.random.default_rng(0), 4096,
                                    collocation_scfg("G1"), 1.0)
    lift = GaussianMomentLifting(40)
    d = lift.pairings(r, m, v)
    with torch.no_grad():
        f = lift.feature_map(torch.as_tensor(d["c"] / d["M0"][:, None])
                             ).numpy()
    print(f"[diag] p=40 on 4096 collocation beliefs: median |f_40| "
          f"{np.median(np.abs(f[:, -1])):.2e}, max |f| {np.abs(f).max():.2e}")
    ok &= check("gaussmom p=40 on the collocation measure: finite, "
                "max |f| < 1e15", 0.0 if np.isfinite(f).all()
                and np.abs(f).max() < 1e15 else 1.0, 0.5)
    return ok


def test_gaussmom_frechet_mpmath():
    """First and second Frechet derivatives of the p = 40 gaussmom
    features along signed mixture directions chi: the code path (chi paired in
    pi's frozen frame, the head differentiated with its detached frame by
    torch.func.jvp-over-jvp and by reverse-over-reverse autograd) vs
    80-digit mpmath central differences of the exact features."""
    import mpmath as mp
    from dhgm_common import _gm_frame
    p = 40
    lift = GaussianMomentLifting(p)
    fm = lift.feature_map
    dirs = [([0.3, -0.2], [-0.5, 0.9], [0.5, 0.3]),
            ([0.05, -0.05], [2.01, 1.99], [0.04, 0.04]),
            ([0.02], [-1.7], [0.3])]
    ok = True
    for name, (r, m, v) in _gm_adversarial().items():
        R, Mm, V = (np.array([x], float) for x in (r, m, v))
        dpi = lift.pairings(R, Mm, V)
        ab = _gm_frame(dpi["M0"], dpi["M1"], dpi["M2"])
        c, c0 = torch.as_tensor(dpi["c"]), torch.as_tensor(dpi["M0"])
        e1 = e2 = e1r = 0.0
        for rd, md, vd in dirs:
            dch = lift.pairings(np.array([rd], float), np.array([md], float),
                                np.array([vd], float), ab=ab)
            dc, dc0 = torch.as_tensor(dch["c"]), torch.as_tensor(dch["M0"])

            def h(eps):
                return fm((c + eps * dc) / (c0 + eps * dc0)[:, None])[0]

            z0 = torch.zeros(())
            one = torch.ones(())
            D1 = torch.func.jvp(h, (z0,), (one,))[1].numpy()
            D2 = torch.func.jvp(lambda e: torch.func.jvp(h, (e,), (one,))[1],
                                (z0,), (one,))[1].numpy()
            eps_t = torch.zeros((), requires_grad=True)
            hv = h(eps_t)
            g1 = torch.stack([torch.autograd.grad(hv[k], eps_t,
                                                  create_graph=True)[0]
                              for k in range(p)])
            D1r = g1.detach().numpy()
            D2r = np.array([float(torch.autograd.grad(g1[k], eps_t,
                                                      retain_graph=True)[0])
                            for k in range(p)])
            with mp.workdps(80):
                def g(eps):
                    eps = mp.mpf(eps)
                    return _mp_gm_features(
                        list(r) + [eps * x for x in rd], list(m) + list(md),
                        list(v) + list(vd), p, dps=80)
                ep1, ep2 = mp.mpf("1e-20"), mp.mpf("1e-15")
                gp, gm_ = g(ep1), g(-ep1)
                R1 = np.array([float((a - b) / (2 * ep1))
                               for a, b in zip(gp, gm_)])
                gp, g0, gm_ = g(ep2), g(0), g(-ep2)
                R2 = np.array([float((a - 2 * b + c_) / ep2 ** 2)
                               for a, b, c_ in zip(gp, g0, gm_)])
            sc1 = np.maximum(1.0, np.abs(R1))
            sc2 = np.maximum(1.0, np.abs(R2))
            e1 = max(e1, float((np.abs(D1 - R1) / sc1).max()))
            e1r = max(e1r, float((np.abs(D1r - R1) / sc1).max()),
                      float((np.abs(D2r - R2) / sc2).max()))
            e2 = max(e2, float((np.abs(D2 - R2) / sc2).max()))
        ok &= check(f"gaussmom Dx vs mpmath ({name})", e1, 1e-9)
        ok &= check(f"gaussmom D2x vs mpmath ({name})", e2, 1e-9)
        ok &= check(f"gaussmom Dx/D2x reverse-mode vs mpmath ({name})",
                    e1r, 1e-9)
    return ok


def test_gaussmom_pairing_keys():
    """Every gaussmom pairing key in the frozen frame (c, B1, A1, A2, A3
    vs 50-digit exact Gaussian z-moments; AF, OB, OM0 on B1/A1 vs a dense
    independent trapezoid in each component's standardised variable), and
    on an atomic particle cloud (v = 0) every key vs direct sums at the
    atoms, numpy and torch (p = 40, above the production p = 20)."""
    import mpmath as mp
    from dhgm_common import _gm_frame
    p = 40
    lift = GaussianMomentLifting(p)
    ok = True
    hz = 0.01
    zt = hz * np.arange(-1600, 1601)
    wt = hz * np.exp(-zt ** 2 / 2) / np.sqrt(2 * np.pi)
    jj = np.arange(3, p + 1)
    for name, (r, m, v) in _gm_adversarial().items():
        R, Mm, V = (np.array([x], float) for x in (r, m, v))
        for bench in ("B1", "A1"):
            mdl = Model(benchmark=bench)
            y = np.array([0.37])
            d = lift.pairings(R, Mm, V, mdl=mdl, y=y)
            a, b = (float(t[0]) for t in _gm_frame(d["M0"], d["M1"],
                                                   d["M2"]))
            if bench == "B1":
                # polynomial keys: exact z-moments in mpmath
                with mp.workdps(50):
                    A, B = mp.mpf(a), mp.mpf(b)
                    S = [mp.mpf(0)] * (p + 2)
                    raw = [mp.mpf(0)] * 4
                    for ri, mi, vi in zip(r, m, v):
                        ri, mi, vi = mp.mpf(ri), mp.mpf(mi), mp.mpf(vi)
                        mu, s2 = (mi - A) / B, vi / B ** 2
                        Z = [mp.mpf(1), mu]
                        for k in range(2, p + 2):
                            Z.append(mu * Z[-1] + (k - 1) * s2 * Z[-2])
                        S = [Sk + ri * Zk for Sk, Zk in zip(S, Z)]
                        X = [mp.mpf(1), mi, mi ** 2 + vi,
                             mi ** 3 + 3 * mi * vi]
                        raw = [q + ri * x for q, x in zip(raw, X)]
                    rw = [float(x) for x in raw]
                    zc = [float(S[j]) for j in range(3, p + 1)]
                    ref = {
                        "c": [rw[1], rw[2]] + zc,
                        "B1": [rw[2], rw[3]] + [float(A * S[j] + B * S[j + 1])
                                                for j in range(3, p + 1)],
                        "A1": [rw[1], 2 * rw[2]] + [
                            float(j * (A / B) * S[j - 1] + j * S[j])
                            for j in range(3, p + 1)],
                        "A2": [rw[0], 2 * rw[1]] + [float(j / B * S[j - 1])
                                                    for j in range(3, p + 1)],
                        "A3": [0.0, 2 * rw[0]] + [
                            float(j * (j - 1) / B ** 2 * S[j - 2])
                            for j in range(3, p + 1)]}
                for k, rv in ref.items():
                    rv = np.array(rv)
                    ok &= check(f"gaussmom {k} vs mpmath ({name})",
                                float(np.abs(d[k][0] - rv).max()
                                      / np.abs(rv).max()), 1e-13)
            # AF, OB, OM0: dense trapezoid per component
            AF = np.zeros(p)
            OB = np.zeros(p)
            OM0 = 0.0
            for ri, mi, vi in zip(r, m, v):
                x = mi + np.sqrt(vi) * zt
                z = (x - a) / b
                F = mdl.drift_fn(x)
                H = mdl.observation_fn(x, y[0])
                pw = np.stack([z ** k for k in range(p + 1)], 1)
                AF += ri * np.concatenate(
                    [[wt @ F, 2 * (wt * F) @ x],
                     jj / b * ((wt * F) @ pw[:, 2:p])])
                OB += ri * np.concatenate(
                    [[(wt * H) @ x, (wt * H) @ x ** 2],
                     (wt * H) @ pw[:, 3:p + 1]])
                OM0 += ri * (wt @ H)
            err = max(float(np.abs(d["AF"][0] - AF).max() / np.abs(AF).max()),
                      float(np.abs(d["OB"][0] - OB).max() / np.abs(OB).max()),
                      abs(float(d["OM0"][0]) - OM0) / max(abs(OM0), 1e-300))
            ok &= check(f"gaussmom AF/OB/OM0 vs dense quadrature "
                        f"({name}, {bench})", err, 1e-12)
    # atomic cloud: every key vs direct sums at the atoms
    rng = np.random.default_rng(29)
    n, N = 6, 1024
    x = 2.0 + 0.2 * rng.normal(size=(n, N))     # tight cloud far out
    x[3] = rng.normal(0.0, 1.2, size=N)
    w = rng.uniform(0.3, 1.0, size=(n, N))
    r = w / w.sum(axis=1, keepdims=True)
    v0 = np.zeros_like(x)
    y = rng.normal(0.0, 0.5, size=n)
    mdl = Model(benchmark="A1")
    d = lift.pairings(r, x, v0, mdl=mdl, y=y)
    M0, M1, M2 = r.sum(1), (r * x).sum(1), (r * x * x).sum(1)
    a, b = _gm_frame(M0, M1, M2)
    z = (x - a[:, None]) / b[:, None]
    P = np.stack([z ** k for k in range(p + 2)], -1)
    S = np.einsum("nk,nkj->nj", r, P)
    F = mdl.drift_fn(x)
    H = mdl.observation_fn(x, y[:, None])
    SF = np.einsum("nk,nkj->nj", r * F, P)
    SH = np.einsum("nk,nkj->nj", r * H, P)
    col = (lambda t: t[:, None])
    ref = dict(
        c=np.concatenate([col(M1), col(M2), S[:, 3:p + 1]], 1),
        B1=np.concatenate([col(M2), col((r * x ** 3).sum(1)),
                           col(a) * S[:, 3:p + 1] + col(b) * S[:, 4:p + 2]], 1),
        A1=np.concatenate([col(M1), col(2 * M2), jj * col(a / b) * S[:, 2:p]
                           + jj * S[:, 3:p + 1]], 1),
        A2=np.concatenate([col(M0), col(2 * M1), jj / col(b) * S[:, 2:p]], 1),
        A3=np.concatenate([col(0 * M0), col(2 * M0),
                           jj * (jj - 1) / col(b * b) * S[:, 1:p - 1]], 1),
        AF=np.concatenate([col(SF[:, 0]), col(2 * (r * F * x).sum(1)),
                           jj / col(b) * SF[:, 2:p]], 1),
        OB=np.concatenate([col((r * H * x).sum(1)),
                           col((r * H * x * x).sum(1)), SH[:, 3:p + 1]], 1),
        OM0=SH[:, 0])
    err = max(float(np.abs(d[k] - rv).max() / max(1.0, np.abs(rv).max()))
              for k, rv in ref.items())
    # two evaluation orders of sums of 1024 z^j terms: roundoff ~1e-13
    ok &= check("gaussmom atomic keys == direct sums at the atoms", err,
                1e-12)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dt = lift.pairings_torch(r, x, v0, dev, mdl=mdl, y=y)
    err = max(float(np.abs(dt[k].cpu().numpy() - d[k]).max()
                    / max(1.0, np.abs(d[k]).max())) for k in d)
    ok &= check(f"gaussmom atomic torch ({dev.type}) vs numpy", err, 1e-12)
    return ok


class _GMTruthNet(torch.nn.Module):
    """Exact value of G1 or Q written through the gaussmom head:
    N = (V* - G)/(T - t), with M_k/c0 (k <= 4) from the head features
    (m, s, f_3, f_4) and the generalized-Lyapunov coefficients
    c(tau) = expm(B tau) (ghat, 1) (torch, differentiable in t)."""

    def __init__(self, mdl, poly, fm, p):
        super().__init__()
        # fm = None: raw-moment row (MomentLifting), M_k/c0 = q_k directly
        self.mdl, self.fm, self.p = mdl, fm, p
        n = len(poly.basis)
        ghat = np.zeros(n)
        for ij, val in {(2, 0): mdl.qTx, (1, 1): 2 * mdl.qTxy,
                        (0, 2): mdl.qTy, (3, 0): mdl.g3,
                        (4, 0): mdl.g4}.items():
            ghat[poly.idx[ij]] += val
        B = np.zeros((n + 1, n + 1))
        B[:n, :n] = poly.L - mdl.gamma * np.eye(n)
        B[:n, n] = poly.fhat
        self.register_buffer("B", torch.as_tensor(B))
        self.register_buffer("c00", torch.as_tensor(
            np.concatenate([ghat, [1.0]])))
        self.basis = poly.basis

    def forward(self, x):
        p, mdl = self.p, self.mdl
        c, c0, y, t = x[:, :p], x[:, p], x[:, p + 1], x[:, p + 2]
        q = c / c0[:, None]
        if self.fm is None:
            E = {0: torch.ones_like(q[:, 0]), 1: q[:, 0], 2: q[:, 1],
                 3: q[:, 2], 4: q[:, 3]}
        else:
            f = self.fm(q)
            m, s = f[:, 0], f[:, 1]
            mu3, mu4 = 2 * f[:, 2], 3 * (f[:, 3] + 1)
            E = {0: torch.ones_like(m), 1: m, 2: m ** 2 + s ** 2,
                 3: m ** 3 + 3 * m * s ** 2 + s ** 3 * mu3,
                 4: m ** 4 + 6 * m ** 2 * s ** 2 + 4 * m * s ** 3 * mu3
                 + s ** 4 * mu4}
        tau = mdl.T - t
        C = torch.linalg.matrix_exp(self.B[None] * tau[:, None, None]) \
            @ self.c00
        V = sum(C[:, k] * c0 * E[i] * y ** j
                for k, (i, j) in enumerate(self.basis))
        G = c0 * (mdl.qTx * E[2] + 2 * mdl.qTxy * E[1] * y
                  + mdl.qTy * y ** 2 + mdl.g3 * E[3] + mdl.g4 * E[4])
        return (V - G) / tau


# Benchmark Q (G1 with a quartic terminal cost; not in the paper) and its
# closed-form value, for the gaussmom exact-value checks below.
_Q_TERMINAL = dict(g3=0.1, g4=0.06)   # M3/M4 share of V sizeable, not dominant


def _q_model():
    return Model(benchmark="Q", **_Q_TERMINAL)


class PolyAnalyticSolution:
    """Closed-form value V*(pi,y,t) = sum_{i,j} c_{ij}(T-t) M_i(pi) y^j,
    with c(tau) solving the generalised-Lyapunov ODE on the degree-`deg`
    monomial basis.  Reference only (not used in training)."""

    def __init__(self, mdl: Model, deg: int = 4):
        from scipy.integrate import solve_ivp

        self.mdl, self.deg = mdl, deg
        self.gamma = mdl.gamma
        # monomial basis {(i,j): i+j<=deg}, fixed order
        self.basis = [(i, j) for d in range(deg + 1)
                      for i in range(d + 1) for j in [d - i]]
        self.idx = {ij: k for k, ij in enumerate(self.basis)}
        N = len(self.basis)
        th, ka, s2, h1, h2 = mdl.theta, mdl.kappa, mdl.sigma2, mdl.h1, mdl.h2
        s12, a_tot = mdl.sigma12, mdl.a_tot()

        L = np.zeros((N, N))

        def add(p, q, col, val):
            if (p, q) in self.idx:
                L[self.idx[(p, q)], col] += val

        for (i, j), col in self.idx.items():
            # G a : (th x + ka y) a_x + 1/2 a_tot a_xx  (drift convention +th x)
            add(i, j, col, th * i)                        #  th x * i x^{i-1}
            add(i - 1, j + 1, col, ka * i)                #  ka y * i x^{i-1}
            add(i - 2, j, col, 0.5 * a_tot * i * (i - 1))  # 1/2 a_tot i(i-1)
            # sigma2 B(a_y) = (h1 x + h2 y) a_y + s2 s12 a_xy
            add(i + 1, j - 1, col, h1 * j)                #  h1 x j x^i y^{j-1}
            add(i, j, col, h2 * j)                        #  h2 y * j ...
            add(i - 1, j - 1, col, s2 * s12 * i * j)      # s2 s12 a_xy
            # 1/2 sigma2^2 a_yy
            add(i, j - 2, col, 0.5 * s2 ** 2 * j * (j - 1))
        self.L = L

        fhat = np.zeros(N)
        for ij, val in {(2, 0): mdl.qx, (1, 1): 2 * mdl.qxy,
                        (0, 2): mdl.qy}.items():
            fhat[self.idx[ij]] += val
        ghat = np.zeros(N)
        for ij, val in {(2, 0): mdl.qTx, (1, 1): 2 * mdl.qTxy,
                        (0, 2): mdl.qTy,
                        (3, 0): mdl.g3, (4, 0): mdl.g4}.items():
            ghat[self.idx[ij]] += val
        self.fhat = fhat
        g = mdl.gamma

        sol = solve_ivp(lambda _t, c: L @ c + fhat - g * c, (0.0, mdl.T), ghat,
                        dense_output=True, rtol=1e-12, atol=1e-14,
                        max_step=mdl.T / 100)
        assert sol.success
        self._sol = sol

    def coeffs(self, tau):
        """c_{ij}(tau) as a dict {(i,j): array}."""
        tau = np.atleast_1d(np.asarray(tau, dtype=float))
        C = self._sol.sol(np.clip(tau, 0.0, self.mdl.T))     # (N, ntau)
        return {ij: C[k] for ij, k in self.idx.items()}

    def coeffs_dot(self, tau):
        """c'_{ij}(tau) = (L c + fhat - gamma c)_{ij}."""
        tau = np.atleast_1d(np.asarray(tau, dtype=float))
        C = self._sol.sol(np.clip(tau, 0.0, self.mdl.T))
        D = self.L @ C + self.fhat[:, None] - self.gamma * C
        return {ij: D[k] for ij, k in self.idx.items()}

    def value(self, moments, y, t):
        """V*(pi,y,t) from raw moments M = {0:M0,...,deg:Mdeg}, y, t."""
        tau = self.mdl.T - np.asarray(t, dtype=float)
        c = self.coeffs(tau)
        y = np.asarray(y, dtype=float)
        return sum(c[(i, j)] * moments[i] * y ** j for (i, j) in self.basis)

    # -- check that L reproduces the quadratic Lyapunov system --
    def matches_quadratic_lyapunov(self):
        if self.mdl.g3 or self.mdl.g4:
            raise ValueError("set g3=g4=0 to compare with the quadratic system")
        ana = AnalyticSolution(self.mdl)
        taus = np.linspace(0, self.mdl.T, 11)
        c = self.coeffs(taus)
        P11, P12, P22, r = ana.P_r(taus)
        errs = [np.max(np.abs(c[(2, 0)] - P11)),
                np.max(np.abs(c[(1, 1)] - 2 * P12)),
                np.max(np.abs(c[(0, 2)] - P22)),
                np.max(np.abs(c[(0, 0)] - r))]
        # all higher coefficients must stay identically zero
        for (i, j) in self.basis:
            if i + j >= 3:
                errs.append(np.max(np.abs(c[(i, j)])))
        return float(max(errs))


def test_gaussmom_residual_at_truth():
    """residual_at_truth (G1) on gaussmom batches, and the stronger
    end-to-end check: the exact G1 and Q values written as networks
    through the gaussmom head (Q's M3, M4 use f_3, f_4, so the j = 3, 4
    pairing columns and the head's frozen-frame Hessian enter) have
    hjb_residual at the roundoff floor of the same construction on raw
    moments, on the batched autograd and the DSGNAR (torch.func) routes."""
    from dhgm_common import (assemble_x, batch_from_params,
                             make_dsgnar_residual, pack_batch,
                             sample_mixtures)
    ok = True
    mdl = Model(benchmark="G1")
    for p in (20, 40):     # the production order and the round-3 p = 40
        b = make_batch_np(GaussianMomentLifting(p), np.random.default_rng(11),
                          512, collocation_scfg(mdl), mdl)
        rms = float(np.sqrt((residual_at_truth(mdl, AnalyticSolution(mdl), b)
                             ** 2).mean()))
        ok &= check(f"residual at truth (gaussmom p={p}, G1)", rms, 1e-9)
    for bench in ("G1", "Q"):
        md = _q_model() if bench == "Q" else Model(benchmark="G1")
        poly = PolyAnalyticSolution(md, deg=4)
        r, m, v, y, t = sample_mixtures(np.random.default_rng(11), 256,
                                        collocation_scfg(md), md.T)
        t = 0.9 * t
        # roundoff floor of the construction itself: the same exact value
        # on the raw-moment dictionary x^k (k <= 4)
        braw = to_torch(batch_from_params(MomentLifting(4), md, r, m, v,
                                          y, t))
        floor = float(np.abs(hjb_residual(
            md, _GMTruthNet(md, poly, None, 4), braw).detach().numpy()).max())
        for p in (4, 20, 40):
            lift = GaussianMomentLifting(p)
            bt = to_torch(batch_from_params(lift, md, r, m, v, y, t))
            net = _GMTruthNet(md, poly, lift.feature_map, p)
            res = hjb_residual(md, net, bt).detach().numpy()
            pts, layout = pack_batch(bt)
            rfn = make_dsgnar_residual(md, layout)
            rd = torch.stack([rfn(net, pts[i]) for i in range(16)]
                             ).reshape(-1).detach().numpy()
            with torch.no_grad():
                scale = float(np.abs(net(assemble_x(bt)).numpy()
                                     * (md.T - t)).max())
            print(f"[diag] exact-value residual {bench} p={p}: max "
                  f"{np.abs(res).max():.2e} (raw-moment floor {floor:.2e}, "
                  f"value scale {scale:.2e})")
            ok &= check(f"gaussmom exact-value residual / raw floor "
                        f"({bench}, p={p})",
                        float(np.abs(res).max()) / floor, 2.0)
            ok &= check(f"gaussmom exact-value residual, DSGNAR route "
                        f"({bench}, p={p})",
                        float(np.abs(rd - res[:16]).max()) / scale, 1e-12)
    return ok


def test_gaussmom_legacy_agreement():
    """At p <= 8 the new map agrees with the legacy raw-moment map
    (MomentLifting + _RawMomentStandardMap) on the training measure, the
    legacy map's own float64 error being ~1e-8 there."""
    from dhgm_common import _RawMomentStandardMap, sample_mixtures
    r, m, v, _, _ = sample_mixtures(np.random.default_rng(5), 4096,
                                    collocation_scfg("G1"), 1.0)
    ok = True
    for p in (3, 4, 6, 8):
        new = GaussianMomentLifting(p)
        dn = new.pairings(r, m, v)
        do = MomentLifting(p).pairings(r, m, v)
        with torch.no_grad():
            fn = new.feature_map(torch.as_tensor(dn["c"] / dn["M0"][:, None]))
            fo = _RawMomentStandardMap(p)(torch.as_tensor(
                do["c"] / do["M0"][:, None]))
        err = float(((fn - fo).abs() / fo.abs().clamp_min(1.0)).max())
        ok &= check(f"gaussmom new vs legacy map (p={p}, 4096 beliefs)",
                    err, 1e-6)
    return ok


def test_hell_floor_sensitivity():
    """Hellinger floor eta (on the normalized mollified density): eta =
    1e-28 is invisible in the closed form, the default eta = 1e-12 leaves
    the documented O(sqrt(eta) ||psi_j||_L1) ~ 2e-6 coordinate offset (a
    pinned bias, not a quadrature error), and an active floor keeps
    degree-1/2 homogeneity."""
    rr, mm, vv = 1.7, 0.4, 0.6 ** 2
    r = np.array([[rr, 0.0, 0.0]])
    m = np.array([[mm, 0.0, 0.0]])
    v = np.array([[vv, 1.0, 1.0]])

    def offset(eta):
        lift = HellingerLifting(eta=eta)
        coords = lift.coords(r, m, v)[0]
        V = vv + lift.delta ** 2
        s2 = lift.s ** 2
        exact = np.sqrt(2 * rr) * (2 * np.pi * V) ** 0.25 \
            * np.sqrt(s2 / (s2 + 2 * V)) \
            * np.exp(-(lift.centers - mm) ** 2 / (2 * (s2 + 2 * V)))
        return float(np.abs(coords - exact).max())

    ok = check("hell floor eta=1e-28 closed-form", offset(1e-28), 1e-10)
    eta_def = HellingerLifting().eta
    off_big = offset(eta_def)
    okk = eta_def == 1e-12 and 1e-7 < off_big < 1e-5
    print(f"[{'ok ' if okk else 'FAIL'}] "
          f"{'hell default floor eta=1e-12: offset ~2e-6 (pinned)':55s} "
          f"{off_big:.3e}  (in [1e-7,1e-5])")
    lift = HellingerLifting(eta=1e-4)
    scale = 37.0
    x1 = lift.coords(r, m, v)
    xa = lift.coords(scale * r, m, v)
    rel = np.abs(xa - np.sqrt(scale) * x1).max() \
        / (np.sqrt(scale) * np.abs(x1).max() + 1e-30)
    ok &= check("hell active-floor degree-1/2 homogeneity", rel, 1e-12)
    return ok and okk


def test_entropic_floor_sensitivity():
    """The entropic floor bias is O(eta) (sup_u |u log sp_eta(u) - u log u|
    <= ~eta/2, vs the Hellinger chart's O(sqrt(eta))), so the closed-form
    offset stays at quadrature precision for eta in [1e-28, 1e-8]."""
    rr, mm, vv = 1.7, 0.4, 0.6 ** 2
    r = np.array([[rr, 0.0, 0.0]])
    m = np.array([[mm, 0.0, 0.0]])
    v = np.array([[vv, 1.0, 1.0]])

    def offset(eta):
        lift = EntropicLifting(eta=eta)
        coords = lift.coords(r, m, v)[0]
        V = vv + lift.delta ** 2
        s2 = lift.s ** 2
        tau2 = s2 * V / (s2 + V)
        dev = (lift.centers - mm) * V / (s2 + V)
        amp = np.sqrt(2 * np.pi) * lift.s \
            * np.exp(-(lift.centers - mm) ** 2 / (2 * (s2 + V))) \
            / np.sqrt(2 * np.pi * (s2 + V))
        exact = amp * (-0.5 * np.log(2 * np.pi * V)
                       - (tau2 + dev ** 2) / (2 * V))
        return float(np.abs(coords - exact).max())

    ok = True
    for eta, tol in ((1e-28, 1e-10), (1e-20, 1e-10), (1e-12, 1e-10),
                     (1e-8, 1e-7)):
        ok &= check(f"entropic floor eta={eta:.0e} on the plateau",
                    offset(eta), tol)
    return ok


def test_g_pairings_independent():
    """g_pairings' terminal-cost generator terms (drift_g = <G(y)g,pi>,
    gy_B = <B(y,0) d_y g,pi>, gyy = <d^2_yy g,pi>) vs direct quadrature of
    the operator applied to g against a mixture belief (G1)."""
    from dhgm_common import g_pairings
    mdl = Model(benchmark="G1")
    th, ka, a = mdl.theta, mdl.kappa, mdl.a_tot()
    h1, h2, s12 = mdl.h1, mdl.h2, mdl.sigma12
    qTx, qTxy, qTy = mdl.qTx, mdl.qTxy, mdl.qTy   # g0 drops out (constant)
    r = np.array([0.7, 0.5]); m = np.array([-0.4, 1.1]); v = np.array([0.5, 0.3])
    yv = 0.8
    xn, wn = np.polynomial.legendre.leggauss(4000)
    xg = 15.0 * xn; wg = 15.0 * wn
    pi = sum(ri / np.sqrt(2 * np.pi * vi) * np.exp(-(xg - mi) ** 2 / (2 * vi))
             for ri, mi, vi in zip(r, m, v))
    gxp = 2 * qTx * xg + 2 * qTxy * yv               # d_x g
    gxpp = 2 * qTx * np.ones_like(xg)                # d^2_xx g
    Gg = (th * xg + ka * yv) * gxp + 0.5 * a * gxpp  # G(y) g (drift +theta x)
    dyg = 2 * qTxy * xg + 2 * qTy * yv               # d_y g
    B_dyg = (h1 * xg + h2 * yv) / mdl.sigma2 * dyg \
        + s12 * (2 * qTxy)                               # B(y,0) d_y g
    drift_q = float((wg * Gg * pi).sum())
    gyB_q = float((wg * B_dyg * pi).sum())
    gyy_q = float((wg * (2 * qTy) * pi).sum())
    M0 = (wg * pi).sum(); M1 = (wg * xg * pi).sum(); M2 = (wg * xg ** 2 * pi).sum()
    dg, gyB, gyy = g_pairings(mdl, dict(M0=np.array([M0]), M1=np.array([M1]),
                                        M2=np.array([M2]), y=np.array([yv])))
    err = max(abs(dg[0] - drift_q), abs(gyB[0] - gyB_q), abs(gyy[0] - gyy_q))
    return check("g_pairings vs independent quadrature of <G g,pi> etc.",
                 err, 1e-7)


def test_chart_curvature_stats():
    """Coarse regression pin (~40% relative) on the scale of the wquant
    Ito corrections gamma_j = D^2 x_j[B* pi, B* pi] (channel g00) over the
    G1 collocation measure (means U[-2, 2], p = 40 windows): mean|gamma|
    ~ 0.365, 99th percentile ~ 7.30.  The statistic is driven by the
    measure (h is linear in x) and by the window order (means U[-3, 3]:
    0.98 / 13.8 at p = 40, 1.45 / 16.3 at p = 20; means U[-4, 4] at
    p = 40: 3.01 / 36.2); the grid does not move it."""
    from dhgm_common import sample_mixtures
    mdl = Model(benchmark="G1")
    rng = np.random.default_rng(0)
    r, m, v, y, _ = sample_mixtures(rng, 4096, collocation_scfg(mdl), mdl.T)
    cb = lifting_for(mdl, "wquant").chart(mdl, r, m, v, y)
    g = np.abs(cb["g00"]).ravel()
    mean_g, q99 = float(g.mean()), float(np.quantile(g, 0.99))
    print(f"[diag] W_2 coordinate-map Ito corrections: "
          f"mean|gamma|={mean_g:.3f}  q99={q99:.3f}  (pin: ~0.365, ~7.30)")
    ok = check("W_2 Ito-correction mean|gamma| ~ 0.365",
               abs(mean_g - 0.365), 0.15)
    okk = check("W_2 Ito-correction 99th pct ~ 7.30", abs(q99 - 7.30), 2.9)
    return ok and okk


# ===========================================================================
# gaussmom: standardized dictionary + _StandardMomentMap head (closed forms).
# ===========================================================================

def _gaussmom_reference(r, m, v, p):
    """Gaussian-standardized centered moments (m, sigma,
    (mtilde_j - g_j)/(j-1)!! for j = 3..p) by brute-force grid quadrature
    of the mixture density, sharing no code with GaussianMomentLifting."""
    x = np.linspace(-40.0, 40.0, 400_001)
    dx = x[1] - x[0]
    dens = np.zeros((r.shape[0], x.size))
    for i in range(r.shape[1]):
        dens += r[:, i:i + 1] * (np.exp(-(x[None, :] - m[:, i:i + 1]) ** 2
                                 / (2 * v[:, i:i + 1]))
                                 / np.sqrt(2 * np.pi * v[:, i:i + 1]))
    w = dens * dx
    c0 = w.sum(1)
    mu = (w * x).sum(1) / c0
    sig = np.sqrt((w * (x[None, :] - mu[:, None]) ** 2).sum(1) / c0)
    dfact = np.ones(p + 1)
    for jj in range(2, p + 1):
        dfact[jj] = (jj - 1) * dfact[jj - 2]
    out = [mu, sig]
    z = (x[None, :] - mu[:, None]) / sig[:, None]
    for jj in range(3, p + 1):
        gj = dfact[jj] if jj % 2 == 0 else 0.0
        out.append(((w * z ** jj).sum(1) / c0 - gj) / dfact[jj])
    return np.array(out).T


def test_gaussmom_closed_form():
    """gaussmom pairings + head give the standardized centered moments
    (closed form for one Gaussian, brute force for a mixture), and the
    registered lifting uses the linear residual path."""
    from dhgm_common import make_lifting
    lift = GaussianMomentLifting(p=6)

    def coords(r, m, v):
        d = lift.pairings(r, m, v)
        with torch.no_grad():
            return lift.feature_map(torch.as_tensor(
                d["c"] / d["M0"][:, None])).cpu().numpy()

    mm, vv = 0.4, 0.6 ** 2
    r = np.array([[1.7, 0.0, 0.0]])
    m = np.array([[mm, 0.0, 0.0]])
    v = np.array([[vv, 1.0, 1.0]])
    got_gauss = coords(r, m, v)[0]
    exact = np.array([mm, 0.6, 0.0, 0.0, 0.0, 0.0])
    ok = check("gaussmom single-Gaussian coords (m,sigma,0,...)",
               np.abs(got_gauss - exact).max(), 1e-12)
    r, m, v = _test_mixture()
    ref = _gaussmom_reference(r, m, v, 6)
    got = coords(r, m, v)
    ok &= check("gaussmom mixture coords vs brute-force quadrature",
                np.abs(got - ref).max() / max(1.0, np.abs(ref).max()), 1e-7)
    registered = make_lifting("gaussmom", p=6)
    b = make_batch_np(registered, np.random.default_rng(8), 8,
                      collocation_scfg("G1"), Model(benchmark="G1"))
    route_err = 0.0 if isinstance(registered, GaussianMomentLifting) \
        and getattr(registered, "kind", "linear") == "linear" \
        and "g00" not in b else 1.0
    ok &= check("registered gaussmom uses linear+fixed-map path",
                route_err, 0.5)
    return ok


def test_gh_af_pairing_accuracy():
    """Bounded-drift pairing AF = <pi, b1 psi'> of the Gauss--Hermite
    liftings (mixture, fourier, cdf) at their default n_gh (2400) vs a
    dense 4000-node GH reference, on B1 and A1 at the broadest sampled
    width sd = 2.  AF has no closed form and its integrand (tanh drift
    poles) is the one that sets the node count.  Only the nodes differ
    between the two instances; the agreement is at roundoff (~1e-13;
    ~2e-12 for the oscillatory Fourier sums)."""
    from scipy.special import roots_hermite
    xi_ref, om_ref = roots_hermite(4000)
    # single broad components (K = 1, sd = 2) at three offsets
    r = np.ones((3, 1))
    m = np.array([[-0.4], [0.0], [0.9]])
    v = np.full((3, 1), 4.0)
    y = np.array([-0.7, 0.3, 1.1])
    ok = True
    for bench in ("B1", "A1"):
        mdl = Model(benchmark=bench)
        for cls in (MixtureLifting, FourierLifting, CDFLifting):
            lift = cls()
            ref = cls()
            ref.xi, ref.om = xi_ref, om_ref
            af = lift.pairings(r, m, v, mdl=mdl, y=y)["AF"]
            af_ref = ref.pairings(r, m, v, mdl=mdl, y=y)["AF"]
            err = np.abs(af - af_ref).max() / np.abs(af_ref).max()
            # fourier's oscillatory node sums floor at ~2e-12
            ok &= check(f"{lift.name} AF drift pairing vs dense GH "
                        f"({bench}, sd=2)", err, 1e-11)
    return ok


def test_bump_primitives():
    """Cost pairings GB0/GB1/GB2 vs closed forms and GBF vs dense
    quadrature, for A1 (asymmetric Gaussian wells below an ambient level)
    and B1 (bump_B x^2); B's y-cost derivatives vs FD; bistable drift
    properties; and the swapped-amplitude reflection identity."""
    import dataclasses as _dc

    from dhgm_common import bump_cost_derivs, bump_moments, obs_cost_derivs
    mdl = Model(benchmark="A1")
    mdl_b = Model(benchmark="B1")
    ok = True
    for md, wells_tag in ((mdl_b, "B1 quad"), (mdl, "A1 asym wells")):
        # each benchmark's collocation measure (B: means U[-4, 4], A:
        # U[-3, 3]); the
        # A1 draw is kept for the reflection checks below
        r, m, v = _sample(np.random.default_rng(9), 128, md.benchmark)
        bm = bump_moments(r, m, v, md)
        w2 = md.bump_w ** 2
        s2 = w2 + v
        root = np.sqrt(w2 / s2)
        if md.is_bistable():
            wells = ((md.x_star, md.bump_G),
                     (-md.x_star, md.bump_asym * md.bump_G))
            # ambient level C pairs as C <1, pi> = C * mass
            GB0 = md.bump_G * (1.0 + md.bump_asym) * r.sum(axis=1)
            GB1 = GB2 = 0.0
            for a, G in wells:
                d = m - a
                E = root * np.exp(-d ** 2 / (2 * s2))
                GB0 = GB0 - G * (r * E).sum(axis=1)
                GB1 = GB1 + G * (r * E * d / s2).sum(axis=1)
                GB2 = GB2 - G * (r * E * (d ** 2 / s2 ** 2 - 1 / s2)
                                 ).sum(axis=1)
        else:
            # B's x-cost bump_B x^2: elementary Gaussian moments
            kB = md.bump_B
            GB0 = (r * kB * (m ** 2 + v)).sum(axis=1)
            GB1 = (r * 2.0 * kB * m).sum(axis=1)
            GB2 = (r * 2.0 * kB).sum(axis=1)
        ok &= check(f"bump pairing GB0 vs closed form ({wells_tag})",
                    np.abs(bm["GB0"] - GB0).max(), 1e-13)
        ok &= check(f"bump pairing GB1 vs closed form ({wells_tag})",
                    np.abs(bm["GB1"] - GB1).max(), 1e-13)
        ok &= check(f"bump pairing GB2 vs closed form ({wells_tag})",
                    np.abs(bm["GB2"] - GB2).max(), 1e-12)
        xl = 14.0 + float(np.abs(m).max())          # >= 6 sd past any mean
        xs = np.linspace(-xl, xl, int(round(1000 * xl)) + 1)
        _, gp, _ = bump_cost_derivs(md, xs)
        integ = md.drift_fn(xs) * gp
        comp = np.exp(-(xs[None, None, :] - m[:, :, None]) ** 2
                      / (2 * v[:, :, None])) \
            / np.sqrt(2 * np.pi * v[:, :, None])
        GBF = np.einsum("nk,nkg->n", r, comp * integ[None, None, :]
                        ) * (xs[1] - xs[0])
        # B's g' = 2 bump_B x grows linearly: relative to the pairing
        tol_gbf = 1e-8 if md.is_bistable() else 1e-7
        ok &= check(f"bump pairing GBF vs dense quadrature ({wells_tag}, "
                    f"rel. to max(1,|GBF|))",
                    np.abs(bm["GBF"] - GBF).max()
                    / max(1.0, np.abs(GBF).max()), tol_gbf)
    # well depths below the ambient level C = bump_G (1 + bump_asym):
    # C - g(-x*) = bump_asym (C - g(+x*)) up to the cross-well tails
    C_amb = mdl.bump_G * (1.0 + mdl.bump_asym)
    gl = float(bump_cost_derivs(mdl, np.array([-mdl.x_star]))[0][0])
    gr = float(bump_cost_derivs(mdl, np.array([mdl.x_star]))[0][0])
    tail = np.exp(-(2 * mdl.x_star) ** 2 / (2 * mdl.bump_w ** 2))
    ok &= check("A well-depth asymmetry (C - g(-x*))/(C - g(+x*)) = "
                "bump_asym",
                abs((C_amb - gl) / (C_amb - gr) - mdl.bump_asym),
                mdl.bump_asym ** 2 * tail + 1e-12)
    # B's y-part: closed-form derivatives vs FD, and zero off B
    yv = np.linspace(-3.0, 3.0, 31)
    p0, p1, p2 = obs_cost_derivs(mdl_b, yv)
    # the second difference amplifies roundoff by eps^-2; 1e-5 balances it
    eps_y = 1e-5
    p1_fd = (obs_cost_derivs(mdl_b, yv + eps_y)[0]
             - obs_cost_derivs(mdl_b, yv - eps_y)[0]) / (2 * eps_y)
    p2_fd = (obs_cost_derivs(mdl_b, yv + eps_y)[0] - 2 * p0
             + obs_cost_derivs(mdl_b, yv - eps_y)[0]) / eps_y ** 2
    ok &= check("B obs-cost phi'/phi'' vs FD",
                max(np.abs(p1 - p1_fd).max(), np.abs(p2 - p2_fd).max()),
                1e-4)
    ok &= check("obs cost identically zero off B",
                max(np.abs(q).max() for q in obs_cost_derivs(mdl, yv)),
                1e-300)
    xs = np.linspace(-4.0, 4.0, 41)
    f, fp = mdl.drift_pair(xs)
    eps = 1e-6
    fp_fd = (mdl.drift_fn(xs + eps) - mdl.drift_fn(xs - eps)) / (2 * eps)
    ok &= check("bistable drift_pair derivative vs FD",
                np.abs(fp - fp_fd).max(), 1e-8)
    ok &= check("bistable drift is odd",
                np.abs(mdl.drift_fn(-xs) + mdl.drift_fn(xs)).max(), 1e-14)
    # the cost is not even, but g_swap(-x) = g(x) with
    # bump_G -> bump_asym bump_G and bump_asym -> 1/bump_asym
    mdl_sw = _dc.replace(mdl, bump_G=mdl.bump_G * mdl.bump_asym,
                         bump_asym=1.0 / mdl.bump_asym)
    g, gp, gpp = bump_cost_derivs(mdl, xs)
    gs, gps, gpps = bump_cost_derivs(mdl_sw, -xs)
    ok &= check("swapped-amplitude reflection (g, g'', -g')",
                max(np.abs(gs - g).max(), np.abs(gpps - gpp).max(),
                    np.abs(gps + gp).max()), 1e-13)
    bm = bump_moments(r, m, v, mdl)
    bmr = bump_moments(r, -m, v, mdl_sw)
    ok &= check("mirrored-mixture swapped-amplitude parities "
                "(GB0/GB2 match, GB1 flips, GBF matches)",
                max(np.abs(bmr["GB0"] - bm["GB0"]).max(),
                    np.abs(bmr["GB2"] - bm["GB2"]).max(),
                    np.abs(bmr["GB1"] + bm["GB1"]).max(),
                    np.abs(bmr["GBF"] - bm["GBF"]).max()), 1e-13)
    # peak drift on the barrier [-x*, x*] is (2 sqrt(c) / (3 sqrt 3)) mu_a
    # (what the unit push must overcome); outside the wells the restoring
    # drift saturates at (1/c - 1) mu_a
    xs = np.linspace(-mdl.x_star, mdl.x_star, 200001)
    peak = np.abs(mdl.drift_fn(xs)).max() / mdl.mu_a
    ok &= check("bistable barrier drift peak |b1|/mu_a ~ 0.2933",
                abs(peak - 2.0 * np.sqrt(mdl.bistable_c())
                    / (3.0 * np.sqrt(3.0))), 1e-6)
    sat = abs(float(mdl.drift_fn(np.array([50.0]))[0])) / mdl.mu_a
    ok &= check("bistable outward saturation |b1|/mu_a -> 1/c - 1",
                abs(sat - (1.0 / mdl.bistable_c() - 1.0)), 1e-9)
    return ok


def test_a2_nested_minimizer():
    """A2 nested exact minimisation (u_nu grid + golden section around the
    scalar u_s quadratic) vs a dense 3-d control grid; argmin_control
    consistency; random-u lower bound; A1 reduction at u = 0."""
    from dhgm_common import argmin_control
    mdl = Model(benchmark="A2")
    lift = MixtureLifting()
    rng = np.random.default_rng(77)
    bn = make_batch_np(lift, rng, 6, collocation_scfg(mdl), mdl)
    bt = to_torch(bn)
    w = np.random.default_rng(5).normal(size=lift.p + 1)
    net = _HandNet(w)
    res_min = hjb_residual(mdl, net, bt).detach()

    mdl1 = Model(benchmark="A1")
    r1 = hjb_residual(mdl1, net, bt).detach()
    r0 = hjb_residual(mdl, net, bt, u=torch.zeros(6, 3)).detach()
    ok = check("A2 residual at u=0 equals A1 residual",
               float((r0 - r1).abs().max()), 1e-12)

    # brute force: one batched call per u_nu slice over a (u_p, u_s) grid
    g17 = np.linspace(-1.0, 1.0, 17)
    UU = np.stack(np.meshgrid(g17, g17, indexing="ij"),
                  axis=-1).reshape(-1, 2)                   # (289, 2)
    G = UU.shape[0]
    rep = {k: t.repeat_interleave(G, dim=0) for k, t in bt.items()}
    best = None
    lo, hi = mdl.u_bounds()
    for unu in np.linspace(lo[2], hi[2], 17):     # u_nu box [0, 1]
        u = np.concatenate([np.tile(UU, (6, 1)),
                            np.full((6 * G, 1), unu)], axis=1)
        r_ = hjb_residual(mdl, net, rep,
                          u=torch.as_tensor(u)).detach().reshape(6, G)
        mv = r_.min(dim=1).values
        best = mv if best is None else torch.minimum(best, mv)
    lb = float((best - res_min).min())
    ub = float((best - res_min).max())
    okk = lb > -1e-9
    print(f"[{'ok ' if okk else 'FAIL'}] "
          f"{'A2 brute-force grid lower-bounded by exact min':55s} "
          f"{lb:.3e}  (must be > -1e-09)")
    ok &= okk
    scale = float(res_min.abs().mean()) + 1.0
    okk = ub < 5e-2 * scale
    print(f"[{'ok ' if okk else 'FAIL'}] "
          f"{'A2 brute-force grid close above exact min':55s} "
          f"{ub:.3e}  (grid resolution; must be < {5e-2 * scale:.1e})")
    ok &= okk

    u_star = argmin_control(mdl, net, bt)
    ok &= check("A2 residual@argmin == min",
                float((hjb_residual(mdl, net, bt, u=u_star).detach()
                       - res_min).abs().max()), 1e-9)
    gen = torch.Generator().manual_seed(3)
    worst = 0.0
    lo_t, hi_t = torch.as_tensor(lo), torch.as_tensor(hi)
    for _ in range(8):
        uu = lo_t + (hi_t - lo_t) * torch.rand(6, 3, generator=gen,
                                               dtype=torch.float64)
        r_u = hjb_residual(mdl, net, bt, u=uu).detach()
        worst = min(worst, float((r_u - res_min).min()))
    okk = worst > -1e-10
    print(f"[{'ok ' if okk else 'FAIL'}] "
          f"{'A2 min-residual lower-bounds random admissible u':55s} "
          f"{worst:.3e}  (must be > -1e-10)")
    inbox = bool(((u_star >= lo_t) & (u_star <= hi_t)).all()) \
        and float(u_star[:, 2].min()) >= 0.0
    print(f"[{'ok ' if inbox else 'FAIL'}] "
          f"{'A2 argmin in the per-control box (u_nu in [0,1])':55s} "
          f"{float(u_star[:, 2].min()):.3f}..{float(u_star[:, 2].max()):.3f}")
    return ok and okk and inbox


def test_a2_sigma2_threading():
    """A2 at u = (0, u_s, u_nu) equals the uncontrolled A1 residual of a
    model rebuilt with sigma12 + g_s12 u_s and sigma2(u_nu), plus the
    control price (exercises every sigma2(u_nu) occurrence); and the u_nu
    derivative, autograd vs FD."""
    from dhgm_common import batch_from_params, sample_mixtures
    ok = True
    rng = np.random.default_rng(13)
    r, m, v, y, t = sample_mixtures(rng, 48, collocation_scfg("A2"), 1.0)
    mdl2 = Model(benchmark="A2")
    for lift in (MixtureLifting(), _charts()[1]):
        bt2 = to_torch(batch_from_params(lift, mdl2, r, m, v, y, t))
        w = np.random.default_rng(5).normal(size=lift.p + 1)
        net = _HandNet(w)
        for us, unu in ((0.3, 0.7), (-0.5, 0.2), (0.0, 1.0)):
            u = torch.zeros(48, 3)
            u[:, 1] = us
            u[:, 2] = unu
            r2 = hjb_residual(mdl2, net, bt2, u=u).detach()
            mdl_eq = Model(benchmark="A1",
                           sigma12=mdl2.sigma12 + mdl2.g_s12 * us,
                           sigma2=float(mdl2.sigma2_u(unu)))
            bt_eq = to_torch(batch_from_params(lift, mdl_eq, r, m, v, y, t))
            r_eq = hjb_residual(mdl_eq, net, bt_eq).detach()
            price = (mdl2.kappa_u * us ** 2 + mdl2.kappa_nu * unu ** 2) \
                * bt2["M0"]
            ok &= check("A2 sigma2(u) threading vs rescaled model "
                        f"({lift.name}, u_s={us}, u_nu={unu})",
                        float((r2 - (r_eq + price)).abs().max()), 1e-10)
    lift = MixtureLifting()
    bt2 = to_torch(batch_from_params(lift, mdl2, r, m, v, y, t))
    net = _HandNet(np.random.default_rng(5).normal(size=lift.p + 1))
    u0 = torch.tensor([0.2, 0.4, 0.25], dtype=torch.float64)
    u = u0.repeat(48, 1).requires_grad_(True)
    res = hjb_residual(mdl2, net, bt2, u=u)
    g_auto = torch.autograd.grad(res.sum(), u)[0][:, 2].detach()
    eps = 1e-6
    up, um = u0.repeat(48, 1), u0.repeat(48, 1)
    up[:, 2] += eps
    um[:, 2] -= eps
    g_fd = (hjb_residual(mdl2, net, bt2, u=up).detach()
            - hjb_residual(mdl2, net, bt2, u=um).detach()) / (2 * eps)
    ok &= check("A2 d(residual)/d u_nu autograd vs FD",
                float((g_auto - g_fd).abs().max()), 1e-6)
    return ok


class _A2SymNet(torch.nn.Module):
    """Value head exactly invariant under (pi(x), y) -> (pi(-x), -y): a
    smooth function of Z2-invariant combinations of (M1..M4, M0, y, t)
    (M1, M3, y are odd)."""

    def __init__(self, seed=5):
        super().__init__()
        g = np.random.default_rng(seed)
        self.register_buffer("a", torch.as_tensor(g.normal(size=10) * 0.2))
        self.register_buffer("b", torch.as_tensor(g.normal(size=10) * 0.2))

    def forward(self, x):
        M1, M2, M3, M4, M0 = x[:, 0], x[:, 1], x[:, 2], x[:, 3], x[:, 4]
        y, t = x[:, 5], x[:, 6]
        s = torch.stack([M2, M4, M0, t, M1 * M1, M3 * M3, M1 * M3,
                         M1 * y, M3 * y, y * y], dim=1)
        return (s @ self.a) * (s @ self.b) + torch.tanh(s @ self.a)


def test_a2_swap_equivariance():
    """x -> -x maps A1/A2 with well amplitudes (G, asym G) onto the model
    with swapped amplitudes (bump_G -> asym G, bump_asym -> 1/asym).  With
    a reflection-invariant net, R_mdl(pi, y, t) = R_swap(R pi, -y, t) for
    A1, exact-min A2 and evaluate-at-u A2 (u_p flipped), and argmin_control
    is u_p-odd, u_s/u_nu-even."""
    import dataclasses as _dc

    from dhgm_common import argmin_control, batch_from_params, \
        sample_mixtures

    def swap(mdl):
        return _dc.replace(mdl, bump_G=mdl.bump_G * mdl.bump_asym,
                           bump_asym=1.0 / mdl.bump_asym)

    # p = 4 keeps raw-moment roundoff below the 1e-12 / 1e-13 tolerances
    lift = MomentLifting(p=4)
    rng = np.random.default_rng(21)
    r, m, v, y, t = sample_mixtures(rng, 64, collocation_scfg("A2"), 1.0)
    net = _A2SymNet()
    ok = True
    for bench in ("A1", "A2"):
        mdl = Model(benchmark=bench)
        mdl_sw = swap(mdl)
        bt = to_torch(batch_from_params(lift, mdl, r, m, v, y, t))
        btR = to_torch(batch_from_params(lift, mdl_sw, r, -m, v, -y, t))
        res = hjb_residual(mdl, net, bt).detach()
        resR = hjb_residual(mdl_sw, net, btR).detach()
        # relative: with T = 5 (A) the residuals reach ~6e4
        ok &= check(f"swap-reflection residual equivariance ({bench}, "
                    f"exact min, relative)",
                    float((res - resR).abs().max()
                          / max(1.0, float(res.abs().max()))), 1e-12)
    mdl = Model(benchmark="A2")
    mdl_sw = swap(mdl)
    bt = to_torch(batch_from_params(lift, mdl, r, m, v, y, t))
    btR = to_torch(batch_from_params(lift, mdl_sw, r, -m, v, -y, t))
    gen = torch.Generator().manual_seed(4)
    lo, hi = (torch.as_tensor(b) for b in mdl.u_bounds())
    uu = lo + (hi - lo) * torch.rand(64, 3, generator=gen,
                                     dtype=torch.float64)
    uuF = uu.clone()
    uuF[:, 0] = -uu[:, 0]
    r_u = hjb_residual(mdl, net, bt, u=uu).detach()
    r_uF = hjb_residual(mdl_sw, net, btR, u=uuF).detach()
    ok &= check("swap-reflection residual equivariance (A2, "
                "evaluate-at-u, u_p flipped, relative)",
                float((r_u - r_uF).abs().max()
                      / max(1.0, float(r_u.abs().max()))), 1e-13)
    us = argmin_control(mdl, net, bt)
    usR = argmin_control(mdl_sw, net, btR)
    flip = torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float64)
    ok &= check("swap-reflection argmin parity (u_p odd; u_s, u_nu even)",
                float((usR - flip * us).abs().max()), 1e-6)
    return ok


# ===========================================================================
# Carousel (2-d) benchmarks M1/M2.
# ===========================================================================


def test_carousel_model():
    """M1/M2 model plumbing: pinned parameters, predicates, ellipticity
    floors, drift bound |b1| <= sqrt(2), drift_pair Jacobian vs FD, and
    the push directions."""
    from dhgm_common import Model
    m1 = Model(benchmark="M1")
    m2 = Model(benchmark="M2")
    ok = check("M pinning", abs(m1.sigma12 - 1) + abs(m1.h1 - 1)
               + abs(m1.h2 + 1) + abs(m1.bump_w - 0.5)
               + abs(m1.sigma1 - 1) + abs(m1.sigma2 - 1), 0.5)
    assert m1.is_carousel() and m2.is_carousel()
    assert not m1.is_bimodal() and not m1.is_bistable()
    assert m1.has_bump_costs() and m2.has_bump_costs()
    assert not m1.has_control() and m2.has_control()
    assert m2.n_ctrl() == 4
    # ellipticity floors: sigma2(u_nu) in [1/2, 1] on the u_nu box
    # [0, 1], a_22(u_s) >= 1 on [-1, 1]
    lo, hi = m2.u_bounds()
    ok &= check("M2 box (u_r,u_t,u_s in [-1,1], u_nu in [0,1])",
                float(np.abs(lo - [-1, -1, -1, 0]).max()
                      + np.abs(hi - [1, 1, 1, 1]).max()), 1e-15)
    unu = np.linspace(lo[3], hi[3], 41)
    u = np.linspace(-1.0, 1.0, 41)
    ok &= check("sigma2_u floor", 0.5 - m2.sigma2_u(unu).min(), 1e-15)
    ok &= check("sigma2_u ceiling", m2.sigma2_u(unu).max() - 1.0, 1e-15)
    ok &= check("a_22 floor", 1.0 - m2.carousel_a22(u).min(), 1e-15)
    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 2.0, size=(257, 2))
    b = m1.drift_fn(x)
    ok &= check("|b1| <= sqrt(2)",
                float(np.sqrt((b ** 2).sum(-1)).max()) - np.sqrt(2.0),
                1e-12)
    bt = m1.drift_fn(torch.as_tensor(x))
    ok &= check("carousel drift np vs torch",
                float(np.abs(bt.numpy() - b).max()), 1e-14)
    b0, J = m1.drift_pair(x)
    ok &= check("drift_pair value", float(np.abs(b0 - b).max()), 1e-15)
    eps = 1e-6
    Jfd = np.empty_like(J)
    for j in range(2):
        e = np.zeros(2)
        e[j] = eps
        Jfd[..., j] = (m1.drift_fn(x + e) - m1.drift_fn(x - e)) / (2 * eps)
    ok &= check("drift Jacobian vs FD", float(np.abs(J - Jfd).max()), 5e-9)
    dr, dt = m1.carousel_push_dirs(x)
    s = (x ** 2).sum(-1, keepdims=True)
    ok &= check("dir_r closed form",
                float(np.abs(dr - x / np.sqrt(1 + s)).max()), 1e-15)
    ok &= check("dir_t orthogonal",
                float(np.abs((dr * dt).sum(-1)).max()), 1e-14)
    return ok


def test_carousel_sampler():
    """sample_mixtures2 shape/mass/padding invariants; sample_beliefs
    delegates unchanged for 1-d benchmarks."""
    from dhgm_common import (Model, SamplerConfig, sample_beliefs,
                             sample_mixtures, sample_mixtures2)
    scfg = collocation_scfg("M1")
    rng = np.random.default_rng(3)
    r, m, v, y, t = sample_mixtures2(rng, 64, scfg, 1.0)
    assert m.shape == (64, scfg.K_max, 2) and v.shape == m.shape
    assert (v > 0).all() and (r >= 0).all()
    mass = r.sum(1)
    ok = check("mass box", max(scfg.mass_lo - mass.min(),
                               mass.max() - scfg.mass_hi), 1e-12)
    ok &= check("padding unit variances",
                float(np.abs(v[r == 0] - 1.0).max()), 0.0 + 1e-15)
    m1 = Model(benchmark="M1")
    r2, m2_, v2, y2, t2 = sample_beliefs(m1, np.random.default_rng(5), 8,
                                         scfg)
    assert m2_.shape == (8, scfg.K_max, 2)
    g1 = Model(benchmark="G1")
    a = sample_mixtures(np.random.default_rng(7), 16, scfg, g1.T)
    b = sample_beliefs(g1, np.random.default_rng(7), 16, scfg)
    ok &= check("1-d dispatcher stream identity",
                max(float(np.abs(x1 - x2).max()) for x1, x2 in zip(a, b)),
                0.0 + 1e-300)
    return ok


def test_carousel_cost_quadratures():
    """carousel_moments: GB0/GB2X/GB2Y vs the Gaussian-bump closed form,
    GBF/GDR/GDT vs a fine tensor-Legendre reference, numpy vs torch."""
    from dhgm_common import (Model, SamplerConfig, carousel_moments,
                            carousel_moments_torch, sample_mixtures2)
    m2 = Model(benchmark="M2")
    rng = np.random.default_rng(9)
    r, m, v, y, t = sample_mixtures2(rng, 48, collocation_scfg("M2"), 1.0)
    cm = carousel_moments(r, m, v, m2)

    def pair1(mm, vv, a):
        w2 = m2.bump_w ** 2
        return np.sqrt(w2 / (vv + w2)) * np.exp(
            -(mm - a) ** 2 / (2 * (vv + w2)))

    def d2c(mm, vv, a):
        w2 = m2.bump_w ** 2
        vw = vv + w2
        return pair1(mm, vv, a) * ((mm - a) ** 2 / vw ** 2 - 1.0 / vw)

    e1 = pair1(m[:, :, 0], v[:, :, 0], m2.x_star)
    e2 = pair1(m[:, :, 1], v[:, :, 1], 0.0)
    # GB0 = bump_G_M (mass - <E1 E2, pi>)
    ok = check("GB0 vs closed form", float(np.abs(
        cm["GB0"] - m2.bump_G_M * (r.sum(1)
                                   - (r * e1 * e2).sum(1))).max()), 1e-12)
    ok &= check("GB2X vs closed form", float(np.abs(
        cm["GB2X"] + m2.bump_G_M * (r * d2c(m[:, :, 0], v[:, :, 0],
                                            m2.x_star) * e2).sum(1)).max()),
        1e-11)
    ok &= check("GB2Y vs closed form", float(np.abs(
        cm["GB2Y"] + m2.bump_G_M * (r * e1 * d2c(m[:, :, 1], v[:, :, 1],
                                                 0.0)).sum(1)).max()), 1e-11)
    cmt = carousel_moments_torch(r, m, v, m2, torch.device("cpu"))
    ok &= check("carousel moments np vs torch", max(
        float((cmt[k].numpy() - cm[k]).max()) for k in cm), 1e-12)
    gl_x, gl_w = np.polynomial.legendre.leggauss(400)
    gx, gw = 14.0 * gl_x, 14.0 * gl_w
    XX = np.stack(np.meshgrid(gx, gx, indexing="ij"), axis=-1)
    bXX = m2.drift_fn(XX)
    drXX, dtXX = m2.carousel_push_dirs(XX)
    w2 = m2.bump_w ** 2
    E1g = np.exp(-(gx - m2.x_star) ** 2 / (2 * w2))
    E2g = np.exp(-gx ** 2 / (2 * w2))
    gxf = -m2.bump_G_M * (-(gx - m2.x_star) / w2 * E1g)[:, None] \
        * E2g[None, :]
    gyf = -m2.bump_G_M * E1g[:, None] * (-gx / w2 * E2g)[None, :]
    for key, F in (("GBF", bXX), ("GDR", drXX), ("GDT", dtXX)):
        integ = F[..., 0] * gxf + F[..., 1] * gyf
        ref = np.zeros(6)
        for i in range(6):
            dens = np.zeros((400, 400))
            for k in range(r.shape[1]):
                if r[i, k] == 0:
                    continue
                n1 = np.exp(-(gx - m[i, k, 0]) ** 2 / (2 * v[i, k, 0])) \
                    / np.sqrt(2 * np.pi * v[i, k, 0])
                n2 = np.exp(-(gx - m[i, k, 1]) ** 2 / (2 * v[i, k, 1])) \
                    / np.sqrt(2 * np.pi * v[i, k, 1])
                dens += r[i, k] * n1[:, None] * n2[None, :]
            ref[i] = np.einsum("g,h,gh->", gw, gw, dens * integ)
        ok &= check(f"{key} vs tensor-Legendre",
                    float(np.abs(cm[key][:6] - ref).max()), 3e-10)
    return ok


def test_carousel_pairings():
    """mixture2/cdf2/hermite2 (small settings): numpy vs torch on every
    key, and the pairing keys vs a fine tensor-Legendre reference on a
    few rows."""
    from dhgm_common import (CDF2Lifting, Hermite2Lifting, Model,
                            Mixture2Lifting, SamplerConfig,
                            sample_mixtures2)
    m2 = Model(benchmark="M2")
    # hermite2 on its default [-20, 20] (sized for the means-U[-4, 4]^2
    # measure, which contains M's U[-3, 3]^2 collocation measure);
    # the reference grid covers the same box at a finer spacing
    lifts = {"mixture2": Mixture2Lifting(n_axis=6, n_gh=240),
             "cdf2": CDF2Lifting(n_axis=6, n_gh=240),
             "hermite2": Hermite2Lifting(deg=7, L=20.0, n_grid=500)}
    r8, m8, v8, y8, t8 = sample_mixtures2(np.random.default_rng(3), 8,
                                          collocation_scfg("M2"), 1.0)
    NG = 700
    gl_x, gl_w = np.polynomial.legendre.leggauss(NG)
    gx, gw = 20.0 * gl_x, 20.0 * gl_w
    XX = np.stack(np.meshgrid(gx, gx, indexing="ij"), axis=-1)
    bXX = m2.drift_fn(XX)
    drXX, dtXX = m2.carousel_push_dirs(XX)
    ok = True
    for name, lift in lifts.items():
        bn = lift.pairings(r8, m8, v8, mdl=m2, y=y8)
        bt = lift.pairings_torch(r8, m8, v8, torch.device("cpu"),
                                 mdl=m2, y=y8)
        worst = max(float(np.abs(bt[k].numpy() - bn[k]).max())
                    / max(1.0, float(np.abs(bn[k]).max())) for k in bn)
        ok &= check(f"{name} np vs torch (all keys)", worst, 5e-13)
        if name == "hermite2":
            D = lift.deg + 1
            xs = gx / lift.delta
            H = np.zeros((D + 2, NG))
            H[0] = np.pi ** (-0.25) * np.exp(-xs ** 2 / 2.0)
            H[1] = np.sqrt(2.0) * xs * H[0]
            for kk in range(2, D + 2):
                H[kk] = xs * np.sqrt(2.0 / kk) * H[kk - 1] \
                    - np.sqrt((kk - 1) / kk) * H[kk - 2]
            Hp = np.zeros((D + 1, NG))
            for kk in range(D + 1):
                lower = np.sqrt(kk / 2.0) * H[kk - 1] if kk >= 1 else 0.0
                Hp[kk] = lower - np.sqrt((kk + 1) / 2.0) * H[kk + 1]
            P0g = (H[:D] / np.sqrt(lift.delta)).T
            P1g = (Hp[:D] / lift.delta ** 1.5).T

            def flat(T):
                return T.reshape(-1)[lift.flat_idx]
        else:
            P0g, P1g, _ = lift._psi1d(gx)

            def flat(T):
                return T.reshape(-1)
        hg = None
        for i in range(3):
            dens = np.zeros((NG, NG))
            for k in range(r8.shape[1]):
                if r8[i, k] == 0:
                    continue
                n1 = np.exp(-(gx - m8[i, k, 0]) ** 2
                            / (2 * v8[i, k, 0])) \
                    / np.sqrt(2 * np.pi * v8[i, k, 0])
                n2 = np.exp(-(gx - m8[i, k, 1]) ** 2
                            / (2 * v8[i, k, 1])) \
                    / np.sqrt(2 * np.pi * v8[i, k, 1])
                dens += r8[i, k] * n1[:, None] * n2[None, :]
            wd = dens * gw[:, None] * gw[None, :]
            hrow = np.tanh(m2.h1 * gx + m2.h2 * y8[i]) / m2.sigma2
            refs = {
                "c": np.einsum("gh,gp,hq->pq", wd, P0g, P0g),
                "A2Y": np.einsum("gh,gp,hq->pq", wd, P0g, P1g),
                "OB": np.einsum("gh,g,gp,hq->pq", wd, hrow, P0g, P0g),
                "AF": np.einsum("gh,gh,gp,hq->pq", wd, bXX[..., 0],
                                P1g, P0g)
                + np.einsum("gh,gh,gp,hq->pq", wd, bXX[..., 1],
                            P0g, P1g),
                "DR": np.einsum("gh,gh,gp,hq->pq", wd, drXX[..., 0],
                                P1g, P0g)
                + np.einsum("gh,gh,gp,hq->pq", wd, drXX[..., 1],
                            P0g, P1g),
                "DT": np.einsum("gh,gh,gp,hq->pq", wd, dtXX[..., 0],
                                P1g, P0g)
                + np.einsum("gh,gh,gp,hq->pq", wd, dtXX[..., 1],
                            P0g, P1g),
            }
            worst = max(float(np.abs(bn[k][i] - flat(ref)).max())
                        / max(1.0, float(np.abs(ref).max()))
                        for k, ref in refs.items())
            ok &= check(f"{name} row {i} vs tensor-Legendre", worst, 2e-9)
        _ = hg
    return ok


def test_m2_hamiltonian():
    """M2 exact minimisation vs a dense control grid (lower bound, close
    at grid resolution); residual at argmin_control equals the min; the
    u_s slice of the evaluate-at-u path is exactly quadratic."""
    from dhgm_common import (Mixture2Lifting, Model, SamplerConfig,
                            ValueNet, argmin_control, batch_from_params,
                            hjb_residual, sample_mixtures2, to_torch)
    m2 = Model(benchmark="M2")
    lift = Mixture2Lifting(n_axis=6, n_gh=240)
    n = 12
    rb, mb, vb, yb, tb = sample_mixtures2(np.random.default_rng(11), n,
                                          collocation_scfg("M2"), 1.0)
    batch = to_torch(batch_from_params(lift, m2, rb, mb, vb, yb, tb))
    torch.manual_seed(0)
    net = ValueNet(lift.p, width=32, depth=2)
    res_min = hjb_residual(m2, net, batch)
    assert torch.isfinite(res_min).all()
    gvals = None
    gr = torch.linspace(-1, 1, 5)
    g4 = torch.linspace(0, 1, 17)           # u_nu box [0, 1]
    for a in gr:
        for b_ in gr:
            for c_ in gr:
                for d_ in g4:
                    u = torch.tensor([a, b_, c_, d_]).expand(n, 4)
                    val = hjb_residual(m2, net, batch, u=u)
                    gvals = val if gvals is None \
                        else torch.minimum(gvals, val)
    gap = (res_min - gvals).detach().numpy()
    ok = check("M2 exact min <= u-grid min", float(gap.max()), 5e-4)
    ok &= check("M2 exact min near u-grid min", float((-gap).max()), 0.6)
    u_star = argmin_control(m2, net, batch)
    assert u_star.shape == (n, 4)
    ok &= check("M2 argmin u_nu in [0, 1]",
                float(max(-u_star[:, 3].min(), u_star[:, 3].max() - 1.0,
                          0.0)), 1e-15)
    res_star = hjb_residual(m2, net, batch, u=u_star)
    ok &= check("residual(argmin) == exact min",
                float((res_star - res_min).abs().max()), 1e-8)
    # the u_s slice of the evaluate-at-u path is exactly quadratic
    u0 = torch.zeros(n, 4)
    u0[:, 3] = 0.3

    def val_at(us):
        u = u0.clone()
        u[:, 2] = us
        return hjb_residual(m2, net, batch, u=u)

    h = 1e-4
    f0, fp_, fm = val_at(0.0), val_at(h), val_at(-h)
    a_fd = ((fp_ + fm - 2 * f0) / h ** 2 / 2).detach().numpy()
    b_fd = ((fp_ - fm) / (2 * h)).detach().numpy()
    worst = 0.0
    for us in (1.0, -1.0, 0.5):
        pred = f0.detach().numpy() + a_fd * us ** 2 + b_fd * us
        got = val_at(us).detach().numpy()
        worst = max(worst, float(np.abs(pred - got).max()))
    ok &= check("u_s slice exactly quadratic (FD reconstruction)",
                worst, 2e-6)
    return ok


def test_unu_engine_shared():
    """Shared A2/M2 u_nu engine: _unu_search matches an inline copy of the
    grid + golden-section loop bitwise, and the fixed-u_nu scalar u_s
    solve matches a dense scan."""
    from dhgm_common import Model, _unu_fixed, _unu_search, _unu_value
    torch.manual_seed(7)
    a2 = Model(benchmark="A2")
    nn = 64
    sc = {k: torch.randn(nn) for k in
          ("QTT", "QTP", "QPP", "C_T", "C_P", "Y2", "DD", "UPb")}
    sc["M0"] = torch.rand(nn) + 0.5
    sc["a_up"] = a2.kappa_u * sc["M0"]
    sc["QPP"] = sc["QPP"].abs()

    def inline_search(mdl, sc_det):
        ref = sc_det["M0"]
        lo, hi = mdl.unu_lo, mdl.unu_hi            # the u_nu box [0, 1]
        K = max(3, int(mdl.nu_nodes))
        step = (hi - lo) / (K - 1)
        grid = lo + step * torch.arange(K, dtype=ref.dtype,
                                        device=ref.device)
        fx = _unu_fixed(mdl, sc_det)

        def val(unu):
            return _unu_value(mdl, sc_det, unu, fixed=fx)[0]

        vals = val(grid[:, None] * torch.ones_like(ref))
        idx = vals.argmin(dim=0)
        best = vals.gather(0, idx[None, :])[0]
        centers = lo + idx.to(ref.dtype) * step
        a_ = (centers - step).clamp_min(lo)
        b_ = (centers + step).clamp_max(hi)
        invphi = (5.0 ** 0.5 - 1.0) / 2.0
        x1 = b_ - invphi * (b_ - a_)
        x2 = a_ + invphi * (b_ - a_)
        f1, f2 = val(x1), val(x2)
        for _ in range(int(mdl.nu_refine)):
            keep_lo = f1 < f2
            a_n = torch.where(keep_lo, a_, x1)
            b_n = torch.where(keep_lo, x2, b_)
            x1_n = torch.where(keep_lo, b_n - invphi * (b_n - a_n), x2)
            x2_n = torch.where(keep_lo, x1, a_n + invphi * (b_n - a_n))
            xe = torch.where(keep_lo, x1_n, x2_n)
            fe = val(xe)
            f1_n = torch.where(keep_lo, fe, f2)
            f2_n = torch.where(keep_lo, f1, fe)
            a_, b_, x1, x2, f1, f2 = a_n, b_n, x1_n, x2_n, f1_n, f2_n
        unur = 0.5 * (a_ + b_)
        fr = val(unur)
        return torch.where(fr <= best, unur, centers).detach()

    u_new = _unu_search(a2, sc)
    u_inline = inline_search(a2, sc)
    ok = check("shared unu-search engine bitwise vs inline copy",
               float((u_new - u_inline).abs().max()), 1e-300)
    val, us = _unu_value(a2, sc, u_new, need_arg=True)
    ug = torch.linspace(a2.u_lo, a2.u_hi, 20001, dtype=torch.float64)
    from dhgm_common import _unu_qp
    const, A22, b2 = _unu_qp(a2, sc, u_new)
    dense = (const[:, None] + A22[:, None] * ug[None, :] ** 2
             + b2[:, None] * ug[None, :]).min(dim=1).values
    ok &= check("scalar u_s solve vs dense scan",
                float((val - dense).abs().max()), 1e-8)
    return ok


def test_carousel_residual_plumbing():
    """M1/M2 residual plumbing on the tensor lifts: finite residual,
    terminal cost batch vs params paths, pack/unpack of the (n, 2) M1
    field, DSGNAR per-point residual == batched autograd, registry."""
    from dhgm_common import (CDF2Lifting, Mixture2Lifting, Model,
                            SamplerConfig, ValueNet, batch_from_params,
                            hjb_residual, make_dsgnar_residual,
                            pack_batch, sample_mixtures2,
                            terminal_G_batch, terminal_G_params,
                            to_torch, _unpack_row)
    m1 = Model(benchmark="M1")
    m2 = Model(benchmark="M2")
    rb, mb, vb, yb, tb = sample_mixtures2(np.random.default_rng(11), 8,
                                          collocation_scfg("M2"), 1.0)
    lift1 = CDF2Lifting(n_axis=6, n_gh=240)
    b1 = to_torch(batch_from_params(lift1, m1, rb, mb, vb, yb, tb))
    torch.manual_seed(1)
    net1 = ValueNet(lift1.p, width=32, depth=2)
    r1 = hjb_residual(m1, net1, b1)
    assert torch.isfinite(r1).all()
    ok = check("terminal GB0 batch vs params", float(np.abs(
        terminal_G_batch(m1, b1).numpy()
        - terminal_G_params(m1, rb, mb, vb, yb)).max()), 1e-12)
    pts, layout = pack_batch(b1)
    assert _unpack_row(pts[0], layout)["M1"].shape == (1, 2)
    rfn = make_dsgnar_residual(m1, layout)
    rv = torch.stack([rfn(net1, pts[i]) for i in range(4)]).squeeze(-1)
    ok &= check("M1 dsgnar-route residual parity",
                float((rv - r1[:4]).abs().max()), 1e-9)
    lift2 = Mixture2Lifting(n_axis=6, n_gh=240)
    b2 = to_torch(batch_from_params(lift2, m2, rb, mb, vb, yb, tb))
    torch.manual_seed(2)
    net2 = ValueNet(lift2.p, width=32, depth=2)
    r2 = hjb_residual(m2, net2, b2)
    pts2, layout2 = pack_batch(b2)
    rfn2 = make_dsgnar_residual(m2, layout2)
    rv2 = torch.stack([rfn2(net2, pts2[i]) for i in range(4)]).squeeze(-1)
    ok &= check("M2 dsgnar-route residual parity",
                float((rv2 - r2[:4]).abs().max()), 1e-9)
    from dhgm_common import LIFTINGS, make_lifting
    for nm in ("hermite2", "mixture2", "cdf2"):
        assert nm in LIFTINGS
        lf = make_lifting(nm)
        assert lf.p in (196, 210)
    return ok


def test_m1_kernel_and_env(quick_grid=(81, 61, 20)):
    """M1 kernel on a coarse grid: linear-swap anchor error, factorized vs
    direct kernel pairing.  M2 environment (dhgm_rl_env, coarse dt): matches
    the kernel at u = 0 for both anchors (in standard errors), is
    deterministic, has a filter-independent physics stream, and the
    rollout engine's run_leg equals run_episodes under a nonzero constant
    control."""
    import dataclasses
    from dhgm_common import Model
    from dhgm_m1_reference import (M1Config, M1FD, reference_value_m1,
                                   reference_value_m1_slow)
    m1 = Model(benchmark="M1")
    n_x, n_y, n_keep = quick_grid
    cfg = M1Config(n_x=n_x, n_y=n_y, n_keep=n_keep, device="")
    fd_a = M1FD(m1, dataclasses.replace(cfg, linear_model_anchor=True))
    fd_a.solve(verbose=False)
    mx, mn = fd_a.anchor_error()
    # the coarse-grid error scales with the cost amplitude bump_G_M
    ok = check("m1 linear-swap anchor (coarse grid)", mx,
               1e-2 * m1.bump_G_M)
    fd = M1FD(m1, cfg)
    interp = fd.solve(verbose=False)
    from dhgm_common import SamplerConfig, sample_mixtures2
    rp, mp, vp, yp, tp = sample_mixtures2(np.random.default_rng(7), 12,
                                          collocation_scfg("M2"), 1.0)
    vf = reference_value_m1(interp, rp, mp, vp, yp, tp)
    vs = reference_value_m1_slow(interp, rp, mp, vp, yp, tp)
    ok &= check("m1 factorized vs direct kernel pairing",
                float(np.abs(vf - vs).max()), 1e-12)

    from dhgm_rl_env import BeliefRLEnv, run_episodes
    from dhgm_rollout_lib import M2_ANCHORS, anchor_params, run_leg
    m2 = Model(benchmark="M2")
    cpu = torch.device("cpu")
    # coarse test grid: Euler dt = 1/40 (the production rollouts use the
    # fixed dt = 1/500 of n_steps_for), a decision every 5 steps
    n_coarse = int(round(40 * m2.T))
    for a_i, anchor in enumerate(M2_ANCHORS):
        seeds = (10_000 + a_i, 20_000 + a_i, 30_000 + a_i)
        env = BeliefRLEnv(m2, 4096, anchor=anchor, obs_mode="raw",
                          n_steps=n_coarse, u_every=5, n_particles=32,
                          device=cpu, seeds=seeds)
        cost, _ = run_episodes(env, controller=None)
        J = float(cost.mean())
        se = float(cost.std() / np.sqrt(4096))
        r0, m0a, v0a = anchor_params(m2, anchor)
        vk = reference_value_m1(interp, r0, m0a, v0a, np.array([0.0]),
                                np.array([0.0]))[0]
        ok &= check(f"m2 env u0 vs kernel (anchor {a_i}, se units)",
                    abs(J - vk) / se, 4.0)
    u_const = torch.tensor([0.25, -0.40, 0.35, 0.30])

    def ctrl(r, x, Y, t):
        return u_const.expand(r.shape[0], -1)

    def env_mix(n, mode):
        return BeliefRLEnv(m2, n, anchor=M2_ANCHORS[1], obs_mode=mode,
                           n_steps=40, u_every=5, n_particles=32,
                           device=cpu, seeds=(11, 12, 13))

    c1, _ = run_episodes(env_mix(48, "belief"), controller=ctrl)
    c2, _ = run_episodes(env_mix(48, "belief"), controller=ctrl)
    assert torch.equal(c1, c2), "M2 env not deterministic"
    cr, _ = run_episodes(env_mix(48, "raw"), controller=None)
    cb, _ = run_episodes(env_mix(48, "belief"), controller=None)
    assert torch.equal(cr, cb), "M2 physics stream depends on the filter"
    c_leg, _, _, _ = run_leg(env_mix(32, "belief"), controller=ctrl)
    c_env, _ = run_episodes(env_mix(32, "belief"), controller=ctrl)
    ok &= check("m2 run_leg == run_episodes (nonzero u incl. u_nu)",
                float(np.abs(c_leg - c_env.numpy()).max()), 1e-13)
    return ok


def test_fo_hamiltonian_argmin():
    """Fully observed reference (dhgm_fo_reference) on a smooth synthetic
    value field, per benchmark: rhs == H(u*) - gamma V with H assembled
    independently from the physical dynamics, and H(u*) <= H on a dense
    control-box grid (channel-argmin optimality)."""
    from dhgm_common import (Model, bump_cost_derivs, carousel_g,
                             obs_cost_derivs)
    from dhgm_fo_reference import FOConfig, _FOProblem, derivs1, derivs2
    torch.manual_seed(3)
    ok = True
    for bench in ("A2", "B2", "M2", "G3", "G2"):
        m = Model(benchmark=bench)
        one_d = bench == "A2"
        cfg = FOConfig(a_max=3.0, n_a=41, b_max=0.0 if one_d else 3.0,
                       n_b=1 if one_d else 41)
        prob = _FOProblem(m, cfg, "cpu")
        a = prob.a
        if one_d:
            V = torch.sin(1.3 * a) + 0.4 * torch.exp(-a ** 2) + 0.2 * a
        else:
            A, B = prob.A, prob.B
            V = (torch.sin(1.3 * A) * torch.cos(0.7 * B)
                 + 0.4 * torch.exp(-(A ** 2 + B ** 2) / 3.0)
                 + 0.15 * A * B)
        rhs, u_star = prob.rhs(V, want_u=True)

        n_ch = u_star.shape[0]
        n_pt, n_g = (15, 7) if n_ch == 5 else (40, 13)
        flat = torch.randperm(V.numel())[:n_pt]
        gs = torch.linspace(m.u_lo, m.u_hi, n_g)
        U = torch.stack([g.reshape(-1) for g in
                         torch.meshgrid(*([gs] * n_ch), indexing="ij")],
                        dim=0)                        # (n_ch, n_g^n_ch)
        us = u_star.reshape(n_ch, -1)[:, flat]

        def H(u, idx=flat):
            """Hamiltonian at the sampled nodes; u broadcastable to
            (n_ch, n_pt, n_u)."""
            ku = m.kappa_u
            if bench == "A2":
                Vx, Vxx = derivs1(V, prob.ha)
                x = a[idx][:, None]
                vx, vxx = Vx[idx][:, None], Vxx[idx][:, None]
                u_p, u_s = u[0], u[1]
                s12 = m.sigma12 + m.g_s12 * u_s
                return ((m.drift_fn(x) + m.g_push * u_p) * vx
                        + 0.5 * (m.sigma1 ** 2 + s12 ** 2) * vxx
                        + bump_cost_derivs(m, x)[0]
                        + ku * (u_p ** 2 + u_s ** 2))
            Va, Vb, Vaa, Vbb, Vab = derivs2(V, prob.ha, prob.hb)
            x = prob.A.reshape(-1)[idx][:, None]
            y = prob.B.reshape(-1)[idx][:, None]
            va, vb = Va.reshape(-1)[idx][:, None], \
                Vb.reshape(-1)[idx][:, None]
            vaa, vbb = Vaa.reshape(-1)[idx][:, None], \
                Vbb.reshape(-1)[idx][:, None]
            vab = Vab.reshape(-1)[idx][:, None]
            if bench == "B2":
                u_p, u_o, u_s = u
                s12 = m.sigma12 + m.g_s12 * u_s
                return ((m.b_amp * m.mu_b * torch.tanh(m.mu_b * x)
                         + m.g_push * u_p) * va
                        + (torch.tanh(m.h1 * x + m.h2 * y)
                           + m.g_obs * u_o) * vb
                        + 0.5 * (m.sigma1 ** 2 + s12 ** 2) * vaa
                        + s12 * m.sigma2 * vab
                        + 0.5 * m.sigma2 ** 2 * vbb
                        + bump_cost_derivs(m, x)[0]
                        + obs_cost_derivs(m, y)[0]
                        + ku * (u_p ** 2 + u_o ** 2 + u_s ** 2))
            if bench == "M2":
                u_r, u_t, u_s = u
                X = torch.stack([x, y], dim=-1)
                b0 = m.drift_fn(X)
                dr, dt_ = m.carousel_push_dirs(X)
                s12 = m.sigma12 + m.g_s12 * u_s
                return ((b0[..., 0] + u_r * dr[..., 0]
                         + u_t * dt_[..., 0]) * va
                        + (b0[..., 1] + u_r * dr[..., 1]
                           + u_t * dt_[..., 1]) * vb
                        + 0.5 * m.sigma1 ** 2 * vaa
                        + 0.5 * (m.sigma1 ** 2 + s12 ** 2) * vbb
                        + carousel_g(m, X)
                        + ku * (u_r ** 2 + u_t ** 2 + u_s ** 2))
            f0 = m.qx * x ** 2 + 2 * m.qxy * x * y + m.qy * y ** 2
            if bench == "G3":
                u_1, u_2, u_3 = u
                s12 = m.sigma12 + m.g_s12 * u_3
                return ((m.theta * x + m.kappa * y
                         + m.g_push * u_1) * va
                        + (m.h1 * x + m.h2 * y + m.g_obs * u_2) * vb
                        + 0.5 * (m.sigma1 ** 2 + s12 ** 2) * vaa
                        + s12 * m.sigma2 * vab
                        + 0.5 * m.sigma2 ** 2 * vbb + f0
                        + ku * (u_1 ** 2 + u_2 ** 2 + u_3 ** 2))
            u_th, u_ka, u_h1, u_h2, u_s = u
            s12 = m.sigma12 + m.g_s12 * u_s
            return (((m.theta + m.g_th * u_th) * x
                     + (m.kappa + m.g_ka * u_ka) * y) * va
                    + ((m.h1 + m.g_h1 * u_h1) * x
                       + (m.h2 + m.g_h2 * u_h2) * y) * vb
                    + 0.5 * (m.sigma1 ** 2 + s12 ** 2) * vaa
                    + s12 * m.sigma2 * vab
                    + 0.5 * m.sigma2 ** 2 * vbb + f0
                    + ku * (u_th ** 2 + u_ka ** 2 + u_h1 ** 2
                            + u_h2 ** 2 + u_s ** 2))

        h_star = H(us[:, :, None])[:, 0]
        ok &= check(f"fo {bench}: rhs == H(u*) - gamma V",
                    float((rhs.reshape(-1)[flat]
                           - (h_star - m.gamma * V.reshape(-1)[flat]))
                          .abs().max()), 1e-10)
        h_grid = H(U[:, None, :]).min(dim=1).values
        ok &= check(f"fo {bench}: H(u*) <= dense control-grid min",
                    float((h_star - h_grid).max().clamp_min(0.0)), 1e-12)
    return ok


def test_fo_policy_interp():
    """FOPolicy interpolation (bilinear in space, linear in time) is exact
    on multilinear fields in 1-d and 2-d, and counts out-of-domain clamps."""
    from dhgm_fo_reference import FOPolicy
    torch.manual_seed(4)
    ok = True
    a = np.linspace(-2.0, 2.0, 21)
    ts = np.linspace(0.0, 1.0, 11)
    # 2-d: two channels, p = c0 + c1 a + c2 b + c3 t (+ c4 a b)
    b = np.linspace(-3.0, 3.0, 31)
    A, B = a[:, None], b[None, :]
    pol = np.stack([np.stack([0.1 + 0.2 * A + 0.3 * B + 0.4 * t
                              + 0.05 * A * B,
                              -0.2 + 0.1 * A - 0.15 * B - 0.1 * t],
                             axis=0) for t in ts])
    ref = {"policy": pol.astype(np.float64), "axis_a_s": a,
           "axis_b_s": b, "ts": ts}
    P = FOPolicy(ref)
    qa = torch.rand(500) * 3.8 - 1.9
    qb = torch.rand(500) * 5.8 - 2.9
    t = 0.437
    out = P(qa, qb, t)
    exact = torch.stack([0.1 + 0.2 * qa + 0.3 * qb + 0.4 * t
                         + 0.05 * qa * qb,
                         -0.2 + 0.1 * qa - 0.15 * qb - 0.1 * t], dim=1)
    ok &= check("fo interp 2-d: multilinear field exact",
                float((out - exact).abs().max()), 1e-12)
    assert P.oob == 0, "in-domain queries must not tally"
    P(torch.tensor([5.0, -5.0]), torch.tensor([0.0, 0.0]), 0.1)
    okk = P.oob == 2
    print(f"[{'ok ' if okk else 'FAIL'}] "
          f"{'fo interp: out-of-domain clamp tally':55s} {P.oob:d}")
    ok &= okk
    # 1-d, single channel
    pol1 = np.stack([(0.3 - 0.2 * a + 0.5 * t)[None] for t in ts])
    P1 = FOPolicy({"policy": pol1, "axis_a_s": a, "axis_b_s": None,
                   "ts": ts})
    out1 = P1(qa, None, 0.81)
    ok &= check("fo interp 1-d: linear field exact",
                float((out1[:, 0] - (0.3 - 0.2 * qa + 0.5 * 0.81))
                      .abs().max()), 1e-12)
    return ok


if __name__ == "__main__":
    ok = True
    ok &= test_regime5_model()
    ok &= test_lift_defaults()
    ok &= test_ode_vs_expm()
    ok &= test_pairings()
    ok &= test_fourier_pairings()
    ok &= test_mixture_hermite_deriv_pairings()
    ok &= test_cdf_pairings()
    ok &= test_moment_pairings()
    ok &= test_gh_af_pairing_accuracy()
    ok &= test_hermite_orthonormality()
    ok &= test_residual_at_truth()
    ok &= test_residual_assembly()
    ok &= test_supervised_ansatz_residual()
    ok &= test_torch_pairings()
    ok &= test_atomic_pairings()
    ok &= test_box_qp()
    ok &= test_box_qp_scaling()
    ok &= test_g2_control_mass_invariance()
    ok &= test_b2_control_hamiltonian_independent()
    ok &= test_bimodal_fields()
    # bistable benchmarks A1/A2
    ok &= test_bump_primitives()
    ok &= test_a2_nested_minimizer()
    ok &= test_a2_sigma2_threading()
    ok &= test_a2_swap_equivariance()
    # carousel benchmarks M1/M2
    ok &= test_carousel_model()
    ok &= test_carousel_sampler()
    ok &= test_carousel_cost_quadratures()
    ok &= test_carousel_pairings()
    ok &= test_m2_hamiltonian()
    ok &= test_unu_engine_shared()
    ok &= test_carousel_residual_plumbing()
    ok &= test_m1_kernel_and_env()
    # chart liftings
    ok &= test_wquant_fields()
    ok &= test_wquant_gaussian_closed_form()
    ok &= test_hell_gaussian_closed_form()
    ok &= test_entropic_gaussian_closed_form()
    ok &= test_chart_frechet_fd()
    ok &= test_chart_euler_identities()
    ok &= test_chart_model_directions()
    ok &= test_chart_torch_parity()
    ok &= test_chart_residual_plumbing()
    ok &= test_chart_residual_assembly()
    ok &= test_chart_residual_at_truth()
    # gaussmom and the homogeneous value head
    ok &= test_gaussmom_closed_form()
    ok &= test_value_net_head()
    ok &= test_gaussmom_features_mpmath()
    ok &= test_gaussmom_frechet_mpmath()
    ok &= test_gaussmom_pairing_keys()
    ok &= test_gaussmom_residual_at_truth()
    ok &= test_gaussmom_legacy_agreement()
    ok &= test_hell_floor_sensitivity()
    ok &= test_entropic_floor_sensitivity()
    ok &= test_g_pairings_independent()
    ok &= test_chart_curvature_stats()
    # G2/G3 reduced FD reference
    ok &= test_gaussian_closure()
    ok &= test_gaussian_closure_g3()
    ok &= test_fd_anchor()
    ok &= test_fd_custom_model()
    ok &= test_fd_observation_noise()
    # fully observed reference
    ok &= test_fo_hamiltonian_argmin()
    ok &= test_fo_policy_interp()
    # B1/A1 kernel reference
    ok &= test_kernel_interp_order()
    # DSGNAR interface
    ok &= test_dsgnar_residual_parity()
    ok &= test_actor_dsgnar_residual()
    ok &= test_actor_box_checkpoint()
    ok &= test_nonhomog_normalisation()
    ok &= test_family_grids()
    ok &= test_r3_pairing_accuracy()
    ok &= test_r3_lmoment_mpmath()
    ok &= test_kernel_field_checks()
    ok &= test_evaluation_measure()
    ok &= test_make_tables_constants()
    if "--smoke" in sys.argv:
        ok &= test_train_smoke()
        ok &= test_actor_dsgnar_train_smoke()
        ok &= test_collocation_records_smoke()
        ok &= test_floor_checkpoint_smoke()
    if "--mc" in sys.argv:
        ok &= test_monte_carlo()
    if "--mc-hp" in sys.argv:
        ok &= test_monte_carlo_hp()
    if not ok:
        print("SOME TESTS FAILED")
    elif SKIPS:
        print(f"ALL RUN TESTS PASSED ({len(SKIPS)} SKIPPED):")
        for s in SKIPS:
            print(f"  [skip] {s}")
    else:
        print("ALL TESTS PASSED")
    sys.exit(0 if ok else 1)
