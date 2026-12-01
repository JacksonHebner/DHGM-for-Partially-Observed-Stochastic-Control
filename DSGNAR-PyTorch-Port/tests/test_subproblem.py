import numpy as np
import pytest
import torch

from dsgnar.subproblem import solve_secular, step_and_pred, svd_square

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _decaying_matrix(n=400, span=-14, dtype=torch.float64, device="cpu",
                     seed=0):
    """A matrix with an exponentially decaying spectrum (like a sketched
    Gauss-Newton Jacobian late in training)."""
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    A = torch.randn(n, n, dtype=dtype, generator=g)
    Q1, _ = torch.linalg.qr(A)
    B = torch.randn(n, n, dtype=dtype, generator=g)
    Q2, _ = torch.linalg.qr(B)
    s = torch.logspace(0, span, n, dtype=dtype)
    return ((Q1 * s) @ Q2.T).to(device)


def _plain_newton_reference(S2, g, radii, n_iters=200):
    """The JAX reference solver: plain Newton on ‖p(λ)‖ - δ."""
    S2 = S2.double().cpu().numpy()
    g = g.double().cpu().numpy()
    radii = radii.double().cpu().numpy()
    tiny = np.finfo(np.float64).tiny
    lam = np.zeros_like(radii)
    for _ in range(n_iters):
        denom = S2[None, :] + lam[:, None]
        p = g[None, :] / denom
        p_norm = np.linalg.norm(p, axis=1)
        phi = p_norm - radii
        d_phi = -np.sum(p * p / (denom + tiny), axis=1) / (p_norm + tiny)
        lam = np.maximum(lam - phi / (d_phi + tiny), 0.0)
    return lam


@pytest.mark.parametrize("device", DEVICES)
def test_secular_hits_target_radius(device):
    B = _decaying_matrix(device=device)
    U, S, V = svd_square(B, method="svd")
    r = torch.randn(400, dtype=torch.float64, device=device,
                    generator=torch.Generator(device=device).manual_seed(1))
    g = S * (U.T @ r)
    # This spectrum puts ‖p(0)‖ around 2e14, so every radius up to 1e2 is
    # binding; the interior arm is only reached by asking for a radius past
    # it, and without that entry it goes untested altogether.
    gn_norm = torch.linalg.norm(g / (S * S))
    radii = torch.cat([torch.logspace(-6, 2, 24, dtype=torch.float64,
                                      device=device),
                       (2.0 * gn_norm).reshape(1)])
    lam = solve_secular(S * S, g, radii, n_iters=25)

    # check ‖p(λ)‖ == δ wherever λ > 0 (constrained case)
    denom = (S * S).unsqueeze(0) + lam.unsqueeze(1)
    norms = torch.linalg.norm(g.unsqueeze(0) / denom, dim=1)
    active = lam > 0
    assert int(active.sum()) == 24
    rel = ((norms - radii).abs() / radii)[active]
    assert rel.max().item() < 1e-10

    # interior case: λ stays at exactly 0 when the GN step is inside the
    # radius, so the step is the unregularised one, not a shrunk copy of it
    inside = ~active
    assert inside.any()
    assert (lam[inside] == 0.0).all()
    assert torch.allclose(norms[inside], gn_norm, rtol=1e-12)
    assert (radii[inside] >= gn_norm * (1 - 1e-12)).all()


@pytest.mark.parametrize("device", DEVICES)
def test_secular_matches_plain_newton(device):
    """The reciprocal-Newton deviation must agree with the JAX solver."""
    B = _decaying_matrix(device=device, seed=3)
    U, S, V = svd_square(B, method="svd")
    r = torch.randn(400, dtype=torch.float64, device=device,
                    generator=torch.Generator(device=device).manual_seed(2))
    g = S * (U.T @ r)
    radii = torch.logspace(-8, 2, 24, dtype=torch.float64, device=device)

    lam = solve_secular(S * S, g, radii, n_iters=25).cpu().numpy()
    ref = _plain_newton_reference(S * S, g, radii)
    denom = np.maximum(ref, 1e-300)
    rel = np.abs(lam - ref) / np.maximum(denom, np.abs(lam))
    rel[(ref == 0) & (lam == 0)] = 0.0
    assert rel.max() < 1e-8


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("span", [-8, -14, -18])
def test_eigh_svd_gives_same_steps(device, span):
    """The Jordan–Wielandt eigh factorisation must match a reference SVD.

    The LM step is a function of B alone, so factorisations agree — up to the
    intrinsic noise floor: below λ ≈ (eps·σ_max)², steps of *any* two
    backward-stable SVDs (e.g. LAPACK gesdd vs gesvd) legitimately diverge in
    the near-null directions.  We therefore assert tight agreement for λ above
    that floor, and radius-matched agreement of the algorithm-facing
    quantities (λ(δ), ‖p‖, predicted reduction) everywhere.
    """
    B = _decaying_matrix(device=device, span=span, seed=4)
    r = torch.randn(400, dtype=torch.float64, device=device,
                    generator=torch.Generator(device=device).manual_seed(5))

    def factor(method):
        U, S, V = svd_square(B, method=method)
        return S, S * (U.T @ r), V

    S_e, g_e, V_e = factor("eigh")
    S_s, g_s, V_s = factor("svd")

    # (1) fixed-λ step agreement above the factorisation noise floor
    lams = torch.tensor([1e-14, 1e-10, 1e-6, 1e-2, 1e2],
                        dtype=torch.float64, device=device)
    st_e, pred_e = step_and_pred(S_e, g_e, V_e, lams)
    st_s, pred_s = step_and_pred(S_s, g_s, V_s, lams)
    for k in range(len(lams)):
        rel = ((st_e[k] - st_s[k]).norm() / (st_s[k].norm() + 1e-300)).item()
        assert rel < 1e-6, (k, lams[k].item(), rel)

    # (2) radius-matched: the quantities the optimiser consumes
    for delta in (1e-6, 1e-2, 1e2, 1e6):
        d_t = torch.tensor([delta], dtype=torch.float64, device=device)
        out = []
        for S, g, V in ((S_e, g_e, V_e), (S_s, g_s, V_s)):
            lam = solve_secular(S * S, g, d_t, 30)
            st, pred = step_and_pred(S, g, V, lam)
            out.append((lam.item(), st[0].norm().item(), pred.item()))
        (l1, n1, p1), (l2, n2, p2) = out
        gn_norm = (g_s / (S_s * S_s + 1e-300)).norm().item()
        if delta < gn_norm:               # constrained case: λ > 0
            assert abs(l1 - l2) / max(l1, l2, 1e-300) < 1e-6
            assert abs(n1 - delta) / delta < 1e-8
            assert abs(n2 - delta) / delta < 1e-8
        assert abs(p1 - p2) / max(abs(p2), 1e-300) < 1e-6


@pytest.mark.parametrize("device", DEVICES)
def test_pred_formula(device):
    """Predicted reduction must equal ½(‖r̃‖² - ‖r̃ + B p‖²) computed directly."""
    B = _decaying_matrix(n=100, span=-6, device=device, seed=6)
    r = torch.randn(100, dtype=torch.float64, device=device,
                    generator=torch.Generator(device=device).manual_seed(7))
    U, S, V = svd_square(B, method="svd")
    g = S * (U.T @ r)
    lams = torch.logspace(-8, 2, 6, dtype=torch.float64, device=device)
    steps, preds = step_and_pred(S, g, V, lams)
    for k in range(len(lams)):
        p = steps[k]
        # pred is the decrease of the *unregularised* quadratic model
        # m(p) = ½‖r̃ + Bp‖² at the λ-regularised minimiser.
        direct = 0.5 * (r @ r - (r + B @ p) @ (r + B @ p))
        assert torch.allclose(preds[k], direct, rtol=1e-9), (k, preds[k], direct)


@pytest.mark.parametrize("device", DEVICES)
def test_secular_survives_nonzero_g_at_zero_sigma(device):
    """``g_j != 0`` where ``S²_j == 0`` must give a finite, correct λ.

    ``svd_square`` happens to return ``g_j = σ_j·(Uᵀr̃)_j``, which is exactly
    zero wherever σ_j is, so the shipped caller never presents this pair.
    That is an invariant of one factorisation route, not of the secular
    equation: any route that supplies ``g`` some other way (the normal-
    equations route, or a truncated factorisation that lumps its discarded
    tail into a single ``S² = 0`` mode) presents it immediately.  It used to
    return NaN for every radius, which ``step_and_pred`` then turned into an
    all-zero step — a silent, total failure that reads as bad mathematics
    rather than as overflow.
    """
    S2 = torch.tensor([4.0, 1.0, 0.0, 0.0], dtype=torch.float64, device=device)
    g = torch.tensor([1.0, 0.5, 0.3, 0.2], dtype=torch.float64, device=device)
    # spans 11 orders: the small radii are where the overflow used to bite
    radii = torch.logspace(-8, 3, 12, dtype=torch.float64, device=device)
    lam = solve_secular(S2, g, radii)
    assert torch.isfinite(lam).all(), lam
    assert (lam >= 0).all()
    # each λ must actually solve ‖p(λ)‖ = δ
    for i, d in enumerate(radii):
        nrm = torch.sqrt((g * g / (S2 + lam[i]) ** 2).sum())
        assert abs(float(nrm) - float(d)) / float(d) < 1e-10, (i, nrm, d)


@pytest.mark.parametrize("device", DEVICES)
def test_secular_bit_identical_on_svd_square_inputs(device):
    """The overflow floor must never bite on a real spectrum.

    It is derived from the data, and sits ~80 orders of magnitude below
    anything ``svd_square`` produces, so every result the shipped caller can
    obtain has to be bit-for-bit what it was before the floor existed.
    """
    def unfloored(S2, g, radii, n_iters=25):
        tiny = torch.finfo(g.dtype).tiny
        g2 = (g * g).unsqueeze(0)
        lam = torch.zeros_like(radii)
        for _ in range(n_iters):
            denom = S2.unsqueeze(0) + lam.unsqueeze(1)
            inv2 = g2 / (denom * denom + tiny)
            norm2 = inv2.sum(dim=1)
            norm = torch.sqrt(norm2 + tiny)
            dsum = (inv2 / (denom + tiny)).sum(dim=1)
            step = (1.0 / norm - 1.0 / radii) * norm2 * norm / (dsum + tiny)
            lam = (lam - step).clamp_min(0.0)
        return lam

    gen = torch.Generator(device=device).manual_seed(0)
    for n, span in ((2000, 24), (500, 12)):
        sig = torch.logspace(0, -span / 2, n, dtype=torch.float64,
                             device=device)
        sig[-25:] = 0.0                      # exact zeros, as eigh clamps to
        g = sig * torch.randn(n, dtype=torch.float64, device=device,
                              generator=gen)
        radii = torch.logspace(-8, 2, 24, dtype=torch.float64, device=device)
        assert torch.equal(solve_secular(sig * sig, g, radii),
                           unfloored(sig * sig, g, radii))
