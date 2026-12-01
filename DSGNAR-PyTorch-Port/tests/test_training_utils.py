import numpy as np
import pytest
import scipy.interpolate

from dsgnar.interpolate import pchip_interpolate
from dsgnar.training import (TargetRatioController, has_passed_minimum,
                             update_weights)


def test_pchip_matches_scipy_on_monotone_data():
    rng = np.random.default_rng(0)
    x = np.sort(rng.uniform(0, 10, 24))
    x += np.arange(24) * 1e-3
    y = np.cumsum(rng.uniform(0.1, 1.0, 24))          # strictly increasing
    xq = np.linspace(x[0], x[-1], 200)
    ours = pchip_interpolate(x, y, xq)
    ref = scipy.interpolate.PchipInterpolator(x, y)(xq)
    assert np.abs(ours - ref).max() < 1e-9 * np.abs(ref).max()


def test_pchip_interpolates_knots_and_stays_in_range():
    x = np.linspace(0, 1, 24)
    y = np.minimum.accumulate(np.clip(np.sin(x * 7) + 0.3, -1, 1))
    xq = np.linspace(0, 1, 500)
    out = pchip_interpolate(x, y, xq)
    knots = pchip_interpolate(x, y, x)
    assert np.abs(knots - y).max() < 1e-12
    # monotone data -> monotone interpolant (Fritsch-Carlson property)
    assert (np.diff(out) <= 1e-12).all()
    assert out.min() >= y.min() - 1e-12 and out.max() <= y.max() + 1e-12


def test_update_weights_normalises_and_pulls_towards_mean():
    w = update_weights([1.0, 1e-6], [1.0, 1.0], alpha=0.05)
    assert abs(sum(w) / len(w) - 1.0) < 1e-12
    assert w[1] > w[0]        # condition with smaller loss gains weight

    # alpha=0 -> no-op (up to normalisation)
    w0 = update_weights([3.0, 0.5], [0.8, 1.2], alpha=0.0)
    assert np.allclose(w0, [0.8, 1.2])


def test_has_passed_minimum():
    down = list(np.logspace(0, -10, 50))
    assert not has_passed_minimum(down, window_size=30)
    vee = list(np.logspace(0, -10, 40)) + list(np.logspace(-10, -6, 35))
    assert has_passed_minimum(vee, window_size=30)
    assert not has_passed_minimum([1.0] * 40, window_size=30)  # flat
    assert not has_passed_minimum([1.0] * 10, window_size=30)  # too short


def test_target_ratio_controller_two_stage():
    ctl = TargetRatioController(0.075, 0.5, window_size=10, grace_period=20)
    lam_path = list(np.logspace(0, -8, 30)) + list(np.logspace(-8, -2, 30))
    targets = [ctl.update(l) for l in lam_path]
    assert targets[0] == 0.075
    assert targets[-1] == 0.5
    switch = targets.index(0.5)
    assert switch > 20                # grace period respected
    assert all(t == 0.5 for t in targets[switch:])   # stays escalated
