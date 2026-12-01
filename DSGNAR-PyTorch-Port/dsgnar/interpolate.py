"""Monotone piecewise-cubic (PCHIP, Fritsch–Carlson) interpolation.

Mirrors the JAX reference implementation exactly (including its boundary
formula and tiny-guards) so that step selection is bit-for-bit comparable.
Runs on the CPU with numpy: the inputs are a couple of dozen scalars per
optimiser iteration, far below GPU dispatch granularity.
"""

from __future__ import annotations

import numpy as np

__all__ = ["pchip_interpolate"]


def pchip_interpolate(x: np.ndarray, y: np.ndarray, xq: np.ndarray
                      ) -> np.ndarray:
    """Evaluate the Fritsch–Carlson monotone cubic through ``(x, y)`` at ``xq``.

    ``x`` must be strictly increasing with at least 3 points.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xq = np.asarray(xq, dtype=np.float64)
    tiny = np.finfo(np.float64).tiny

    hk = x[1:] - x[:-1]
    dk = (y[1:] - y[:-1]) / (hk + tiny)

    # Interior slopes: weighted harmonic mean where the data is monotone.
    d1, d2 = dk[:-1], dk[1:]
    h1, h2 = hk[:-1], hk[1:]
    w1 = 2.0 * h2 + h1
    w2 = h2 + 2.0 * h1
    mono = (np.sign(d1) * np.sign(d2)) > 0
    val = (w1 + w2) / (w1 / (d1 + tiny) + w2 / (d2 + tiny))
    d_mid = np.where(mono, val, 0.0)

    def boundary(d_e, d_n, h_e, h_n):
        v = ((2.0 * h_e + h_n) * d_e - h_e * d_n) / (h_e + h_n)
        return v if np.sign(v) == np.sign(d_e) else 0.0

    m_s = boundary(dk[0], dk[1], hk[0], hk[1])
    m_e = boundary(dk[-1], dk[-2], hk[-1], hk[-2])
    derivs = np.concatenate([[m_s], d_mid, [m_e]])

    idx = np.clip(np.searchsorted(x, xq) - 1, 0, x.shape[0] - 2)
    h = x[idx + 1] - x[idx]
    t = (xq - x[idx]) / (h + tiny)
    t2, t3 = t * t, t * t * t
    y0, y1 = y[idx], y[idx + 1]
    m0, m1 = derivs[idx], derivs[idx + 1]

    return ((2 * t3 - 3 * t2 + 1) * y0 + (t3 - 2 * t2 + t) * h * m0
            + (-2 * t3 + 3 * t2) * y1 + (t3 - t2) * h * m1)
