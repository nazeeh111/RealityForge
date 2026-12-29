"""Reference for a planar, inextensible, naturally straight pinned elastica.

Integrate the half-period in amplitude, not simulated time. No rod solver
or simulated coordinates enter the reference. See docs/elastica.md.
"""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=4)
def nodes(order):
    u, w = np.polynomial.legendre.leggauss(order)
    return (u + 1) * 0.5, w * 0.5


def integrals(k, stop, order=48):
    """Arc-length parameter and x coordinate before normalization."""
    v, w = nodes(order)
    a = np.asarray(stop)[..., None] * v
    m = (np.asarray(k)[..., None] * np.cos(a)) ** 2
    b = w * np.asarray(stop)[..., None] / np.sqrt(1.0 - m)
    return b.sum(-1), (b * (1 - 2 * m)).sum(-1)


def half_wave(ratios, arcs, order=48):
    """Coordinates per unit length in the chord frame, on one of two sides."""
    r = np.asarray(ratios, float)
    s = np.asarray(arcs, float)
    if (
        r.ndim != 1
        or s.ndim != 1
        or not np.isfinite(r).all()
        or not np.isfinite(s).all()
        or not (np.all((r >= 0.38) & (r <= 1.0)) and np.all((s >= 0.0) & (s <= 1.0)))
    ):
        raise ValueError(
            "Use finite end distances between .38 and 1, and normalized arc lengths"
        )
    lo = np.zeros_like(r)
    hi = lo + 0.85
    for _ in range(53):
        k = (lo + hi) * 0.5
        length, distance = integrals(k, np.pi, order)
        keep = distance > r * length
        lo = np.where(keep, k, lo)
        hi = np.where(keep, hi, k)
    k = np.where(r == 1.0, 0.0, (lo + hi) * 0.5)
    length, distance = integrals(k, np.pi, order)
    if not np.allclose(distance / length, r, atol=5.0e-12, rtol=0):
        raise ArithmeticError("Reference endpoint did not close")
    a = np.broadcast_to(np.pi * s, (len(r), len(s))).copy()
    for _ in range(9):
        at, _ = integrals(k[:, None], a, order)
        a -= (at - length[:, None] * s) * np.sqrt(1.0 - (k[:, None] * np.cos(a)) ** 2)
    at, x = integrals(k[:, None], a, order)
    if not np.allclose(at / length[:, None], s[None], atol=1.0e-11, rtol=0):
        raise ArithmeticError("Arc parameter did not converge")
    y = 2 * k[:, None] * np.sin(a)
    return np.stack([x, y], axis=-1) / length[:, None, None]


def cosine(ratios, segments):
    """A one-mode inextensible tangent-angle control with exact endpoint fit."""
    a = np.cos((np.arange(segments) + 0.5) * np.pi / segments)
    lo = np.zeros_like(ratios)
    hi = lo + 2.0
    for _ in range(48):
        u = (lo + hi) / 2
        valid = np.cos(u[:, None] * a).mean(1) > ratios
        lo = np.where(valid, u, lo)
        hi = np.where(valid, hi, u)
    theta = ((lo + hi) / 2)[:, None] * a
    span = np.stack([np.cos(theta), np.sin(theta)], axis=-1) / segments
    return np.cumsum(np.pad(span, ((0, 0), (1, 0), (0, 0))), axis=1)
