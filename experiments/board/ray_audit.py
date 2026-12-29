"""Post-seal optical diagnostics. There is no metric depth or identity label.

Separate same-index normal displacement, same-wire intersections with
the finite scan and physical proximity to the pixels a query could see.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from forge import optical, strip

from . import film, metrics

CLEAR = 8.0


def intersections(p, n, y):
    """Signed scan offsets for crossings with every tracked segment in mm.

    The first axes are tick and ray. The last two enumerate cables and
    segments. Count a shared vertex on the following segment only.
    Collinear segments have no unique intersection and receive no entry.
    """
    a = y[:, None, :, :-1] * 1000.0
    b = np.diff(y, axis=2)[:, None] * 1000.0
    q = p[:, :, None, None] * 1000.0
    u = n[:, :, None, None]
    den = metrics.cross(b, u)
    lam = metrics.cross(q - a, u) / np.where(np.abs(den) > 1.0e-9, den, 1.0)
    dist = ((a - q + lam[..., None] * b) * u).sum(-1)
    valid = (
        (np.abs(den) > 1.0e-9)
        & (lam >= 0.0)
        & ((lam < 1.0) | ((lam <= 1.0) & (np.arange(b.shape[-2]) == b.shape[-2] - 1)))
        & (np.abs(dist) <= 48.0)
    )
    return np.where(valid, dist, np.nan)


def close_uv(uv, landmarks):
    """Compare with the actual 97 rounded sample addresses, not a bounding line."""
    left = uv.min(-2) - CLEAR
    right = uv.max(-2) + CLEAR
    inside = (
        (landmarks[:, None] >= left[:, :, None])
        & (landmarks[:, None] <= right[:, :, None])
    ).all(-1)
    hit = np.zeros_like(inside)
    a, b, c = np.nonzero(inside)
    for first in range(0, len(a), 1024):
        j = slice(first, first + 1024)
        diff = uv[a[j], b[j]] - landmarks[a[j], c[j], None]
        hit[a[j], b[j], c[j]] = np.any(np.square(diff).sum(-1) <= CLEAR**2, axis=1)
    return hit


@dataclass
class Visibility:
    near: np.ndarray
    count: np.ndarray
    nearest: np.ndarray
    closer: np.ndarray
    truncated: np.ndarray
    residual: np.ndarray

    @classmethod
    def compute(cls, x, y, projection, z):
        p, n = (np.stack(a) for a in zip(*(strip.aim(v) for v in x[2:-1]), strict=True))
        offsets = strip.OFFSETS[:, None] * n[:, :, None]
        uv = optical.design(p[:, :, None] + offsets * 0.001) @ projection
        rounded = np.rint(uv)
        clipped = ((rounded < 0) | (rounded >= [film.WIDTH, film.HEIGHT])).any((-1, -2))
        site = y[2:-1, :, strip.TARGETS].reshape(len(p), -1, 2)
        hits = close_uv(rounded, optical.design(site) @ projection)
        shift = uv - uv[:, :, 48:49] - offsets * optical.SCALE
        rms = np.sqrt(np.square(shift).sum(-1).mean(-1))
        grid = intersections(p, n, y[2:-1])
        active = np.arange(12) // 3
        same = grid[:, np.arange(12), active]
        count = np.isfinite(same).sum(-1)
        delta = np.abs(grid - z[2:-1, :, None, None])
        delta = np.where(np.isfinite(delta), delta, np.inf)
        nearest = delta[:, np.arange(12), active].min(-1)
        delta[:, np.arange(12), active] = np.inf
        foreign = delta.min((-1, -2))
        return cls(hits, count, nearest, foreign < nearest, clipped, rms)

    def readings(self, mask, z):
        tried = mask[2:-1]
        received = tried & np.isfinite(z[2:-1])
        good = received & (self.count == 1)
        ambiguous = received & (self.count > 1)
        missing = received & (self.count == 0)
        return {
            "clipped_attempts": int(self.truncated[tried].sum()),
            "near_node_ticks": int((self.near & tried[:, :, None]).any(1).sum()),
            "source_node_ticks": int(len(tried) * self.near.shape[-1]),
            "unique": int(good.sum()),
            "multiple": int(ambiguous.sum()),
            "absent": int(missing.sum()),
            "other_closer": int((received & self.closer).sum()),
            "unique_absolute_sum_mm": float(self.nearest[good].sum()),
            "unique_gross": int((self.nearest[good] > 10.0).sum()),
            "projection_rms_px": float(np.sqrt(np.square(self.residual[tried]).mean()))
            if tried.any()
            else "",
        }

    def remote(self, x, y):
        # Common and conservative. Exclude a landmark from the entire
        # comparison if it could enter any of the 12 strip neighborhoods
        # in any query tick of this recording and initialization.
        eligible = ~self.near.any((0, 1))
        count = int(eligible.sum())
        result = {"remote_points": count, "remote_mm": None, "remote_change_mm": None}
        if not count:
            return result
        d = (x - y)[2:, :, strip.TARGETS].reshape(len(y) - 2, -1, 2)[
            :, eligible
        ] * 1000.0
        if not np.isfinite(x).all() or np.abs(x).max() > 10.0:
            result.update(remote_mm=1000.0, remote_change_mm=1000.0)
        else:
            result.update(
                remote_mm=float(metrics.length(d).mean()),
                remote_change_mm=float(metrics.length(d[4:] - d[:-4]).mean()),
            )
        return result
