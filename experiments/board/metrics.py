"""Physical proxies in the recorded plane. No 3D contact labels are assumed."""

from __future__ import annotations

import ctypes
import itertools
from functools import lru_cache

import numpy as np

from forge.sources import ROOT

PAIRS = tuple(itertools.combinations(range(4), 2))
LIMIT = 20.0


def length(v):
    return np.sqrt(np.square(v).sum(-1))


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def approach(a, b):
    """Exact closest distance of two planar polylines, vectorized over ticks."""

    def vertex_distance(p, q, d):
        z = p - q
        h = (z * d).sum(-1) / np.maximum(1.0e-14, (d * d).sum(-1))
        return length(z - np.clip(h, 0.0, 1.0)[..., None] * d)

    p = a[:, :-1, None]
    u = a[:, 1:, None] - p
    q = b[:, None, :-1]
    v = b[:, None, 1:] - q
    norm = cross(u, v)
    h = cross(q - p, v)
    k = cross(q - p, u)
    event = (
        (norm != 0)
        & (h * norm >= 0)
        & (k * norm >= 0)
        & ((h - norm) * norm <= 0)
        & ((k - norm) * norm <= 0)
    )
    distance = np.minimum.reduce(
        [
            vertex_distance(p, q, v),
            vertex_distance(p + u, q, v),
            vertex_distance(q, p, u),
            vertex_distance(q + v, p, u),
        ]
    )
    return np.where(event, 0.0, distance).min((1, 2))


def reference(x):
    # Use only segments with both vertices in 2..13. A zero distance is a
    # planar intersection, including tangency to floating-point tolerance.
    z = x[2:, :, 2:14] * 1000.0
    return np.stack([approach(z[:, i], z[:, j]) for i, j in PAIRS], axis=1)


@lru_cache(maxsize=1)
def native():
    f = ctypes.CDLL(str(ROOT / "build/separation.so")).rf_separation
    ptr = np.ctypeslib.ndpointer(np.float64, flags=("ALIGNED", "C_CONTIGUOUS"))
    f.argtypes = [ctypes.c_int, ptr, ptr]
    f.restype = ctypes.c_int
    return f


def proximity(x):
    if x.ndim != 4 or x.shape[1:] != (4, 16, 2) or len(x) < 3:
        raise ValueError("Expected four planar polylines with 16 points")
    z = np.empty((len(x) - 2, 6))
    arr = np.ascontiguousarray(x[2:], dtype=np.float64)
    if native()(len(z), arr, z):
        raise ValueError("Unsupported proximity query")
    return z


def before(y):
    return {
        "pairs": proximity(y),
        "edges": np.diff(y[2:] * 1000.0, axis=2),
        "shape": y.shape,
    }


def evaluate(x, y, known):
    if x.shape != known["shape"]:
        raise ValueError("Missing forecast")
    # Keep divergent submissions. A failed take costs 1 metre and loses
    # every per-frame decision. Preserve the reference event counts.
    failure = bool(not np.isfinite(x).all() or np.abs(x).max() > 10.0)
    target = known["pairs"] <= 1.0e-7
    count = int(target.size)
    near = known["pairs"] <= 10.0
    if failure:
        return {
            "failed": 1,
            "mm": 1000.0,
            "core_mm": 1000.0,
            "tail_mm": 1000.0,
            "last_mm": 1000.0,
            "p95_mm": 1000.0,
            "peak_mm": 1000.0,
            "delta_mm": 1000.0,
            "edge_mm": 1000.0,
            "angle_deg": 180.0,
            "spread_mm": 1000.0,
            "max_gain": 1000.0,
            "pair_mm": 1000.0,
            "pair_regret_mm": 1000.0,
            "gap_error": 1.0,
            "miss": 1.0,
            "cross_error": 1.0,
            "tp": 0,
            "fp": int((~target).sum()),
            "fn": int(target.sum()),
            "tn": 0,
            "near_tp": 0,
            "near_fp": int((~near).sum()),
            "near_fn": int(near.sum()),
            "near_tn": 0,
            **{f"wire{i}_mm": 1000.0 for i in range(4)},
        }
    error = (x[2:, :, 1:-1] - y[2:, :, 1:-1]) * 1000.0
    gaps = length(error)
    d = np.diff(x[2:] * 1000.0, axis=2)
    r = known["edges"]
    direction = np.arctan2(np.abs(cross(d, r)), (d * r).sum(-1))
    direction = np.where(length(d) < 1.0e-7, np.pi, direction)
    p = proximity(x)
    q = known["pairs"]
    closest = p.argmin(1)
    chosen = q[np.arange(len(q)), closest]
    mark = p <= 1.0e-7
    tp = int((target & mark).sum())
    fp = int((~target & mark).sum())
    fn = int((target & ~mark).sum())
    # A view centered on each predicted midpoint in turn would miss it
    # at more than 20 mm from the center. No reading feeds back.
    return {
        "failed": 0,
        "mm": float(gaps.mean()),
        "core_mm": float(gaps[:, :, 1:-1].mean()),
        "tail_mm": float(gaps[len(gaps) * 3 // 4 :].mean()),
        "last_mm": float(gaps[-1].mean()),
        "p95_mm": float(np.quantile(gaps, 0.95)),
        "peak_mm": float(gaps.max()),
        "delta_mm": float(length(error[4:] - error[:-4]).mean()),
        "edge_mm": float(length(d - r).mean()),
        "angle_deg": float(np.rad2deg(direction.mean())),
        "spread_mm": float(np.abs(length(d) - length(r)).mean()),
        "max_gain": float(
            (
                length(d) / np.maximum(0.001, length(np.diff(x[1] * 1000.0, axis=1)))
            ).max()
        ),
        "pair_mm": float(np.abs(q - p).mean()),
        "pair_regret_mm": float((chosen - q.min(1)).mean()),
        "gap_error": float(((p <= 10.0) != (q <= 10.0)).mean()),
        "miss": float((gaps[:, :, 7] > LIMIT).mean()),
        "cross_error": (fp + fn) / count,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": count - tp - fp - fn,
        "near_tp": int((near & (p <= 10.0)).sum()),
        "near_fp": int((~near & (p <= 10.0)).sum()),
        "near_fn": int((near & (p > 10.0)).sum()),
        "near_tn": int((~near & (p > 10.0)).sum()),
        **{f"wire{i}_mm": float(gaps[:, i].mean()) for i in range(4)},
    }


def location(x, y, remove):
    keep = np.ones((4, 16), bool)
    keep[:, [0, -1]] = False
    for i, j in remove:
        keep[i, j] = False
    if not np.isfinite(x).all() or np.abs(x).max() > 10.0:
        return {
            "start_failed": 1,
            "start_mm": 1000.0,
            "visible_mm": 1000.0,
            "start_peak_mm": 1000.0,
        }
    e = length(1000 * (x - y))
    return {
        "start_failed": 0,
        "start_mm": float(e[:, 1:-1].mean()),
        "visible_mm": float(e[keep].mean()),
        "start_peak_mm": float(e[:, 1:-1].max()),
    }
