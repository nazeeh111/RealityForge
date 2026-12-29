"""Check for a negative second variation at a planar equilibrium candidate.

This is a separate diagnostic and conditional solver. It does not change
the planar benchmark, enforce contact, or certify global stability.
"""

from __future__ import annotations

import ctypes
from functools import lru_cache

import numpy as np

from . import lead, table
from .planar import Trial
from .sources import ROOT

FORMAT = "rf-planar/2"
OUTPUTS = (
    "base",
    "positive",
    "negative",
    "curvature",
    "residual",
    "separation_mm",
    "status",
    "side",
    "node",
)
DRAG = ("viscous", "slide", "slider")


@lru_cache(maxsize=1)
def engine():
    dll = ctypes.CDLL(str(ROOT / "build/buckle.so"))
    positions = np.ctypeslib.ndpointer(np.float64, flags=("ALIGNED", "C_CONTIGUOUS"))
    sides = np.ctypeslib.ndpointer(np.int32, flags=("ALIGNED", "C_CONTIGUOUS"))
    f = dll.rf_buckle
    f.argtypes = [ctypes.c_int] * 5 + [positions] * 5 + [sides, positions]
    f.restype = ctypes.c_int
    g = dll.rf_variation
    g.argtypes = [ctypes.c_int] * 2 + [positions] * 7
    g.restype = ctypes.c_int
    return f, g


def choices(values, n):
    if (
        not isinstance(values, (tuple, list))
        or len(values) != n
        or any(type(x) is not int or x not in (-1, 0, 1) for x in values)
    ):
        raise ValueError("Give each cable a side of -1, 0 or 1")
    return np.array(values, dtype=np.int32)


def rollout(t, law=lead.BASE, sides=None):
    """0 audits the existing model, +1 and -1 allow opposing descent."""
    f, _ = engine()
    ticks, cables = t.ends.shape[:2]
    points = t.start.shape[2]
    if not law.iterations:
        raise ValueError("Buckling checks require a positive iteration budget")
    opt = np.tile(law.row(), (cables, 1))
    commands = np.concatenate((t.ends.reshape(ticks, cables, 4), t.angle), axis=2)
    x = np.empty((ticks, cables, points, 2))
    stats = np.empty((ticks, cables, 6))
    diagnostics = np.empty((ticks, cables, len(OUTPUTS)))
    mode = choices([0] * cables if sides is None else sides, cables)
    code = f(
        ticks,
        points,
        cables,
        law.iterations,
        DRAG.index(law.law),
        t.start,
        commands,
        opt,
        x,
        stats,
        mode,
        diagnostics,
    )
    if code or not all(np.isfinite(y).all() for y in (x, stats, diagnostics)):
        raise ValueError(f"Cannot test this rod ({code})")
    if np.any(stats[:, :, 1] > stats[:, :, 0] + 1.0e-9):
        raise ArithmeticError("Endpoint work step increased the objective")
    return x, stats, {name: diagnostics[:, :, i] for i, name in enumerate(OUTPUTS)}


def variation(start, previous, anchor, d, law, theta):
    """Return energy, gradient, Hessian and signed curvature for validation."""
    _, f = engine()
    n = len(theta)
    values = [start, previous, anchor, d, law.row(), theta]
    arrays = [np.ascontiguousarray(v, dtype=np.float64) for v in values]
    if (
        not 3 <= n <= 40
        or [z.shape for z in arrays] != [(n + 1, 2)] * 3 + [(6,), (8,), (n,)]
        or not all(np.isfinite(z).all() for z in arrays)
    ):
        raise ValueError("Invalid shape for second variation")
    out = np.empty(n * n + n + 2)
    code = f(n + 1, DRAG.index(law.law), *arrays, out)
    if code:
        raise ValueError(
            "Undefined angular or slider derivative"
            if code == 9
            else "Invalid rod inputs"
        )
    return out[0], out[1 : n + 1], out[1 + n : -1].reshape(n, n), out[-1]


def document(t, law, sides):
    values = choices(sides, t.ends.shape[1])
    if not law.iterations:
        raise ValueError("Increase planar iteration count")
    return {**table.program(t, law), "format": FORMAT, "branch": values.tolist()}


def parse(doc):
    if not isinstance(doc, dict) or doc.get("format") != FORMAT or "branch" not in doc:
        raise ValueError("Use a planar/2 model and its per-lead branch choices")
    source = {k: v for k, v in doc.items() if k != "branch"}
    source["format"] = table.PROGRAM
    t, law = table.parse(source)
    return t, law, choices(doc["branch"], t.ends.shape[1]).tolist()


def compression():
    """A symmetric end shortening with a distinct mirrored response."""
    x = np.zeros((1, 16, 2))
    x[0, :, 0] = np.arange(16) * 0.04
    count = 62
    u = np.broadcast_to(x[:, [0, -1]], (count, 1, 2, 2)).copy()
    a = np.clip((np.arange(count) - 4) / 22.0, 0.0, 1.0)
    b = np.clip((np.arange(count) - 38) / 22.0, 0.0, 1.0)
    s = 0.12 * (a * a * (3.0 - 2.0 * a) - b * b * (3.0 - 2.0 * b))
    u[:, 0, 1, 0] -= s
    return Trial(np.stack([x, x]), u, np.zeros((count, 1, 2)))
