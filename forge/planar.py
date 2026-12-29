"""In-plane rods. The solver accepts two shapes and fixture histories only."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .sources import ROOT
from .world import checked


@dataclass(frozen=True)
class Law:
    stretch: float = 200.0
    hub: float = 2.0
    plug: float = 2.0
    drag: float = 0.01
    rounding: float = 0.04
    memory: float = 0.25
    hold: float = 1.0
    step: float = 0.45
    law: str = "slide"
    iterations: int = 8

    def row(self):
        vals = (
            self.stretch,
            self.hub,
            self.plug,
            self.drag,
            self.rounding,
            self.memory,
            self.hold,
            self.step,
        )
        if (
            not 0.0 < self.stretch < 1.0e8
            or min(self.hub, self.plug, self.drag) < 0
            or self.rounding <= 0.0
            or not 0 <= self.memory <= 1.5
            or not 0 <= self.hold <= 1.0
            or not 0 < self.step <= 1.5
            or self.law not in ("viscous", "slide", "slider")
            or type(self.iterations) is not int
            or not 0 <= self.iterations <= 60
        ):
            raise ValueError("Invalid planar law")
        return checked(vals, (8,), "parameters")


@dataclass
class Trial:
    start: np.ndarray
    ends: np.ndarray
    angle: np.ndarray
    dt: float = 0.25

    def __post_init__(self):
        t, c, _, _ = np.shape(self.ends)
        n = self.start.shape[-2]
        if not (
            3 <= t <= 3000 and 1 <= c <= 32 and 4 <= n <= 41 and 0 < self.dt <= 1.0
        ):
            raise ValueError("Invalid clock or topology")
        self.start = checked(self.start, (2, c, n, 2), "initial shapes")
        self.ends = checked(self.ends, (t, c, 2, 2), "endpoint positions")
        self.angle = checked(self.angle, (t, c, 2), "socket rotations")
        if not np.allclose(
            self.start[:, :, [0, -1]], self.ends[:2], rtol=0, atol=1.0e-10
        ):
            raise ValueError("Endpoint start positions differ")
        if np.any(np.abs(self.angle[1]) > 1e-10):
            raise ValueError("Use turns relative to sample one")

    @classmethod
    def measured(cls, y, angle=None, dt=0.25):
        c = y.shape[1]
        return cls(
            y[:2].copy(),
            y[:, :, [0, -1]].copy(),
            np.zeros((len(y), c, 2)) if angle is None else angle,
            dt,
        )


@lru_cache(maxsize=1)
def native():
    f = ctypes.CDLL(str(ROOT / "build/planar.so")).rf_planar
    arr = np.ctypeslib.ndpointer(np.float64, flags=("ALIGNED", "C_CONTIGUOUS"))
    f.argtypes = [ctypes.c_int] * 5 + [arr] * 5
    f.restype = ctypes.c_int
    return f


DEFAULT = Law()


def solve(t, law=DEFAULT):
    frames, c = t.ends.shape[:2]
    n = t.start.shape[2]
    records = [law] * c if isinstance(law, Law) else list(law)
    if len(records) != c or any(
        q.law != records[0].law or q.iterations != records[0].iterations
        for q in records
    ):
        raise ValueError(
            "Specify one configuration per curve with common solver and budget"
        )
    opt = np.stack([p.row() for p in records])
    xd = np.concatenate([t.ends.reshape(frames, c, 4), t.angle], axis=2)
    y = np.empty((frames, c, n, 2))
    stats = np.empty((frames, c, 6))
    rc = native()(
        frames,
        n,
        c,
        records[0].iterations,
        ("viscous", "slide", "slider").index(records[0].law),
        t.start,
        xd,
        opt,
        y,
        stats,
    )
    if rc or not np.isfinite(y).all() or not np.isfinite(stats).all():
        raise ValueError(f"Rejected planar problem ({rc})")
    if np.max(stats[:, :, 1] - stats[:, :, 0]) > 1.0e-10:
        raise ArithmeticError("Objective increase")
    return y, stats
