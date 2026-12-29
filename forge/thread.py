"""First-frame trace without a shape library. Coordinates are image pixels."""

from __future__ import annotations

import ctypes
from functools import lru_cache

import numpy as np

from .sources import ROOT
from .world import checked


@lru_cache(maxsize=1)
def engine():
    file = ctypes.CDLL(str(ROOT / "build/trace.so"))
    vec = np.ctypeslib.ndpointer(np.float64, flags=("ALIGNED", "C_CONTIGUOUS"))
    mask = np.ctypeslib.ndpointer(np.uint8, flags=("ALIGNED", "C_CONTIGUOUS"))
    f = file.rf_trace
    f.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        mask,
        ctypes.c_int,
        vec,
        vec,
        *[ctypes.c_int] * 3,
        vec,
        vec,
        vec,
        ctypes.c_void_p,
    ]
    f.restype = ctypes.c_int
    return f, file.rf_trace_bytes()


def trace(
    frame,
    ends,
    *,
    waypoint=None,
    previous=None,
    aspect=1.0,
    level=165.0,
    pins=None,
    cover=0.0,
    light=False,
    bending=0.20,
):
    if frame.ndim != 2 or frame.dtype != np.uint8:
        raise ValueError("Need one grayscale image")
    a, b = engine()
    workspace = np.empty((b + 7) // 8, dtype=np.uint64)
    start = checked(ends, (2, 2), "pin pixels")
    xy = (
        start
        if waypoint is None
        else np.vstack([start, checked(waypoint, (2,), "point")])
    )
    p = (
        np.empty((0, 2))
        if pins is None
        else checked(pins, (len(pins), 2), "occluded pins")
    )
    old = np.empty(0) if previous is None else checked(previous, (16, 2), "route")
    out = np.empty(35)
    v = checked((aspect, level, cover, bending), (4,), "contrast and bend")
    rc = a(
        frame.shape[1],
        frame.shape[0],
        np.ascontiguousarray(frame),
        len(p),
        p,
        xy,
        int(light),
        int(waypoint is not None),
        int(previous is not None),
        old,
        v,
        out,
        workspace.ctypes.data,
    )
    if rc:
        raise ValueError(f"Check socket separation, coordinates and camera ({rc})")
    return out[:32].reshape(16, 2), out[32:]
