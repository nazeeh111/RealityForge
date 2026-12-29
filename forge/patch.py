"""Small-motion endpoint tracking for two hand-picked image features."""

import ctypes
from functools import lru_cache

import numpy as np

from .sources import ROOT


@lru_cache(maxsize=1)
def engine():
    a = ctypes.CDLL(str(ROOT / "build/patch.so")).rf_patch
    pic = np.ctypeslib.ndpointer(np.uint8, flags=("ALIGNED", "C_CONTIGUOUS"))
    vec = np.ctypeslib.ndpointer(np.float64, flags=("ALIGNED", "C_CONTIGUOUS"))
    a.argtypes = [ctypes.c_int, ctypes.c_int, pic, pic, ctypes.c_int, vec, vec]
    a.restype = ctypes.c_int
    return a


def track(previous, current, points, velocity=None, *, radius=None, search=None):
    """Return evidence rows. A nonzero last column requires human review."""
    if (
        previous.shape != current.shape
        or current.ndim != 2
        or previous.dtype != np.uint8
        or current.dtype != np.uint8
    ):
        raise ValueError("Use two matching monochrome frames")
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) > 16:
        raise ValueError("Use up to sixteen pixel locations")
    h, w = current.shape
    scale = max(h, w)
    r = radius if radius is not None else min(48.0, max(8.0, scale * 0.026))
    s = search if search is not None else min(140.0, max(28.0, scale * 0.081))
    estimate = points if velocity is None else points + 0.65 * np.asarray(velocity)
    x = np.column_stack(
        [
            points,
            np.clip(estimate, 0, [w - 1, h - 1]),
            np.full((len(points), 2), [r, s]),
        ]
    )
    output = np.empty((len(points), 7))
    code = engine()(
        w,
        h,
        np.ascontiguousarray(previous),
        np.ascontiguousarray(current),
        len(points),
        np.ascontiguousarray(x),
        output,
    )
    if code:
        raise ValueError("Check image size, points and search windows")
    return output
