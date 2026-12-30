"""Exposure-relative ridge evidence for a single frame, no training required."""

from __future__ import annotations

import ctypes
from functools import lru_cache

import numpy as np

from .sources import ROOT


@lru_cache(maxsize=1)
def native():
    f = ctypes.CDLL(str(ROOT / "build/contrast.so")).rf_contrast
    image = np.ctypeslib.ndpointer(np.uint8, flags=("C_CONTIGUOUS", "ALIGNED"), ndim=2)
    f.argtypes = [ctypes.c_int] * 4 + [image, image]
    f.restype = ctypes.c_int
    return f


def ridges(frame, *, gap=6, light=False):
    """Dark response image for a thin cable of either polarity."""
    a = np.ascontiguousarray(frame)
    if (
        a.dtype != np.uint8
        or a.ndim != 2
        or not all(32 <= s <= 4096 for s in a.shape)
        or type(gap) is not int
        or not 1 <= gap <= 15
        or type(light) is not bool
    ):
        raise ValueError("Use a single grayscale frame, a pixel gap and a polarity")
    h, w = a.shape
    out = np.empty_like(a)
    if native()(w, h, gap, int(light), a, out):
        raise ValueError("Invalid ridge operation")
    return out
