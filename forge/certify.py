"""Worst-case improvement of a reset-and-choose policy over a fixed move.

This is a conditional bound, not an estimate of the accuracy of the models.
The application documents the required uncertainty set.
"""

from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np

from .planning import valid


@lru_cache(maxsize=1)
def library():
    d = ctypes.CDLL(str(Path(__file__).resolve().parents[1] / "build/probe.so"))
    a = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    d.rf_protect.argtypes = [ctypes.c_int] * 3 + [ctypes.c_double] * 4 + [a] * 4
    d.rf_protect.restype = ctypes.c_int
    return d


def compare(
    weights, costs, coordinates, noise=6.0, bias=12.0, error=4.0, contamination=0.1
):
    w, c = valid(weights, costs)
    x = np.ascontiguousarray(coordinates, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(w) or len(x) > 50000:
        raise ValueError("One reading per world per coordinate")
    out = np.zeros(6)
    code = library().rf_protect(
        len(w), len(c), len(x), noise, bias, error, contamination, w, c, x, out
    )
    if code:
        raise ValueError(f"Unacceptable comparator input (code {code})")
    gain, k, th, no, yes, base = out
    return {
        "gain": float(gain),
        "index": int(k),
        "threshold": float(th),
        "no": int(no),
        "yes": int(yes),
        "base": int(base),
    }
