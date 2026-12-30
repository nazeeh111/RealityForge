"""One reset decision shared between competing calibration sources.

Rows of weights describe alternative distributions over the same world
columns. A physical reading has a common unknown zero plus uniform noise.
The loss of a move is measured relative to each world's own best move.
"""

from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _kernel():
    f = ctypes.CDLL(
        str(Path(__file__).resolve().parents[1] / "build/banks.so")
    ).rf_banks
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    f.argtypes = [ctypes.c_int] * 4 + [ctypes.c_double] * 2 + [ptr] * 4
    f.restype = ctypes.c_int
    return f


def offsets(z, cut, width, bias):
    """Only breakpoints and the ends can maximize expected loss at a fixed cut."""
    return np.unique(
        np.clip(np.r_[-bias, bias, cut - z - width, cut - z + width], -bias, bias)
    )


def branch_risks(weights, costs, readings, width, bias, plan):
    """Recompute worst regrets, including interior offsets, without native code."""
    w = weights / weights.sum(1, keepdims=True)
    regret = costs - costs.min(0)
    if plan["site"] < 0:
        return w @ regret[plan["base"]], np.zeros(len(w))
    z = readings[plan["site"]]
    delta = offsets(z, plan["cut"], width, bias)
    p = np.clip(0.5 + (z[None, :] + delta[:, None] - plan["cut"]) / (2 * width), 0, 1)
    values = ((1 - p) * regret[plan["no"]] + p * regret[plan["yes"]]) @ w.T
    return values.max(0), delta[values.argmax(0)]


def decide(weights, costs, readings, *, width=6.0, bias=0.0, price=0.0):
    """Order an experiment only if the reduction in worst risk exceeds price.

    Each row in readings identifies one possible scalar measurement. The
    no branch includes equality. All dimensions use the convention rows
    by worlds and the measurement price uses the units of costs.
    """
    w, c, z = [
        np.ascontiguousarray(q, dtype=np.float64) for q in (weights, costs, readings)
    ]
    if (
        w.ndim != 2
        or c.ndim != 2
        or z.ndim != 2
        or w.shape[1] != c.shape[1]
        or w.shape[1] != z.shape[1]
    ):
        raise ValueError(
            "Need weights, moves and questions with the same world columns"
        )
    width, bias, price = map(float, (width, bias, price))
    if not 0 <= price <= 1.0e6:
        raise ValueError("Invalid price")
    out = np.empty(33)
    status = _kernel()(w.shape[1], len(w), len(c), len(z), width, bias, w, c, z, out)
    if status:
        raise ValueError(
            f"Check source weights, losses, instrument or shape (code {status})"
        )
    base, start, best, site, cut, a, b = out[:7].tolist()
    mix, dual = out[9 : 9 + len(c)], out[21 : 21 + len(w)]
    plan = {
        "base": int(base),
        "fixed": start,
        "best": best,
        "site": int(site),
        "cut": cut,
        "no": int(a),
        "yes": int(b),
        "lower": float(out[7]),
        "upper": float(out[8]),
        "mix": mix.tolist(),
        "dual": dual.tolist(),
    }
    by_source, at = branch_risks(w, c, z, width, bias, plan)
    backup = (w / w.sum(1, keepdims=True)) @ (c - c.min(0)).T
    if not (
        np.isfinite(out).all()
        and mix.min() >= 0
        and dual.min() >= 0
        and abs(mix.sum() - 1) < 1.0e-10
        and abs(dual.sum() - 1) < 1.0e-10
        and abs((backup @ mix).max() - out[8]) <= 1.0e-7
        and abs((dual @ backup).min() - out[7]) <= 1.0e-7
        and abs(out[8] - out[7]) <= 1.0e-6
    ):
        raise ArithmeticError("The no-reading comparison lacks a valid bound")
    if (
        abs(by_source.max() - best) > 1.0e-6
        or abs(backup.max(0).min() - start) > 1.0e-6
        or abs(backup[:, int(base)].max() - start) > 1.0e-6
    ):
        raise ArithmeticError("The proposed policy fails direct risk evaluation")
    plan["measure"] = bool(
        site >= 0
        and max(best, by_source.max()) + price
        < min(out[7], (dual @ backup).min()) - 1.0e-7
    )
    plan["risk"] = float(by_source.max() + price) if plan["measure"] else start
    plan.update(worst=by_source.tolist(), offset=at.tolist())
    return plan
