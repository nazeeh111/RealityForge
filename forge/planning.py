"""Value of information for a binary, deliberately noisy probe.

The WASM lab uses the Blood implementation. The NumPy reference works on
any machine and tests the native implementation when available.
"""

from __future__ import annotations
import ctypes
from functools import lru_cache
from pathlib import Path
import numpy as np


def valid(weights, costs):
    w = np.ascontiguousarray(weights, dtype=float)
    c = np.ascontiguousarray(costs, dtype=float)
    if w.ndim != 1 or not len(w) or c.ndim != 2 or not len(c) or c.shape[1] != len(w):
        raise ValueError("Supply one cost per action and world")
    if (
        not np.isfinite(c).all()
        or not np.isfinite(w).all()
        or c.min() < 0
        or c.max() >= 1e12
        or w.min() < 0
        or w.max() > 1
        or w.sum() <= 0
    ):
        raise ValueError("Invalid loss or world weight")
    return w, c


def decide(weights, costs):
    w, c = valid(weights, costs)
    risk = c @ w / w.sum()
    best = int(np.argmin(risk))
    return best, float(risk[best]), float(max(0, risk[best] - c.min(0) @ w / w.sum()))


def value(weights, costs, positive):
    w, c = valid(weights, costs)
    p = np.asarray(positive, dtype=float)
    if p.shape != w.shape or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Expected one binary likelihood per world")
    return float(
        max(0, (min(c @ w) - min(c @ (w * p)) - min(c @ (w * (1 - p)))) / w.sum())
    )


@lru_cache(maxsize=1)
def blood():
    lib = ctypes.CDLL(str(Path(__file__).resolve().parents[1] / "build/decision.so"))
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    for fn, ret in [
        (lib.rf_decide, ctypes.c_int32),
        (lib.rf_probe_value, ctypes.c_double),
    ]:
        fn.argtypes = [ptr, ctypes.c_size_t] * 3
        fn.restype = ret
    return lib


def native(weights, costs, positive):
    w, c = valid(weights, costs)
    p = np.ascontiguousarray(positive, dtype=float)
    if p.shape != w.shape:
        raise ValueError("Wrong number of likelihoods")
    answer = np.zeros(2)
    lib = blood()
    choice = lib.rf_decide(w, w.size, c, c.size, answer, 2)
    if lib.blood_last_trap_code() or choice < 0:
        raise ValueError("Decision rejected")
    info = lib.rf_probe_value(w, w.size, c, c.size, p, p.size)
    if lib.blood_last_trap_code() or info < 0:
        raise ValueError("Probe rejected")
    return choice, *answer, info


def best_probe(w, costs, probes_mm, noise=5.0):
    """Rank measurement coordinates with an adjustable comparator threshold."""
    w, costs = valid(w, costs)
    probes = np.asarray(probes_mm, dtype=float)
    if (
        probes.ndim != 2
        or probes.shape[1] != len(w)
        or len(probes) == 0
        or not np.isfinite(probes).all()
        or not 0 < noise < 1e6
    ):
        raise ValueError(
            "Supply finite probe responses and positive uniform half-width"
        )
    # With bounded uniform error the observation probabilities are piecewise
    # affine. Value is convex on every interval between knots, so its maximum
    # occurs at one of these 2*M candidate thresholds.
    thresholds = np.stack((probes - noise, probes + noise), axis=2).reshape(
        len(probes), -1
    )
    p = np.clip(
        0.5 + (probes[:, None, :] - thresholds[:, :, None]) / (2 * noise), 0.0, 1.0
    )
    total = costs @ w
    high = (p * w) @ costs.T
    risk = high.min(2) + (total - high).min(2)
    i, j = np.unravel_index(np.argmin(risk), risk.shape)
    gain = value(w, costs, p[i, j])
    return int(i), float(thresholds[i, j]), gain, p[i, j]


def robust_probe(weights, costs, probes_mm, noise=5.0, bias=12.0):
    """Minimize worst measurement risk for a finite menu of follow-up actions.

    Uniform comparator noise is independent of each world's unknown additive
    error in [-bias,bias]. For each *ordered* pair of subsequent actions the
    adversarial probability is an endpoint determined by the loss difference.
    The risk is piecewise affine, so it suffices to check the four knots per
    world. Costs themselves are held fixed.
    """
    w, c = valid(weights, costs)
    w = w / w.sum()
    probes = np.asarray(probes_mm, dtype=float)
    if (
        probes.ndim != 2
        or probes.shape[1] != len(w)
        or not len(probes)
        or not np.isfinite(probes).all()
        or not 0 < noise < 1e6
        or not 0 <= bias < 1e6
    ):
        raise ValueError("Invalid sensor or probe geometry")
    if len(c) > 64 or len(w) > 32:
        raise ValueError("Use at most 64 actions and 32 worlds")
    # First action for no, second for yes. Equal actions allow for rejection.
    difference = (c[None, :, :] - c[:, None, :]).reshape(-1, len(w))
    pos = np.maximum(difference, 0.0) * w
    neg = np.minimum(difference, 0.0) * w
    base = np.repeat(c @ w, len(c))
    winner = (float("inf"), 0, 0.0, 0)
    knots = np.array([-bias - noise, -bias + noise, bias - noise, bias + noise])
    for lo in range(0, len(probes), 8):
        x = probes[lo : lo + 8]
        th = (x[:, :, None] + knots).reshape(len(x), -1)
        gap = x[:, None, :] - th[:, :, None]
        p_lo = np.clip(0.5 + (gap - bias) / (2 * noise), 0, 1)
        p_hi = np.clip(0.5 + (gap + bias) / (2 * noise), 0, 1)
        risk = base + p_lo @ neg.T + p_hi @ pos.T
        k, j, pair = np.unravel_index(risk.argmin(), risk.shape)
        record = float(risk[k, j, pair]), int(k + lo), float(th[k, j]), int(pair)
        if record[0] < winner[0]:
            winner = record
    risk, k, threshold, pair = winner
    a, b = divmod(pair, len(c))
    return k, threshold, float(max(0.0, base.min() - risk)), a, b
