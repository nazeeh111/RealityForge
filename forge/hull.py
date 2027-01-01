"""Hindsight limits for the mean Euclidean error of a fixed blend.

A numerical optimizer proposes weights. The lower bound is valid for every
weight vector, including those found using the entire withheld response.
It uses only the signed projections of the individual prediction errors.
"""

from __future__ import annotations

import numpy as np


def simplex_quadratic(gram, initial):
    """Minimize a local positive quadratic on a small simplex by face changes."""
    k = len(initial)
    x = initial.copy()
    active = x > 0
    for _ in range(4 * k + 4):
        sel = np.flatnonzero(active)
        block = gram[np.ix_(sel, sel)]
        # A tiny ridge resolves repeated predictions. We always report bounds
        # for the actual error, with neither this ridge nor a smoothed loss.
        solution = np.linalg.solve(block, np.ones(len(sel)))
        proposed = np.zeros(k)
        proposed[sel] = solution / solution.sum()
        negative = proposed < 0
        if negative.any():
            alpha = (x[negative] / (x[negative] - proposed[negative])).min()
            x += alpha * (proposed - x)
            x[x < 1e-12] = 0
            x /= x.sum()
            active = x > 0
            continue
        x = proposed
        g = gram @ x
        j = g.argmin()
        if active[j] or g[j] >= g @ x - 1e-12:
            break
        active[j] = True
    return x


def bound(errors, *, tolerance=1e-4, steps=60):
    """Errors in mm indexed by model, arbitrary samples, and XYZ."""
    a = np.asarray(errors, float)
    if (
        a.ndim < 3
        or not 1 <= len(a) <= 64
        or a.shape[-1] != 3
        or a.size == 0
        or not np.isfinite(a).all()
        or steps < 1
        or tolerance < 0
    ):
        raise ValueError(
            "Supply finite position errors and a positive iteration budget"
        )
    k = len(a)
    e = np.ascontiguousarray(a.reshape(k, -1, 3).transpose(1, 2, 0))
    flat = e.reshape(-1, k)
    w = np.full(k, 1.0 / k)
    low = -np.inf
    high = np.inf
    for _ in range(steps):
        r = (flat @ w).reshape(-1, 3)
        lengths = np.linalg.norm(r, axis=-1)
        safe = np.maximum(lengths, 1.0e-7)
        grad = (flat.T @ (r / safe[:, None]).ravel()) / len(r)
        if lengths.mean() < high:
            high = float(lengths.mean())
            best = w.copy()
        if grad.min() > low:
            low = float(grad.min())
            witness = w.copy()
        if high - low < tolerance:
            break
        gram = flat.T @ (flat / np.repeat(safe, 3)[:, None])
        scale = max(1.0, float(np.trace(gram)))
        w = simplex_quadratic(gram / scale + 1.0e-12 * np.eye(k), w)
    if not np.isfinite([low, high]).all() or low > high + 1.0e-7:
        raise ValueError("Invalid mixture calculation")
    return best, witness


def certify(errors, best, witness):
    """Recompute the primal error and all model projections at a witness."""
    e = np.asarray(errors, float)
    k = len(e)
    for weights in (best, witness):
        if (
            np.shape(weights) != (k,)
            or not np.isfinite(weights).all()
            or min(weights) < 0
            or abs(sum(weights) - 1) > 1e-9
        ):
            raise ValueError("Invalid weights")
    e = e.reshape(k, -1, 3)
    r = np.einsum("k,knd->nd", witness, e)
    u = r / np.maximum(np.linalg.norm(r, axis=1)[:, None], 1.0e-7)
    # Strictly contract the dual test, with slack for floating point roundoff.
    u *= 1 - 1.0e-12
    if not np.all(np.linalg.norm(u, axis=1) <= 1):
        raise ValueError("Invalid direction")
    dual = np.einsum("knd,nd->k", e, u) / len(r)
    fit = np.einsum("k,knd->nd", best / sum(best), e)
    upper = float(np.linalg.norm(fit, axis=1).mean())
    lower = max(0.0, float(dual.min()))
    if not np.isfinite([upper, lower]).all() or upper + 1e-7 < lower:
        raise ValueError("Inconsistent bounds")
    return lower, upper, dual
