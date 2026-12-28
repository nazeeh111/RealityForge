"""Snap learned shape estimates back toward the measured cable metric."""

import numpy as np
from .world import edges


def project(x, trial, rest, steps=5):
    """In-frame position correction. No smoothing across time, no contacts inferred."""
    y = x.copy()
    a, b = edges(trial.chains).T
    moves = 1.0 - trial.driver[2:, :, 0]
    # Jacobi updates with degree normalization avoid branch-order dependence.
    degree = np.bincount(np.r_[a, b], minlength=x.shape[1])
    for _ in range(steps):
        diff = y[2:, b] - y[2:, a]
        mag = np.maximum(np.linalg.norm(diff, axis=-1), 1.0e-8)
        corr = (
            diff
            * ((1 - rest / mag) / np.maximum(moves[:, a] + moves[:, b], 1.0))[..., None]
        )
        delta = np.zeros_like(y[2:])
        for k, (i, j) in enumerate(zip(a, b)):
            delta[:, i] += corr[:, k]
            delta[:, j] -= corr[:, k]
        y[2:] += 0.9 * delta * (moves / degree)[..., None]
    return y
