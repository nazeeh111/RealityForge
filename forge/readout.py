"""Noise-aware fitting of a periodic innovation filter, after registration.

Only the added stream is noisy. The two initial poses and grip coordinates
are treated as exact. Coefficients remain compatible with the C++ receiver.
"""

from __future__ import annotations

import numpy as np

from experiments.sweep.packet import Filter, Plan, prior, residual, sites, training
from forge.identify import ensemble
from forge.projection import project


def covariance(age, durations):
    """Expected X-noise Gram for independent unit-variance readings.

    The same noisy observation can appear in two neighboring differences.
    Count the actual nonzero support, including the warmup after frame 1.
    """
    age = np.asarray(age)
    k = len(age)
    offsets = (age[None, :] + k * np.array([0, 1, 3, 8])[:, None]).ravel()
    counts = sum(np.maximum(0, n - 2 - offsets) for n in durations)
    total = sum(n - 2 for n in durations)
    transform = np.kron(
        np.array([[1.0, 1, 0, 0], [0, -1, 1, 0], [0, 0, -1, 1], [0, 0, 0, -1]]),
        np.eye(k * 3),
    )
    return transform.T @ (transform * np.repeat(counts, 3)[:, None]) / total


def fit_family(trials, residuals, rest, levels):
    """Minimize expected regularized squared error for specified noise SDs."""
    plan = Plan(sites(trials[0]))
    k = plan.k
    sizes = [len(t.driver) for t in trials]
    levels = tuple(float(v) for v in levels)
    if not levels or any(not 0 <= v <= 0.1 for v in levels):
        raise ValueError("Use 0–100 mm per-axis sensor deviation in metres")
    if len(residuals) != len(sizes) or any(
        len(q) != n for q, n in zip(residuals, sizes, strict=True)
    ):
        raise ValueError("Mismatched calibration lengths")
    gains = {v: [] for v in levels}
    reg = np.repeat([0.001, 0.0015, 0.0025, 0.0035], k * 3) ** 2
    for phase in range(k):
        age, ids = plan.phase(phase)
        a = prior(trials[0], age, ids, rest)
        x, targets = training(residuals, age, ids)
        gram = x.T @ x + np.diag(reg * len(x))
        rhs = x.T @ targets + (reg * len(x))[:, None] * a
        corr = covariance(age, sizes) * len(x)
        for sd, matrices in gains.items():
            matrices.append(np.linalg.solve(gram + sd**2 * corr, rhs))
    return {v: Filter(plan, np.array(mats), rest) for v, mats in gains.items()}


def from_world(ts, ys, model, levels):
    errors = []
    for t, y in zip(ts, ys, strict=True):
        state = ensemble(model.geometry, model.members, t)
        pred = project(model.learner.predict(t, state), t, model.geometry.rest)
        errors.append(residual(t, pred, y))
    return fit_family(ts, errors, model.geometry.rest, levels)
