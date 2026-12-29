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


def fit_family(trials, residuals, rest, levels, *, plan=None):
    """Minimize expected regularized squared error for specified noise SDs."""
    plan = plan or Plan(sites(trials[0]))
    plan.check(trials[0])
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
    for phase in range(1 if plan.kind == "static" else k):
        age, ids = plan.phase(phase)
        a = prior(trials[0], age, ids, rest)
        x, targets = training(residuals, age, ids)
        gram = x.T @ x + np.diag(reg * len(x))
        rhs = x.T @ targets + (reg * len(x))[:, None] * a
        corr = covariance(age, sizes) * len(x)
        for sd, matrices in gains.items():
            matrices.append(np.linalg.solve(gram + sd**2 * corr, rhs))
    if plan.kind == "static":
        gains = {v: mats * k for v, mats in gains.items()}
    return {v: Filter(plan, np.array(mats), rest) for v, mats in gains.items()}


def from_world(ts, ys, model, levels):
    errors = []
    for t, y in zip(ts, ys, strict=True):
        state = ensemble(model.geometry, model.members, t)
        pred = project(model.learner.predict(t, state), t, model.geometry.rest)
        errors.append(residual(t, pred, y))
    return fit_family(ts, errors, model.geometry.rest, levels)


def stationary_sd(x):
    """Per-axis sample SD pooled over three separately centered axes.

    Positions are rows. Caller must verify stationarity and consistent units.
    """
    data = np.asarray(x, dtype=np.float64)
    if data.ndim != 2 or data.shape[1] != 3 or not 16 <= len(data) <= 1_000_000:
        raise ValueError("Use 16–1,000,000 stationary XYZ readings")
    if not np.isfinite(data).all() or abs(data).max() > 100:
        raise ValueError("Use finite XYZ readings in metres within 100 m")
    return float(np.sqrt(np.var(data, ddof=1, axis=0).mean()))


def main():
    import argparse
    import csv
    import json

    p = argparse.ArgumentParser(
        description="Estimate per-axis noise from a stationary reference"
    )
    p.add_argument("csv", help="A separate hold with header x_m,y_m,z_m")
    f = p.parse_args()
    with open(f.csv, newline="", encoding="utf-8-sig") as stream:
        rows = csv.reader(stream)
        if next(rows, None) != ["x_m", "y_m", "z_m"]:
            p.error("Expected x_m,y_m,z_m")
        data = []
        for j, row in enumerate(rows):
            if len(row) != 3 or j >= 1_000_000:
                p.error("Expected at most one million three-column rows")
            data.append(list(map(float, row)))
    sd = stationary_sd(data)
    v = np.array(data)
    m = len(v) // 2
    print(
        json.dumps(
            {
                "samples": len(v),
                "pooled_sd_mm": 1000 * sd,
                "axis_sd_mm": (1000 * v.std(axis=0, ddof=1)).tolist(),
                "shift_between_halves_mm": (
                    1000 * (v[-m:].mean(0) - v[:m].mean(0))
                ).tolist(),
                "assumption": "Check stability, drift, shared reference noise and axis differences before use. This is the total observed variation of the hold.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
