"""Causal transfer of model discrepancies along related fixture motions.

All poses in metres. Angles are relative to the second initial sample.
The registry of earlier responses is immutable throughout each replay.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .optical import center, chord
from .planar import Law, Trial, solve

BASE = Law(stretch=25.0, hub=20.0, plug=20.0, drag=0.02, law="viscous", memory=1.0)


def restore(t, poses):
    x = poses.copy()
    x[:2] = t.start
    x[:, :, [0, -1]] = t.ends
    return x


def lag(x, delay):
    return x[np.maximum(0, np.arange(len(x)) - delay)]


def signature(t, include_turns):
    u = center(t.ends).reshape(len(t.ends), -1) * 1000.0
    terms = [u, *[0.5 * (u - lag(u, k)) for k in (5, 10, 20)]]
    if include_turns:
        terms.append(70.0 * np.column_stack((t.angle[:, 0, 0], t.angle[:, :, 1])))
    return np.column_stack(terms)


def distance(x, y):
    # Stable reduction over the feature axis, independent of stream length.
    a, b = np.einsum("ij,ij->i", x, x), np.einsum("ij,ij->i", y, y)
    return np.maximum(
        0.0, (a[:, None] + b[None, :] - 2 * np.einsum("ij,kj->ik", x, y)) / 5.0
    )


def history(cost):
    # Causal, forward-only dynamic programming on the stored reference.
    # Row i refers to all possible matching times in one completed prior take.
    prior = np.full(cost.shape[1], np.inf)
    prior[: min(len(prior), 5)] = 20.0 * np.arange(min(len(prior), 5))
    path = np.empty(len(cost), dtype=int)
    left = np.empty_like(prior)
    prior += cost[0]
    path[0] = int(prior.argmin())
    for i, local in enumerate(cost[1:], 1):
        left[:] = prior + 125.0
        left[1:] = np.minimum(left[1:], prior[:-1])
        left[2:] = np.minimum(left[2:], prior[:-2] + 125.0)
        prior = 0.9 * left + local
        path[i] = int(prior.argmin())
    return path


@dataclass(frozen=True)
class Memory:
    trial: Trial
    y: np.ndarray
    estimate: np.ndarray

    @classmethod
    def fit(cls, t, y):
        if y.shape != (len(t.ends), 4, 16, 2) or not np.isfinite(y).all():
            raise ValueError("A calibration take needs all four leads")
        if not np.array_equal(t.start, y[:2]) or not np.array_equal(
            t.ends, y[:, :, [0, -1]]
        ):
            raise ValueError("Calibration track and controls differ")
        return cls(t, y, solve(t, BASE)[0])


@dataclass(frozen=True)
class Match:
    index: np.ndarray
    cost: np.ndarray
    nearest: np.ndarray
    running: np.ndarray
    shape: np.ndarray

    def weights(self, strength=2.0, power=1.0, scope="running"):
        if scope not in ("running", "instant", "uniform"):
            raise ValueError("Unknown weighting rule")
        value = self.running if scope == "running" else self.nearest
        v = 120.0 + value[:, :, None] + strength * self.shape[:, None, :]
        if scope == "uniform":
            v = np.ones_like(v)
        w = v ** (-power)
        return w / w.sum(0, keepdims=True)

    def field(self, array, weights):
        # One matched training time per archive take and one reliability
        # weight per lead. No label at the current time is in this lookup.
        y = np.stack([x[j] for x, j in zip(array, self.index, strict=True)])
        return (weights.reshape(weights.shape + (1,) * (y.ndim - 3)) * y).sum(0)


def match(t, records, turns=True):
    if not records:
        raise ValueError("No calibrated motions")
    x = signature(t, turns)
    index = []
    errors = []
    causal = []
    initial = []
    for p in records:
        d = distance(x, signature(p.trial, turns))
        ix = history(d)
        index.append(d.argmin(1))
        costs = d[np.arange(len(ix)), ix]
        errors.append(d.min(1))
        causal.append(costs)
        # Evaluate pose similarity at the first unambiguous phase of
        # each archived motion, not at a future best match to this clip.
        initial.append(
            np.square(1000 * (t.start[1] - p.y[index[-1][1]])).sum(2).mean(1)
        )
    cost = np.stack(causal)
    running = cost.cumsum(1) / np.arange(1, len(x) + 1)
    return Match(np.stack(index), cost, np.stack(errors), running, np.stack(initial))


def infer_rotation(t, records, m, w):
    a = m.field([p.trial.angle for p in records], w)
    # A single hub cannot receive four incompatible imposed turns.
    # Average the archive contributions to this shared degree of freedom.
    a[:, :, 0] = a[:, :, 0].mean(1, keepdims=True)
    return replace(t, angle=a - a[1].copy())


def offset(t, records, m, w, raw=None):
    if raw is None:
        raw = solve(t, BASE)[0]
    correction = m.field([p.y - p.estimate for p in records], w)
    return restore(t, raw + correction)


def retrieve(t, records, m, w):
    curve = m.field([p.y - chord(p.trial.ends) for p in records], w)
    return restore(t, curve + chord(t.ends))


def predict(t, records):
    links = match(t, records)
    return offset(t, records, links, links.weights())
