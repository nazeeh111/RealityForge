"""Forecast programs; the sole adaptive input is a two-component change."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from experiments.offset.method import empirical, seal

from . import lab

OLD = (
    "original",
    "closest",
    "updated",
    "stiff",
    "material",
    "fallback",
    "empirical",
    "hybrid",
)
RICH = ("revised", "pooled", "pooled_set", "center", "cautious")
CONTROL = (
    "vertical",
    "lateral",
    "early",
    "middle",
    "disagreement",
    "unconditional",
    "sphere_mean",
    "sphere_fit",
)
NAMES = OLD + RICH + CONTROL
MAIN = "revised"

FAMILIAR = np.arange(3)
RETUNE = np.arange(6)
SPHERES = np.arange(6, 9)
PRIOR = np.r_[FAMILIAR, SPHERES]
MEMORY = np.arange(9, 12)
BLEND = np.arange(12, 15)
QUESTIONS = tuple(product(range(3), (65, 105, 145)))
# Independent -2,0,2 mm errors at reset and at the selected time on both axes.
GRID = np.array(list(product((-2.0, 0.0, 2.0), repeat=4)))
DELTA = GRID[:, 2:] - GRID[:, :2]
BOUND = 10.0
EPS = 1.0e-8


def sense(x):
    return np.stack(
        [1000 * (x[..., i, t, 6, 1:] - x[..., i, 1, 6, 1:]) for i, t in QUESTIONS]
    )


@dataclass
class Library:
    signal: np.ndarray
    y: np.ndarray
    contact: np.ndarray
    diagnostic: int

    def stamp(self):
        return {
            "signal": seal(self.signal),
            "y": seal(self.y),
            "contact": seal(self.contact),
            "alternative": self.diagnostic,
        }


def spread(signals):
    s = signals[:, FAMILIAR, :]
    d = s[:, :, None, :] - s[:, None, :, :]
    return int(np.square(d).sum(-1).max((1, 2)).round(7).argmax())


def forecast(base, k, t, archive):
    nominal = lab.nominal(t, int(k))
    cases = [lab.load(base, nominal, n) for n in lab.HYPOTHESES]
    x, f = empirical(t, archive)
    original, flags = cases[0]
    cases.extend([(x, f), ((x + original) / 2.0, (f + flags) / 2.0)])
    pose, events = (np.concatenate(v, axis=0) for v in zip(*cases, strict=True))
    if (
        pose.shape != (15, 9, 161, 13, 3)
        or not np.isfinite(pose).all()
        or np.max(abs(pose)) > 2
    ):
        raise ValueError("Outside the forecast workspace")
    if (
        events.shape != (15, 9, 161)
        or not np.isfinite(events).all()
        or events.min() < -1e-10
        or events.max() > 1 + 1.0e-10
    ):
        raise ValueError("Invalid event probabilities")
    response = sense(pose)
    return Library(
        response, pose[:, 3:, 2:, 2:12] * 1000, events[:, 3:, 2:], spread(response)
    )


def site(rule, alternative):
    if rule == "early":
        return 0
    if rule == "middle":
        return 1
    if rule == "disagreement":
        return alternative
    return 2


def choose(gaps, rule):
    """Given measured minus predicted changes for one site, return support masks."""
    if gaps.shape != (15, 2) or not np.isfinite(gaps).all() or rule not in NAMES:
        raise ValueError("Check the supplied displacements and policy")
    residual = np.abs(gaps[None] + DELTA[:, None])
    if rule == "vertical":
        gap = residual[:, :, 1]
    elif rule == "lateral":
        gap = residual[:, :, 0]
    else:
        gap = residual.max(2)

    def search(ids, nearest=False):
        errors = gap[:, ids]
        smallest = errors.min(1)
        within = smallest <= BOUND + EPS
        allowed = smallest if nearest else np.where(within, BOUND, smallest)
        return (errors <= allowed[:, None] + EPS) @ (1 << ids), within

    old, exists = search(FAMILIAR)
    best, present = search(SPHERES, True)
    if rule == "unconditional":
        return np.full(len(DELTA), 1 << 7)
    if rule == "sphere_mean":
        return np.full(len(DELTA), 448)
    if rule == "sphere_fit":
        return best
    if rule == "fallback":
        return np.where(exists, old, search(np.arange(3, 6), True)[0])
    if rule == "original":
        return np.full(len(DELTA), 7)
    for name, ids in (("closest", FAMILIAR), ("stiff", RETUNE), ("pooled", PRIOR)):
        if rule == name:
            return search(ids, True)[0]
    for name, ids in (
        ("updated", FAMILIAR),
        ("material", RETUNE),
        ("pooled_set", PRIOR),
        ("hybrid", BLEND),
        ("empirical", MEMORY),
    ):
        if rule == name:
            return search(ids)[0]
    if rule == "center":
        best = np.full(len(DELTA), 1 << 7)
    if rule == "cautious":
        best = np.where(present, search(SPHERES)[0], 7)
    return np.where(exists, old, best)


def average(bank, mask):
    ids = np.flatnonzero((mask >> np.arange(15)) & 1)
    if not 0 < mask < 1 << 15:
        raise ValueError("No eligible hypothesis")
    return bank.y[ids].mean(0), bank.contact[ids].mean(0)


def interpolate(gaps):
    """Fit a segment of responses per mounting using only the two measured changes.

    Endpoints are the nominal and stiff responses. We interpolate outputs,
    not the equations of motion. Break exact mounting ties by archive order.
    """
    if gaps.shape != (15, 2) or not np.isfinite(gaps).all():
        raise ValueError("Expected change residuals for one sensor address")
    start = gaps[FAMILIAR]
    slope = gaps[3:6] - start
    norm2 = np.square(slope).sum(1)
    observed = start + DELTA[:, None]
    projection = -(observed * slope).sum(2)
    weight = np.divide(
        projection, norm2, where=norm2 > 0, out=np.zeros_like(projection)
    )
    weight = np.clip(weight, 0, 1)
    fit = observed + slope * weight[:, :, None]
    idx = np.square(fit).sum(-1).round(8).argmin(1)
    return idx, weight[np.arange(len(idx)), idx]
