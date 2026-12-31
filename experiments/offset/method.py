"""Choose two absolute measurements and predict with an interval of possible zeros."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product

import numpy as np

from experiments.sides.method import extract
from experiments.touch.method import linear, seal
from forge.offset import TOL, design, radius

from . import rig

WIDTH = 8.0
BIAS = 25.0
NOISE = 2.0
LOCATIONS = tuple(product(range(3), (65, 105, 145), (1, 2)))
PAIR = tuple(LOCATIONS.index((a, 105, 2)) for a in (1, 2))
MODELS = ("mechanics", "empirical", "blend")
POLICIES = (
    "none",
    "one",
    "nearest_one",
    "mean_one",
    "close_one",
    "mean_pair",
    "reset",
    "joint",
    "matched",
    "independent",
    "difference",
    "fixed",
    "nearest",
)
FULL = "mechanics_joint"
XERR = np.array(
    list(
        product(
            (-25.0, -12.5, 0.0, 12.5, 25.0), (-NOISE, 0.0, NOISE), (-NOISE, 0.0, NOISE)
        )
    )
)
PERTURBATION = XERR[:, :1] + XERR[:, 1:]


@dataclass
class Archive:
    shapes: np.ndarray
    residual: np.ndarray
    events: np.ndarray


def train():
    folder = rig.source()
    starts, errors, events = [], [], []
    for j in range(rig.previous.TEST[1]):
        shapes = []
        values = []
        hits = []
        for h in rig.MODES:
            x, flag = extract(folder / f"{j:03d}" / h)
            shapes.append(x[0, :2])
            values.append(x)
            hits.append(flag)
        for v in shapes:
            np.testing.assert_array_equal(v, shapes[0])
        subject = rig.scene.known_shape(shapes[0])
        baseline = linear(rig.scene.earlier.trials(subject, rig.OLD))
        starts.append(shapes[0][1])
        errors.append(np.stack(values) - baseline)
        events.append(hits)
    return Archive(np.stack(starts), np.stack(errors), np.array(events))


def empirical(t, archive):
    old = np.array([v[1:] for v in rig.OLD])
    commands = np.stack(
        [(u.driver[-1, [0, 12], 1:] - u.start[1, [0, 12]]).ravel() * 1000 for u in t]
    )
    ids = np.sum((commands[:, None, :] - old) ** 2, axis=-1).round(8).argmin(1)
    dist = 1000 * (archive.shapes - t[0].start[1])
    w = np.exp(-np.square(dist).sum(-1).mean(1) / 200)
    w /= w.sum()
    base = linear(t)
    pose = base + np.einsum("k,khatij->hatij", w, archive.residual)[:, ids]
    pose[:, :, :2] = base[:, :2]
    for j in rig.scene.sim.GRIPS:
        pose[:, :, :, j] = base[:, :, j]
    return pose, np.einsum("k,khat->hat", w, archive.events)[:, ids]


def scalars(x):
    return np.stack([x[..., a, t, 6, u] for a, t, u in LOCATIONS]) * 1000


def choose(values, dist, n):
    moves, _, axes = zip(*LOCATIONS, strict=True)
    return design(values, moves, axes, dist, WIDTH, BIAS, n)


@dataclass
class Forecast:
    name: str
    signals: np.ndarray
    target: np.ndarray
    flag: np.ndarray
    plans: dict

    def commit(self):
        return {
            "name": self.name,
            "signals": seal(self.signals),
            "responses": seal(self.target),
            "intervals": seal(self.flag),
            "plans": self.plans,
        }


def proxy(target):
    """Loss of each possible subset estimate against each forecast as truth."""
    estimates = []
    for mask in range(8):
        valid = [i for i in range(3) if (mask or 7) & (1 << i)]
        center = target[valid].mean(0)
        estimates.append(np.linalg.norm(target - center, axis=-1).mean((1, 2, 3)))
    return np.array(estimates).T


def expected(signals, target):
    """Search for mean error on model outcomes, including a direct zero calibration."""
    losses = proxy(target)
    pairs = [
        (i, j)
        for i, j in combinations(range(len(LOCATIONS)), 2)
        if i // 6 != j // 6 and i % 2 == j % 2
    ]
    one = [(i,) for i in range(len(LOCATIONS))]
    resets = [(18 + i % 2, i) for i in range(len(LOCATIONS))]
    requests = {}
    for mode, choices in (
        ("mean_one", one),
        ("close_one", one),
        ("mean_pair", pairs),
        ("reset", resets),
    ):
        rank = []
        for ids in choices:
            v = signals[list(ids)]
            loss = 0.0
            for i in range(3):
                keep = memberships(v, v[:, i] + PERTURBATION[:, : len(ids)], mode)
                selected = keep.astype(int) @ np.array([1, 2, 4])
                loss += losses[i, selected].mean() / 3
            rank.append(round(float(loss), 7))
        j = int(np.argmin(rank))
        requests[mode] = {"indices": list(choices[j]), "estimate": rank[j]}
    return requests


def produce(t, folder, archive):
    pos, evt = zip(*(extract(folder / h) for h in rig.MODES), strict=True)
    x, f = np.stack(pos), np.stack(evt).astype(float)
    y, g = empirical(t, archive)
    collection = [(x, f), (y, g), ((x + y) * 0.5, (f + g) * 0.5)]
    for name, (p, q) in zip(MODELS, collection, strict=True):
        if not np.isfinite(p).all() or abs(p).max() > 2.0:
            raise ValueError("Invalid model")
        values = scalars(p)
        target = p[:, 3:, 2:, 2:12] * 1000
        dis = target[:, None] - target[None, :]
        dist = np.sqrt(np.square(dis).sum(-1).mean((2, 3, 4)))
        pair = choose(values, dist, 2)
        one = choose(values, dist, 1)
        # The separate reset reading is an absolute position of the same P6
        # supplied by the two known starting poses, on the same sensor axis.
        reset = np.repeat(1000 * t[0].start[1, 6, 1:, None], 3, axis=1)
        all_signals = np.vstack((values, reset))
        plans = {"one": one, "joint": pair, **expected(all_signals, target)}
        yield Forecast(name, all_signals, target, q[:, 3:, 2:], plans)


def query(b, matching, method):
    if method == "none":
        return ()
    if method in ("one", "nearest_one"):
        return tuple(b.plans["one"]["indices"])
    if method in b.plans:
        return tuple(b.plans[method]["indices"])
    if method == "fixed":
        return PAIR
    return tuple(matching)


def memberships(pred, readings, rule):
    """One row per combination of actual readings. No retry on an empty set."""
    delta = readings[:, :, None] - pred[None, :, :]
    if rule == "reset":
        bound = np.array([NOISE, WIDTH])[None, :, None]
        bottom = np.maximum(-BIAS, (delta - bound).max(1))
        top = np.minimum(BIAS, (delta + bound).min(1))
        return bottom <= top + TOL
    lo = delta.min(1)
    hi = delta.max(1)
    spread = (hi - lo) * 0.5
    absolute = np.maximum(hi - BIAS, -lo - BIAS)
    mismatch = np.maximum(spread, absolute)
    if rule == "difference":
        mismatch = spread
    if rule == "independent":
        mismatch = absolute
    if rule in ("nearest", "nearest_one", "close_one"):
        return mismatch <= mismatch.min(1, keepdims=True) + TOL
    return (
        spread <= WIDTH + TOL / 2
        if rule == "difference"
        else (
            absolute <= WIDTH + TOL
            if rule == "independent"
            else (spread <= WIDTH + TOL / 2) & (absolute <= WIDTH + TOL)
        )
    )


def guaranteed(pred, actual, i):
    """After reveal only. Worst-case coverage for every zero and error in bounds."""
    gap = actual[:, None] - pred
    true = bool(np.max(np.abs(gap[:, i])) + NOISE <= WIDTH)
    possible = 2 * radius(gap, BIAS) <= WIDTH + NOISE + TOL
    return true, bool(true and np.count_nonzero(possible) == 1 and possible[i])
