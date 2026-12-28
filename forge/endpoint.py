"""Direct transfer of a causal response model between discretizations.

All predictors see only a Trial. A shared scalar per vector field permits a
different point count, cable length and yaw on each calibration instance.
"""

from __future__ import annotations

from time import perf_counter, process_time

import numpy as np

from .balance import catenary, hold, member, prescribed, shape
from .engine import stationary, transport
from .geometry import reconstruct
from .projection import project
from .world import solve


# The seven base menus get eight members each. Fixed menus have log-spaced
# rates. The mixed menu distributes the budget across four hypotheses.
def menu(law, contact):
    rates = np.geomspace(300.0, 40000.0, 4 if contact == "both" else 8)
    choices = [False, True] if contact == "both" else [contact == "clamp"]
    return [(law, float(v), c) for c in choices for v in rates]


MENUS = {
    "pin": menu("straight", "pin"),
    "clamp": menu("straight", "clamp"),
    "memory": menu("memory", "pin"),
    "socket": menu("memory", "clamp"),
    "attach": menu("memory", "both"),
    "balance": menu("balance", "both"),
    "mixed": [
        (law, v, grip)
        for grip in [False, True]
        for law in ["memory", "balance"]
        for v in [800.0, 14000.0]
    ],
}
# Cross every restriction on a matched grid. The repeated columns keep the
# model with exactly eight slots, equal mass per slot and a common ridge.
for loading in (None, "memory", "balance"):
    for attached in (None, False, True):
        if loading is None and attached is None:
            continue
        key = (
            "cross_"
            + (loading or "both")
            + "_"
            + {None: "both", False: "pin", True: "clamp"}[attached]
        )
        MENUS[key] = [
            (
                law if loading is None else loading,
                rate,
                c if attached is None else attached,
            )
            for law, rate, c in MENUS["mixed"]
        ]
PRIMARY = "mixed_transfer"
SIMPLE = ("stationary", "rigid", "slide", "affine", "projected", "catenary")
HEADS = ("raw", "anchored", "gated", "direct", "transfer")
METHODS = (*SIMPLE, "delay", *(name + "_" + s for name in MENUS for s in HEADS))


class Time:
    def __init__(self):
        self.times = {}
        self.mark()

    def mark(self):
        self.start = (perf_counter(), process_time())

    def add(self, key):
        wall, cpu = self.start
        self.times[key] = {
            "wall_s": perf_counter() - wall,
            "cpu_s": process_time() - cpu,
        }
        self.mark()


def feature_history(t, fields):
    _, length, u, grip, chord, yaw, affine = fields
    # Localized changes and lags in the actuator trajectories. Under
    # horizontal rotations each feature rotates with the motion.
    profile = (4 * u * (1 - u))[None, :, None]
    scale = length.sum()
    skew = (2 * u - 1)[None, :, None]
    time = np.maximum(0, np.arange(len(grip)) - 1)[:, None, None] * t.dt
    velocity = (t.start[1] - t.start[0]) / t.dt
    speed = np.median(np.linalg.norm(velocity, axis=1))
    h = grip[:, 1:2] - grip[:, 0:1]
    span = np.linalg.norm(h, axis=-1, keepdims=True)
    demand = np.linalg.norm(grip - grip[1], axis=-1).mean(1)[:, None, None]
    confidence = np.exp(-((speed / 0.18) ** 2) - (demand / (0.38 * scale)) ** 2)
    residual = (t.start[1] - chord[1]) @ yaw
    change = span - span[1]
    z = np.array([0.0, 0.0, 1.0])
    features = [
        profile * velocity * time * np.exp(-time / 0.16),
        profile * residual * (1.0 - np.exp(-time / 0.26)),
        profile * skew * (h - h[1]),
        profile * z * change,
        profile * z * skew * (h[:, :, 2:] - h[1, :, 2:]),
        residual * (change / scale),
        profile * skew * change * h / scale,
        profile * (residual - (t.start[1] - chord[1])),
    ]
    for lag in (1, 3, 6, 10, 16, 24, 36):
        before = np.maximum(np.arange(len(affine)) - lag, 1)
        diff = grip - grip[before]
        center = 0.5 * (diff[:, 0:1] + diff[:, 1:2])
        features.extend(
            (
                profile * center,
                profile * skew * (diff[:, 1:2] - diff[:, 0:1]),
                profile * (affine - affine[before]),
                profile * center[:, :, 2:] * z,
                profile * z * (span - span[before]),
            )
        )
    return np.stack(features, axis=-1), confidence


NUMERICAL = (ValueError, ArithmeticError, np.linalg.LinAlgError)


def paired(geometry, t, law, k, grip):
    m, q = member(geometry, t, law, k, grip)
    driven = solve(m, q)[0]
    try:
        control = solve(m, hold(q))[0]
    except NUMERICAL as exc:
        return driven, None, str(exc)
    return driven, control, None


def assemble(t, fields, name, cache):
    geometry, _, _, _, _, yaw, _ = fields
    driven, drift = [], []
    problem = None
    for key in MENUS[name]:
        if key not in cache:
            cache[key] = paired(geometry, t, *key)
        actual, rest, error = cache[key]
        driven.append(actual)
        if rest is None:
            problem = error or "stationary solve failed"
        else:
            drift.append((t.start[1] - rest) @ yaw)
    return (
        np.stack(driven, axis=-1),
        None if problem else np.stack(drift, axis=-1),
    ), problem


def matrix(basis, history, state, tracking):
    if state is None:
        return basis, history
    driven, drift = state
    average = driven.mean(axis=-1)
    responses = driven - average[..., None]
    x = [history, responses, (average - basis)[..., None]]
    if tracking:
        x.append(drift)
    return average, np.concatenate(x, axis=-1)


def normal_equations(t, fields, y):
    tm = Time()
    basis = fields[-1]
    history, _ = feature_history(t, fields)
    rows = {}

    def collect(key, state, tracking):
        mean, x = matrix(basis, history, state, tracking)
        design = x[2:, 1:-1].reshape(-1, x.shape[-1])
        target = (y - mean)[2:, 1:-1].ravel()
        # Equal influence for each development trial irrespective of resolution.
        rows[key] = (design.T @ design / len(target), design.T @ target / len(target))

    collect("delay", None, False)
    tm.add("delay")
    cache = {}
    for name in MENUS:
        state, problem = assemble(t, fields, name, cache)
        if problem:
            raise ValueError("Incomplete training member " + problem)
        tm.add(name + "/physics")
        collect(name + "_direct", state, False)
        collect(name + "_transfer", state, True)
        tm.add(name + "/features")
    return rows, tm.times


def train(equations, penalty=0.008):
    learned = {}
    for key in equations[0]:
        x, y = (np.mean([e[key][i] for e in equations], axis=0) for i in (0, 1))
        learned[key] = np.linalg.solve(x + np.eye(len(y)) * penalty**2, y)
    return learned


def forecast(t, learned):
    tm = Time()
    results = {}
    errors = {}

    def compute(key, fn, *args):
        try:
            results[key] = fn(*args)
        except NUMERICAL as exc:
            errors[key] = str(exc)

    def finish(reason):
        for key in METHODS:
            if key not in results:
                errors.setdefault(key, reason)
        return results, errors, tm.times

    compute("stationary", lambda: stationary(t))
    compute("rigid", lambda: transport(t))
    try:
        fields = shape(t, mechanics=False)
    except NUMERICAL as exc:
        tm.add("shape")
        return finish(str(exc))
    _, rest, _, grip, chord, _, basis = fields
    tm.add("shape")

    def snap(y):
        return project(prescribed(t, y), t, rest)

    compute("slide", lambda: prescribed(t, chord + (t.start[1] - chord[1])))
    compute("affine", lambda: basis)
    compute("projected", lambda: snap(basis))
    compute("catenary", lambda: catenary(t, rest, grip, chord))
    tm.add("simple")
    history, confidence = feature_history(t, fields)

    def predict(key, state=None, tracking=False):
        offset, x = matrix(basis, history, state, tracking)
        coef = np.array(learned[key], float)
        correction = np.einsum("tnck,k->tnc", x, coef)
        length = np.linalg.norm(correction, axis=-1, keepdims=True)
        correction *= np.minimum(1.0, 0.20 * rest.sum() / np.maximum(length, 1.0e-10))
        return snap(offset + correction)

    compute("delay", lambda: predict("delay"))
    tm.add("delay")
    try:
        geometry = reconstruct(t.chains, t.material_frame, [t.start])
    except NUMERICAL as exc:
        tm.add("reconstruct")
        return finish(str(exc))
    fields = (geometry, *fields[1:])
    tm.add("reconstruct")
    cache = {}
    for name in MENUS:
        try:
            state, problem = assemble(t, fields, name, cache)
        except NUMERICAL as exc:
            tm.add(name + "/failure")
            for suffix in HEADS:
                errors[name + "_" + suffix] = str(exc)
            continue
        tm.add(name + "/physics")
        out = state[0].mean(axis=-1)
        compute(name + "_raw", snap, out)
        compute(name + "_direct", predict, name + "_direct", state)
        if problem is not None:
            for suffix in ("anchored", "gated", "transfer"):
                errors[name + "_" + suffix] = problem
        else:
            drift = state[1].mean(axis=-1)
            compute(name + "_anchored", snap, out + drift)
            compute(name + "_gated", snap, out + confidence * drift)
            compute(name + "_transfer", predict, name + "_transfer", state, True)
        tm.add(name + "/heads")
    if set(results) | set(errors) != set(METHODS):
        raise RuntimeError("Missing forecast")
    return results, errors, tm.times
