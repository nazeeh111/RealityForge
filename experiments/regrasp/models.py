"""Predictors for existing end-grasp calibration and a new set of supports."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product

import numpy as np

from benchmarks.transfer import prior
from forge.engine import Timer, calibrate, transport
from forge.equilibrium import NumericalFailure, Settings, solve
from forge.identify import Calibration, ensemble
from forge.learn import ShapePrior, train
from forge.partial import Paired
from forge.projection import project
from forge.world import Trial, axes, edges

from .response import corrected, local_maps, residual_fit

PRIMARY = "loaded"
GRID = tuple(product((4.0, 50.0, 500.0), (0.0, 0.5, 5.0, 100.0)))
FAMILIES = ("fixed", "preload", "revision", "no_material")
REFERENCES = ("earlier", "refresh_length", "refresh_bend")
MASKED = ("midpoint", "grip_prior", "end_prior", "paired", "cubature")
SCALAR = ("axis_x", "axis_y", "axis_z", "axis_selected")
TRANSFERS = ("translate", "local", "left", "right")
DIFFERENCES = ("lift", "stretch1", "stretch10", "moves", "angles")
ANGLE = np.deg2rad(20.0).item()


def candidates(kind):
    return [f"{kind}_{index:02d}" for index in range(len(GRID))]


def conventional():
    result = [
        "rigid",
        "delay",
        "delay_projected",
        "tcn",
        "tcn_aligned",
        "cubic",
        "bend_only",
        *candidates("earlier"),
    ]
    for key in FAMILIES:
        result.extend(key + "_" + m for m in ("best", "mean", "hybrid"))
    for key in ("preload", "revision"):
        result.extend(
            key + "_" + m
            for m in ("reframed", "subtract", "virtual", "virtual_subtract")
        )
    result.extend(
        mode + "_" + m + suffix
        for mode in ("fixedframe", "chord")
        for m in DIFFERENCES
        for suffix in ("", "_raw", "_loaded")
    )
    return result


def methods():
    return [
        *conventional(),
        PRIMARY,
        "jacobian",
        "quadratic",
        "residual",
        "residual_projected",
        "hinge",
        "refined",
        "twist_plus",
        "twist_minus",
        *TRANSFERS,
        *candidates("refresh_length"),
        *candidates("refresh_bend"),
        *MASKED,
        *SCALAR,
    ]


def masked_index(t):
    return t.chains[0][len(t.chains[0]) // 2]


def metric(t):
    i, j = edges(t.chains).T
    return np.linalg.norm(t.start[1, j] - t.start[1, i], axis=1)


def restore(raw, t, ell):
    x = raw.copy()
    x[:2] = t.start
    x[:, t.fixed] = t.driver[:, t.fixed, 1:]
    return project(x, t, ell)


def chord(t, style):
    u = t.driver[:, :, 1:]
    a, b, c = t.fixed
    center = (u[:, a : a + 1] + u[:, c : c + 1]) * 0.5
    if style == "fixedframe":
        basis = np.broadcast_to(np.eye(3), (len(u), 3, 3))
    elif style == "chord":
        direction = u[:, c] - u[:, a]
        direction = direction / np.maximum(
            1.0e-10, np.linalg.norm(direction, axis=1, keepdims=True)
        )
        normal = np.cross([0.0, 0.0, 1.0], direction)
        normal = normal / np.maximum(
            1.0e-10, np.linalg.norm(normal, axis=1, keepdims=True)
        )
        basis = np.stack([direction, normal, np.cross(direction, normal)], axis=-1)
    else:
        raise ValueError("Unsupported moving frame")
    h = u[:, [a, b, c]]
    local = (h - center) @ basis
    return center, basis, local - local[1]


def harmonic(t, ell):
    """Map a boundary displacement into the graph with fixed edge weights."""
    i, j = edges(t.chains).T
    eye = np.eye(len(t.start[1]))
    d = eye[i] - eye[j]
    k = (d.T / ell) @ d
    k[t.fixed] = eye[t.fixed]
    return np.linalg.solve(k, eye[t.fixed].T)


def design(t, style, kind):
    _, r, delta = chord(t, style)
    fs = [delta.reshape(len(r), -1)]
    h = t.driver[:, t.fixed, 1:]
    if kind in ("moves", "angles"):
        fs.append(((h - h[1]) @ r).reshape(len(r), -1))
    if kind == "angles":
        for delay in (2, 5, 10, 20, 40, 80, 150, 250):
            z = (h - h[np.maximum(np.arange(len(h)) - delay, 0)]) @ r
            fs.append(z.reshape(len(r), -1))
        fs.append((r - r[1]).reshape(len(r), -1))
    return np.hstack(fs)


def diff_fit(cal, grips):
    """Learn displacements from complete calibration takes, never absolute test poses."""
    proxy = [
        Trial.measured(t.chains, grips, y, t.dt)
        for t, y in zip(cal.trials, cal.y, strict=True)
    ]
    lift = harmonic(proxy[0], cal.geometry.rest)
    coefs = {}
    for style in ("fixedframe", "chord"):
        targets = []
        for t, y in zip(proxy, cal.y, strict=True):
            c, r, delta = chord(t, style)
            pose = (y - c) @ r
            targets.append((pose - pose[1] - lift @ delta)[2::4])
        y = np.vstack(targets)
        output = y.reshape(len(y), -1)
        for kind in DIFFERENCES[1:]:
            x = np.vstack([design(t, style, kind)[2::4] for t in proxy])
            scale = np.maximum(x.std(0), 0.005)
            x = x / scale
            k = 10.0 if kind == "stretch10" else 1.0
            matrix = np.linalg.solve(
                x.T @ x + len(x) * k * np.eye(x.shape[1]), x.T @ output
            )
            coefs[style + "_" + kind] = (scale, matrix)
    return lift, coefs


def diff_predict(t, ell, params):
    lift, coefs = params
    out = {}
    for style in ("fixedframe", "chord"):
        c, r, delta = chord(t, style)
        base = (t.start[1] - c[1]) @ r[1] + lift @ delta
        for kind in DIFFERENCES:
            key = style + "_" + kind
            state = base
            if kind != "lift":
                scale, matrix = coefs[key]
                correction = np.clip(design(t, style, kind) / scale, -6.0, 6.0) @ matrix
                state = base + correction.reshape(base.shape)
            raw = state @ r.transpose(0, 2, 1) + c
            raw[:2] = t.start
            raw[:, t.fixed] = t.driver[:, t.fixed, 1:]
            out[key + "_raw"] = raw
            out[key] = project(raw, t, ell)
            out[key + "_loaded"] = project(raw, t, metric(t))
    return out


def extra_grips(t):
    """Only predicted translations. No additional observations are used."""
    a, b, c = t.fixed
    ids = [*range(a + 2), b, c]
    d = t.driver[:, :, 1:].copy()
    d[:, : a + 2] = d[:, a : a + 1] + t.start[1, : a + 2] - t.start[1, a]
    d[:2] = t.start
    return Trial.measured(t.chains, ids, d, t.dt)


def still(t):
    d = t.driver.copy()
    d[2:] = d[1]
    return replace(t, driver=d)


def unavailable(t):
    return np.full((*t.driver.shape[:2], 3), np.nan)


def simulate(t, *args, **kwargs):
    """Only solver-declared numerical failures become per-method penalties."""
    try:
        return solve(t, *args, **kwargs)
    except NumericalFailure:
        return unavailable(t), np.zeros((len(t.driver), 6))


def attempt(fn, *args):
    try:
        return fn(*args)
    except ValueError as exc:
        if str(exc) != "Solver rejected diverging trajectory":
            raise
        return None


def mechanical(w, t, key):
    run = attempt(w.forecast, t)
    if run is None:
        out = {k: unavailable(t) for k in conventional() if k.startswith(key + "_")}
        best = attempt(w.members[0].predict, w.geometry, t)
        if best is not None:
            out[key + "_best"] = best
        return out
    scores, state = run
    out = {key + "_" + m: scores[m] for m in ("best", "mean", "hybrid")}
    if key not in ("revision", "preload"):
        return out
    # Keep the calibration frame by using model predictions for the released points.
    relabeled = Trial.measured(t.chains, list(w.learner.controls), state[0], t.dt)
    out[key + "_reframed"] = restore(
        w.learner.predict(relabeled, state), t, w.geometry.rest
    )
    idle = still(t)
    rest = attempt(ensemble, w.geometry, w.members, idle)
    out[key + "_subtract"] = (
        unavailable(t)
        if rest is None
        else restore(
            scores["linear"] + t.start[1] - w.learner.predict(idle, rest),
            t,
            w.geometry.rest,
        )
    )
    # Another strong control imposes a translated extension of the grip,
    # adopts the new measured lengths and subtracts a stationary prediction.
    ell = metric(t)
    geom = replace(w.geometry, rest=ell, high=ell)
    active = extra_grips(t)
    quiet = extra_grips(idle)
    active_state = attempt(ensemble, geom, w.members, active)
    quiet_state = attempt(ensemble, geom, w.members, quiet)
    front = (
        unavailable(t)
        if active_state is None
        else w.learner.predict(active, active_state)
    )
    out[key + "_virtual"] = restore(front, t, ell)
    out[key + "_virtual_subtract"] = (
        unavailable(t)
        if quiet_state is None
        else restore(front + t.start[1] - w.learner.predict(quiet, quiet_state), t, ell)
    )
    return out


def align(y, ends):
    center = y[:, list(ends)].mean(1, keepdims=True)
    return (y - center) @ axes(y, ends)


@dataclass
class System:
    worlds: dict
    rest: np.ndarray
    earlier: np.ndarray
    delay: object
    difference: tuple
    residual: tuple


def fit(ts, ys, grips, clock=None):
    if len(ts) != 8 or len(ys) != 8:
        raise ValueError("Use eight calibration takes")
    timer = clock or Timer()
    timer.start()
    cal = Calibration.prepare(ts, ys)
    prior_bank = prior()
    poses = align(np.vstack(ys), ts[0].material_frame)
    a, b = edges(ts[0].chains).T
    calibration = np.vstack(ys)
    rest = np.median(
        np.linalg.norm(calibration[:, a] - calibration[:, b], axis=-1), axis=0
    )
    timer.stop("reconstruction")
    timer.start()
    delay, _ = train(cal, controls=grips)
    timer.stop("delay_train")
    timer.start()
    difference = diff_fit(cal, grips)
    timer.stop("increment_train")
    timer.start()
    residual = residual_fit(ts, ys, grips)
    timer.stop("residual_train")
    models = {}
    for key in FAMILIES:
        models[key] = calibrate(cal, key, prior_bank, timer=timer)[0]
    return System(models, rest, poses, delay, difference, residual)


def earlier(system, t):
    """Nearest complete calibration shape after alignment on the initial trunk."""
    x = t.start[1]
    ends = t.material_frame
    v = align(t.start[1:], ends)
    j = int(np.argmin(((system.earlier - v) ** 2).sum((1, 2))))
    return (system.earlier[j] @ axes(x, ends).T + x[list(ends)].mean(0))[
        : len(t.chains[0])
    ]


def full(system, t, clock=None):
    timer = clock or Timer()
    timer.start()
    y, tr = simulate(t)
    timer.stop("loaded")
    out = {PRIMARY: y}
    timer.start()
    out.update(local_maps(t, solver=simulate))
    timer.stop("localized")
    timer.start()
    out["residual"] = corrected(t, y, system.residual)
    out["residual_projected"] = restore(out["residual"], t, metric(t))
    timer.stop("residual")
    timer.start()
    template = earlier(system, t)
    for group in REFERENCES:
        kwargs = {}
        if group != "refresh_length":
            kwargs["metric"] = system.rest[: len(t.chains[0]) - 1]
        if group != "refresh_bend":
            kwargs["reference"] = template
        for code, (k, penalty) in zip(candidates(group), GRID, strict=True):
            out[code] = simulate(t, Settings(stretch=k, socket=penalty), **kwargs)[0]
    timer.stop("template_grids")
    timer.start()
    for name in TRANSFERS:
        out[name] = simulate(t, Settings(transport=name))[0]
    for name, opt in {
        "hinge": Settings(socket=0.0),
        "refined": Settings(iterations=96),
        "cubic": Settings(iterations=0),
        "bend_only": Settings(stretch=0.0),
        "twist_plus": Settings(roll_left=ANGLE, roll_right=ANGLE),
        "twist_minus": Settings(roll_left=-ANGLE, roll_right=-ANGLE),
    }.items():
        out[name] = simulate(t, opt)[0]
    timer.stop("ablations")
    timer.start()
    out["rigid"] = transport(t)
    out["delay"] = system.delay.predict(t)
    out["delay_projected"] = project(
        out["delay"], t, system.worlds["revision"].geometry.rest
    )
    timer.stop("delay_rollout")
    timer.start()
    out.update(
        diff_predict(t, system.worlds["revision"].geometry.rest, system.difference)
    )
    timer.stop("increment_rollout")
    for name in FAMILIES:
        timer.start()
        out.update(mechanical(system.worlds[name], t, name))
        timer.stop(name + "/transfer")
    return out, tr


def completion_prior(ts, ys):
    return Paired.fit(ts, ys), ShapePrior.fit(ts, ys)


def complete(priors, t):
    """Caller supplies a masked trial. No complete poses or extra scalar."""
    paired, original = priors
    p = paired.condition(t)
    i = p.index
    if i != masked_index(t) or np.any(t.start[:, i]):
        raise ValueError("Expected a zeroed missing landmark")
    hidden = t.start.copy()
    hidden[:, i] = np.nan
    midpoint = t.start.copy()
    midpoint[:, i] = 0.5 * (t.start[:, i - 1] + t.start[:, i + 1])
    initial = {"midpoint": midpoint, "paired": p.trial(t).start}
    for k, frame in [("grip_prior", t.frame), ("end_prior", t.material_frame)]:
        initial[k] = np.stack([original.condition(x, frame)[0] for x in hidden])
    out = {k: simulate(replace(t, start=x))[0] for k, x in initial.items()}
    cloud = np.stack([simulate(p.trial(t, v))[0] for v in p.points()])
    out["cubature"] = cloud.mean(0)
    out["cubature"][:2] = initial["paired"]
    return out, p


def scalar(t, p, axis, reading):
    # One scalar at frame 1 is the only newly supplied datum.
    q, _ = p.update(axis, reading)
    return simulate(q.trial(t))[0]
