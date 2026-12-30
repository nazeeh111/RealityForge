"""Transfer residual fields between prescribed actions on similar shapes.

This code operates on anonymous starting poses and proposed drives. Only
earlier calibration specimens provide response curves or support labels.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from forge import support
from forge.questions import Choices

from ..fixture_decision import COORDS, TASKS
from ..fixture_run import SCENE

SURFACES = ("none", "plane", "ball")
FREE = slice(2, 12)
BAND = 6.0
FEE = (0.0, 30.0)
MODES = (
    "corrected",
    "empirical",
    "half",
    "shared",
    "mechanics",
    "earlier",
    "earlier_empirical",
    *SURFACES,
)
POLICIES = ("task", "motion", "blind", "none")


@dataclass
class Menu:
    # [world, action, time, node, xyz] in metres
    position: np.ndarray
    # [world, action, time] before posterior averaging
    contact: np.ndarray


@dataclass
class Archive:
    # [cable, support, action, time, node, xyz]
    actual: np.ndarray
    contact: np.ndarray
    model: np.ndarray
    linear: np.ndarray
    previous: np.ndarray
    previous_contact: np.ndarray


def linear(trials):
    """Transport each point with the motion of the two driven ends."""
    u = np.clip((np.arange(13) - 1) / 11, 0, 1)[None, :, None]
    values = []
    for t in trials:
        cmd = t.driver[:, t.fixed, 1:]
        d = cmd - t.start[1, t.fixed]
        x = t.start[1] + (1 - u) * d[:, 1:2] + u * d[:, -1:]
        x[:, t.fixed] = cmd
        values.append(x)
    return np.stack(values)


def simulate(trials):
    bank = support.candidates("switch")
    assert [h.surface for h in bank] == [s for s in SURFACES for _ in range(6)]
    out, bits = zip(
        *(support.trajectories(t, SCENE, bank, flags=True) for t in trials), strict=True
    )
    return Menu(np.stack(out, axis=1), np.stack(bits, axis=1))


def average(physics):
    return physics.position.reshape(3, 6, *physics.position.shape[1:]).mean(1)


def transfer(trials, archive):
    nominal = simulate(trials)
    base = linear(trials)
    # Same earlier response under each hypothesis. Vary how the change in
    # commands is transferred, with the full residual or a partial one.
    empirical = base[None, None] + (archive.actual - archive.linear[:, None])
    delta = (
        average(nominal)[None]
        - base[None, None]
        - (archive.model - archive.linear[:, None])
    )

    def menu(v, prob):
        x = v.reshape(-1, *base.shape).copy()
        x[:, :, :2] = base[:, :2]
        x[:, :, :, [0, 1, 12]] = base[None, :, :, [0, 1, 12]]
        return Menu(x, prob.reshape(len(x), *base.shape[:2]))

    adjusted = empirical + delta
    yield "corrected", menu(adjusted, archive.contact)
    yield "empirical", menu(empirical, archive.contact)
    yield "half", menu(empirical + 0.5 * delta, archive.contact)
    yield "shared", menu(empirical + delta.mean(axis=1, keepdims=True), archive.contact)
    yield "mechanics", nominal
    previous = base[None, None] + (archive.previous - archive.linear[:, None])
    yield "earlier", menu(previous + delta, archive.previous_contact)
    yield "earlier_empirical", menu(previous, archive.previous_contact)
    for i, name in enumerate(SURFACES):
        yield name, menu(adjusted[:, i], archive.contact[:, i])


def readings(x):
    # An observable displacement relative to the initial pose. The task
    # never gets a direct support or material label.
    return 1000.0 * np.stack(
        [x[:, a, k, i, j] - x[:, a, 1, i, j] for a, k, i, j in COORDS]
    )


def losses(menu):
    """[goal, proposed intervention, world]. Frame-averaged terminal distance
    plus a separate penalty for intervals containing a contact event.
    """
    xyz = menu.position
    contact = menu.contact[:, 3:, -20:].mean(-1).T
    vals = []
    for j, y, z in TASKS:
        goal = xyz[0, 0, 1, j].copy() * 1000
        goal[1] += y
        goal[2] = z
        d = np.linalg.norm(1000 * xyz[:, 3:, -20:, j] - goal, axis=-1).mean(-1)
        vals.append(d.T)
    return np.concatenate([np.stack(vals) + s * contact for s in FEE])


def discordance(menu):
    # Static geometry for the nominal fixture, distinct from the archived
    # peak-force event. No label from a test subject enters this check.
    x = menu.position[:, 3:, 2:]
    hit = np.zeros(x.shape[:3], bool)
    r = SCENE.radius_m
    hit[1::3] = x[1::3, ..., 2].min(-1) <= SCENE.plane_m + r
    z = x[2::3] - np.asarray(SCENE.center_m)
    d = np.diff(z, axis=-2)
    a = z[..., :-1, :]
    w = np.clip(-(d * a).sum(-1) / np.maximum(1.0e-14, (d * d).sum(-1)), 0.0, 1.0)
    hit[2::3] = (
        np.linalg.norm(a + w[..., None] * d, axis=-1).min(-1) <= SCENE.ball_m + r
    )
    return float(np.mean(hit != menu.contact[:, 3:, 2:]))


def design(menu):
    bank = Choices.build(readings(menu.position), BAND)
    values = menu.position[:, 3:, 2:, FREE, :] * 1000
    j = bank.informative(values.reshape(len(values), -1))
    weights = np.vstack([bank.weights, bank.posterior(j)])
    costs = losses(menu)
    pol = bank.policies(costs, j, len(TASKS))
    # Branches are prior, answer no, answer yes. None uses the future
    # response. A zero-probability branch reverts to the prior.
    pos = np.einsum("bw,watij->batij", weights, menu.position[:, 3:])
    hits = np.einsum("bw,wat->bat", weights, menu.contact[:, 3:])
    if not np.isfinite(pos).all() or np.abs(pos).max() > 2.0:
        raise ValueError("Invalid physical response")
    return (
        {"probe": bank.question(j), "plans": pol, "weights": weights.tolist()},
        pos,
        hits,
    )


def seal(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype="<f8").tobytes()).hexdigest()


def predict(trials, archive):
    for name, menu in transfer(trials, archive):
        doc, x, h = design(menu)
        if name in (
            "corrected",
            "shared",
            "half",
            "empirical",
            "earlier",
            "earlier_empirical",
        ):
            doc["event_disagreement"] = discordance(menu)
        doc.update(trajectory=seal(x), contact=seal(h))
        yield name, doc, x, h
