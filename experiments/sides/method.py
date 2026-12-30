"""Estimation using anonymous starting poses and an archive from one rail only."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from benchmarks.io import digest, read
from experiments.touch.method import linear, seal
from forge.questions import Choices

from . import rig

MODES = (
    "reflected",
    "uniform",
    "half",
    "transport",
    "shared",
    "mechanical",
    "collapsed",
    "minus",
    "plus",
    "shape_only",
    "unturned",
)
OBSERVATIONS = ("none", "fixed", "active", "matched")
WIDTH = 6.0
SITES = tuple((a, t, j) for a in range(3) for t in (65, 105, 145) for j in (1, 2))
FIXED = SITES.index((1, 145, 2))
INTERNAL = slice(2, 12)


@dataclass
class Bank:
    x: np.ndarray
    events: np.ndarray
    base: np.ndarray
    transport: np.ndarray
    shape: np.ndarray


def extract(folder):
    with np.load(folder / "motion.npz", allow_pickle=False) as data:
        x = data["xyz"]
        events = data["force"] > 0.005
    if (
        x.shape != (9, 161, 13, 3)
        or events.shape != (9, 161)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Incomplete archive")
    return x, events


def library():
    originals = rig.history()
    nominal = read(rig.NOMINAL / "complete.json")
    if set(originals) != set(nominal):
        raise ValueError("Missing pairs")
    a, h, b, u, shapes = [], [], [], [], []
    for k in sorted(originals):
        old = rig.original(k)
        rig.completed(old, originals[k])
        folder = rig.NOMINAL / k
        r = rig.completed(folder, nominal[k])
        x, event = extract(old)
        s = rig.known_shape(x[0, :2])
        expected = {
            "owner": {"source": originals[k], **rig.config()},
            "specimen": s.design(),
            "side": "minus",
            "commands": [list(c) for c in rig.OLD],
        }
        if r["identity"] != expected:
            raise ValueError("Nominal archive changed")
        f, _ = extract(folder)
        v = linear(rig.earlier.trials(s, rig.OLD))
        for values in (x, f):
            np.testing.assert_allclose(values[:, :2], v[:, :2], rtol=0, atol=1.0e-10)
        a.append(x)
        h.append(event)
        b.append(f)
        u.append(v)
        shapes.append(s.pose())
    return Bank(*map(np.stack, (a, h, b, u, shapes)))


def pairings(trials):
    """Nearest pair of displacements in the coordinate frame of the library."""
    prior = np.array([p[1:] for p in rig.OLD], float)
    query = np.stack(
        [(t.driver[-1, [0, 12], 1:] - t.start[1, [0, 12]]) * 1000 for t in trials]
    )
    return np.stack(
        [
            np.square((query * v).reshape(len(trials), 1, 6) - prior)
            .sum(-1)
            .round(8)
            .argmin(1)
            for v in (np.ones(3), rig.FLIP)
        ]
    )


def variants(start, laws, nominal, library_data):
    """Generate competing menus. Only guesses from the nominal instrument enter here."""
    n = len(library_data.x)
    if len(laws) != 9 or any(not np.array_equal(a.start, start) for a in laws):
        raise ValueError("Unexpected plan")
    address = pairings(laws)
    loc = linear(laws)
    packed = np.stack([x[0] for x in nominal])
    flags = np.stack([x[1] for x in nominal])

    def conditional(i):
        sign = np.ones(3) if i == 0 else rig.FLIP
        old = address[i]
        hist = library_data.x[:, old]
        error = hist - library_data.base[:, old]
        shift = hist - library_data.transport[:, old]
        response = packed[i] + sign * error
        empirical = loc + sign * shift
        event = library_data.events[:, old].astype(float)
        weight = np.exp(
            -np.square((library_data.shape - start[1] * sign) * 1000).sum(-1).mean(1)
            / 200
        )
        return response, empirical, event, weight / weight.sum()

    p, e, h, w = [np.stack(q) for q in zip(conditional(0), conditional(1), strict=True)]
    w = w / 2

    def clean(name, x, f, weights):
        z = x.reshape(-1, *loc.shape).copy()
        z[:, :, :2] = loc[:, :2]
        z[:, :, :, list(rig.sim.GRIPS)] = loc[None, :, :, list(rig.sim.GRIPS)]
        if not np.isfinite(z).all() or np.abs(z).max() > 2.0:
            raise ValueError("Invalid forecast")
        return name, z, f.reshape(-1, *loc.shape[:2]), weights.ravel()

    blend = 0.5 * (flags[:, None] + h)
    yield clean("reflected", p, blend, w)
    yield clean("uniform", p, blend, np.ones_like(w) / (2 * n))
    yield clean("half", 0.5 * (p + e), blend, w)
    yield clean("transport", e, h, w)
    yield clean("shared", e + (p - e).mean(0), blend, w)
    yield clean("mechanical", packed, flags, np.array([0.5, 0.5]))
    # Marginalize the mounting position before asking. There remains one
    # world per earlier object. This need not produce a physical shape.
    marginal = w.sum(0)
    coeff = w / marginal[None, :]
    yield clean(
        "collapsed",
        np.einsum("ij,ijatpk->jatpk", coeff, p),
        np.einsum("ij,ijat->jat", coeff, blend),
        marginal,
    )
    for i, name in enumerate(rig.SIGNS):
        yield clean(name, p[i], blend[i], w[i] * 2)
    # Change only the sign of the lateral component of the residual.
    altered = p.copy()
    altered[1, ..., 1] = 2 * packed[1, ..., 1] - p[1, ..., 1]
    yield clean("unturned", altered, blend, w)
    # Same nominal physics, but mistakenly copy each discrepancy without
    # reflecting it or looking up the reflected action.
    yield clean(
        "shape_only",
        packed[:, None] + (p[0] - packed[0]),
        0.5 * (flags[:, None] + h[0]),
        np.broadcast_to(w[0], w.shape),
    )


def sensor(x):
    return 1000 * np.stack([x[:, a, t, 6, j] - x[:, a, 1, 6, j] for a, t, j in SITES])


def update(values, index, prior):
    prob = np.clip(0.5 + (values[index["site"]] - index["cut"]) / (2 * WIDTH), 0, 1)
    mass = np.stack([prior * (1 - prob), prior * prob])
    return np.stack([prior if row.sum() < 1.0e-12 else row / row.sum() for row in mass])


def proposal(name, x, f, prior, common=None):
    q = Choices.build(sensor(x), WIDTH, prior)
    path = x[:, 3:, 2:, INTERNAL, :] * 1000
    j = q.informative(path.reshape(len(x), -1))
    fixed = float(prior @ sensor(x)[FIXED])
    shared = q.question(j) if common is None else common
    fixed_question = {"site": FIXED, "cut": fixed}
    weights = np.vstack(
        [
            prior,
            update(sensor(x), fixed_question, prior),
            q.posterior(j),
            update(sensor(x), shared, prior),
        ]
    )
    pose = np.einsum("ij,jatnd->iatnd", weights, path)
    hit = np.einsum("ij,jat->iat", weights, f[:, 3:, 2:])
    doc = {
        "method": name,
        "active": q.question(j),
        "fixed": fixed_question,
        "matched": shared,
        "position": seal(pose),
        "event": seal(hit),
        "weights": seal(weights),
    }
    return doc, pose, hit


def predictions(trials, base, library_data):
    bundles = [extract(base / h) for h in rig.SIGNS]
    query = None
    for args in variants(trials[0].start, trials, bundles, library_data):
        result = proposal(*args, common=query)
        if query is None:
            if args[0] != "reflected":
                raise ValueError("Set the common question before controls")
            query = result[0]["active"]
        yield result


def nominal(root, k, trials, identity):
    """One prescribed-mass hypothesis per side, without a material label."""
    subject = rig.known_shape(trials[0].start)
    for a, b in zip(trials, rig.earlier.trials(subject, rig.NEW), strict=True):
        np.testing.assert_allclose(a.driver, b.driver, rtol=0, atol=1.0e-10)
    stamps = {}
    for side in rig.SIGNS:
        path = root / "template" / k / side
        rig.generate(path, subject, rig.NEW, side, identity)
        stamps[side] = digest(path / "receipt.json")
    return stamps
