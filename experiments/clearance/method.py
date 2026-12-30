"""Decision rules with no access to references for the new specimens."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from benchmarks.io import digest, read
from experiments import fixture_data as sim
from experiments.fixture_decision import COORDS, TASKS
from experiments.touch import method as motion
from forge.banks import decide
from forge.questions import Choices

from . import rig

FEE = 30
PRICE = 0.25
BIAS = 2.0
WIDTH = 6.0
MODES = (
    "corrected",
    "shared",
    "empirical",
    "half",
    "mechanics",
    "none",
    "plane",
    "ball",
    "local",
)
RULES = (
    "fixed",
    "mix",
    "protect",
    "unrestricted",
    "option",
    "prior",
    "uniform",
    "common",
    "priced",
    "motion",
)
# The probe reads the height change at the midpoint. Both the diagnostic
# action and the instant can be chosen. It cannot use a force sensor.
SITES = [i for i, (_, _, m, d) in enumerate(COORDS) if m == 6 and d == 2]


def read_library():
    records = read(rig.ARCHIVE / "references.json")
    if set(records) != {
        f"{k:03d}/{s}" for k in range(rig.HISTORY[1]) for s in rig.KNOWN
    }:
        raise ValueError("Missing history")
    actual, contact, model, linear, shapes = [], [], [], [], []
    for specimen in sim.specimens(*rig.HISTORY):
        actions = rig.trials(specimen, rig.OLD)
        model.append(motion.average(motion.simulate(actions)))
        linear.append(motion.linear(actions))
        shapes.append(actions[0].start[1])
        data, flags = [], []
        for h in rig.KNOWN:
            key = f"{specimen.idx:03d}/{h}"
            home = rig.ARCHIVE / key
            stamp = read(home / "receipt.json")
            if (
                digest(home / "receipt.json") != records[key]
                or stamp["stamp"] != rig.identity()
                or stamp["spec"] != specimen.design()
                or stamp["surface"] != h
                or stamp["old"] is not True
                or digest(home / "motion.npz") != stamp["motion"]
            ):
                raise ValueError("Different library")
            with np.load(home / "motion.npz", allow_pickle=False) as z:
                np.testing.assert_allclose(
                    z["xyz"][:, :2],
                    np.stack([t.start for t in actions]),
                    atol=1e-10,
                    rtol=0,
                )
                data.append(z["xyz"])
                flags.append(z["force"] > 0.005)
        actual.append(data)
        contact.append(flags)
    y, e, f, b, v = map(np.stack, (actual, contact, model, linear, shapes))
    return motion.Archive(y, e, f, b, y, e), v


@dataclass
class Forecast:
    tag: str
    plans: list
    question: dict
    poses: np.ndarray
    contact: np.ndarray

    def manifest(self):
        return {
            "tag": self.tag,
            "plans": self.plans,
            "question": self.question,
            "poses": motion.seal(self.poses),
            "contact": motion.seal(self.contact),
        }


def options(trials, archive, shapes):
    for name, menu in motion.transfer(trials, archive):
        if name not in MODES:
            continue
        n = len(menu.position)
        labels = np.arange(n) % 3
        if name == "mechanics":
            labels = np.arange(n) // 6
        if name in rig.KNOWN:
            labels = np.zeros(n, int)
        weights = (np.unique(labels)[:, None] == labels[None, :]).astype(float)
        weights /= weights.sum(1, keepdims=True)
        yield name, menu, weights
        if name == "corrected":
            # Smooth conditional empirical model, learned from the same
            # histories. The kernel compares the complete starting shapes.
            d2 = np.square((shapes - trials[0].start[1]) * 1000).sum(-1).mean(-1)
            local = weights * np.repeat(np.exp(-0.5 * d2 / 10.0**2), 3)
            yield "local", menu, local / local.sum(1, keepdims=True)


def fixed(a):
    return {"distribution": [float(j == a) for j in range(6)]}


def binary(q):
    if q["no"] == q["yes"]:
        return fixed(q["no"])
    return {k: q[k] for k in ("site", "cut", "no", "yes")}


def common_with_skip(prior, branch, price):
    """A common design can be declined after the goal is known."""
    value = np.minimum(prior[:, None], branch + price).mean(0)
    return int(value.round(10).argmin())


def priced(q, cost):
    prior = cost @ q.weights
    above = cost @ q.high.T
    both = above.min(1) + (prior[:, :, None] - above).min(1)
    k = common_with_skip(prior.min(1), both, PRICE)
    return q.policies(cost, k)


def plan(c, z, weights, nominal):
    b = decide(weights, c, z, width=WIDTH, bias=BIAS, price=PRICE)
    yes = b["measure"]
    use = b["site"] >= 0 and b["best"] + PRICE < b["fixed"] - 1.0e-7
    mix = {"distribution": b["mix"]}
    base = fixed(b["base"])
    # Only option may fall back to a randomized move. It is a mathematical
    # comparison with an expected cost, not the deployed deterministic rule.
    result = {
        "fixed": base,
        "mix": mix,
        "protect": binary(b) if yes else base,
        "unrestricted": binary(b) if use else base,
        "option": binary(b) if yes else mix,
        "prior": fixed(nominal["none"]["no"]),
    }
    for key, label in (
        ("task", "uniform"),
        ("blind", "common"),
        ("priced", "priced"),
        ("motion", "motion"),
    ):
        q = nominal[key]
        result[label] = (
            binary(q)
            if q["estimated"] + PRICE < nominal["none"]["estimated"] - 1.0e-7
            else result["prior"]
        )
    return result


def predict(trials, library):
    for name, m, w in options(trials, *library):
        pos = m.position[:, 3:, 2:, 2:12] * 1000
        z = motion.readings(m.position)[SITES]
        c = motion.losses(m)[len(TASKS) :]
        q = Choices.build(z, WIDTH, w.mean(0))
        j = q.informative(pos.reshape(len(pos), -1))
        post = np.vstack((q.weights, q.posterior(j)))
        nom = q.policies(c, j)
        for v, r in zip(nom, priced(q, c), strict=True):
            v["priced"] = r["motion"]
        plans = [plan(row, z, w, n) for row, n in zip(c, nom, strict=True)]
        # Anonymous prediction of free points. Contacts are event flags,
        # never inferred by reading the current simulator's test reactions.
        free = np.einsum("kn,natij->katij", post, pos)
        contact = np.einsum("kn,nat->kat", post, m.contact[:, 3:, 2:])
        if not np.isfinite(free).all() or abs(free).max() > 2000:
            raise ValueError("Invalid trajectory")
        yield Forecast(name, plans, q.question(j), free, contact)
