"""New grip programs for a prospective replication of the compression check."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks.io import digest, read
from experiments.offset import rig as old
from experiments.offset import run as previous
from forge.sources import DEFAULT

HOME = DEFAULT / "expansion"
HYPOTHESES = ("original", "stiff", "sphere")
TRUTH = "reference"
SITES = (-9, 0, 9)
MOVES = (
    *old.MOVES[:3],
    ("veer", 25, -70, -25, -45, -35, -60),
    ("reverse", 15, 54, -38, -33, 90, -51),
    ("sink", 33, -7, -32, -15, 1, -54),
    ("carry", 50, 38, -42, -47, 5, -25),
    ("cross", 25, -39, -26, -26, 62, -43),
    ("return", 33, 45, -41, -19, -52, -39),
)
DEV = old.EXAMPLE


def signature():
    if previous.freeze() != read(previous.LOCK):
        raise ValueError("Changed instruments")
    return {
        "method": digest(Path(__file__)),
        "old": digest(previous.LOCK),
        "binary": digest(old.scene.paired.DRIVEN),
    }


def nominal(t, index):
    result = replace(old.scene.known_shape(t[0].start), idx=index)
    for entered, expected in zip(
        t, old.scene.earlier.trials(result, MOVES), strict=True
    ):
        np.testing.assert_allclose(
            entered.driver, expected.driver, rtol=0, atol=1.0e-12
        )
        np.testing.assert_allclose(entered.start, expected.start, rtol=0, atol=1.0e-12)
    return result


def layouts(subject, name):
    if name == TRUTH:
        for h in old.ALL:
            yield h, subject, h
    elif name == "sphere":
        for y in SITES:
            yield (
                str(y),
                replace(subject, center=[0.0, y / 1000.0, 0.116], ball=0.050),
                "ball",
            )
    elif name in ("original", "stiff"):
        if name == "stiff":
            subject = replace(
                subject, stiffness=10.0**-1.5, density=0.07, drag=0.00023, radius=0.006
            )
        for h in old.MODES:
            yield h, subject, h
    else:
        raise ValueError("Unknown arm")


def location(root, name, subject, label):
    k = f"{subject.idx:03d}"
    return root / name / k / label


def job(data):
    root, name, person, label, h, owner = data
    # Reuse the earlier numerical generator without changing its input contract.
    folder = location(root, name, person, label)
    token = {**owner, "stage": name, "label": label}
    _, receipt = old.generate((folder, person, h, MOVES, token))
    return f"{name}/{person.idx:03d}/{label}", receipt


def folder(root, name, subject, label, h):
    return location(root, name, subject, label) / f"{subject.idx:03d}" / h


def simulate(root, roster, stages, owner, jobs):
    tasks = [
        (root, name, person, l, h, owner)
        for subject in roster
        for name in stages
        for l, person, h in layouts(subject, name)
    ]
    group = root / ("outcomes" if TRUTH in stages else "templates")
    with ProcessPoolExecutor(jobs) as executor:
        old.scene.group(executor, group, job, tasks)


def records(root, roster, stages, owner):
    index = read(
        root / ("outcomes" if TRUTH in stages else "templates") / "complete.json"
    )
    out = {}
    for subject in roster:
        k = f"{subject.idx:03d}"
        for name in stages:
            for label, obj, h in layouts(subject, name):
                place = folder(root, name, obj, label, h)
                identity = {
                    "owner": {**owner, "stage": name, "label": label},
                    "commands": [list(m) for m in MOVES],
                    "side": h,
                    "specimen": obj.design(),
                }
                row = old.scene.completed(place, index[f"{name}/{k}/{label}"])
                if row["identity"] != identity:
                    raise ValueError("Different command, fixture or object")
                out[k, name, label] = row
    if len(out) != len(index):
        raise ValueError("Incomplete roster")
    return out


def load(root, subject, name):
    poses = []
    contacts = []
    planned = old.scene.earlier.trials(subject, MOVES)
    for label, obj, h in layouts(subject, name):
        path = folder(root, name, obj, label, h)
        from experiments.sides.method import extract

        x, flag = extract(path)
        np.testing.assert_allclose(
            x[:, :2], np.stack([a.start for a in planned]), rtol=0, atol=1.0e-10
        )
        np.testing.assert_allclose(
            x[:, :, :2],
            np.stack([a.driver[:, :2, 1:] for a in planned]),
            rtol=0,
            atol=1.0e-9,
        )
        poses.append(x)
        contacts.append(flag)
    return np.stack(poses), np.stack(contacts)
