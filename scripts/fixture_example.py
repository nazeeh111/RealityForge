"""Create an offline, redistributable support identification exercise.

Uses the synthetic development fixture exclusively. Never accepts personal
recordings or benchmark responses intended for a private checkout.
"""

from __future__ import annotations

import json
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path

import numpy as np

from benchmarks.io import digest, read
from benchmarks.metrics import score
from experiments.fixture_data import GRIPS, PROGRAMS, action, specimens
from experiments.fixture_run import DEV, SCENE
from forge.capture import Capture
from forge.lab import replay
from forge.support import reconstruct_support


def example(folder):
    spec = next(specimens(*DEV))
    source = folder / "oracle/000/ball"
    meta = read(source / "index.json")
    if (
        meta["spec"] != spec.design()
        or meta["lock"] != "development"
        or meta["support"] != "ball"
        or meta["sim"] != digest(source / "result.npz")
    ):
        raise ValueError("Wrong synthetic source")
    with np.load(source / "result.npz", allow_pickle=False) as data:
        xyz = data["xyz"]
    samples = []
    for j, cmd in enumerate(PROGRAMS):
        t = action(spec, cmd)
        points = xyz[j].copy()
        points[:, t.fixed] = t.driver[:, t.fixed, 1:]
        samples.append(
            Capture(
                f"Reset {cmd[0]}",
                t.chains,
                list(GRIPS),
                t.dt,
                points,
                {"kind": "simulation", "label": "MuJoCo · synthetic"},
            )
        )
    take = samples[7]
    doc = reconstruct_support(take, samples[:3], SCENE)
    doc["label"] = "Hidden support"
    doc["source"]["note"] += (
        " Reference generated in MuJoCo with a ball below an articulated chain. "
        "The distal grip displays its commanded position. See the fixture study for actuator tracking error."
    )
    t, p = replay(doc)
    doc["metrics"] = score(t, p, take.xyz)
    return doc, samples


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("work/fixture-dev"))
    p.add_argument("--out", type=Path, default=Path("work/fixture.json"))
    p.add_argument("--tutorial", type=Path)
    args = p.parse_args()
    doc, captures = example(args.run)
    print("Synthetic exercise", doc["metrics"]["mm"], "mm")
    for item, w in zip(doc["world"]["members"], doc["world"]["weights"]):
        print(item["surface"], round(item["support_fit_mm"], 3), round(w, 3))
    if args.tutorial:
        args.tutorial.mkdir(parents=True, exist_ok=True)
        for a, c in zip(PROGRAMS, captures):
            with (args.tutorial / (a[0] + ".json")).open("x") as f:
                json.dump(c.to_dict(), f, allow_nan=False, separators=(",", ":"))
        with (args.tutorial / "survey.json").open("x") as f:
            json.dump(asdict(SCENE), f, indent=2)
    with args.out.open("x") as f:
        json.dump(doc, f, allow_nan=False, separators=(",", ":"))
