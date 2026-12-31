"""Post hoc support proposals on the already scored offset study.

Generate three virtual sphere placements from a nominal start. True contact
geometry and test trajectories are not inputs to these proposal solves.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from benchmarks.io import digest, read
from experiments.offset import rig, run
from forge.sources import DEFAULT

SHIFTS = (-9, 0, 9)
ROOT = DEFAULT / "offset/study"
DEST = DEFAULT / "support-replay"


def assumptions(t, key, mm):
    if mm not in SHIFTS:
        raise ValueError("Unknown lateral proposal")
    s = rig.nominal(t, int(key))
    return replace(s, center=[0.0, mm / 1000.0, 0.116], ball=0.050)


def owner(root):
    if read(run.LOCK) != run.freeze():
        raise ValueError("Earlier instrument changed")
    return {
        "inputs": digest(root / "inputs.json"),
        "lock": digest(run.LOCK),
        "proposals": digest(Path(__file__)),
        "driver": digest(rig.scene.paired.DRIVEN),
    }


def verify(root, out):
    keys = run.boundary(root, False)
    origin = owner(root)
    receipts = {}
    for mm in SHIFTS:
        home = out / str(mm)
        records = read(home / "complete.json")
        if set(records) != {k + "/ball" for k in keys}:
            raise ValueError("Missing candidate")
        for key in keys:
            subject = assumptions(rig.scene.paired.trials(root, key), key, mm)
            k = key + "/ball"
            document = rig.scene.completed(home / k, records[k])
            if document["identity"] != {
                "owner": origin,
                "specimen": subject.design(),
                "side": "ball",
                "commands": [list(v) for v in rig.MOVES],
            }:
                raise ValueError("Different sphere proposal")
            receipts[key, mm] = document
    return receipts


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", type=Path, default=ROOT)
    cli.add_argument("--out", type=Path, default=DEST)
    cli.add_argument("--jobs", type=int, choices=(1, 2, 3), default=1)
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    root = args.study
    out = args.out.resolve()
    if not (root / "results/verdict.json").is_file():
        cli.error("Use the already scored paired study")
    if (
        not out.is_relative_to(DEFAULT.resolve())
        or out == DEFAULT.resolve()
        or out.is_relative_to(root.resolve())
        or out.exists() != args.resume
    ):
        cli.error(
            "Choose a fresh folder under work/ or resume interrupted proposal generation"
        )
    keys = run.boundary(root, False)
    origin = owner(root)
    for mm in SHIFTS:
        objects = [assumptions(rig.scene.paired.trials(root, k), k, mm) for k in keys]
        rig.batch(out / str(mm), objects, ("ball",), rig.MOVES, origin, args.jobs)
    print("Checked additional nominal candidates", len(verify(root, out)))


if __name__ == "__main__":
    main()
