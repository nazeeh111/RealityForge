"""Check the force workflow using training-only examples and fake sensor signals."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks.io import dump, read
from experiments.tendon import run
from experiments.tendon.protocol import KEYS, METHODS, VIEW
from experiments.tendon.source import split


def simulate(out):
    if out.exists():
        raise ValueError("Use a fresh location inside work/")
    original = split("train")
    rng = np.random.default_rng(9924)
    groups = {"train": original}
    for m in ("10", "15"):
        synthetic = original.copy()
        synthetic[:, :, :6] += rng.normal(size=synthetic[:, :, :6].shape) * 0.0001
        groups[m] = synthetic
    base = out / "synthetic"
    report = out / "practice-statistics"
    # Mock every data entry point. The labels are synthetic throughout.
    codes = {x: ["synthetic"] * 4 for x in groups}
    with (
        patch.object(run, "split", side_effect=lambda key, root: groups[key]),
        patch.object(run, "fetch", return_value=b"practice"),
        patch.object(run, "audit", return_value=codes),
    ):
        run.prepare(base, out)
        run.predict(base)
        run.predict(base)
        run.score(base, out, report)
        assert read(report / "decision.json")["scores"] == len(KEYS) * len(
            METHODS
        ) * len(VIEW)
        path = base / "predicted.json"
        previous = read(path)
        changed = read(path)
        changed["clips"]["10g_0"]["methods"]["start"]["digest"] = "changed"
        dump(path, changed)
        try:
            run.committed(base)
        except ValueError:
            print("Corrupt forecast rejected")
        else:
            raise RuntimeError("Accepted a false forecast")
        dump(path, previous)
        run.committed(base)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    simulate(args.out)
