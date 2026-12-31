"""Check retrospective limits and recovery using only scalar summary tables."""

from __future__ import annotations

import argparse
import math
import re
from itertools import product
from pathlib import Path

import numpy as np

from benchmarks.io import digest, read
from forge.sources import ROOT
from scripts.check_board import indexed, match, require, table

STUDY = ROOT / "results/offset"
PATH = ROOT / "results/exploratory/support"
SIDES = ("minus", "plus", "absent", "ball")
NAMES = ("initial", "center", "closest", "survivors")
MEASURES = (
    "mm",
    "edge_mm",
    "change_mm",
    "late_mm",
    "peak_mm",
    "brier",
    "outside",
    "hits",
    "false",
    "miss",
)
WEIGHTS = np.array([1, 2, 3, 2, 1])
LEVELS = np.arange(-4, 5, 2)
SHIFTS = np.array(list(product(LEVELS, repeat=2)))
FREQ = np.outer(WEIGHTS, WEIGHTS).ravel()


def gaps(row):
    g = np.array([[float(row[t + str(i)]) for t in ("y", "z")] for i in range(3)])
    require(np.isfinite(g).all(), "Non-finite displacement errors")
    return g


def grade(row):
    a = np.asarray([float(row[v]) for v in MEASURES])
    require(
        np.isfinite(a).all() and a.min() >= 0 and max(a[5:7]) <= 1 + 1e-9,
        "Invalid score",
    )
    require(
        sum(a[7:]) <= 159 + 1e-9 and a[4] >= max(a[0], a[3]) - 1e-9, "Bad intervals"
    )
    return a


def tally(selected):
    return np.bincount(selected, weights=FREQ, minlength=8).astype(int)


def recompute(before, added):
    # Differences of two ternary perturbations give five levels with
    # multiplicities 1,2,3,2,1. Count distinct differences, then expand.
    old = np.max(abs(SHIFTS[:, None] + before), axis=2)
    new = np.max(abs(SHIFTS[:, None] + added), axis=2)
    rejected = old.min(1) > 10.0 + 1.0e-8
    ids = np.array([1, 2, 4])
    return {
        "initial": tally(np.zeros(25, int)),
        "center": tally(2 * rejected),
        "closest": tally(
            ((new <= new.min(1, keepdims=True) + 1.0e-8) @ ids) * rejected
        ),
        "survivors": tally(((new <= 10.0 + 1.0e-8) @ ids) * rejected),
    }


def verify(path=PATH, study=STUDY):
    names = [f"{i:03d}" for i in range(24)]
    src = indexed(table(study / "motion.csv"), "case", "side", "rule")
    proof = read(path / "receipt.json")
    require(
        proof["scope"] == "post hoc simulated stress"
        and proof["source"] == digest(study / "receipt.json")
        and proof["method"] == digest(ROOT / "scripts/support_audit.py")
        and proof["new_models"] == digest(ROOT / "scripts/support_replay.py")
        and len(proof["proposals"]) == 3
        and all(re.fullmatch("[0-9a-f]{64}", v) for v in proof["proposals"]),
        "Source mismatch",
    )
    check = indexed(table(path / "checks.csv"), "case", "side", "frame")
    lower = indexed(table(path / "ambiguity.csv"), "case")
    added = indexed(table(path / "shifts.csv"), "case", "side")
    choices = indexed(table(path / "updates.csv"), "case", "side", "rule")
    detail = indexed(table(path / "subsets.csv"), "case", "side", "mask")
    quality = indexed(table(path / "quality.csv"), "case", "shift")
    require(
        set(check) == set(product(names, SIDES, ("65", "105", "145")))
        and set(added) == set(product(names, SIDES))
        and set(quality) == set(product(names, ("-9", "0", "9")))
        and set(lower) == set(product(names))
        and set(choices) == set(product(names, SIDES, NAMES))
        and set(detail) == set(product(names, SIDES, map(str, range(1, 8)))),
        "Unexpected inventory",
    )
    require(
        all(
            0 <= float(r[t]) < math.inf
            for r in quality.values()
            for t in (
                "clearance_mm",
                "peak_N",
                "tracking_mm",
                "depth_mm",
                "accel_m_s2",
                "cpu_s",
                "child_s",
                "wall_s",
            )
        ),
        "Invalid simulation diagnostics",
    )
    for key in names:
        info = lower[key,]
        old = src[key, "absent", "mechanics_joint"]
        new = src[key, "ball", "mechanics_joint"]
        for j in range(2):
            item = "gap" + str(3 * j)
            match(info["gap" + str(j)], float(new[item]) - float(old[item]))
        match(info["event_rate"], (float(new["hits"]) + float(new["miss"])) / 159.0)
        require(
            0
            <= float(info["all_box_mm"])
            <= float(info["box_mm"])
            <= float(new["mm"]) + 1.0e-8
            and 0 <= float(info["trajectory_mm"]) <= float(info["max_mm"]) < math.inf,
            "Impossible motion lower bound",
        )
        for h in SIDES:
            for at in ("65", "105", "145"):
                row = check[key, h, at]
                v = gaps(row)
                for name, ix in (("y", [0]), ("z", [1]), ("both", [0, 1])):
                    match(row[name + "_min"], float(abs(v[:, ix]).max(1).min()))
                    fail = (
                        (np.abs((SHIFTS[:, None] + v)[:, :, ix]) > 10.0 + 1.0e-8)
                        .any(2)
                        .all(1)
                    )
                    require(
                        int(row[name + "_reject"]) == int(FREQ[fail].sum()),
                        "Rejection count changed",
                    )
            forecast = grade(src[key, h, "mechanics_joint"])
            variants = np.vstack(
                (forecast, *(grade(detail[key, h, str(i)]) for i in range(1, 8)))
            )
            require(
                np.ptp(variants[:, 7] + variants[:, 9]) < 1.0e-8,
                "Contact counts differ",
            )
            for arm, counts in recompute(
                gaps(check[key, h, "145"]), gaps(added[key, h])
            ).items():
                row = choices[key, h, arm]
                require(
                    np.array_equal(counts, [int(row[f"count{i}"]) for i in range(8)]),
                    "New choices disagree",
                )
                np.testing.assert_allclose(
                    grade(row), counts @ variants / 81, atol=1e-9, rtol=0
                )
    print(
        "Exploratory support audit",
        len(choices),
        "updates",
        len(check),
        "diagnostic cases",
        len(quality),
        "new simulation batches",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, default=PATH)
    cli.add_argument("--study", type=Path, default=STUDY)
    cfg = cli.parse_args()
    verify(cfg.report, cfg.study)
