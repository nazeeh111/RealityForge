"""Audit the side, motion, contact and camera comparison without the simulator."""

from __future__ import annotations

import argparse
import itertools
import math
import re
from pathlib import Path

import numpy as np

from benchmarks.io import read
from experiments.sides import run
from forge.sources import ROOT
from scripts.check_board import indexed, match, require, table

MODELS = (
    "mechanical",
    "uniform",
    "reflected",
    "collapsed",
    "transport",
    "shape_only",
    "unturned",
    "shared",
    "minus",
    "plus",
    "half",
)
RULES = ("active", "fixed", "none", "matched")
MAIN = "reflected_active"
D = ROOT / "results/sides"
SETS = {
    "paired": ("minus", "plus"),
    "reversed": ("plus",),
    "original": ("minus",),
    "absent": ("absent",),
}
ALL = {m + "_" + r for m in MODELS for r in RULES}
NOREAD = {m + "_none" for m in MODELS}
OBS = {m + "_" + s for m in MODELS for s in ("fixed", "active")} - {MAIN}
TESTS = {
    "sensing": NOREAD,
    "placement": {m + "_" + r for m in ("minus", "plus", "collapsed") for r in RULES},
    "other_bit": OBS,
    "same_observation": {m + "_matched" for m in MODELS if m != "reflected"},
    "vector": {"unturned_matched"},
    "transfer": {"mechanical_active"},
    "reflection": {"shape_only_active"},
    "adjustment": {"shared_active"},
    "choice": {"reflected_fixed"},
    "weighting": {"uniform_active"},
    "camera": NOREAD,
    "camera_bit": OBS,
}


def inventory(folder, keys):
    rows = indexed(table(folder / "motion.csv"), "case", "side", "method")
    require(
        set(rows) == set(itertools.product(keys, ("minus", "plus", "absent"), ALL)),
        "Motion rows missing",
    )
    for (k, scene, method), r in rows.items():
        for col, n in r.items():
            if col in ("case", "side", "method"):
                continue
            require(math.isfinite(float(n)), "Nonfinite statistic")
            if col not in ("site", "cut_mm"):
                require(float(n) >= 0, "Negative statistic")
        for col in ("brier", "outside", "yes"):
            require(float(r[col]) <= 1.0 + 1e-10, "Invalid rate")
        require(
            float(r["peak_mm"]) + 1.0e-10 >= max(float(r["late_mm"]), float(r["mm"])),
            "Wrong peak",
        )
        events = float(r["hits"]) + float(r["miss"])
        ref = rows[k, scene, MAIN]
        match(events, float(ref["hits"]) + float(ref["miss"]))
        require(events + float(r["false"]) <= 159.0 + 1e-9, "Too many intervals")
        if scene == "absent":
            match(events, 0.0)
        require(0 <= int(r["site"]) < 18 or method.endswith("_none"), "Invalid sensor")
        if method.endswith("_none"):
            require(
                int(r["site"]) == -1 and float(r["cut_mm"]) == float(r["yes"]) == 0.0,
                "Unexpected measurement",
            )
        if method.endswith("_fixed"):
            require(int(r["site"]) == 11, "Wrong fixed time or axis")
        if method.endswith("_matched"):
            for f in ("site", "cut_mm", "yes"):
                require(r[f] == ref[f], "Common question mismatch")
            if method == "reflected_matched":
                for f in ("mm", "change_mm", "late_mm", "edge_mm", "brier", "outside"):
                    match(r[f], float(ref[f]))
        raw = rows[k, "minus", method]
        for field in ("site", "cut_mm"):
            require(r[field] == raw[field], "Question changed with hidden support")
    quality = indexed(table(folder / "quality.csv"), "phase", "case", "side")
    trainkeys = [f"{i:03d}" for i in range(24)]
    expected = (
        set(itertools.product(("archive", "nominal_old"), trainkeys, ("minus",)))
        | set(itertools.product(("nominal",), keys, ("minus", "plus")))
        | set(itertools.product(("test",), keys, ("minus", "plus", "absent")))
    )
    require(set(quality) == expected, "Missing a case or quality check")
    valid = {}
    for address, r in quality.items():
        for f in ("peak_N", "tracking_mm", "accel_m_s2", "depth_mm", "clearance_mm"):
            require(
                math.isfinite(float(r[f]))
                and (float(r[f]) >= 0.0 or f == "clearance_mm"),
                "Invalid diagnostic",
            )
        valid[address] = (
            float(r["peak_N"]) <= 5.0
            and float(r["tracking_mm"]) <= 5.0
            and float(r["accel_m_s2"]) <= 0.01
            and float(r["depth_mm"]) <= 1.0
            and float(r["clearance_mm"]) > 0.0
        )
    costs = indexed(table(folder / "timing.csv"), "phase", "case", "side")
    require(
        set(costs)
        == expected
        | {(k, "all", "all") for k in ("prepare", "library", "score")}
        | {("prediction", k, "all") for k in keys},
        "Incomplete cost",
    )
    require(
        all(
            0 <= float(r[k]) < math.inf
            for r in costs.values()
            for k in ("cpu_s", "child_s", "wall_s")
        ),
        "Invalid cost",
    )
    return rows, valid


def estimate(keys, rows, valid, scenes, sample):
    good = all(
        ok
        for (phase, _, side), ok in valid.items()
        if phase != "test" or side in scenes
    )

    def curve(name, metric):
        return np.array(
            [np.mean([float(rows[k, s, name][metric]) for s in scenes]) for k in keys]
        )

    comparisons = {}
    for key, others in TESTS.items():
        roster = sorted(others)
        field = "outside" if key.startswith("camera") else "mm"
        y = curve(MAIN, field)
        gains = np.column_stack([curve(r, field) - y for r in roster])
        j = int(gains.mean(0).argmin())
        rival = roster[j]
        gain = float(gains[:, j].mean())
        before = float(curve(rival, field).mean())
        win = int(np.count_nonzero(gains[:, j] > 1.0e-9))
        interval, frequencies = None, {}
        if sample is not None:
            x = sample @ gains
            interval = np.percentile(x.min(1), [2.5, 97.5]).tolist()
            frequencies = dict(
                zip(
                    roster,
                    np.bincount(x.argmin(1), minlength=len(roster)).tolist(),
                    strict=True,
                )
            )
        tests = {
            "absolute": gain >= (0.05 if field == "outside" else 1.0),
            "relative": gain >= before * 0.1,
            "wins": win >= 16,
            "all_valid": good,
            "interval": interval is not None and interval[0] > 0.0,
        }
        for col, cap in (("edge_mm", 0.25), ("change_mm", 0.25), ("brier", 0.02)):
            tests[col] = float((curve(MAIN, col) - curve(rival, col)).mean()) <= cap
        comparisons[key] = {
            "method": MAIN,
            "field": field,
            "mean": float(y.mean()),
            "rival": rival,
            "reference": before,
            "gain": gain,
            "wins": win,
            "interval": interval,
            "rivals": frequencies,
            "conditions": tests,
            "pass": None if sample is None else all(tests.values()),
        }
    return comparisons


def check(folder=D, dev=False):
    proof = read(folder / "receipt.json")
    require(proof["dev"] is dev and proof["code"] == run.freeze(), "Unexpected source")
    if not dev:
        require(proof["code"] == read(run.LOCK), "Method changed")
    for name in ("archive", "forecasts", "outcomes"):
        require(re.fullmatch("[0-9a-f]{64}", proof[name]), "Missing commitment")
    n = 1 if dev else 24
    keys = [f"{i:03d}" for i in range(n)]
    rows, quality = inventory(folder, keys)
    require(
        proof["cases"] == n and proof["series"] == 6 * len(rows), "Wrong sample size"
    )
    draws = (
        None
        if dev
        else np.random.default_rng(149273).multinomial(n, [1.0 / n] * n, 20000) / n
    )
    fresh = {k: estimate(keys, rows, quality, f, draws) for k, f in SETS.items()}
    match(read(folder / "verdict.json"), fresh)
    print(
        "Support transfer audit",
        len(rows),
        "motion cells",
        len(quality),
        "quality records",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, default=D)
    p.add_argument("--dev", action="store_true")
    a = p.parse_args()
    check(a.report, a.dev)
