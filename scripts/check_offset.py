"""Independently recompute paired-query selection, survivor sets and motion scores."""

from __future__ import annotations

import argparse
import math
import re
from collections import Counter
from itertools import combinations, product
from pathlib import Path

import numpy as np

from benchmarks.io import read
from experiments.offset import run
from forge.sources import ROOT
from scripts.check_board import indexed, match, require, table

HOME = ROOT / "results/offset"
FAMILIES = ("mechanics", "empirical", "blend")
FIXTURES = ("minus", "plus", "absent", "ball")
SPLITS = {
    "all": FIXTURES[:3],
    "rails": FIXTURES[:2],
    "absent": ("absent",),
    "stress": ("ball",),
}
SHORT = ("none", "one", "nearest_one", "mean_one", "close_one")
LONG = (
    "joint",
    "matched",
    "independent",
    "difference",
    "fixed",
    "nearest",
    "mean_pair",
    "reset",
)
METHODS = {f + "_" + m for f, m in product(FAMILIES, SHORT + LONG)} - {
    "mechanics_matched"
}
MAIN = "mechanics_joint"
LESS = {a + "_" + b for a, b in product(FAMILIES, SHORT)}
BOTH = METHODS - LESS - {MAIN}
TESTS = {
    "one": LESS,
    "two": BOTH,
    "no_readings": {f + "_none" for f in FAMILIES},
    "zero_reading": {f + "_reset" for f in FAMILIES},
    "mean_design": {"mechanics_mean_pair"},
    "model": {"empirical_matched", "blend_matched"},
    "script": {"mechanics_fixed"},
    "contrast": {"mechanics_difference"},
    "paired_zero": {"mechanics_independent"},
    "camera": LESS,
    "camera_pair": BOTH,
}
SCORE = (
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
LEVELS = list(
    product((-25.0, -12.5, 0.0, 12.5, 25.0), (-2.0, 0.0, 2.0), (-2.0, 0.0, 2.0))
)
SHIFT = np.array([[u + v, u + w] for u, v, w in LEVELS])
ASK = [(i,) for i in range(18)]
PAIR = [
    (i, j)
    for i in range(18)
    for j in range(i + 1, 18)
    if i // 6 != j // 6 and i % 2 == j % 2
]
Z = [(18 + i % 2, i) for i in range(18)]


def masks(gaps, rule):
    """Intersect the possible zero intervals, with errors expressed in mm."""
    if not len(gaps):
        return np.full(45, 7)
    y = gaps[None] + SHIFT[:, : len(gaps), None]
    width = np.full(len(gaps), 8.0)
    if rule == "reset":
        width[0] = 2.0
    left = (y - width[None, :, None]).max(1)
    right = (y + width[None, :, None]).min(1)
    if rule == "difference":
        survives = left <= right + 1.0e-8
    elif rule == "independent":
        survives = (left <= 25.0 + 1.0e-8) & (right >= -25.0 - 1.0e-8)
    elif rule in ("nearest", "nearest_one", "close_one"):
        center = np.clip(0.5 * (y.min(1) + y.max(1)), -25.0, 25.0)
        radius = np.abs(y - center[:, None]).max(1)
        survives = radius <= radius.min(1, keepdims=True) + 1.0e-8
    else:
        survives = np.maximum(left, -25.0) <= np.minimum(right, 25.0) + 1.0e-8
    return survives @ np.array([1, 2, 4])


def values(d):
    a = np.zeros((20, 3))
    for j in range(18):
        for i in (1, 2):
            a[j, i] = float(d[f"delta{j}_{i}"])
    require(np.isfinite(a).all(), "Invalid predicted difference")
    return a


def rank_choices(d, published):
    a = values(d)
    ids = list(combinations(range(3), 2))
    dist = np.array([float(d[f"gap{i}{j}"]) for i, j in ids])
    loss = np.array(
        [[float(d[f"loss{i}_{k or 7}"]) for k in range(8)] for i in range(3)]
    )
    require(
        np.isfinite(loss).all()
        and loss.min() >= 0
        and np.isfinite(dist).all()
        and dist.min() >= 0,
        "Invalid prediction scores",
    )
    for i in range(3):
        match(loss[i, 1 << i], 0.0)
    for column, (i, j) in enumerate(ids):
        match(loss[i, 1 << j], float(loss[j, 1 << i]))
        require(loss[i, 1 << j] <= dist[column] + 1e-9, "Mean above RMS")

    def worst(choice):
        x = a[list(choice)]
        unresolved = []
        radii = []
        for index, (i, j) in enumerate(ids):
            delta = x[:, i] - x[:, j]
            zero = np.clip((delta.max() + delta.min()) / 2.0, -50.0, 50.0)
            radii.append(float(np.abs(delta - zero).max()) / 2)
            if (
                np.max(delta - 16.0) <= np.min(delta + 16.0) + 1e-8
                and np.max(delta - 16.0) <= 50.0 + 1.0e-8
                and np.min(delta + 16.0) >= -50.0 - 1.0e-8
            ):
                unresolved.append(dist[index])
        rank = tuple(
            round(float(v), 7)
            for v in (
                max(unresolved, default=0.0),
                sum(unresolved),
                -min(radii),
                -sum(radii),
            )
        )
        return rank, len(unresolved), max(unresolved, default=0.0), min(radii)

    for rule, choices in (
        ("one", ASK),
        ("joint", PAIR),
        ("mean_one", ASK),
        ("close_one", ASK),
        ("mean_pair", PAIR),
        ("reset", Z),
    ):
        row = published[rule]
        if rule in ("one", "joint"):
            costs = [worst(c) for c in choices]
            j = min(range(len(costs)), key=lambda u: costs[u][0])
            _, count, diam, rad = costs[j]
            require(count == int(row["remaining"]), "Inconsistent ambiguity count")
            for field, v in (
                ("before", max(dist)),
                ("diameter", diam),
                ("radius", rad),
            ):
                match(row[field], float(v))
        else:
            scores = []
            for c in choices:
                x = a[list(c)]
                q = [loss[i, masks(x[:, [i]] - x, rule)].mean() for i in range(3)]
                scores.append(round(float(np.mean(q)), 7))
            j = int(np.argmin(scores))
            match(row["estimate"], scores[j])
        i = choices[j]
        require(
            (int(row["first"]), int(row["second"]))
            == (i[0], i[1] if len(i) > 1 else -1),
            "Query did not minimize its stated criterion",
        )


def evidence(keys, folder):
    designs = indexed(table(folder / "designs.csv"), "case", "estimator")
    queries = indexed(table(folder / "queries.csv"), "case", "estimator", "rule")
    rules = ("one", "joint", "mean_one", "close_one", "mean_pair", "reset")
    require(
        set(designs) == set(product(keys, FAMILIES))
        and set(queries) == set(product(keys, FAMILIES, rules)),
        "Missing test designs",
    )
    for (k, f), d in designs.items():
        rank_choices(d, {r: queries[k, f, r] for r in rules})
    predictions = {k: values(d) for k, d in designs.items()}
    raw = indexed(table(folder / "subsets.csv"), "case", "side", "estimator", "set")
    expect = set(product(keys, FIXTURES, FAMILIES, [str(j) for j in range(1, 8)]))
    require(set(raw) == expect, "Missing subset scores")
    scores = {}
    for k, s, f in product(keys, FIXTURES, FAMILIES):
        vals = np.array(
            [[float(raw[k, s, f, str(j or 7)][key]) for key in SCORE] for j in range(8)]
        )
        require(
            np.isfinite(vals).all()
            and np.all(vals >= 0)
            and np.all(vals[:, 5:7] <= 1.0 + 1.0e-9),
            "Invalid score",
        )
        require(
            np.all(vals[:, 4] + 1.0e-9 >= vals[:, 0])
            and np.all(vals[:, 4] + 1.0e-9 >= vals[:, 3]),
            "Peak too small",
        )
        require(
            np.all(vals[:, 7:].sum(1) <= 159.0 + 1.0e-9), "Too many contact intervals"
        )
        support = vals[:, 7] + vals[:, 9]
        if s == "absent":
            require(np.max(support) < 1.0e-9, "Support reaction in empty scene")
        require(np.ptp(support) < 1.0e-9, "Inconsistent number of active intervals")
        scores[k, s, f] = vals
    rows = indexed(table(folder / "motion.csv"), "case", "side", "rule")
    require(set(rows) == set(product(keys, FIXTURES, METHODS)), "Incomplete evaluation")
    for (k, s, policy), row in rows.items():
        f, rule = policy.split("_", 1)
        if rule == "none":
            q = (-1, -1)
        elif rule == "fixed":
            q = (9, 15)
        else:
            if rule in ("independent", "matched", "nearest", "difference"):
                site = queries[k, "mechanics", "joint"]
            else:
                site = queries[k, f, "one" if rule == "nearest_one" else rule]
            q = (int(site["first"]), int(site["second"]))
        require(
            q == (int(row["first"]), int(row["second"])), "Mismatched sensor access"
        )
        pos = [i for i in q if i >= 0]
        delta = np.array([float(row[f"gap{j}"]) for j in range(6)]).reshape(2, 3)
        require(np.all(delta[len(pos) :] == 0) and np.isfinite(delta).all(), "Bad gaps")
        gaps = delta[: len(pos)]
        if pos:
            np.testing.assert_allclose(
                gaps[:, [0]] - gaps, predictions[k, f][pos], rtol=0, atol=1.0e-9
            )
            if rule == "reset":
                require(np.max(abs(gaps[0])) < 1.0e-9, "Reset datum changed")
        counts = np.bincount(masks(gaps, rule), minlength=8)
        require(
            counts.tolist() == [int(row[f"set{i}"]) for i in range(8)],
            "Wrong survivor sets",
        )
        mix = counts / 45
        for field, num in zip(SCORE, mix @ scores[k, s, f], strict=True):
            match(row[field], float(num))
        match(row["reject"], float(mix[0]))
        match(row["ambiguous"], float(mix[[3, 5, 6, 7]].sum()))
        actual = FIXTURES.index(s)
        correct = float(mix[1 << actual]) if actual != 3 else 0.0
        match(row["wrong_unique"], float(mix[[1, 2, 4]].sum()) - correct)
        if actual == 3:
            require(not row["retain"] and not row["correct"], "Invalid sphere truth")
        else:
            match(row["correct"], correct)
            match(row["retain"], float(mix[(np.arange(8) & (1 << actual)) != 0].sum()))
        if rule in ("one", "joint", "fixed", "matched") and actual != 3:
            guaranteed = all(abs(v) <= 6.0 for v in gaps[:, actual])
            overlap = []
            for i in range(3):
                overlap.append(
                    max(-50.0, max(gaps[:, i]) - 10.0)
                    <= min(50.0, min(gaps[:, i]) + 10.0) + 1.0e-8
                )
            only = guaranteed and sum(overlap) == 1 and overlap[actual]
            require(
                int(row["all_errors"]) == int(guaranteed)
                and int(row["unique_all"]) == int(only),
                "Bad continuous certificate",
            )
        else:
            require(
                not row["all_errors"] and not row["unique_all"],
                "Unexpected coverage claim",
            )
    return rows


def audit(keys, folder):
    quality = indexed(table(folder / "quality.csv"), "stage", "case", "side")
    costs = indexed(table(folder / "timing.csv"), "stage", "case", "side")
    expected = (
        set(product(("archive",), [f"{j:03d}" for j in range(24)], FIXTURES[:3]))
        | set(product(("nominal",), keys, FIXTURES[:3]))
        | set(product(("reference",), keys, FIXTURES))
    )
    require(set(quality) == expected, "Quality roster")
    require(
        set(costs)
        == expected
        | {(p, "all", "all") for p in ("prepare", "fit", "score")}
        | {("issue", k, "all") for k in keys},
        "Cost roster",
    )
    require(
        all(
            0 <= float(x[c]) < math.inf
            for x in costs.values()
            for c in ("wall_s", "cpu_s", "child_s")
        ),
        "Invalid cost",
    )
    good = {}
    for address, v in quality.items():
        require(
            all(
                math.isfinite(float(v[a])) and (a == "clearance_mm" or float(v[a]) >= 0)
                for a in (
                    "peak_N",
                    "clearance_mm",
                    "depth_mm",
                    "accel_m_s2",
                    "tracking_mm",
                )
            ),
            "Invalid stress record",
        )
        good[address] = (
            float(v["peak_N"]) <= 5
            and float(v["tracking_mm"]) <= 5
            and float(v["clearance_mm"]) > 0
            and float(v["depth_mm"]) <= 1
            and float(v["accel_m_s2"]) <= 0.01
        )
    return good


def results(rows, keys, valid, dev):
    sample = (
        None
        if dev
        else np.random.default_rng(116844).multinomial(24, np.ones(24) / 24, 20000) / 24
    )
    all_results = {}
    for group, sides in SPLITS.items():

        def series(arm, col, names=sides):
            return np.array(
                [np.mean([float(rows[k, h, arm][col]) for h in names]) for k in keys]
            )

        answer = {}
        for name, options in TESTS.items():
            roster = sorted(options)
            field = "outside" if name.startswith("camera") else "mm"
            main = series(MAIN, field)
            diffs = np.column_stack([series(t, field) - main for t in roster])
            j = int(diffs.mean(0).argmin())
            rival = roster[j]
            before = float(series(rival, field).mean())
            wins = int((diffs[:, j] > 1.0e-9).sum())
            gain = float(diffs.mean(0)[j])
            choices = {}
            ci = None
            if not dev:
                draws = sample @ diffs
                ci = np.percentile(draws.min(1), [2.5, 97.5]).tolist()
                counts = Counter(draws.argmin(1))
                choices = {r: counts[i] for i, r in enumerate(roster)}
            checks = {
                "absolute": gain >= (0.05 if field == "outside" else 1.0),
                "relative": gain >= before * 0.1,
                "wins": wins >= 16,
                "interval": ci is not None and ci[0] > 0,
                "numerics": all(
                    v
                    for (t, _, s), v in valid.items()
                    if t != "reference" or s in sides
                ),
            }
            for col, margin in (
                ("change_mm", 0.25),
                ("edge_mm", 0.25),
                ("brier", 0.02),
            ):
                checks[col] = (
                    float((series(MAIN, col) - series(rival, col)).mean()) <= margin
                )
            answer[name] = {
                "field": field,
                "reference": rival,
                "before": before,
                "mean": float(main.mean()),
                "gain": gain,
                "wins": wins,
                "interval": ci,
                "rivals": choices,
                "conditions": checks,
                "pass": None if dev else all(checks.values()),
            }
        all_results[group] = answer
    return all_results


def check(folder=HOME, dev=False):
    stamp = read(folder / "receipt.json")
    count = 1 if dev else 24
    require(
        stamp["dev"] is dev
        and stamp["cases"] == count
        and stamp["method"] == run.freeze(),
        "Changed test method",
    )
    if not dev:
        require(stamp["method"] == read(run.LOCK), "Wrong source")
    require(
        all(
            re.fullmatch(r"[0-9a-f]{64}", stamp[a])
            for a in ("history", "inputs", "nominal", "predictions", "reference")
        ),
        "Missing commitments",
    )
    keys = [f"{i:03d}" for i in range(count)]
    rows = evidence(keys, folder)
    valid = audit(keys, folder)
    match(read(folder / "verdict.json"), results(rows, keys, valid, dev))
    print(
        "Paired measurement audit",
        len(rows),
        "prediction rows",
        len(valid),
        "numerical records",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, default=HOME)
    cli.add_argument("--dev", action="store_true")
    a = cli.parse_args()
    check(a.report, a.dev)
