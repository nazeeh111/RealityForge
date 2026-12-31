"""Check the reported decisions and paired tests without access to the motion files."""

from __future__ import annotations

import argparse
import math
import re
from itertools import product
from pathlib import Path

import numpy as np

from benchmarks.io import read
from experiments.expansion import run
from forge.sources import ROOT
from scripts.check_board import indexed, match, require, table
from scripts.check_offset import FIXTURES, SCORE

HOME = ROOT / "results/expansion"
OLDER = {
    "original",
    "closest",
    "updated",
    "stiff",
    "material",
    "fallback",
    "interpolate",
    "empirical",
    "hybrid",
}
EXPANDED = {"pooled", "pooled_set"}
TESTS = {
    "old": OLDER,
    "retune": {"stiff", "material", "interpolate", "fallback"},
    "both": EXPANDED,
    "always_center": {"center"},
    "unresolved": {"cautious"},
    "one_axis": {"vertical", "lateral"},
    "earlier": {"early", "middle"},
    "spread": {"disagreement"},
    "camera": OLDER,
    "camera_both": EXPANDED,
    "matched": {"fallback"},
    "no_challenge": {"sphere_fit"},
    "ignore_reading": {"sphere_mean", "unconditional"},
}
METHODS = {"revised"}.union(*TESTS.values())
FAMILIAR = [0, 1, 2]
NEW = [6, 7, 8]
TOL = 1e-8
MASS = {-4: 1, -2: 2, 0: 3, 2: 2, 4: 1}
SHIFT = list(product(MASS, repeat=2))
COUNTS = np.array([MASS[y] * MASS[z] for y, z in SHIFT])


def eligible(v, name):
    for rule, mask in (("original", 7), ("unconditional", 128), ("sphere_mean", 448)):
        if name == rule:
            return mask

    def retain(ids, force=False):
        least = min(v[i] for i in ids)
        limit = least if force or least > 10 + TOL else 10.0
        return sum(1 << i for i in ids if v[i] <= limit + TOL)

    for a, b, ids in [
        ("closest", "updated", FAMILIAR),
        ("stiff", "material", range(6)),
        ("pooled", "pooled_set", FAMILIAR + NEW),
    ]:
        if name in (a, b):
            return retain(ids, name == a)
    if name == "empirical":
        return retain(range(9, 12))
    if name == "hybrid":
        return retain(range(12, 15))
    if name == "sphere_fit":
        return retain(NEW, True)
    if min(v[:3]) <= 10 + TOL:
        return retain(FAMILIAR)
    if name == "center":
        return 128
    if name == "fallback":
        return retain([3, 4, 5], True)
    if name == "cautious":
        return retain(NEW) if min(v[6:9]) <= 10 + TOL else 7
    return retain(NEW, True)


def fits(residuals):
    options = []
    for i in FAMILIAR:
        a, b = residuals[i], residuals[i + 3]
        direction = a - b
        norm = direction @ direction
        w = min(1.0, max(0.0, (direction @ a) / norm)) if norm else 0.0
        r = (1.0 - w) * a + w * b
        options.append((np.round(r @ r, 8), i, float(w)))
    return min(options)[1:]


def segment(g):
    def valid(r):
        for i in FAMILIAR:
            low, high = 0.0, 1.0
            for a, b in zip(g[i], g[i + 3], strict=True):
                if a == b:
                    if abs(a) > r:
                        high = -1.0
                else:
                    left, right = sorted([(-r - a) / (b - a), (r - a) / (b - a)])
                    low, high = max(low, left), min(high, right)
            if low <= high:
                return True
        return False

    l, u = 0.0, float(abs(g[:6]).max())
    for _ in range(55):
        mid = (l + u) / 2
        if valid(mid):
            u = mid
        else:
            l = mid
    return u


def stats(row):
    y = np.array([float(row[c]) for c in SCORE])
    require(
        np.isfinite(y).all()
        and (y >= 0).all()
        and max(y[5:7]) <= 1 + 1e-10
        and sum(y[-3:]) <= 159 + 1e-9
        and y[4] + 1e-8 >= max(y[0], y[3]),
        "Impossible motion measures",
    )
    return y


def evidence(keys, folder):
    points = indexed(table(folder / "motion.csv"), "case", "side", "rule")
    sensors = indexed(table(folder / "sensors.csv"), "case", "side", "site")
    checks = indexed(table(folder / "checks.csv"), "case", "side")
    masks = indexed(table(folder / "subsets.csv"), "case", "side", "mask")
    segments = indexed(table(folder / "segments.csv"), "case", "side", "dy", "dz")
    effects = indexed(table(folder / "effects.csv"), "case", "move")
    commands = ("veer", "reverse", "sink", "carry", "cross", "return")
    require(set(effects) == set(product(keys, commands)), "Incomplete effects")
    require(
        all(
            0 <= float(r["mean_mm"]) <= float(r["peak_mm"]) < math.inf
            and 0 <= int(r["contact_frames"]) <= 159
            for r in effects.values()
        ),
        "Invalid support effect",
    )
    require(set(checks) == set(product(keys, FIXTURES)), "Incomplete checks")
    require(set(points) == set(product(keys, FIXTURES, METHODS)), "Incomplete methods")
    require(
        set(sensors) == set(product(keys, FIXTURES, map(str, range(9)))), "Missing site"
    )
    require(
        set(segments) == set(product(keys, FIXTURES, map(str, MASS), map(str, MASS))),
        "Missing noise scenario",
    )
    used = set()
    for k in keys:
        differences = None
        for h in FIXTURES:
            q = checks[k, h]
            g = np.array(
                [
                    [
                        [float(sensors[k, h, str(j)][a + str(i)]) for a in "yz"]
                        for i in range(15)
                    ]
                    for j in range(9)
                ]
            )
            require(np.isfinite(g).all(), "Missing reading")
            d = g - g[:, 0:1]
            if differences is None:
                differences = d
            require(
                np.allclose(d, differences, rtol=0, atol=1e-9),
                "Predictions depend on fixture",
            )
            require(
                np.allclose(g[:, 12:], (g[:, :3] + g[:, 9:12]) / 2, rtol=0, atol=1e-9),
                "Incorrect hybrid",
            )
            u = g[:, :3]
            spread = (
                np.square(u[:, :, None] - u[:, None, :]).sum(-1).max((1, 2)).round(7)
            )
            site = int(spread.argmax())
            match(int(q["query"]), site)
            radius = float(abs(g[2, :3]).max(-1).min())
            match(q["gap_mm"], radius)
            match(q["six_mm"], float(abs(g[2, :6]).max(-1).min()))
            match(q["segment_mm"], segment(g[2]))
            match(int(q["sure_accept"]), int(radius <= 6 + TOL))
            match(int(q["sure_reject"]), int(radius > 14 + TOL))
            allg = g[:, None] + np.array(SHIFT)[None, :, None, :]
            reduced = abs(allg).max(-1)
            for key, ids in (
                ("challenge", FAMILIAR),
                ("unsupported", FAMILIAR + NEW),
                ("reject_six", list(range(6))),
            ):
                count = (reduced[2][:, ids].min(1) > 10 + TOL) @ COUNTS
                match(int(q[key]), int(count))
            for a in ("material", "all"):
                low = float(q[a + "_lower"])
                high = float(q[a + "_upper"])
                require(
                    0 <= float(q[a + "_box"]) <= low <= high + TOL < math.inf,
                    "Invalid oracle limits",
                )
            require(
                float(q["material_box"]) + TOL >= float(q["all_box"]), "Nested boxes"
            )
            total_hits = None
            for name in sorted(METHODS):
                row = points[k, h, name]
                j = {"early": 0, "middle": 1, "disagreement": site}.get(name, 2)
                match(int(row["site"]), j)
                if name == "interpolate":
                    scores = []
                    for e, (dy, dz) in enumerate(SHIFT):
                        p = segments[k, h, str(dy), str(dz)]
                        i, w = fits(allg[j, e])
                        match(int(p["mount"]), i)
                        match(p["weight"], w)
                        scores.append(stats(p))
                else:
                    err = reduced[j]
                    if name in ("vertical", "lateral"):
                        err = abs(allg[j, :, :, int(name == "vertical")])
                    codes = [str(eligible(v, name)) for v in err]
                    used.update((k, h, c) for c in codes)
                    cache = {c: stats(masks[k, h, c]) for c in set(codes)}
                    scores = [cache[c] for c in codes]
                expected = COUNTS @ np.stack(scores) / 81
                match(stats(row).tolist(), expected.tolist())
                if name in OLDER:
                    require(
                        expected[0] + TOL >= float(q["all_lower"]), "Impossible mixture"
                    )
                    if name not in ("empirical", "hybrid"):
                        require(
                            expected[0] + TOL >= float(q["material_lower"]),
                            "Impossible material estimate",
                        )
                actual = float(expected[7] + expected[9])
                if total_hits is None:
                    total_hits = actual
                match(actual, total_hits)
                if h == "absent":
                    match(actual, 0.0)
                if h == "ball":
                    match(
                        actual,
                        sum(int(effects[k, c]["contact_frames"]) for c in commands) / 6,
                    )
    require(used == set(masks), "Unreachable forecast")
    return points, checks


def audit(keys, folder):
    quality = indexed(table(folder / "quality.csv"), "stage", "case", "side")
    time = indexed(table(folder / "timing.csv"), "stage", "case", "side")
    want = (
        set(product(["archive"], [f"{i:03d}" for i in range(24)], FIXTURES[:3]))
        | set(product(["original", "stiff"], keys, FIXTURES[:3]))
        | set(product(["sphere"], keys, ["-9", "0", "9"]))
        | set(product(["reference"], keys, FIXTURES))
    )
    require(set(quality) == want, "Quality roster")
    want |= {(p, "all", "all") for p in ["prepare", "fit", "score"]} | {
        ("issue", k, "all") for k in keys
    }
    require(set(time) == want, "Cost roster")
    require(
        all(
            0 <= float(r[a]) < math.inf
            for r in time.values()
            for a in ("wall_s", "cpu_s", "child_s")
        ),
        "Invalid timing",
    )
    valid = True
    for q in quality.values():
        for k, limit in {
            "peak_N": 5,
            "depth_mm": 1,
            "tracking_mm": 5,
            "accel_m_s2": 0.01,
        }.items():
            v = float(q[k])
            require(0 <= v < math.inf, "Invalid simulation")
            valid = valid and v <= limit
        clearance = float(q["clearance_mm"])
        require(math.isfinite(clearance), "Invalid clearance")
        valid = valid and clearance > 0
    return valid


def results(keys, rows, checks, valid, dev):
    rng = np.random.default_rng(841017)
    weights = (
        None
        if dev
        else rng.multinomial(len(keys), np.ones(len(keys)) / len(keys), 20000)
    )
    out = {}

    def interval(y):
        return (
            None
            if dev
            else np.percentile(
                (weights @ y).min(axis=1) / len(keys), [2.5, 97.5]
            ).tolist()
        )

    for group, sides in [
        ("all", FIXTURES),
        ("familiar", FIXTURES[:3]),
        ("sphere", FIXTURES[-1:]),
    ]:

        def column(name, key, scope=sides):
            return np.mean(
                [
                    [
                        float((rows[k, s, name] if name else checks[k, s])[key])
                        for s in scope
                    ]
                    for k in keys
                ],
                axis=1,
            )

        report = {
            a: sum(int(checks[k, s][a]) for k in keys for s in sides)
            for a in ("sure_accept", "sure_reject", "challenge", "unsupported")
        }
        for test, methods in TESTS.items():
            metric = "outside" if test.startswith("camera") else "mm"
            own = column("revised", metric)
            rivals = sorted(methods)
            y = np.stack([column(name, metric) for name in rivals], axis=1)
            delta = y - own[:, None]
            j = int(delta.mean(0).argmin())
            before = float(y[:, j].mean())
            reference = rivals[j]
            diff = float(delta[:, j].mean())
            wins = int(sum(delta[:, j] > 1e-9))
            ci = interval(delta)
            flags = {
                "wins": wins >= 16,
                "interval": bool(ci and ci[0] > 0),
                "numerics": valid,
                "absolute": diff >= (0.05 if metric == "outside" else 1.0),
                "relative": diff >= before * 0.1,
            }
            for c, limit in [("edge_mm", 0.25), ("change_mm", 0.25), ("brier", 0.02)]:
                flags[c] = (
                    float((column("revised", c) - column(reference, c)).mean()) <= limit
                )
            report[test] = {
                "field": metric,
                "before": before,
                "mean": float(own.mean()),
                "reference": reference,
                "gain": diff,
                "wins": wins,
                "interval": ci,
                "conditions": flags,
                "pass": None if dev else all(flags.values()),
            }
        for a in ("all", "material"):
            x = column(None, a + "_lower")
            d = x - column("revised", "mm")
            report[a + "_floor"] = {
                "mean": float(x.mean()),
                "gain": float(d.mean()),
                "wins": int(sum(d > 1e-9)),
                "interval": interval(d[:, None]),
            }
        out[group] = report
    out["detection"] = (
        None
        if dev
        else valid
        and out["sphere"]["sure_reject"] >= 20
        and out["familiar"]["sure_accept"] >= 66
    )
    return out


def check(folder=HOME, dev=False):
    data = read(folder / "receipt.json")
    n = 1 if dev else 24
    require(
        data["dev"] is dev and data["cases"] == n and data["method"] == run.freeze(),
        "Changed experiment",
    )
    if not dev:
        require(data["method"] == read(run.LOCK), "Check locked code")
    require(
        all(
            re.fullmatch(r"[0-9a-f]{64}", data[a])
            for a in ("history", "inputs", "nominal", "issued", "reference")
        ),
        "Missing digest",
    )
    keys = [f"{i:03d}" for i in range(n)]
    points, checks = evidence(keys, folder)
    valid = audit(keys, folder)
    match(read(folder / "verdict.json"), results(keys, points, checks, valid, dev))
    print(
        "Compression audit",
        len(keys),
        "objects",
        len(points),
        "predictions",
        len(checks) * 81,
        "nuisance scenarios",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, default=HOME)
    cli.add_argument("--dev", action="store_true")
    a = cli.parse_args()
    check(a.report, a.dev)
