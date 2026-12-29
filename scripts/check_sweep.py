"""Independent arithmetic for the published switching experiment.

Reconstruct the roster, packet counts, score masks, fixed-site oracles,
decisions, subgroup comparisons and object resampling from public tables.
No imports of the estimator or original scoring module are needed.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math

import numpy as np

from benchmarks.io import digest, read
from experiments.sweep.roster import LOCK, NAMES, verify
from forge.sources import DEV, ROOT, TEST

BASE = ROOT / "results/sweep"
CANDIDATE = "revision_cycle"
FIELDS = ["mm", "response_mm", "late_mm", "edge_mm", "peak_mm", "trigger_mm", "target_mm"]
BASES = ("transport", "delay", "preload", "revision")


def same(a, b):
    if isinstance(a, (int, float)):
        ok = math.isclose(float(a), float(b), abs_tol=2.0e-8, rel_tol=1.0e-10)
    else:
        ok = a == b
    if not ok:
        raise ValueError(f"Difference in published analysis: {a} vs {b}")


def load(name, keys):
    rows = {}
    with (BASE / (name + ".csv")).open(newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in keys)
            if key in rows:
                raise ValueError("Duplicate table entry")
            rows[key] = row
    return rows


def values(row):
    a = np.array([float(row[field]) for field in FIELDS])
    if not np.isfinite(a).all() or min(a) < 0:
        raise ValueError("Unexpected score")
    return a


def code(x):
    payload = json.dumps(x, allow_nan=False, sort_keys=True, indent=2) + "\n"
    return hashlib.sha256(payload.encode()).hexdigest()


def checks():
    roster = verify()
    summary = read(BASE / "decision.json")
    receipts = read(BASE / "receipts.json")
    lock = digest(LOCK)
    same(lock, receipts["seal"]["lock"])
    same(code({"index": receipts["input"], "lock": lock}), receipts["seal"]["prepared"])
    seq = load("sequences", ["object", "clip", "method"])
    obj = load("objects", ["object", "method"])
    means = load("means", ["pool", "method"])
    vectors = {}
    total = failures = groups = 0
    clips = 0
    labels = set()
    common = set()
    for g in NAMES:
        meta = roster[g]
        info = receipts["input"][g]
        done = receipts["forecasts"][g]
        same(done["prepared"], receipts["seal"]["prepared"])
        same(code(done), receipts["seal"]["commitments"][g])
        same(done["lock"], lock)
        chains = meta["chains"]
        ids = [chains[0][r * len(chains[0]) // 4] for r in range(1, 4)]
        ids.extend(path[len(path) // 2] for path in chains[1:])
        same(ids, info["sites"])
        same(
            sorted(set(range(meta["points"])) - set(ids + meta["grips"])), info["score"]
        )
        k = len(ids)
        addresses = {f"point{j}": 497 for j in ids}
        addresses.update(cycle=497, burst=k * (497 // k), slow=488)
        clips += len(meta["targets"])
        same([q["label"] for q in info["clips"]], meta["targets"])
        valid = [
            q["key"]
            for q in info["clips"]
            if not done["commits"][q["key"]].get("failure")
        ]
        same(done["prefix_checked"], valid[0] if valid else None)
        for j, q in enumerate(info["clips"]):
            key = f"{j:03d}"
            same(key, q["key"])
            same(q.get("input"), done["commits"][key]["input"])
            if not q.get("failure"):
                same({m: r["packets"] for m, r in q["streams"].items()}, addresses)
        extensions = ["open", "cycle", "burst", "slow", "tied", "hold", "linear", "instant", "zero_prior", "selected", "unprojected"]
        stable = {p + "_" + z for p in BASES for z in extensions} | {
            "preload_physics",
            "revision_physics",
        }
        static = sorted(
            f"{p}_{mode}{v}" for p in BASES for mode in ("short", "wide") for v in ids
        )
        names = set(static) | stable
        same(set(done["methods"]), names)
        same(len(done["methods"]), len(names))
        matrix = {}
        for m in names:
            records = []
            for q in info["clips"]:
                key = q["key"]
                r = seq[g, key, m]
                same(r["failure"], done["commits"][key].get("failure", ""))
                if r["failure"]:
                    labels.add((g, key))
                    failures += 1
                    same(all(v == 1000 for v in values(r)), True)
                records.append(values(r))
                total += 1
            matrix[m] = np.stack(records)
            vectors[g, m] = matrix[m].mean(0)
        for p in BASES:
            chosen = done["fit"]["fixed_choice"][p]
            same(chosen in done["fit"]["fixed_in_sample_mm"][p], True)
            np.testing.assert_array_equal(
                matrix[p + "_selected"], matrix[p + "_" + chosen]
            )
        slow = np.array([vectors[g, p][0] for p in static])
        best = static[int(np.argmin(slow))]
        same(best, summary["single_by_specimen"][g])
        vectors[g, "best_static_by_specimen"] = vectors[g, best]
        all_values = np.stack([matrix[m] for m in static], axis=1)
        column = np.argmin(all_values[:, :, 0], axis=1)
        vectors[g, "best_static_by_clip"] = all_values[
            np.arange(len(column)), column
        ].mean(0)
        extra = {"best_static_by_specimen", "best_static_by_clip"}
        common = stable | extra
        for m in names | extra:
            np.testing.assert_allclose(
                values(obj[g, m]), vectors[g, m], atol=1.0e-9, rtol=0
            )
            same(len(matrix[CANDIDATE]), int(obj[g, m]["clips"]))
            groups += 1
        if g.startswith("B"):
            report = summary["branches"][g]
            single = min(
                (m for m in static if m.startswith("revision_")),
                key=lambda m: vectors[g, m][1],
            )
            same(single, report["best_response_static"])
            for method, val in report["response_mm"].items():
                same(vectors[g, method][1], val)
    for field, num in (
        ("scores", total),
        ("failed_clips", len(labels)),
        ("failures", failures),
        ("trajectories", clips),
    ):
        same(num, summary[field])
    same(total, len(seq))
    same(groups, len(obj))
    same(len(means), 3 * len(common))
    same(clips, 294)
    same(CANDIDATE, summary["primary"])
    for pool, group in (("all", NAMES), ("eval", DEV), ("train", TEST)):
        for m in common:
            avg = np.mean([vectors[g, m] for g in group], axis=0)
            np.testing.assert_allclose(values(means[pool, m]), avg, atol=1e-9, rtol=0)

    sample = np.random.default_rng(54177).integers(11, size=(10000, 11))
    for comparison, models in {
        "schedule": ["best_static_by_specimen"],
        "hindsight": ["best_static_by_clip"],
        "structure": ["transport_cycle", "delay_cycle", "preload_cycle"],
        "burst": ["revision_burst"],
        "open": ["revision_open"],
    }.items():
        a = np.stack([vectors[g, CANDIDATE] for g in NAMES])
        b = np.array([[vectors[g, m] for g in NAMES] for m in models])
        winner = int(np.argmin(b[:, :, 0].mean(1)))
        ref = b[winner]
        delta = ref - a
        report = summary[comparison]
        same(report["reference"], models[winner])
        same(a[:, 0].mean(), report["candidate_mm"])
        same(ref[:, 0].mean(), report["reference_mm"])
        for i, g in enumerate(NAMES):
            same(delta[i, 0], report["by_specimen_mm"][g])
        for i, field in enumerate(FIELDS):
            same(delta[:, i].mean(), report["gains"][field])
        dist = np.min((b[:, :, 0] - a[:, 0])[..., sample].mean(-1), axis=0)
        lo, hi = np.percentile(dist, [2.5, 97.5])
        np.testing.assert_allclose([lo, hi], report["interval_mm"], atol=1e-10, rtol=0)
        wins = int(sum(delta[:, 0] > 0))
        same(wins, report["wins"])
        minimum = 2.0 if comparison == "structure" else 1.0
        passed = bool(
            delta[:, 0].mean() >= max(minimum, 0.1 * ref[:, 0].mean())
            and wins >= 8
            and lo > 0
            and delta[:, 1].mean() >= -0.25
            and not failures
        )
        same(passed, report["passed"])
    print(
        "Scheduled sensing",
        clips,
        "motions,",
        total,
        "scores, scheduling",
        summary["schedule"]["passed"],
        "representation",
        summary["structure"]["passed"],
    )


if __name__ == "__main__":
    checks()
