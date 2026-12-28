"""Recompute the public study decisions using only the distributed numbers.

Designed for independent inspection on a CPU without source datasets or
external model dependencies. Exit nonzero on incomplete pairs or drift.
"""

from __future__ import annotations

import csv
import math

import numpy as np

from benchmarks.io import digest, freeze_files, read
from benchmarks.predict import DEFAULT_METHODS, PRIMARY, RIVALS
from experiments.fixture_run import LOCK as FIXTURE_LOCK
from experiments.fixture_run import freeze
from forge.endpoint import METHODS
from forge.sources import ROOT, TEST
from scripts import replication as repeat
from scripts.markerless import LOCK as CAMERA_LOCK
from scripts.markerless import ROSTER as CAMERA_ROSTER
from scripts.markerless import frozen

BASE = ROOT / "results"


def validate_files():
    if (
        freeze_files() != read(ROOT / "benchmarks/lock.json")
        or frozen() != read(CAMERA_LOCK)
        or freeze() != read(FIXTURE_LOCK)
        or repeat.freeze() != read(repeat.LOCK)
    ):
        raise ValueError("Changed source or protocol")
    if not set(TEST).issubset(read(ROOT / "benchmarks/roster.json")):
        raise ValueError("Missing test object")


def table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def keymap(rows, columns):
    pairs = {tuple(r[k] for k in columns): r for r in rows}
    if len(pairs) != len(rows):
        raise ValueError("Duplicated row")
    return pairs


def close(x, y, atol=2.0e-6):
    if not math.isclose(float(x), float(y), abs_tol=atol, rel_tol=1.0e-8):
        raise ValueError(f"Summary differs: {x} vs {y}")


def paired(primary, competitors, reps, seed):
    g = np.random.default_rng(seed)
    ix = g.choice(np.arange(len(primary)), size=(reps, len(primary)), replace=True)
    z = competitors[:, ix].mean(2).min(0) - primary[ix].mean(1)
    return np.quantile(z, [0.025, 0.975])


def recorded():
    root = BASE / "recorded"
    forecast = keymap(
        table(root / "sequences.csv"), ("object", "clip", "grip", "method")
    )
    roster = read(ROOT / "benchmarks/roster.json")
    objects = keymap(table(root / "objects.csv"), ("object", "grip", "method"))
    averages = keymap(table(root / "averages.csv"), ("grip", "method"))
    keys = [
        (name, f"{i:03d}", "middle" if "_mid_clamp/" in label else "ends")
        for name in TEST
        for i, label in enumerate(roster[name]["targets"])
    ]
    methods = (*DEFAULT_METHODS, "tcn", "deft")
    expected = {
        k + (m,) for k in keys for m in methods if m != "deft" or k[0].startswith("B")
    }
    if expected != forecast.keys():
        raise ValueError("Incomplete first experiment")
    if len(keys) != 169 or sum(k[2] == "ends" for k in keys) != 139:
        raise ValueError("Changed eligibility")
    if any(v.get("failure") for v in forecast.values()):
        raise ValueError("Unexpected failed row")
    for name, grip, m in objects:
        clips = [forecast[k + (m,)] for k in keys if k[0] == name and k[2] == grip]
        for metric in (
            "mm",
            "trigger_mm",
            "online_mm",
            "edge_mm",
            "late_mm",
            "response_mm",
            "boundary_deg",
        ):
            close(
                np.mean([float(r[metric]) for r in clips]),
                objects[name, grip, m][metric],
            )
    for (grip, m), v in averages.items():
        z = [
            r
            for (obj, kind, method), r in objects.items()
            if grip == kind and m == method
        ]
        for metric in (
            "mm",
            "trigger_mm",
            "online_mm",
            "edge_mm",
            "late_mm",
            "response_mm",
            "boundary_deg",
        ):
            close(np.mean([float(r[metric]) for r in z]), v[metric])

    def vec(m, field="mm"):
        return np.array([float(objects[n, "ends", m][field]) for n in TEST])

    mat = np.asarray([vec(m) for m in RIVALS])
    base = RIVALS[int(np.argmin(mat.mean(1)))]
    x = vec(PRIMARY)
    z = vec(base) - x
    ci = paired(x, mat, 10000, 20261227)
    trigger = float(np.mean(vec(PRIMARY, "trigger_mm") - vec(base, "trigger_mm")))
    passed = bool(
        z.mean() >= 2
        and z.mean() >= 0.10 * vec(base).mean()
        and (z > 0).sum() >= 5
        and ci[0] > 0
        and trigger <= 2
    )
    d = read(root / "decision.json")
    if d["passed"] != passed or d["best"] != base or d["wins"] != int((z > 0).sum()):
        raise ValueError("Primary decision mismatch")
    np.testing.assert_allclose(ci, d["ci"], atol=2.0e-6)
    close(z.mean(), d["gain_mm"])
    close(trigger, d["trigger_increase_mm"])
    for j, name in enumerate(TEST):
        keep = np.arange(len(TEST)) != j
        close(d["leave_out_mm"][name], min(mat[:, keep].mean(1)) - x[keep].mean())
    print(
        "Recorded",
        len(keys),
        "sequences,",
        len(forecast),
        "scores,",
        base,
        round(vec(base).mean(), 4),
        "vs",
        round(x.mean(), 4),
        "pass",
        passed,
    )


def camera():
    root = BASE / "markerless"
    rows = keymap(table(root / "sequences.csv"), ("object", "key", "method"))
    means = keymap(table(root / "means.csv"), ("method",))
    detail = keymap(table(root / "objects.csv"), ("object", "method"))
    roster = read(CAMERA_ROSTER)
    pairs = {(i["object"], i["key"], m) for i in roster for m in METHODS}
    if pairs != rows.keys() or len(roster) != 325 or len(METHODS) != 82:
        raise ValueError("Missing camera results")
    if any(r.get("failure") for r in rows.values()):
        raise ValueError("Unexpected camera failures")
    for m in METHODS:
        for name in ("rope", "wire"):
            selected = [rows[name, r["key"], m] for r in roster if r["object"] == name]
            for k in ("mm", "trigger_mm", "response_mm", "edge_mm"):
                close(np.mean([float(r[k]) for r in selected]), detail[name, m][k])
        for k in ("mm", "trigger_mm", "response_mm", "edge_mm"):
            close(
                0.5 * (float(detail["rope", m][k]) + float(detail["wire", m][k])),
                means[m,][k],
            )
    d = read(root / "decision.json")
    primary = "mixed_transfer"
    rival = min(
        (m for m in METHODS if m != primary), key=lambda m: float(means[m,]["mm"])
    )
    delta = np.array(
        [
            float(detail[n, rival]["mm"]) - float(detail[n, primary]["mm"])
            for n in ("rope", "wire")
        ]
    )
    extra = float(means[primary,]["trigger_mm"]) - float(means[rival,]["trigger_mm"])
    close(delta.mean(), d["gain_mm"])
    passed = bool(
        delta.min() > 0
        and delta.mean() >= 2
        and delta.mean() >= 0.10 * float(means[rival,]["mm"])
        and extra <= 2
    )
    if d["passed"] != passed or d["strongest"] != rival:
        raise ValueError("Camera decision mismatch")
    print(
        "Markerless",
        len(roster),
        "clips,",
        len(rows),
        "scores,",
        rival,
        round(float(means[rival,]["mm"]), 4),
        "vs",
        round(float(means[primary,]["mm"]), 4),
        "pass",
        passed,
    )


def replication():
    root = BASE / "replication"
    rows = keymap(table(root / "sequences.csv"), ("key", "method"))
    roster = read(repeat.ROSTER)
    evidence = read(root / "integrity.json")
    refs = keymap(evidence["observed"], ("key",))
    means = keymap(table(root / "means.csv"), ("method",))
    expected = {(i["key"], m) for i in roster for m in METHODS}
    keys = {i["key"] for i in roster}
    if len(roster) != 44 or expected != rows.keys() or len(means) != len(METHODS):
        raise ValueError("Incomplete replication scores")
    if (
        evidence["replication"] != digest(repeat.LOCK)
        or evidence["seal"]["lock"] != digest(CAMERA_LOCK)
        or evidence["seal"]["receipts"].keys() != keys
        or len(refs) != len(keys)
    ):
        raise ValueError("Different replication inventory")
    if any(r.get("failure") for r in rows.values()):
        raise ValueError("Unexpected replication failures")
    overlap = 0
    for item in roster:
        k = item["key"]
        ref = refs[k,]
        if any(item[col] != ref[col] for col in item):
            raise ValueError("Source mismatch")
        overlap += ref["overlap_original"]
        for m in METHODS:
            r = rows[k, m]
            if int(r["chunk"]) != item["chunk"] or int(r["frames"]) != ref["frames"]:
                raise ValueError("Chunk or horizon mismatch")

    def vec(m, metric="mm"):
        return np.array([float(rows[r["key"], m][metric]) for r in roster])

    for m in METHODS:
        if int(means[m,]["failures"]):
            raise ValueError("Unexpected reported failure")
        for metric in means[m,]:
            if metric not in ("method", "failures"):
                close(vec(m, metric).mean(), means[m,][metric], atol=1.0e-10)
    losses = {m: vec(m).mean() for m in METHODS}
    candidate = "cross_memory_both_gated"
    single = min(("cross_memory_pin_gated", "cross_memory_clamp_gated"), key=losses.get)
    other = min((m for m in METHODS if m != candidate), key=losses.get)
    rank = 1 + sum(x < losses[candidate] for x in losses.values())
    diff = vec(single) - vec(candidate)
    lag = vec(candidate, "trigger_mm").mean() - vec(single, "trigger_mm").mean()
    chunks = np.array([i["chunk"] for i in roster])
    gains = {str(a): diff[chunks == a].mean() for a in np.unique(chunks)}
    wins = sum(i > 0 for i in gains.values())
    gap = losses[candidate] - losses[other]
    ok = bool(
        overlap == 0
        and diff.mean() >= max(2, 0.1 * losses[single])
        and wins > len(gains) / 2
        and lag <= 2
        and gap <= 2
    )
    d = read(root / "decision.json")
    if (
        d["candidate"],
        d["single"],
        d["strongest_alternative"],
        d["rank"],
        d["shared_windows"],
        d["passed"],
    ) != (candidate, single, other, rank, overlap, ok):
        raise ValueError("Replication decision mismatch")
    if len(gains) != 18 or gains.keys() != d["chunks"].keys():
        raise ValueError("Missing replication chunks")
    for k, v in gains.items():
        close(v, d["chunks"][k])
    close(diff.mean(), d["improvement_mm"])
    close(gap, d["vs_best_extra_mm"])
    close(lag, d["trigger_increase_mm"])
    print(
        "Reserved wire",
        len(keys),
        "clips,",
        len(rows),
        "scores, rank",
        rank,
        "wins",
        wins,
        "of",
        len(gains),
        "pass",
        ok,
    )


def fixture():
    from experiments.fixture_score import analyze

    root = BASE / "fixture"

    def convert(row):
        out = {}
        for k, v in row.items():
            if v == "":
                continue
            if k in ("surface", "method", "action"):
                out[k] = v
            elif k in (
                "specimen",
                "marker",
                "dy_mm",
                "z_mm",
                "tp",
                "fp",
                "fn",
                "tn",
                "onset_ms",
            ):
                out[k] = int(v)
            else:
                out[k] = float(v)
        return out

    rows = list(map(convert, table(root / "trials.csv")))
    plans = list(map(convert, table(root / "decisions.csv")))
    val = analyze(rows, plans, 12)
    expected = read(root / "summary.json")
    if any(v != expected[k] for k, v in val.items()):
        raise ValueError("Cross-engine scores differ")
    control = {
        (r["specimen"], r["surface"], r["action"]): r
        for r in rows
        if r["method"] == "parked"
    }
    for r in rows:
        if r["method"] == "switch":
            other = control[r["specimen"], r["surface"], r["action"]]
            close(r["mm"], other["mm"], 1.0e-10)
            if any(r[k] != other[k] for k in ("tp", "fp", "tn", "fn")):
                raise ValueError("Fixed graph control mismatch")
    print(
        "Simulated",
        len(control),
        "sequences,",
        len(rows),
        "scores,",
        len(plans),
        "decisions, pass",
        val["known_surface_comparison"]["passed"],
    )


if __name__ == "__main__":
    validate_files()
    recorded()
    camera()
    replication()
    fixture()
