"""Recompute the published decisions directly from trajectory and camera rows.

This code reads only hashes, the split declaration and loss tables. It never
imports the original scorer, the planners or any controller implementation.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.io import digest, read
from experiments.regrasp.roster import LOCK, NAMES, verify
from forge.sources import ROOT

BASE = ROOT / "results/regrasp"
STATS = (
    "down_mm",
    "mm",
    "tips_mm",
    "tail_mm",
    "down_response_mm",
    "response_mm",
    "down_edge_mm",
    "edge_mm",
    "length_mm",
    "boundary_deg",
    "early_mm",
    "late_mm",
    "worst_mm",
    "max_stretch",
    "trigger_mm",
    "online_mm",
    "imputation_mm",
    "hidden_mm",
)
FIELDS = STATS + ("failures",)
ARM_RULES = ["translate", "local", "left", "right"]
MASK = ["midpoint", "grip_prior", "end_prior", "paired", "cubature"]
EXTRA = ["axis_x", "axis_y", "axis_z", "axis_selected"]
RULES = ["nominal", "guard", "sign", "optimized"]


def grid(k):
    return [f"{k}_{j:02d}" for j in range(12)]


def inventory():
    conventional = [
        "rigid",
        "delay",
        "delay_projected",
        "tcn",
        "tcn_aligned",
        "cubic",
        "bend_only",
        *grid("earlier"),
    ]
    for i in ("fixed", "preload", "revision", "no_material"):
        for j in ("best", "mean", "hybrid"):
            conventional.append(f"{i}_{j}")
    for i in ("preload", "revision"):
        for j in ("reframed", "subtract", "virtual", "virtual_subtract"):
            conventional.append(f"{i}_{j}")
    for i in ("fixedframe", "chord"):
        for j in ("lift", "stretch1", "stretch10", "moves", "angles"):
            for k in ("", "_raw", "_loaded"):
                conventional.append(f"{i}_{j}{k}")
    assert len(conventional) == 69
    all_methods = (
        conventional
        + [
            "loaded",
            "jacobian",
            "quadratic",
            "residual",
            "residual_projected",
            "hinge",
            "refined",
            "twist_plus",
            "twist_minus",
            *ARM_RULES,
        ]
        + grid("refresh_length")
        + grid("refresh_bend")
        + MASK
        + EXTRA
    )
    assert len(set(all_methods)) == 115
    return conventional, all_methods


def same(actual, expected):
    if isinstance(expected, (int, float, np.number)) and not isinstance(expected, bool):
        if math.isclose(float(actual), float(expected), abs_tol=2e-8, rel_tol=1e-10):
            return
    elif isinstance(expected, dict):
        if set(actual) == set(expected):
            for k, v in expected.items():
                same(actual[k], v)
            return
    elif actual == expected:
        return
    raise ValueError(
        f"Incorrect published value {str(actual)[:70]} vs {str(expected)[:70]}"
    )


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def matrix(records, roster, methods, fields):
    positions = [
        (o, f"{i:03d}", g) for o in NAMES for i, g in enumerate(roster[o]["groups"])
    ]
    expected = {(o, i, g, m) for o, i, g in positions for m in methods}
    lookup = {(r["object"], r["clip"], r["group"], r["method"]): r for r in records}
    if len(lookup) != len(records) or set(lookup) != expected:
        raise ValueError("Missing, repeated or shifted score")
    x = np.array(
        [
            [
                [
                    float(lookup[(*q, m)][k])
                    if k != "failures"
                    else float(bool(lookup[(*q, m)]["failure"]))
                    for k in fields
                ]
                for m in methods
            ]
            for q in positions
        ]
    )
    if not np.isfinite(x).all() or x.min() < 0:
        raise ValueError("Bad loss entry")
    return x, np.array([p[0] for p in positions]), np.array([p[2] for p in positions])


def aligned(x, names):
    return np.array([x[names == o].mean(0) for o in NAMES])


def by_group(x, groups):
    return {k: x[groups == k].mean(0) for k in sorted(set(groups))}


def summary(check, table, methods, names, groups):
    actual = {(r["object"], r["group"], r["method"]): r for r in check}
    if len(actual) != len(check) or len(check) != (len(set(groups)) + 3) * len(methods):
        raise ValueError("Invalid group summary size")
    for k in sorted(set(groups)) + [*NAMES, "balanced"]:
        indices = (
            np.where(groups == k)[0]
            if k in groups
            else np.where(names == k)[0]
            if k in names
            else np.arange(len(names))
        )
        val = (
            table[indices].mean(0) if k != "balanced" else aligned(table, names).mean(0)
        )
        group = k if k in groups else "all"
        who = names[indices[0]] if k in groups else k
        source = [actual[who, group, m] for m in methods]
        published = np.array([[float(r[s]) for s in STATS] for r in source])
        np.testing.assert_allclose(published, val[:, :-1], atol=1e-8, rtol=0)
        for j, r in enumerate(source):
            same(r["count"], len(indices))
            same(r["failures"], table[indices, j, -1].sum())


def verdict(
    check,
    x,
    methods,
    names,
    groups,
    label,
    candidate,
    competitors,
    key,
    absolute,
    relative,
    guard,
):
    idx = methods.index(candidate)
    paired = aligned(x, names)
    mean = paired.mean(0)
    col = FIELDS.index(key)

    def best(arr):
        return min((arr[methods.index(m), col], m) for m in competitors)

    ref, name = best(mean)
    rival = methods.index(name)
    gain = ref - mean[idx, col]
    frac = gain / max(ref, 1.0e-12)
    per_obj = {
        o: float(pair[rival, col] - pair[idx, col])
        for o, pair in zip(NAMES, paired, strict=True)
    }
    oracle = {
        o: float(best(pair)[0] - pair[idx, col])
        for o, pair in zip(NAMES, paired, strict=True)
    }
    group = {}
    omit = {}
    for g, v in by_group(x, groups).items():
        group[g] = v[rival, col] - v[idx, col]
        if set(names[groups != g]) == set(NAMES):
            a = aligned(x[groups != g], names[groups != g]).mean(0)
            omit[g] = best(a)[0] - a[idx, col]
    change = dict(zip(STATS, (mean[idx] - mean[rival])[:-1], strict=True))
    req = {
        "absolute": bool(gain >= absolute),
        "relative": bool(frac >= relative),
        "specimens": min(per_obj.values()) > 0,
        "groups": sum(q > 0 for q in group.values()) >= 4,
        "complete": all(
            mean[methods.index(m), -1] == 0 for m in [candidate, *competitors]
        ),
    }
    if guard:
        req.update(
            motion=bool(change["down_response_mm"] <= 0.25),
            edges=bool(change["down_edge_mm"] <= 0.5),
        )
    expected = {
        "candidate": candidate,
        "compared_with": competitors,
        "best": name,
        "metric": key,
        "rival": ref,
        "estimate": mean[idx, col],
        "gain_mm": gain,
        "relative": frac,
        "by_specimen_mm": per_obj,
        "hindsight_specimen_mm": oracle,
        "by_group_mm": group,
        "leave_one_group_out_mm": omit,
        "change": change,
        "criteria": req,
        "passed": all(req.values()),
    }
    same(check[label], expected)
    print(
        label,
        candidate,
        name,
        "gain",
        round(float(gain), 5),
        "mm",
        check[label]["passed"],
    )


def cameras(path, roster):
    check = read(path / "camera.json")
    records = rows(path / "camera.csv")
    fields = ("mm", "mm2", "bits", "failures", "exceeded", "bound_mm2", "precision_mm2")
    m, n, g = matrix(records, roster, RULES, fields)
    for r in records:
        miss, square, limit = float(r["mm"]), float(r["mm2"]), float(r["bound_mm2"])
        if r["failure"]:
            assert (
                miss == 1000.0
                and square == 1.0e6
                and int(r["frame"]) == -1
                and not int(r["exceeded"])
            )
        else:
            assert 50 <= int(r["frame"]) < 500 and square + 1.0e-7 >= miss**2
            assert int(r["exceeded"]) == int(square > limit + 1.0e-7)
        assert int(r["bits"]) in ((0, 1) if r["method"] in RULES[2:] else (0,))
    valid = (m[:, :, 3] == 0).all(axis=1)
    assert np.all(m[valid, 3, 5] <= m[valid, 2, 5] + 1.0e-7)
    assert np.all(m[valid, 2, 5] <= m[valid, 1, 5] + 1.0e-7)
    assert np.all(m[valid, 1, 5] <= m[valid, 0, 5] + 1.0e-7)
    stats = {}
    by = aligned(m, n)
    avg = by.mean(0)
    grouped = by_group(m, g)
    for j, k in enumerate(RULES):
        sel = m[:, j, 3] == 0
        stats[k] = {
            "specimens": {
                o: dict(zip(fields[:3], v[j, :3], strict=True))
                for o, v in zip(NAMES, by, strict=True)
            },
            "groups_mm": {z: w[j, 0] for z, w in grouped.items()},
            "mean": dict(zip(fields[:3], avg[j, :3], strict=True)),
            "exceeded": int(m[:, j, 4].sum()),
            "bits": int(m[:, j, 2].sum()),
            "tested": int(sel.sum()),
            "mean_bound_over_successes_mm2": m[sel, j, 5].mean() if sel.any() else None,
            "precision_mm2": float(m[:, j, 6].max()),
        }
    best = min(range(3), key=lambda j: (avg[j, 0], RULES[j]))
    gain = avg[best, 0] - avg[3, 0]
    relative = gain / max(avg[best, 0], 1.0e-12)
    req = {
        "complete": bool(valid.all()),
        "specimens": bool((by[:, best, 0] > by[:, 3, 0]).all()),
        "groups": sum(w[best, 0] > w[3, 0] for w in grouped.values()) >= 4,
        "gain": bool(gain >= 0.5),
        "relative": bool(relative >= 0.1),
        "squared": bool(avg[3, 1] <= avg[best, 1]),
    }
    same(
        check,
        {
            "best": RULES[best],
            "gain_mm": gain,
            "relative": relative,
            "stats": stats,
            "criteria": req,
            "passed": all(req.values()),
        },
    )
    print(
        "one-bit camera",
        RULES[best],
        "gain",
        round(float(gain), 5),
        "mm",
        check["passed"],
    )


def receipt(path, roster, methods):
    payload = read(path / "receipt.json")
    fingerprint = digest(LOCK)
    same(payload["lock"], fingerprint)
    order = ["visible", *EXTRA, "full", "neural"]
    net = ["tcn", "tcn_aligned"]
    full = [k for k in methods if k not in {*net, *EXTRA, *MASK}]
    phases = [MASK, *[[k] for k in EXTRA], full, net]
    prepared = {n: payload["objects"][n]["preparation"] for n in NAMES}
    manifest = (
        json.dumps(
            {"lock": fingerprint, "subjects": prepared},
            allow_nan=False,
            sort_keys=True,
            indent=2,
        )
        + "\n"
    )
    origin = hashlib.sha256(manifest.encode()).hexdigest()
    for n in NAMES:
        p = payload["objects"][n]
        source = prepared[n]
        assert len(source["training"]) == 8
        assert [e["label"] for e in source["clips"]] == roster[n]["targets"]
        available = [e["key"] for e in source["clips"] if "failure" not in e]
        for i, r in enumerate(source["clips"]):
            assert r["key"] == f"{i:03d}" and re.fullmatch(
                "[0-9a-f]{64}", r["recording"]
            )
            if not r.get("failure"):
                assert not r["shared_earlier"] and set(r["scalar"]) == set(EXTRA)
        previous = None
        for phase, keys in zip(order, phases, strict=True):
            obj = p["phases"][phase]
            same(
                obj["header"],
                {
                    "lock": fingerprint,
                    "prepared": origin,
                    "previous": previous,
                    "phase": phase,
                    "methods": keys,
                },
            )
            previous = p["seals"][phase]
            assert re.fullmatch("[0-9a-f]{64}", previous)
            assert sorted(obj["files"]) == available
            assert all(re.fullmatch("[0-9a-f]{64}", v) for v in obj["files"].values())
            expect = (
                set(keys) - set(obj["failed"].get(available[0], {}))
                if available
                else set()
            )
            assert set(obj["prefix_max_m"]) == expect
            assert all(
                0 <= v <= (1.0e-4 if phase == "neural" else 1.0e-9)
                for v in obj["prefix_max_m"].values()
            )
        for selector in net:
            history = p["tcn"][selector]
            scores = history["every_five_epochs_mm"]
            same(history["validation_mm"], min(scores))
            assert len(scores) == 32 and history["selected"] == 5 * (
                1 + scores.index(min(scores))
            )
        for mode, phase in [("nonneural", "full"), ("neural", "neural")]:
            same(payload["passes"][mode]["prepared"], origin)
            same(payload["passes"][mode]["manifests"][n], p["seals"][phase])


def check(path=BASE):
    if not __debug__:
        raise RuntimeError("Run without Python optimization flags")
    path = Path(path)
    reg = verify()
    conventional, methods = inventory()
    receipt(path, reg, methods)
    rows0 = rows(path / "scores.csv")
    x, objects, groups = matrix(rows0, reg, methods, FIELDS)
    if len(set(groups)) != 5 or Counter(objects) != {"BDLO1": 44, "BDLO3": 30}:
        raise ValueError("Unexpected roster")
    assert np.all(x[x[:, :, -1] > 0, :-1] == 1000.0)
    summary(rows(path / "means.csv"), x, methods, objects, groups)
    result = read(path / "decision.json")
    comparisons = [
        ("transfer", "loaded", conventional, "down_mm", 3.0, 0.15, True),
        (
            "reference",
            "loaded",
            grid("earlier") + grid("refresh_length") + grid("refresh_bend"),
            "down_mm",
            3.0,
            0.15,
            True,
        ),
        (
            "nonlinearity",
            "loaded",
            ["jacobian", "quadratic"],
            "down_mm",
            1.0,
            0.10,
            True,
        ),
        ("side_chain", "loaded", ARM_RULES, "tips_mm", 2.0, 0.10, True),
        ("paired", "paired", MASK[:3], "imputation_mm", 2.0, 0.10, False),
        ("projection", "axis_selected", EXTRA[:3], "imputation_mm", 1.0, 0.10, False),
        (
            "learned_residual",
            "residual_projected",
            ["loaded"],
            "down_mm",
            1.0,
            0.10,
            True,
        ),
    ]
    assert set(result) == {a[0] for a in comparisons}
    for args in comparisons:
        verdict(result, x, methods, objects, groups, *args)
    diag = rows(path / "diagnostics.csv")
    assert len(diag) == int(np.sum(x[:, methods.index("loaded"), -1] == 0))
    index = {
        (r["object"], r["clip"]): r
        for r in rows0
        if r["method"] == "loaded" and not r["failure"]
    }
    assert set(index) == {(r["object"], r["clip"]) for r in diag}
    for r in diag:
        v = index[r["object"], r["clip"]]
        assert (
            0
            <= float(r["perfect_roll_mm"])
            <= float(r["bounded_roll_mm"]) + 1.0e-7
            <= float(v["tips_mm"]) + 2.0e-7
        )
        assert 0 <= float(r["outside"]) <= 1 and float(r["max_rise"]) < 1.0e-8
        same(r["response_peak_strain"], float(v["max_stretch"]))
        same(
            r["response_peak_strain"],
            max(float(r["imposed_peak_strain"]), float(r["free_peak_strain"])),
        )
        assert (int(r["wraps"]) == 0) == (int(r["wrap_largest_tip_step_frame"]) == -1)
    cameras(path, reg)
    print(
        len(rows0),
        "trajectory scores,",
        len(objects) * len(RULES),
        "camera choices verified",
    )


if __name__ == "__main__":
    check()
