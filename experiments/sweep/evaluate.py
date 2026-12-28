"""Audit complete one-channel forecasts before measuring unsensed response."""

from __future__ import annotations

import csv
from collections import Counter

import numpy as np

from benchmarks.io import dump, read
from benchmarks.split import load
from forge.sources import DEFAULT, DEV, TEST, acquire
from forge.world import axes, edges

from .data import elapsed, files, fit_set, get_trial, manifest, packet, start
from .forecast import seal
from .method import BASES, PRIMARY, channels, methods
from .packet import scored
from .roster import NAMES, split, verify

FIELDS = (
    "mm",
    "response_mm",
    "late_mm",
    "edge_mm",
    "peak_mm",
    "trigger_mm",
    "target_mm",
)
ORACLE = "best_static_by_specimen"


def metric(t, y, x):
    """Score only unmeasured positions on the original grid."""
    mask = scored(t)
    z = y[:, mask]
    if x.shape != z.shape or not np.isfinite(x).all() or np.max(abs(x)) > 10:
        raise ValueError("Invalid prediction shape or value")
    if not np.allclose(x[:2], z[:2], atol=1e-6, rtol=0):
        raise ValueError("Initial poses changed")
    e = (x - z)[2:] * 1000
    error = np.linalg.norm(e, axis=-1)
    remap = {i: j for j, i in enumerate(mask)}
    pairs = [
        (remap[a], remap[b]) for a, b in edges(t.chains) if a in remap and b in remap
    ]
    if not pairs:
        raise ValueError("No fully unobserved segment")
    a, b = np.array(pairs).T
    trunk, *arms = t.chains
    ix = (
        arms[-1][-1]
        if arms
        else min(mask, key=lambda i: (abs(i - (len(trunk) - 1) / 2), i))
    )
    j = remap[ix]
    target = (
        t.start[1, ix] + 0.1 * axes(t.start[1], t.frame)[:, 1] + np.array([0, 0, -0.04])
    )
    observed = np.linalg.norm(z[50:, j] - target, axis=1) * 1000
    gap = np.linalg.norm(x[50:, j] - target, axis=1) * 1000
    hits = np.flatnonzero(gap <= 70.0)
    chosen = hits[0] if len(hits) else -1
    return {
        "mm": float(error.mean()),
        "response_mm": float(np.linalg.norm(e[10:] - e[:-10], axis=-1).mean()),
        "late_mm": float(error[-100:].mean()),
        "edge_mm": float(np.linalg.norm(e[:, a] - e[:, b], axis=-1).mean()),
        "peak_mm": float(error.max()),
        "trigger_mm": float(observed[chosen] - observed.min()),
        "target_mm": float(error[:, j].mean()),
    }


def means(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in FIELDS}


def summarize(rows, inventory):
    by = {(r["object"], r["clip"], r["method"]): r for r in rows}
    if len(by) != len(rows):
        raise ValueError("Repeated score")
    obj = []
    common = None
    used = 0
    targets = {}
    for name in NAMES:
        available = {k for n, _, k in by if n == name}
        common = available if common is None else available & common
        items = inventory[name]["targets"]
        labels = [f"{i:03d}" for i in range(len(items))]
        local = {}
        for m in sorted(available):
            q = [by[name, i, m] for i in labels]
            local[m] = means(q)
            obj.append({"object": name, "method": m, "clips": len(items), **local[m]})
            used += len(q)
        singles = [m for m in local if m.split("_")[1].startswith(("short", "wide"))]
        code = min(singles, key=lambda k: (local[k]["mm"], k))
        targets[name] = code
        obj.append(
            {"object": name, "method": ORACLE, "clips": len(items), **local[code]}
        )
        # This control grossly advantages a single site by granting access
        # to the score of each site and method on the individual motion.
        perclip = [
            min((by[name, i, k] for k in singles), key=lambda r: r["mm"])
            for i in labels
        ]
        obj.append(
            {
                "object": name,
                "method": "best_static_by_clip",
                "clips": len(items),
                **means(perclip),
            }
        )
    if used != len(by):
        raise ValueError("Wrong target inventory")
    common = {k for k in common if not k.split("_")[1].startswith(("short", "wide"))}
    common.update((ORACLE, "best_static_by_clip"))
    pairs = {(r["object"], r["method"]): r for r in obj}
    avg = []
    for group, names in (("all", NAMES), ("train", TEST), ("eval", DEV)):
        for m in sorted(common):
            avg.append(
                {"pool": group, "method": m, **means([pairs[g, m] for g in names])}
            )
    failures = sum(bool(r["failure"]) for r in rows)
    ids = np.random.default_rng(54177).integers(0, len(NAMES), size=(10000, len(NAMES)))

    def compare(refs, margin):
        def vec(method, k):
            return np.asarray([pairs[name, method][k] for name in NAMES])

        ref = min(refs, key=lambda r: float(vec(r, "mm").mean()))
        a = vec(PRIMARY, "mm")
        b = vec(ref, "mm")
        deltas = b - a
        interval = np.quantile(
            np.min([vec(m, "mm")[ids].mean(1) for m in refs], axis=0) - a[ids].mean(1),
            [0.025, 0.975],
        )
        gains = {k: float(np.mean(vec(ref, k) - vec(PRIMARY, k))) for k in FIELDS}
        wins = int(np.count_nonzero(deltas > 0))
        criteria = {
            "absolute": gains["mm"] >= margin,
            "relative": gains["mm"] >= 0.10 * b.mean(),
            "wins": wins >= 8,
            "interval": interval[0] > 0,
            "response": gains["response_mm"] >= -0.25,
            "complete": failures == 0,
        }
        return {
            "reference": ref,
            "candidate_mm": float(a.mean()),
            "reference_mm": float(b.mean()),
            "gains": gains,
            "interval_mm": interval.tolist(),
            "wins": wins,
            "by_specimen_mm": dict(zip(NAMES, deltas.tolist(), strict=True)),
            "criteria": {k: bool(v) for k, v in criteria.items()},
            "passed": bool(all(criteria.values())),
        }

    def motion(names):
        result = {}
        for name in names:
            validate = [
                key
                for g, key in pairs
                if g == name and key.startswith(("revision_wide", "revision_short"))
            ]
            static = min(
                validate, key=lambda code: (pairs[name, code]["response_mm"], code)
            )
            inv = {}
            for k in (
                PRIMARY,
                "revision_open",
                "revision_selected",
                "revision_tied",
                static,
                ORACLE,
            ):
                inv[k] = pairs[name, k]["response_mm"]
            result[name] = {"best_response_static": static, "response_mm": inv}
        return result

    decision = {
        "primary": PRIMARY,
        "trajectories": sum(len(inventory[g]["targets"]) for g in NAMES),
        "scores": len(rows),
        "failures": failures,
        "failed_clips": len({(q["object"], q["clip"]) for q in rows if q["failure"]}),
        "branches": motion([s for s in NAMES if s.startswith("B")]),
        "single_by_specimen": targets,
        "schedule": compare([ORACLE], 1.0),
        "structure": compare([m + "_cycle" for m in BASES if m != "revision"], 2.0),
        "hindsight": compare(["best_static_by_clip"], 1.0),
        "burst": compare(["revision_burst"], 1.0),
        "open": compare(["revision_open"], 1.0),
    }
    return obj, avg, decision


def table(p, rows):
    with p.open("x", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def score_object(folder, name, meta, data, source):
    result = []
    cal, stored = fit_set(folder, meta, data)
    receipt = read(folder / "commitment.json")
    if receipt["methods"] != methods(cal[0]):
        raise ValueError("Method roster changed")
    train, _, clips = split(name, source)
    if [s.digest() for s in train] != data["sources"]:
        raise ValueError("Changed source calibration")
    for original, used in zip(train, stored, strict=True):
        if not np.array_equal(load(original)[1], used):
            raise ValueError("Calibration content or order changed")
    for item, s in zip(data["clips"], clips, strict=True):
        key = item["key"]
        q = receipt["commits"][key]
        if item["recording"] != s.digest() or item["label"] != s.label:
            raise ValueError("Changed source")
        reason = q.get("failure", "")
        estimates = {}
        if not reason:
            p = key + ".npz"
            t = get_trial(folder, meta, item)
            truth = files(folder / "outcomes" / p, item["truth"], ["y"])["y"]
            raw, y = load(s)
            if t.to_dict() != raw.to_dict() or not np.array_equal(truth, y):
                raise ValueError("Wrong recorded action or response")
            # Independent reconstruction of the allowed tensor without
            # calling the Trial masking code a second time.
            ix = meta["grips"]
            empty = np.zeros((len(y), y.shape[1], 4))
            empty[:, ix, 0] = 1
            empty[:, ix, 1:] = y[:, ix]
            if not np.array_equal(t.start, y[:2]) or not np.array_equal(
                t.driver, empty
            ):
                raise ValueError("Forbidden data in boundary")
            for ch, plan in channels(t).items():
                if not np.array_equal(y[plan.index(t)], packet(folder, item, ch)):
                    raise ValueError("Wrong timed stream")
            for which, field in (("base", "open"), ("predicted", "sensor")):
                keys = [
                    k
                    for k in methods(t)
                    if k.endswith(("_open", "_physics")) == (field == "open")
                ]
                estimates.update(files(folder / which / p, q[field], keys))
            for family in BASES:
                name0 = receipt["fit"]["fixed_choice"][family]
                if not np.array_equal(
                    estimates[family + "_selected"], estimates[family + "_" + name0]
                ):
                    raise ValueError("Static choice changed")
        for m in methods(cal[0]):
            diagnostics = (
                {k: 1000.0 for k in FIELDS}
                if reason
                else metric(t, y, estimates[m].astype(float))
            )
            result.append(
                {
                    "object": name,
                    "clip": key,
                    "method": m,
                    **diagnostics,
                    "failure": reason,
                }
            )
    return result, receipt


def score(run, report, source=DEFAULT):
    stamp = start()
    roster = verify()
    data = manifest(run)
    frozen = read(run / "sealed.json")
    if frozen != seal(run):
        raise ValueError("No matching forecast seal")
    acquire(source)
    if report.exists():
        raise FileExistsError("Use a new report folder")
    rows = []
    receipts = {}
    costs = {}
    for name in NAMES:
        output, receipt = score_object(
            run / name, name, roster[name], data[name], source
        )
        rows.extend(output)
        receipts[name] = receipt
        for k, z in receipt["cost"].items():
            costs.setdefault(k, Counter()).update(z)
        costs.setdefault("preparation", Counter()).update(data[name]["cost"])
        print("Scored", name, len(output), flush=True)
    if frozen != seal(run):
        raise ValueError("Forecasts changed during scoring")
    obj, avg, report0 = summarize(rows, roster)
    report.mkdir(parents=True)
    table(report / "sequences.csv", rows)
    table(report / "objects.csv", obj)
    table(report / "means.csv", avg)
    dump(report / "decision.json", report0)
    dump(
        report / "receipts.json",
        {
            "input": data,
            "forecasts": receipts,
            "seal": frozen,
            "cost": costs,
            "scoring": elapsed(stamp),
        },
    )
    print(report0["schedule"], flush=True)
