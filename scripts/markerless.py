"""Sealed endpoint-only forecasts from the raw TrackDeform3D camera tracks.

Stages are independent. Loading can see full tracks. Prediction opens only
the model and a masked input. Scoring waits for the complete roster.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import subprocess
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks.audit import windows
from benchmarks.io import check_lane, digest, dump, read, save
from benchmarks.metrics import failure, score
from forge.endpoint import METHODS, PRIMARY, Time, forecast
from forge.sources import DEFAULT, ROOT
from forge.world import Trial

from .marker_train import check_training, fit

REV = "d8cff606f0dda3d6453025d8bf20259039e5db15"
REMOTE = "https://github.com/roahmlab/trackDeform3D-core-tracking.git"
LOCK = ROOT / "scripts/markerless.lock.json"
ROSTER = ROOT / "scripts/markerless.roster.json"
GROUPS = {"rope": 227, "wire": 98}
NODES = {"rope": 14, "wire": 15}
EXTRA = (
    "mm",
    "response_mm",
    "edge_mm",
    "length_mm",
    "boundary_deg",
    "early30_mm",
    "late30_mm",
    "trigger_mm",
    "online_mm",
    "worst_mm",
    "p95_mm",
    "rmse_mm",
    "tip_mm",
    "center_response_mm",
)
PINNED = (
    "benchmarks/lock.json",
    "forge/balance.py",
    "forge/endpoint.py",
    "scripts/marker_train.py",
    "scripts/markerless.py",
    "scripts/markerless.roster.json",
    "docs/markerless.md",
)


def frozen():
    return {name: digest(ROOT / name) for name in PINNED}


def git(folder, *args):
    return subprocess.check_output(["git", "-C", str(folder), *args], text=True).strip()


def obtain(target):
    if not target.exists():
        target.mkdir(parents=True)
        git(target, "init", "-q")
        git(target, "remote", "add", "origin", REMOTE)
        git(
            target,
            "sparse-checkout",
            "set",
            "--cone",
            "datasets/rope",
            "datasets/wire/4sec",
        )
        git(target, "fetch", "--depth=1", "--filter=blob:none", "origin", REV)
        git(target, "checkout", "-q", "--detach", REV)
    if git(target, "rev-parse", "HEAD") != REV:
        raise ValueError("Use the pinned raw-track revision")


def inventory(target):
    data = git(
        target, "ls-tree", "-r", REV, "--", "datasets/rope", "datasets/wire/4sec"
    )
    listing = []
    for item in data.splitlines():
        mode, name = item.split("\t")
        match = re.fullmatch(
            r"datasets/(rope|wire/4sec)/chunk_(\d+)/clip_(\d+)/3d_keypoints\.npz", name
        )
        if not match:
            continue
        prefix, chunk, clip = match.groups()
        obj = prefix.split("/")[0]
        a, b, blob = mode.split()
        if (a, b) != ("100644", "blob"):
            raise ValueError("Expected ordinary data blobs")
        listing.append(
            {
                "object": obj,
                "chunk": int(chunk),
                "clip": int(clip),
                "path": name,
                "blob": blob,
                "key": f"{obj}-{int(chunk):03d}-{int(clip):03d}",
            }
        )
    if Counter(x["object"] for x in listing) != GROUPS or len(
        {x["key"] for x in listing}
    ) != sum(GROUPS.values()):
        raise ValueError("Incomplete or ambiguous camera corpus")
    return sorted(listing, key=lambda x: x["key"])


def order_chain(edges, n):
    e = np.asarray(edges)
    if (
        e.shape != (n - 1, 2)
        or e.dtype.kind not in "fiu"
        or not np.all(np.isfinite(e))
        or not np.all(e == np.floor(e))
    ):
        raise ValueError("Need integer graph edges")
    adj = [set() for _ in range(n)]
    for a, b in e.astype(int).tolist():
        if not (0 <= a < n and 0 <= b < n and a != b):
            raise ValueError("Unknown graph endpoint")
        adj[a].add(b)
        adj[b].add(a)
    leaves = [i for i, x in enumerate(adj) if len(x) == 1]
    if len(leaves) != 2 or not all(1 <= len(x) <= 2 for x in adj):
        raise ValueError("Expected a path")
    order = [min(leaves)]
    while len(order) < n:
        nxt = adj[order[-1]].difference(order)
        if len(nxt) != 1:
            raise ValueError("Disconnected graph")
        order.append(nxt.pop())
    return order


def unpack(raw, obj):
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        points = np.asarray(data["full"], dtype=np.float64)
        order = order_chain(data["edge_connection"], NODES[obj])
    if (
        points.ndim != 3
        or points.shape[1:] != (NODES[obj], 3)
        or not 7 <= len(points) <= 150
        or not np.all(np.isfinite(points))
        or np.max(np.abs(points)) > 10000
    ):
        raise ValueError("Invalid raw camera series")
    # No filtering. Preserve the camera frame and every frame of the clip.
    y = points[:, order][:, :, [0, 2, 1]] * np.array([0.001, 0.001, -0.001])
    n = points.shape[1]
    return Trial.measured([list(range(n))], [0, n - 1], y, 1.0 / 30), y, order


def prepare(root, run, roster):
    obtain(root)
    if inventory(root) != roster:
        raise ValueError("Changed raw corpus")
    prior = run / "masked/index.json"
    if prior.exists():
        old = read(prior)
        if old["lock"] != digest(LOCK):
            raise ValueError("The existing run has different methods")
        clips = old["clips"]
        audit = read(run / "observed/index.json")["items"]
        roster_check(clips, roster)
        roster_check(audit, roster)
        for inp, ref in zip(clips, audit):
            if inp.get("failure") != ref.get("failure"):
                raise ValueError("Mismatched import failure")
            if "failure" in inp:
                continue
            key = inp["key"]
            if (
                digest(run / "masked" / (key + ".npz")) != inp["input"]
                or digest(run / "observed" / (key + ".npz")) != ref["result"]
                or digest(root / ref["path"]) != ref["sha256"]
            ):
                raise ValueError("An earlier input or observation changed")
        print("Verified earlier preparation", len(clips))
        return
    clips = []
    audit = []
    seen = set()
    timer = Time()
    for row in roster:
        key = row["key"]
        path = root / row["path"]
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Unknown path")
        blob = path.read_bytes()
        if (
            hashlib.sha1(b"blob " + str(len(blob)).encode() + b"\0" + blob).hexdigest()
            != row["blob"]
        ):
            raise ValueError("Camera file differs from its pinned Git blob")
        src = run / "masked" / (key + ".npz")
        ref = run / "observed" / (key + ".npz")
        try:
            trial, y, order = unpack(blob, row["object"])
        except (ValueError, KeyError, IndexError, FloatingPointError) as exc:
            clips.append({"key": key, "failure": str(exc)[:140]})
            audit.append({**row, "failure": str(exc)[:140]})
            continue
        save(src, start=trial.start, driver=trial.driver)
        save(ref, y=y)
        clips.append({"key": key, "input": digest(src)})
        hashes = windows(y, length=15)
        audit.append(
            dict(
                **row,
                order=order,
                frames=len(y),
                sha256=digest(path),
                result=digest(ref),
                earlier_shared_15frames=len(seen & hashes),
            )
        )
        seen.update(hashes)
    timer.add("prepare")
    dump(run / "observed/index.json", {"items": audit, "cost": timer.times})
    dump(run / "masked/index.json", {"clips": clips, "lock": digest(LOCK)})
    print(
        "masked",
        len(clips),
        "failed inputs",
        sum("failure" in x for x in clips),
        flush=True,
    )


def stream(path, expected):
    if digest(path) != expected:
        raise ValueError("Changed masked input")
    with np.load(path, allow_pickle=False) as a:
        if set(a.files) != {"start", "driver"}:
            raise ValueError("Unexpected input")
        n = a["start"].shape[1]
        trial = Trial([list(range(n))], 1.0 / 30, a["start"], a["driver"], (0, n - 1))
    if trial.fixed != [0, n - 1] or not np.all(
        trial.driver[:, :, 0] == trial.driver[0, :, 0]
    ):
        raise ValueError("Mask is not endpoint-only")
    return trial


def committed(run, row, head):
    d = run / "forecast"
    key = row["key"]
    receipt = d / (key + ".json")
    info = read(receipt)
    if info["input"] != row or info["lock"] != digest(LOCK) or info["training"] != head:
        raise ValueError("Stale predictions")
    if set(info["methods"]) & set(info["errors"]) or set(info["methods"]) | set(
        info["errors"]
    ) != set(METHODS):
        raise ValueError("Incomplete forecast")
    if info["sha256"] != digest(d / (key + ".npz")):
        raise ValueError("A forecast has changed")
    return info


def record(args):
    run, row, head = args
    key = row["key"]
    folder = run / "forecast"
    if (folder / (key + ".json")).is_file():
        committed(run, row, head)
        return key
    timer = Time()
    result = {}
    errors = {}
    costs = {}
    if "failure" in row:
        errors = dict.fromkeys(METHODS, row["failure"])
    else:
        t = stream(run / "masked" / (key + ".npz"), row["input"])
        if digest(run / "heads.json") != head:
            raise ValueError("Changed training")
        learned = read(run / "heads.json")["coef"]
        result, errors, costs = forecast(t, learned)
        for method, x in list(result.items()):
            if (
                x.shape != (len(t.driver), len(t.free) + 2, 3)
                or not np.isfinite(x).all()
                or np.max(np.abs(x)) > 10
            ):
                errors[method] = "Invalid trajectory"
                del result[method]
            else:
                np.testing.assert_allclose(x[:2], t.start, atol=1.0e-10, rtol=0)
                np.testing.assert_allclose(
                    x[:, t.fixed], t.driver[:, t.fixed, 1:], atol=1.0e-10, rtol=0
                )
    out = folder / (key + ".npz")
    save(out, **result)
    timer.add("total")
    info = {
        "input": row,
        "training": head,
        "lock": digest(LOCK),
        "methods": sorted(result),
        "errors": errors,
        "costs": costs,
        "elapsed": timer.times,
        "sha256": digest(out),
    }
    dump(folder / (key + ".json"), info)
    committed(run, row, head)
    return key


def roster_check(items, roster):
    if [q["key"] for q in items] != [r["key"] for r in roster]:
        raise ValueError("Incomplete or reordered roster")


def run_all(run, roster, jobs):
    meta = read(run / "masked/index.json")
    if meta["lock"] != digest(LOCK):
        raise ValueError("Input version mismatch")
    roster_check(meta["clips"], roster)
    check_training(read(run / "heads.json"))
    head = digest(run / "heads.json")
    pool = ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else None
    try:
        tasks = [(run, row, head) for row in meta["clips"]]
        for i, name in enumerate((pool.map if pool else map)(record, tasks), 1):
            if i % 10 == 0 or i in (1, len(tasks)):
                print(i, name, flush=True)
    finally:
        if pool:
            pool.shutdown()
    dump(
        run / "sealed.json",
        {
            "lock": digest(LOCK),
            "index": digest(run / "masked/index.json"),
            "training": head,
            "receipts": {
                row["key"]: digest(run / "forecast" / (row["key"] + ".json"))
                for row in meta["clips"]
            },
        },
    )


def table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def summary(rows):
    reports = {}
    for name in METHODS:
        v = [r for r in rows if r["method"] == name]
        stats = {"clips": len(v), "failures": sum("failure" in r for r in v)}
        for k in EXTRA:
            z = [r[k] for r in v if k in r]
            if z:
                stats[k] = float(np.mean(z))
        reports[name] = stats
    return reports


def decision(rows, roster):
    expected = {(entry["key"], entry["object"], m) for entry in roster for m in METHODS}
    actual = {(r["key"], r["object"], r["method"]) for r in rows}
    if expected != actual or len(rows) != len(expected):
        raise ValueError("Missing, duplicated or foreign result")
    if not all(
        np.isfinite(r[k]) for r in rows for k in ("mm", "trigger_mm", "online_mm")
    ):
        raise ValueError("Missing primary metric")
    groups = {n: summary([r for r in rows if r["object"] == n]) for n in GROUPS}

    def value(method, metric):
        return float(np.mean([g[method][metric] for g in groups.values()]))

    other = min((m for m in METHODS if m != PRIMARY), key=lambda m: value(m, "mm"))
    gaps = {n: g[other]["mm"] - g[PRIMARY]["mm"] for n, g in groups.items()}
    gain = value(other, "mm") - value(PRIMARY, "mm")
    limit = value(PRIMARY, "trigger_mm") - value(other, "trigger_mm")
    passed = (
        all(x > 0 for x in gaps.values())
        and gain >= 2.0
        and gain >= 0.1 * value(other, "mm")
        and limit <= 2.0
    )
    means = []
    for m in METHODS:
        row = {"method": m}
        for k in EXTRA:
            if all(k in v[m] for v in groups.values()):
                row[k] = value(m, k)
        row["failures"] = sum(g[m]["failures"] for g in groups.values())
        means.append(row)
    return (
        groups,
        sorted(means, key=lambda x: x["mm"]),
        {
            "primary": PRIMARY,
            "strongest": other,
            "gain_mm": gain,
            "gaps_mm": gaps,
            "trigger_change_mm": limit,
            "passed": passed,
        },
    )


def outcomes(run, roster, report):
    seal = read(run / "sealed.json")
    if (
        seal["training"] != digest(run / "heads.json")
        or seal["index"] != digest(run / "masked/index.json")
        or seal["lock"] != digest(LOCK)
    ):
        raise ValueError("The forecast lock has changed")
    clips = read(run / "masked/index.json")["clips"]
    roster_check(clips, roster)
    receipts = {}
    for clip in clips:
        key = clip["key"]
        if digest(run / "forecast" / (key + ".json")) != seal["receipts"][key]:
            raise ValueError("Receipt changed")
        receipts[key] = committed(run, clip, seal["training"])
    source = read(run / "observed/index.json")
    items = source["items"]
    roster_check(items, roster)
    rows = []
    times = defaultdict(Counter)
    for clip, src, entry in zip(clips, items, roster):
        key = clip["key"]
        if any(src[k] != v for k, v in entry.items()):
            raise ValueError("Changed data source")
        info = receipts[key]
        for phase, timespan in {**info["costs"], **info["elapsed"]}.items():
            times[phase].update(timespan)
        path = run / "observed" / (key + ".npz")
        if "failure" not in src:
            if digest(path) != src["result"]:
                raise ValueError("Observation digest mismatch")
            with np.load(path, allow_pickle=False) as arr:
                y = arr["y"]
            t = stream(run / "masked" / (key + ".npz"), clip["input"])
            np.testing.assert_array_equal(t.start, y[:2])
            np.testing.assert_array_equal(t.driver[:, [0, -1], 1:], y[:, [0, -1]])
        with np.load(run / "forecast" / (key + ".npz"), allow_pickle=False) as arr:
            if sorted(arr.files) != info["methods"]:
                raise ValueError("Receipt and forecast differ")
            for m in METHODS:
                if m in info["errors"]:
                    a = failure(info["errors"][m])
                else:
                    q = arr[m]
                    a = score(t, q, y)
                    dev = np.linalg.norm((q - y)[2:, 1:-1], axis=-1) * 1000
                    a["early30_mm"] = float(dev[:30].mean())
                    a["late30_mm"] = float(dev[-30:].mean())
                    a["center_response_mm"] = float(
                        np.mean(
                            np.linalg.norm(
                                np.diff((q - y)[2:, len(y[0]) // 2], axis=0), axis=-1
                            )
                        )
                        * 1000
                    )
                rows.append(
                    dict(
                        key=key,
                        method=m,
                        object=src["object"],
                        chunk=src["chunk"],
                        frames=src.get("frames"),
                        **a,
                    )
                )
    g, means, verdict = decision(rows, roster)
    report.mkdir(parents=True, exist_ok=True)
    heads = read(run / "heads.json")
    check_training(heads)
    train = defaultdict(Counter)
    for entry in heads["per_clip"]:
        for phase, timespan in entry.items():
            train[phase].update(timespan)
    dump(report / "decision.json", verdict)
    dump(
        report / "cost.json",
        {
            "train": train,
            "parent": heads["costs"],
            "prepare": source["cost"],
            "predict": times,
        },
    )
    dump(
        report / "integrity.json",
        {"seal": seal, "inputs": items, "sources": heads["sources"]},
    )
    table(report / "sequences.csv", rows)
    table(
        report / "objects.csv",
        [dict(object=n, method=m, **s) for n, v in g.items() for m, s in v.items()],
    )
    table(report / "means.csv", means)
    print(json.dumps(verdict, indent=2))
    for r in means:
        print(r["method"], round(r["mm"], 3), r["failures"])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("train", "prepare", "predict", "score"))
    p.add_argument("--run", type=Path, default=DEFAULT / "markerless")
    p.add_argument("--data", type=Path, default=DEFAULT)
    p.add_argument("--report", type=Path)
    p.add_argument("--jobs", type=int, choices=range(1, 9), default=1)
    args = p.parse_args()
    run = args.run
    check_lane(run, "test")
    if frozen() != read(LOCK):
        raise ValueError("Changed extension code")
    roster = read(ROSTER)
    if args.stage == "train":
        fit(run / "heads.json", args.data, args.jobs)
    elif args.stage == "prepare":
        prepare(args.data / "track-source", run, roster)
    elif args.stage == "predict":
        run_all(run, roster, args.jobs)
    elif args.stage == "score":
        outcomes(run, roster, args.report or run / "scores")
