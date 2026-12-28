"""One prospective replication on the excluded wire action collection.

Implements no new forecast. Every method delegates to the locked endpoint
code. Identifying labels and the distinct protocol are used for scoring.
"""

from __future__ import annotations

import argparse
import hashlib
import re
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.audit import windows
from benchmarks.io import check_lane, digest, dump, read, save
from benchmarks.metrics import failure, score
from forge.endpoint import METHODS
from forge.sources import DEFAULT, ROOT
from scripts import markerless as base

ROSTER = ROOT / "scripts/replication.roster.json"
LOCK = ROOT / "scripts/replication.lock.json"
PREDICTOR = "cross_memory_both_gated"
SINGLE = ("cross_memory_pin_gated", "cross_memory_clamp_gated")
FROZEN = (
    "scripts/replication.py",
    "scripts/replication.roster.json",
    "docs/replication.md",
    "scripts/markerless.lock.json",
    "results/markerless/means.csv",
)


def freeze():
    return {s: digest(ROOT / s) for s in FROZEN}


def roster(target):
    entries = []
    prefix = "datasets/wire/2sec"
    for line in base.git(target, "ls-tree", "-r", base.REV, "--", prefix).splitlines():
        record, name = line.split("\t")
        m = re.fullmatch(prefix + r"/chunk_(\d+)/clip_(\d+)/3d_keypoints\.npz", name)
        if not m:
            continue
        mode, kind, oid = record.split()
        if mode != "100644" or kind != "blob":
            raise ValueError("Invalid source path")
        a, b = map(int, m.groups())
        entries.append(
            {
                "key": f"repeat-{a:03d}-{b:03d}",
                "chunk": a,
                "clip": b,
                "object": "wire",
                "path": name,
                "blob": oid,
            }
        )
    if len(entries) != 44 or len({r["key"] for r in entries}) != 44:
        raise ValueError("Expected all 44 wire/2sec clips")
    return sorted(entries, key=lambda q: q["key"])


def raw(target, row):
    path = target / row["path"]
    if path.is_symlink() or not path.resolve().is_relative_to(target.resolve()):
        raise ValueError("Untrusted raw file")
    data = path.read_bytes()
    if (
        hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        != row["blob"]
    ):
        raise ValueError("Raw data differ from Git")
    return data


def prepare(run, source, items, training):
    base.obtain(source)
    if roster(source) != items:
        raise ValueError("Unexpected action inventory")
    if (run / "masked/index.json").exists():
        check_inputs(run, items)
        print("Validated earlier replication inputs")
        return
    # Add to the local sparse checkout after the new design is public.
    if not all((source / r["path"]).is_file() for r in items):
        base.git(source, "sparse-checkout", "add", "datasets/wire/2sec")
    trained = read(training)
    base.check_training(trained)
    dump(run / "heads.json", trained)
    clips = []
    reference = []
    for row in items:
        data = raw(source, row)
        key = row["key"]
        try:
            t, y, order = base.unpack(data, "wire")
        except (ValueError, KeyError, IndexError, ArithmeticError) as exc:
            clips.append({"key": key, "failure": str(exc)[:140]})
            reference.append({**row, "failure": str(exc)[:140]})
            continue
        masked = run / "masked" / (key + ".npz")
        secret = run / "observed" / (key + ".npz")
        save(masked, start=t.start, driver=t.driver)
        save(secret, y=y)
        clips.append({"key": key, "input": digest(masked)})
        reference.append(
            {**row, "result": digest(secret), "order": order, "frames": len(y)}
        )
    dump(run / "observed/index.json", {"items": reference})
    dump(
        run / "masked/index.json",
        {
            "lock": digest(base.LOCK),
            "replication": digest(LOCK),
            "training": digest(run / "heads.json"),
            "clips": clips,
        },
    )
    print("Prepared", len(items), "masked trajectories")


def check_inputs(run, items):
    meta = read(run / "masked/index.json")
    if (
        meta["replication"] != digest(LOCK)
        or meta["lock"] != digest(base.LOCK)
        or meta["training"] != digest(run / "heads.json")
    ):
        raise ValueError("Method changed")
    base.roster_check(meta["clips"], items)
    base.check_training(read(run / "heads.json"))
    for row in meta["clips"]:
        if (
            "failure" not in row
            and digest(run / "masked" / (row["key"] + ".npz")) != row["input"]
        ):
            raise ValueError("Masked input changed")
    return meta["clips"]


def summarize(rows, items, overlap):
    keys = {(r["key"], r["chunk"], m) for r in items for m in METHODS}
    if len(rows) != len(keys) or keys != {
        (r["key"], r["chunk"], r["method"]) for r in rows
    }:
        raise ValueError("Missing replication scores")
    mat = {m: {r["key"]: r for r in rows if r["method"] == m} for m in METHODS}

    def vector(m, field="mm"):
        v = np.array([float(mat[m][r["key"]][field]) for r in items])
        if not np.isfinite(v).all():
            raise ValueError("Missing decision metric")
        return v

    stats = []
    for m in METHODS:
        z = {"method": m, "failures": sum("failure" in x for x in mat[m].values())}
        for field in ("mm", "trigger_mm", "online_mm"):
            z[field] = float(vector(m, field).mean())
        for field in (
            "response_mm",
            "edge_mm",
            "boundary_deg",
            "early30_mm",
            "late30_mm",
        ):
            v = [float(r[field]) for r in mat[m].values() if field in r]
            if v:
                z[field] = float(np.mean(v))
        stats.append(z)
    stats.sort(key=lambda r: r["mm"])
    best = min(SINGLE, key=lambda n: float(vector(n).mean()))
    a = vector(PREDICTOR)
    b = vector(best)
    gap = float(np.mean(b - a))
    other = next(r["method"] for r in stats if r["method"] != PREDICTOR)
    extra = float(a.mean() - vector(other).mean())
    lag = float(
        vector(PREDICTOR, "trigger_mm").mean() - vector(best, "trigger_mm").mean()
    )
    groups = {}
    for chunk in sorted({r["chunk"] for r in items}):
        mask = np.array([r["chunk"] == chunk for r in items])
        groups[chunk] = float((b - a)[mask].mean())
    passed = bool(
        not overlap
        and gap >= 2
        and gap >= 0.1 * float(b.mean())
        and extra <= 2
        and lag <= 2
        and sum(v > 0 for v in groups.values()) > len(groups) / 2
    )
    return {
        "candidate": PREDICTOR,
        "single": best,
        "strongest_alternative": other,
        "improvement_mm": gap,
        "vs_best_extra_mm": extra,
        "trigger_increase_mm": lag,
        "chunks": groups,
        "passed": passed,
        "shared_windows": overlap,
        "rank": 1 + sum(r["mm"] < a.mean() for r in stats),
    }, stats


def evaluate(run, source, items, report):
    clips = check_inputs(run, items)
    seal = read(run / "sealed.json")
    if (
        seal["training"] != digest(run / "heads.json")
        or seal["index"] != digest(run / "masked/index.json")
        or seal["lock"] != digest(base.LOCK)
        or len(seal["receipts"]) != len(items)
    ):
        raise ValueError("Wrong replication seal")
    costs = Counter()
    info = {}
    for row in clips:
        key = row["key"]
        if digest(run / "forecast" / (key + ".json")) != seal["receipts"][key]:
            raise ValueError("Changed receipt")
        info[key] = base.committed(run, row, seal["training"])
        costs.update(info[key]["elapsed"]["total"])
    previous = set()
    for item in read(base.ROSTER):
        if item["object"] != "wire":
            continue
        _, other, _ = base.unpack(raw(source, item), "wire")
        previous.update(windows(other, 15))
    rows = []
    seen = set()
    overlap = 0
    refs = read(run / "observed/index.json")["items"]
    base.roster_check(refs, items)
    for row, src, entry in zip(clips, refs, items):
        key = row["key"]
        if any(src[k] != v for k, v in entry.items()):
            raise ValueError("Result order changed")
        path = run / "observed" / (key + ".npz")
        if "failure" not in row:
            if digest(path) != src["result"]:
                raise ValueError("Outcome changed")
            with np.load(path, allow_pickle=False) as f:
                y = f["y"]
            _, upstream, _ = base.unpack(raw(source, entry), "wire")
            np.testing.assert_array_equal(upstream, y)
            blocks = windows(y, 15)
            src["overlap_original"] = len(previous & blocks)
            src["overlap_other_repeats"] = len(seen & blocks)
            seen.update(blocks)
            overlap += src["overlap_original"]
            t = base.stream(run / "masked" / (key + ".npz"), row["input"])
            np.testing.assert_array_equal(t.start, y[:2])
            np.testing.assert_array_equal(t.driver[:, [0, -1], 1:], y[:, [0, -1]])
        with np.load(run / "forecast" / (key + ".npz"), allow_pickle=False) as a:
            if sorted(a.files) != info[key]["methods"]:
                raise ValueError("Incomplete prediction")
            for m in METHODS:
                if m in info[key]["errors"]:
                    z = failure(info[key]["errors"][m])
                else:
                    z = score(t, a[m], y)
                    d = np.linalg.norm((a[m] - y)[2:, 1:-1], axis=-1) * 1.0e3
                    z["early30_mm"] = float(d[:30].mean())
                    z["late30_mm"] = float(d[-30:].mean())
                rows.append(
                    {
                        "key": key,
                        "chunk": src["chunk"],
                        "frames": src.get("frames"),
                        "method": m,
                        **z,
                    }
                )
    decision, stats = summarize(rows, items, overlap)
    report.mkdir(parents=True, exist_ok=True)
    dump(report / "decision.json", decision)
    dump(
        report / "integrity.json",
        {
            "seal": seal,
            "replication": digest(LOCK),
            "observed": refs,
            "forecast_costs": costs,
        },
    )
    base.table(report / "means.csv", stats)
    base.table(report / "sequences.csv", rows)
    print(decision)
    print(stats[:3])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "predict", "score"))
    p.add_argument("--source", type=Path, default=DEFAULT / "track-source")
    p.add_argument("--run", type=Path, default=DEFAULT / "replication")
    p.add_argument("--train", type=Path, default=DEFAULT / "markerless/heads.json")
    p.add_argument("--jobs", type=int, choices=range(1, 9), default=1)
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    check_lane(args.run, "test")
    if freeze() != read(LOCK) or base.frozen() != read(base.LOCK):
        raise ValueError("Protocol mismatch")
    items = read(ROSTER)
    if args.stage == "prepare":
        prepare(args.run, args.source, items, args.train)
    else:
        check_inputs(args.run, items)
        if args.stage == "predict":
            base.run_all(args.run, items, args.jobs)
        else:
            evaluate(args.run, args.source, items, args.report or args.run / "scores")
