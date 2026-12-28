"""Inventory, graph reconstruction and masked inputs for the double-fork study."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from benchmarks.audit import windows
from benchmarks.io import digest, dump, read, save
from forge.sources import ROOT
from forge.world import Trial
from scripts import markerless, replication

from .topology import Chart, decode

HERE = Path(__file__).resolve().parent
ROSTER = HERE / "roster.json"
LOCK = HERE / "lock.json"
GROUPS = ("branched_rope", "branched_wire")
NODES = dict(zip(GROUPS, (25, 24)))
STRATA = ("2sec", "4sec", "bdlo_contact")


def elapsed(start):
    return {"cpu_s": process_time() - start[0], "wall_s": perf_counter() - start[1]}


def now():
    return process_time(), perf_counter()


def frozen():
    files = sorted(HERE.glob("*.py")) + [
        ROSTER,
        ROOT / "docs/branches.md",
        markerless.LOCK,
        replication.LOCK,
    ]
    return {str(p.relative_to(ROOT)): digest(p) for p in files}


def inventory(source):
    result = []
    for group in GROUPS:
        prefix = "datasets/" + group + "/"
        listing = markerless.git(source, "ls-tree", "-r", markerless.REV, "--", prefix)
        items = []
        for row in listing.splitlines():
            desc, path = row.split("\t")
            if not path.endswith("/3d_keypoints.npz"):
                continue
            match = re.fullmatch(
                prefix
                + r"(4sec|2sec|bdlo_contact)/chunk_(\d+)/clip_(\d+)/3d_keypoints\.npz",
                path,
            )
            if not match:
                raise ValueError("Unexpected raw track")
            stratum, chunk, clip = match.groups()
            mode, kind, oid = desc.split()
            if mode != "100644" or kind != "blob":
                raise ValueError("Non-file in inventory")
            chunk, clip = int(chunk), int(clip)
            key = f"{group}-{stratum}-{chunk:03d}-{clip:03d}"
            items.append(
                {
                    "key": key,
                    "group": group,
                    "stratum": stratum,
                    "chunk": chunk,
                    "clip": clip,
                    "path": path,
                    "blob": oid,
                }
            )
        chosen = {}
        for x in sorted(
            items,
            key=lambda z: hashlib.sha256(("fork1/" + z["path"]).encode()).digest(),
        ):
            if x["stratum"] == "4sec" and len(chosen) < 8 and x["chunk"] not in chosen:
                chosen[x["chunk"]] = x["key"]
        if len(chosen) != 8:
            raise ValueError("Insufficient calibration chunks")
        for x in sorted(items, key=lambda i: i["key"]):
            flag = x["stratum"] == "4sec" and x["chunk"] in chosen
            role = (
                "fit" if x["key"] in chosen.values() else ("buffer" if flag else "test")
            )
            result.append({**x, "role": role})
    counts = Counter((x["group"], x["stratum"]) for x in result)
    if counts != {
        (GROUPS[0], "2sec"): 50,
        (GROUPS[0], "4sec"): 126,
        (GROUPS[0], "bdlo_contact"): 13,
        (GROUPS[1], "2sec"): 40,
        (GROUPS[1], "4sec"): 68,
    }:
        raise ValueError("Unexpected roster")
    return result


def get_source(source):
    markerless.obtain(source)
    items = read(ROSTER)
    if inventory(source) != items:
        raise ValueError("Roster changed")
    if not all((source / i["path"]).is_file() for i in items if i["role"] != "buffer"):
        markerless.git(
            source, "sparse-checkout", "add", *("datasets/" + g for g in GROUPS)
        )
    return items


def checked(path, code):
    if path.is_symlink() or digest(path) != code:
        raise ValueError(f"File mismatch for {path.name}")
    return path


def read_np(path, code, field):
    with np.load(checked(path, code), allow_pickle=False) as z:
        if set(z.files) != {field}:
            raise ValueError("Unanticipated features")
        return z[field]


def fingerprints(y):
    """Exact 15-sample point sets, invariant to even frame-wise relabeling."""
    order = np.lexsort((y[:, :, 2], y[:, :, 1], y[:, :, 0]), axis=1)
    return windows(np.take_along_axis(y, order[:, :, None], axis=1), 15)


def stage(run, source):
    timer = now()
    items = get_source(source)
    pack = run / "input/index.json"
    if pack.exists():
        manifest(run, verify_signals=True)
        print("Reusing masked inputs")
        return
    train, targets, outcomes = [], [], []
    seen = {g: set() for g in GROUPS}
    prior = {g: set() for g in GROUPS}
    for role in ("fit", "test"):
        for row in items:
            if row["role"] != role:
                continue
            k, g = row["key"], row["group"]
            record = replication.raw(source, row)
            try:
                t, y = decode(record, NODES[g])
                c = Chart.build(t)
            except (ValueError, IndexError, KeyError, ArithmeticError) as e:
                if role == "fit":
                    raise ValueError(f"Ineligible calibration: {k}") from e
                targets.append(
                    {"key": k, "group": g, "failure": "Reconstruction failed"}
                )
                outcomes.append({"key": k, "failure": str(e)[:180]})
                continue
            block = fingerprints(y)
            if block & seen[g]:
                raise ValueError(f"Calibration repeats a trajectory in {k}")
            if role == "fit":
                seen[g].update(block)
                p = run / "calibration" / (k + ".npz")
                save(p, y=y)
                train.append(
                    {"key": k, "group": g, "chains": t.chains, "sha256": digest(p)}
                )
                continue
            q = run / "input" / (k + ".json")
            dump(q, t.to_dict())
            out = run / "outcome" / (k + ".npz")
            save(out, y=y)
            signals = []
            for j, i in enumerate(c.observed_sites):
                path = run / "signal" / (k + f"-{j}.npz")
                save(path, history=y[:-1, i])
                signals.append(digest(path))
            targets.append(
                {"key": k, "group": g, "trial": digest(q), "signals": signals}
            )
            outcomes.append(
                {
                    "key": k,
                    "y": digest(out),
                    "frames": len(y),
                    "shared_15": len(block & prior[g]),
                    "anchors": t.chains[0][:: len(t.chains[0]) - 1],
                    "sites": c.observed_sites,
                }
            )
            prior[g].update(block)
    dump(run / "outcome/index.json", outcomes)
    dump(
        pack,
        {
            "lock": digest(LOCK),
            "calibration": train,
            "targets": targets,
            "elapsed": elapsed(timer),
        },
    )
    print(len(train), "calibration and", len(targets), "test clips staged", flush=True)


def manifest(run, verify_signals=False):
    v = read(run / "input/index.json")
    roster = read(ROSTER)
    if v["lock"] != digest(LOCK):
        raise ValueError("Stale design")
    for role, items in (("fit", v["calibration"]), ("test", v["targets"])):
        expected = [(r["key"], r["group"]) for r in roster if r["role"] == role]
        if expected != [(i["key"], i["group"]) for i in items]:
            raise ValueError("Row order or split changed")
    for item in v["calibration"]:
        checked(run / "calibration" / (item["key"] + ".npz"), item["sha256"])
    for item in v["targets"]:
        if "failure" in item:
            continue
        k = item["key"]
        checked(run / "input" / (k + ".json"), item["trial"])
        if verify_signals:
            for slot, sha in enumerate(item["signals"]):
                checked(run / "signal" / (k + f"-{slot}.npz"), sha)
    return v


def masked(run, row):
    t = Trial.parse(read(checked(run / "input" / (row["key"] + ".json"), row["trial"])))
    if t.material_frame != t.frame or set(t.fixed) != set(t.frame):
        raise ValueError("Unexpected driver layout")
    return t
