"""Write separate observation and response packages for reviewable evaluation."""

from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np

from forge.sources import DEV, TEST, REVS, verify, layout
from forge.world import Trial
from .split import load, partition
from .audit import audit_names, overlaps


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, data):
    # Atomic publication prevents interrupted writes looking complete.
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(data, f, allow_nan=False, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(f.name, path)


def save(path, **arrays):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as f:
        np.savez(f, **arrays)
    os.replace(f.name, path)


def read(path):
    return json.loads(Path(path).read_text())


def freeze_files():
    root = Path(__file__).resolve().parents[1]
    core = [
        "__init__",
        "sources",
        "world",
        "geometry",
        "inverse",
        "identify",
        "learn",
        "projection",
        "engine",
        "planning",
        "capture",
    ]
    sources = [
        *(root / "forge" / (p + ".py") for p in core),
        *root.glob("benchmarks/*.py"),
        *root.glob("native/decision/*.blood"),
    ]
    sources.extend(
        root / p
        for p in (
            "docs/split.md",
            "docs/protocol.md",
            "native/solver.cpp",
            "benchmarks/prior.json",
            "benchmarks/roster.json",
            "Makefile",
        )
    )
    return {str(p.relative_to(root)): digest(p) for p in sorted(sources)}


def check_lane(run, lane):
    if lane not in ("dev", "test"):
        raise ValueError("Use dev or test")
    if lane == "test":
        if freeze_files() != read(Path(__file__).with_name("lock.json")):
            raise ValueError("Benchmark code differs from the declared freeze")
    file = run / "lane.json"
    if file.exists() and read(file)["lane"] != lane:
        raise ValueError("Use separate destinations for development and test")


def roster():
    return read(Path(__file__).with_name("roster.json"))


def prepare(run, lane, data, names):
    check_lane(run, lane)
    for repo in {("DEFT" if n.startswith("B") else "DEFORM") for n in names}:
        verify(data / repo, repo)
    dump(run / "lane.json", dict(lane=lane, revisions=REVS))
    for name in names:
        a, b = partition(name, data)
        if name not in (DEV if lane == "dev" else TEST):
            raise ValueError("Wrong specimen in partition")
        gaps = audit_names(a, b)
        if lane == "test":
            actual = dict(
                calibration=[x.label for x in a], targets=[x.label for x in b]
            )
            if actual != roster()[name]:
                raise ValueError("Source roster differs from the precommitment")
        seen = run / "input" / name
        secret = run / "outcome" / name
        train = [load(s)[1] for s in a]
        file = seen / "calibration.npz"
        save(file, y=np.stack(train))
        index = {"object": name, "calibration": digest(file), "clips": []}
        truth = []
        labels = []
        for k, s in enumerate(b):
            key = f"{k:03d}"
            try:
                trial, y = load(s)
            except (ValueError, TypeError, OverflowError) as exc:
                index["clips"].append(
                    dict(
                        id=key,
                        grip="middle" if s.middle else "ends",
                        failure="Failed capture",
                    )
                )
                labels.append(
                    dict(id=key, source=s.label, sha256=s.digest(), failure=str(exc))
                )
                truth.append(np.empty((0, 1, 3)))
                continue
            truth.append(y)
            obs = seen / (key + ".npz")
            save(obs, start=trial.start, driver=trial.driver)
            ref = secret / (key + ".npz")
            save(ref, y=y)
            index["clips"].append(
                dict(id=key, grip="middle" if s.middle else "ends", input=digest(obs))
            )
            labels.append(
                dict(id=key, source=s.label, sha256=s.digest(), response=digest(ref))
            )
        matches = overlaps(train, truth)
        receipt = dict(
            object=name,
            targets=labels,
            fit=[dict(source=s.label, sha256=s.digest()) for s in a],
            minimum_separation=gaps,
            windows=matches,
        )
        dump(secret / "sources.json", receipt)
        if any(r["fit"] for r in matches):
            raise ValueError(f"Calibration overlap detected for {name}")
        dump(seen / "index.json", index)
        print(name, len(a), "fit", len(b), "held out", flush=True)


def inputs(folder):
    index = read(folder / "index.json")
    name = index["object"]
    chain, p, _ = layout(name)
    path = folder / "calibration.npz"
    if digest(path) != index["calibration"]:
        raise ValueError("Calibration digest mismatch")
    with np.load(path, allow_pickle=False) as archive:
        y = list(archive["y"])
    train = [Trial.measured(chain, p, x) for x in y]
    probes = []
    for item in index["clips"]:
        if item.get("failure"):
            continue
        path = folder / (item["id"] + ".npz")
        if digest(path) != item["input"]:
            raise ValueError("Trial digest mismatch")
        _, grips, n = layout(name, item["grip"] == "middle")
        with np.load(path, allow_pickle=False) as a:
            if set(a.files) != {"start", "driver"} or a["driver"].shape != (500, n, 4):
                raise ValueError("Unexpected predictors")
            t = Trial(chain, 0.01, a["start"], a["driver"], (grips[0], grips[-1]))
            if t.fixed != grips or not np.all(t.driver[:, :, 0] == t.driver[0, :, 0]):
                raise ValueError("Unexpected grip change inside recording")
        probes.append((item, t))
    return train, y, probes
