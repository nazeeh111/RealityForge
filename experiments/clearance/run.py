"""Prepare, commit and score reset decisions under uncertain supports."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from benchmarks.io import digest, dump, read, save
from forge.sources import DEFAULT, ROOT

from . import method, rig, score

LOCK = Path(__file__).with_name("lock.json")
BANKS = ROOT / "build/banks.so"
TEST = (706318, 24)


def sources():
    if rig.paired.fingerprints() != read(rig.paired.LOCK):
        raise ValueError("Changed earlier sources")
    files = [
        *LOCK.parent.glob("*.py"),
        ROOT / "docs/clearance.md",
        rig.paired.LOCK,
        ROOT / "native/banks.cpp",
        ROOT / "native/banks.mk",
        ROOT / "forge/banks.py",
    ]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(files)}


def environment(dev):
    return {
        "dev": dev,
        "solver": digest(rig.paired.SOLVER),
        "decision": digest(BANKS),
        "rig": rig.identity(),
        "history": digest(rig.ARCHIVE / "references.json"),
        "sources": sources(),
    }


def prepare(root, dev):
    start = rig.paired.clock()
    if root.exists() and any(root.iterdir()):
        raise ValueError("Preserve the previous run")
    fingerprints = environment(dev)
    records = {}
    for s in rig.sim.specimens(*(rig.DEV if dev else TEST)):
        k = f"{s.idx:03d}"
        path = root / "input" / (k + ".npz")
        actions = rig.trials(s, rig.NEW)
        save(
            path,
            start=np.stack([t.start for t in actions]),
            driver=np.stack([t.driver for t in actions]),
        )
        records[k] = digest(path)
    dump(
        root / "inputs.json",
        {
            "environment": fingerprints,
            "records": records,
            "cost": rig.paired.cost(start),
        },
    )


def verify(root, dev, complete=True):
    meta = read(root / "inputs.json")
    keys = [f"{j:03d}" for j in range(1 if dev else TEST[1])]
    if meta["environment"] != environment(dev) or sorted(meta["records"]) != keys:
        raise ValueError("Wrong frozen inputs")
    identity = digest(root / "inputs.json")
    if complete:
        info = read(root / "issued.json")
        if (
            info["inputs"] != identity
            or info["sources"] != sources()
            or sorted(info["records"]) != keys
        ):
            raise ValueError("Incomplete commitments")
    for k in keys:
        if digest(root / "input" / (k + ".npz")) != meta["records"][k]:
            raise ValueError("Different start or drives")
        if complete:
            file = root / "forecast" / (k + ".json")
            r = read(file)
            if (
                r["input"] != identity
                or r["case"] != k
                or info["records"][k] != digest(file)
                or sorted(row["tag"] for row in r["predictions"])
                != sorted(method.MODES)
            ):
                raise ValueError("Wrong policy")
    return keys


def forecast(root, dev):
    keys = verify(root, dev, False)
    if (root / "issued.json").exists() or (root / "oracle").exists():
        raise ValueError("Already committed or response directory present")
    start = rig.paired.clock()
    library = method.read_library()
    sig = digest(root / "inputs.json")
    issued = {
        "sources": sources(),
        "inputs": sig,
        "fit": rig.paired.cost(start),
        "records": {},
    }
    for k in keys:
        path = root / "forecast" / (k + ".json")
        if not path.exists():
            clock = rig.paired.clock()
            predictions = [
                r.manifest()
                for r in method.predict(rig.paired.trials(root, k), library)
            ]
            dump(
                path,
                {
                    "input": sig,
                    "case": k,
                    "predictions": predictions,
                    "cost": rig.paired.cost(clock),
                },
            )
        old = read(path)
        if old["input"] != sig or old["case"] != k:
            raise ValueError("Wrong partial prediction")
        issued["records"][k] = digest(path)
        print("Planned", k, flush=True)
    verify(root, dev, False)
    dump(root / "issued.json", issued)
    verify(root, dev)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=("freeze", "prepare", "forecast", "verify", "simulate", "score"),
    )
    p.add_argument("--root", type=Path)
    p.add_argument("--dev", action="store_true")
    p.add_argument("--jobs", type=int, choices=(1, 2, 3), default=1)
    args = p.parse_args()
    root = args.root or rig.HOME / ("dev" if args.dev else "study")
    if not root.resolve().is_relative_to(DEFAULT.resolve()):
        p.error("Keep local custody under work/")
    if args.stage == "freeze" and not LOCK.exists():
        dump(LOCK, sources())
        return
    if not args.dev and sources() != read(LOCK):
        raise ValueError("Different sources")
    if args.stage == "prepare":
        prepare(root, args.dev)
    if args.stage == "forecast":
        forecast(root, args.dev)
    if args.stage in ("verify", "simulate", "score"):
        keys = verify(root, args.dev)
        print("Verified inputs and policies", len(keys))
        stamp = {"issued": digest(root / "issued.json")}
        if args.dev:
            refs = rig.HOME / "practice"
            stamp = rig.identity()
            if args.stage == "simulate":
                p.error("Practice uses existing development motions")
        else:
            refs = root / "oracle"
        if args.stage == "simulate":
            rig.generate(refs, TEST, False, (*rig.KNOWN, rig.STRESS), stamp, args.jobs)
        if args.stage == "score":
            score.score(
                root, refs, keys, stamp, args.dev, rig.DEV if args.dev else TEST
            )


if __name__ == "__main__":
    main()
