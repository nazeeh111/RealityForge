"""Source lock, masked commands, both branches, then evaluation."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks.io import digest, dump, read, save
from forge.sources import DEFAULT, ROOT

from . import method, rig
from .rig import paired

TEST = (5063721, 24)
LOCK = Path(__file__).with_name("lock.json")


def freeze():
    if rig.sources() != read(rig.LOCK):
        raise ValueError("Changed simulation dependencies")
    files = [rig.LOCK, ROOT / "docs/sides.md", *LOCK.parent.glob("*.py")]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(files)}


def context(dev):
    return {
        "dev": dev,
        "rig": rig.config(),
        "lock": freeze(),
        "history": rig.history(),
        "templates": digest(rig.NOMINAL / "complete.json"),
    }


def prepare(root, dev):
    if root.exists() and any(root.iterdir()):
        raise ValueError("Choose a fresh run directory")
    start = paired.clock()
    records = {}
    setup = context(dev)
    for spec in rig.sim.specimens(*(rig.EXAMPLE if dev else TEST)):
        k = f"{spec.idx:03d}"
        store = root / "input" / (k + ".npz")
        actions = rig.earlier.trials(spec, rig.NEW)
        save(
            store,
            start=np.stack([t.start for t in actions]),
            driver=np.stack([t.driver for t in actions]),
        )
        records[k] = digest(store)
    dump(
        root / "inputs.json",
        {"records": records, "env": setup, "cost": paired.cost(start)},
    )


def inspect(root, dev, stage):
    rows = read(root / "inputs.json")
    n = 1 if dev else TEST[1]
    keys = [f"{j:03d}" for j in range(n)]
    if rows["env"] != context(dev) or sorted(rows["records"]) != keys:
        raise ValueError("Changed test inputs or sources")
    signature = digest(root / "inputs.json")
    if stage >= 1:
        templates = read(root / "templates.json")
        if templates["input"] != signature or sorted(templates["outputs"]) != keys:
            raise ValueError("Missing nominal predictions")
    if stage >= 2:
        manifest = read(root / "issued.json")
        if (
            manifest["source"] != digest(root / "templates.json")
            or sorted(manifest["records"]) != keys
        ):
            raise ValueError("Incomplete commitments")
    for k in keys:
        if digest(root / "input" / (k + ".npz")) != rows["records"][k]:
            raise ValueError("Replaced boundary conditions")
        if stage >= 1:
            for h in rig.SIGNS:
                meta = rig.completed(
                    root / "template" / k / h, templates["outputs"][k][h]
                )
                ident = meta["identity"]
                if (
                    ident["owner"] != {"case": k, "input": signature}
                    or ident["side"] != h
                ):
                    raise ValueError("Wrong nominal attachment")
        if stage >= 2:
            path = root / "issued" / (k + ".json")
            info = read(path)
            if (
                digest(path) != manifest["records"][k]
                or info["source"] != manifest["source"]
                or info["case"] != k
                or sorted(plan["method"] for plan in info["plans"])
                != sorted(method.MODES)
            ):
                raise ValueError("Predictions or active questions changed")
    return keys


def nominal(args):
    folder, key, signature = args
    return key, method.nominal(
        folder, key, paired.trials(folder, key), {"input": signature, "case": key}
    )


def templates(root, dev, jobs):
    keys = inspect(root, dev, 0)
    d = digest(root / "inputs.json")
    receipts = {}
    with ProcessPoolExecutor(jobs) as pool:
        for k, r in pool.map(nominal, [(root, k, d) for k in keys]):
            receipts[k] = r
            print("Nominal pair", k, flush=True)
    inspect(root, dev, 0)
    dump(root / "templates.json", {"input": d, "outputs": receipts})


def forecast(root, dev):
    keys = inspect(root, dev, 1)
    sig = digest(root / "templates.json")
    start = paired.clock()
    archive = method.library()
    manifest = {"source": sig, "records": {}, "fit": paired.cost(start)}
    for k in keys:
        path = root / "issued" / (k + ".json")
        if not path.exists():
            start = paired.clock()
            t = paired.trials(root, k)
            predictions = [
                r for r, _, _ in method.predictions(t, root / "template" / k, archive)
            ]
            dump(
                path,
                {
                    "source": sig,
                    "case": k,
                    "plans": predictions,
                    "cost": paired.cost(start),
                },
            )
        data = read(path)
        if data["source"] != sig or data["case"] != k:
            raise ValueError("Wrong prediction")
        manifest["records"][k] = digest(path)
        print("Sealed alternatives", k, flush=True)
    inspect(root, dev, 1)
    dump(root / "issued.json", manifest)
    inspect(root, dev, 2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=(
            "freeze",
            "prepare",
            "templates",
            "forecast",
            "verify",
            "simulate",
            "score",
        ),
    )
    p.add_argument("--dev", action="store_true")
    p.add_argument("--root", type=Path)
    p.add_argument("--jobs", type=int, choices=(1, 2, 3), default=1)
    args = p.parse_args()
    dev = args.dev
    stage = args.stage
    root = args.root or rig.HOME / ("dev" if dev else "study")
    if not root.resolve().is_relative_to(DEFAULT.resolve()):
        p.error("Keep the study inside work/")
    if stage == "freeze" and not LOCK.exists():
        dump(LOCK, freeze())
        return
    if not dev and freeze() != read(LOCK):
        raise ValueError("Not the frozen experiment")
    if stage in ("prepare", "templates", "forecast") and (
        (root / "issued.json").exists() or (root / "reference").exists()
    ):
        raise ValueError("Already issued or simulation directory present")
    if stage == "prepare":
        prepare(root, dev)
    if stage == "templates":
        if (root / "templates.json").exists():
            raise ValueError("Already simulated the nominal prior")
        templates(root, dev, args.jobs)
    if stage == "forecast":
        forecast(root, dev)
    if stage in ("simulate", "verify", "score"):
        keys = inspect(root, dev, 2)
        print("Checked commitments for", len(keys), "cables", flush=True)
        ref = rig.HOME / "practice" if dev else root / "reference"
        stamp = rig.config() if dev else {"commitments": digest(root / "issued.json")}
        if stage == "simulate":
            if dev:
                p.error("Reuse development examples")
            tasks = [
                (ref, s, h, stamp)
                for s in rig.sim.specimens(*TEST)
                for h in rig.HOLDOUT
            ]
            with ProcessPoolExecutor(args.jobs) as pool:
                rig.group(pool, ref, rig.group_task, tasks)
        if stage == "score":
            from .score import score

            score(root, ref, stamp, dev)


if __name__ == "__main__":
    main()
