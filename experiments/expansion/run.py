"""Lock, issue, verify and only then generate the replication responses."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from benchmarks.io import digest, dump, read, save
from experiments.offset import method as archive
from forge.sources import DEFAULT, ROOT

from . import lab, method

LOCK = Path(__file__).with_name("lock.json")
TEST = (15308431, 24)
PRACTICE = lab.HOME / "practice"


def freeze():
    if lab.previous.freeze() != read(lab.previous.LOCK):
        raise ValueError("Earlier dependencies changed")
    files = [*LOCK.parent.glob("*.py"), ROOT / "docs/expansion.md", lab.previous.LOCK]
    return {str(f.relative_to(ROOT)): digest(f) for f in sorted(files)}


def setup(dev):
    return {
        "source": freeze(),
        "instrument": lab.signature(),
        "dev": dev,
        "history": digest(lab.old.source() / "complete.json"),
    }


def prepare(root, dev):
    if root.exists() and any(root.iterdir()):
        raise ValueError("Use an unused destination")
    mark = lab.old.clock()
    lab.old.history()
    info = setup(dev)
    rows = {}
    for s in lab.old.scene.sim.specimens(*(lab.DEV if dev else TEST)):
        t = lab.old.scene.earlier.trials(s, lab.MOVES)
        k = f"{s.idx:03d}"
        file = root / "input" / (k + ".npz")
        save(
            file,
            start=np.stack([v.start for v in t]),
            driver=np.stack([v.driver for v in t]),
        )
        rows[k] = digest(file)
    dump(
        root / "inputs.json", {"setup": info, "rows": rows, "cost": lab.old.cost(mark)}
    )


def inputs(root, dev):
    meta = read(root / "inputs.json")
    keys = [f"{j:03d}" for j in range(1 if dev else TEST[1])]
    if keys != sorted(meta["rows"]) or meta["setup"] != setup(dev):
        raise ValueError("Changed cohort, setup or code")
    for k in keys:
        if digest(root / "input" / (k + ".npz")) != meta["rows"][k]:
            raise ValueError("Changed boundary")
    return keys


def trial(root, k):
    return lab.old.scene.paired.trials(root, k)


def base(root, dev):
    return PRACTICE if dev else root


def owner(root, dev, truth):
    if dev:
        return lab.signature()
    return {"parent": digest(root / ("committed.json" if truth else "inputs.json"))}


def simulations(root, dev, truth, *, jobs=None):
    keys = inputs(root, dev)
    stages = (lab.TRUTH,) if truth else lab.HYPOTHESES
    if truth:
        verify(root, dev)
        if not dev and read(root / "verified.json")["issued"] != digest(
            root / "committed.json"
        ):
            raise ValueError("Verify all forecasts before simulating")
        roster = list(lab.old.scene.sim.specimens(*(lab.DEV if dev else TEST)))
        for k, s in zip(keys, roster, strict=True):
            for a, b in zip(
                trial(root, k), lab.old.scene.earlier.trials(s, lab.MOVES), strict=True
            ):
                np.testing.assert_array_equal(a.start, b.start)
                np.testing.assert_array_equal(a.driver, b.driver)
    else:
        roster = [lab.nominal(trial(root, k), int(k)) for k in keys]
    origin = owner(root, dev, truth)
    if jobs is not None:
        if dev:
            raise ValueError("Use practice")
        lab.simulate(root, roster, stages, origin, jobs)
    return lab.records(base(root, dev), roster, stages, origin)


def compute(root, dev, *, issue=False):
    simulations(root, dev, False)
    keys = inputs(root, dev)
    start = lab.old.clock()
    lab.old.history()
    prior = archive.train()
    cost = lab.old.cost(start)
    dependency = {
        "nominal": digest(base(root, dev) / "templates/complete.json"),
        "input": digest(root / "inputs.json"),
    }
    rows = {}
    for k in keys:
        start = lab.old.clock()
        proposed = method.forecast(base(root, dev), k, trial(root, k), prior)
        item = {"source": dependency, "key": k, "commitment": proposed.stamp()}
        file = root / "issued" / (k + ".json")
        if issue and not file.exists():
            dump(file, {**item, "cost": lab.old.cost(start)})
        saved = read(file)
        saved.pop("cost")
        if saved != item:
            raise ValueError("Changed prediction")
        rows[k] = digest(file)
    if keys != inputs(root, dev) or dependency["input"] != digest(root / "inputs.json"):
        raise ValueError("Changed during prediction")
    return {"rows": rows, "source": dependency}, cost


def verify(root, dev):
    result, _ = compute(root, dev)
    file = read(root / "committed.json")
    file.pop("fit")
    if file != result:
        raise ValueError("Not the committed plans")
    print("Verified all", len(file["rows"]), "sets of forecasts", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "stage",
        choices=(
            "freeze",
            "practice",
            "prepare",
            "nominal",
            "issue",
            "verify",
            "simulate",
            "score",
        ),
    )
    cli.add_argument("--dev", action="store_true")
    cli.add_argument("--root", type=Path)
    cli.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=1)
    a = cli.parse_args()
    dev = a.dev
    root = a.root or lab.HOME / ("dev" if dev else "test")
    k = a.stage
    if not root.resolve().is_relative_to(DEFAULT.resolve()) or root.resolve() in (
        DEFAULT.resolve(),
        PRACTICE.resolve(),
    ):
        cli.error("Use a fresh working folder under work/")
    if k == "freeze":
        if not LOCK.exists():
            dump(LOCK, freeze())
        if read(LOCK) != freeze():
            cli.error("Changed protocol")
        return
    if not dev and read(LOCK) != freeze():
        cli.error("Use the frozen version")
    if k == "practice":
        s = next(lab.old.scene.sim.specimens(*lab.DEV))
        t = lab.old.scene.earlier.trials(s, lab.MOVES)
        lab.simulate(
            PRACTICE, [lab.nominal(t, 0)], lab.HYPOTHESES, lab.signature(), a.jobs
        )
        lab.simulate(PRACTICE, [s], (lab.TRUTH,), lab.signature(), a.jobs)
        return
    if k in ("prepare", "nominal", "issue") and any(
        (root / p).exists()
        for p in ("committed.json", "verified.json", "reference", "outcomes")
    ):
        cli.error("A forecast or outcome already exists")
    if k == "prepare":
        prepare(root, dev)
    if k == "nominal":
        simulations(root, dev, False, jobs=a.jobs)
    if k == "issue":
        result, cost = compute(root, dev, issue=True)
        dump(root / "committed.json", {**result, "fit": cost})
    if k == "verify":
        verify(root, dev)
        path = root / "verified.json"
        value = {"issued": digest(root / "committed.json")}
        if not path.exists():
            dump(path, value)
        if value != read(path):
            raise ValueError("Prior verification differs")
    if k == "simulate":
        simulations(root, dev, True, jobs=a.jobs)
    if k == "score":
        from .score import evaluate

        evaluate(root, dev)


if __name__ == "__main__":
    main()
