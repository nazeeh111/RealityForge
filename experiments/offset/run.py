"""Issue every estimate before simulating any of the new subjects."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from benchmarks.io import digest, dump, read, save
from forge.sources import DEFAULT, ROOT

from . import method, rig

LOCK = Path(__file__).with_name("lock.json")
TEST = (6019278, 24)
DEV = rig.STUDY / "example"


def freeze():
    if rig.previous.freeze() != read(rig.previous.LOCK):
        raise ValueError("Different numerical base")
    files = [
        *LOCK.parent.glob("*.py"),
        rig.previous.LOCK,
        ROOT / "docs/offset-test.md",
        ROOT / "forge/offset.py",
    ]
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(files)}


def environment(dev):
    return {
        "code": freeze(),
        "history": digest(rig.source() / "complete.json"),
        "apparatus": rig.simulation_id(),
        "dev": dev,
    }


def prepare(folder, dev):
    if folder.exists() and any(folder.iterdir()):
        raise ValueError("Use a fresh test directory")
    start = rig.clock()
    data = {}
    rig.history()
    context = environment(dev)
    for spec in rig.scene.sim.specimens(*(rig.EXAMPLE if dev else TEST)):
        key = f"{spec.idx:03d}"
        actions = rig.scene.earlier.trials(spec, rig.MOVES)
        path = folder / "input" / (key + ".npz")
        save(
            path,
            start=np.stack([t.start for t in actions]),
            driver=np.stack([t.driver for t in actions]),
        )
        data[key] = digest(path)
    dump(
        folder / "inputs.json",
        {"env": context, "records": data, "cost": rig.cost(start)},
    )


def boundary(folder, dev):
    record = read(folder / "inputs.json")
    keys = [f"{i:03d}" for i in range(1 if dev else TEST[1])]
    if sorted(record["records"]) != keys or record["env"] != environment(dev):
        raise ValueError("Changed inputs, instrument or sources")
    for k in keys:
        if record["records"][k] != digest(folder / "input" / (k + ".npz")):
            raise ValueError("Changed reset or drive")
    return keys


def owner(folder, dev, hold):
    if dev:
        return rig.simulation_id()
    return {"depends": digest(folder / ("issued.json" if hold else "inputs.json"))}


def base(folder, dev, hold):
    return (DEV if dev else folder) / ("reference" if hold else "nominal")


def verify_sim(folder, dev, hold=False):
    data = base(folder, dev, hold)
    keys = boundary(folder, dev)
    sides = rig.ALL if hold else rig.MODES
    meta = read(data / "complete.json")
    if set(meta) != {f"{k}/{h}" for k in keys for h in sides}:
        raise ValueError("Different batch membership")
    pending = owner(folder, dev, hold)
    truth = (
        list(rig.scene.sim.specimens(*(rig.EXAMPLE if dev else TEST))) if hold else None
    )
    receipts = {}
    for k in keys:
        t = rig.scene.paired.trials(folder, k)
        j = int(k)
        spec = truth[j] if hold else rig.nominal(t, j)
        if hold:
            for x, y in zip(t, rig.scene.earlier.trials(spec, rig.MOVES), strict=True):
                np.testing.assert_array_equal(x.start, y.start)
                np.testing.assert_array_equal(x.driver, y.driver)
        for h in sides:
            path = k + "/" + h
            rec = rig.scene.completed(data / path, meta[path])
            if rec["identity"] != {
                "owner": pending,
                "specimen": spec.design(),
                "side": h,
                "commands": [list(v) for v in rig.MOVES],
            }:
                raise ValueError("Different trial, subject or command")
            x, _ = method.extract(data / path)
            np.testing.assert_allclose(
                x[:, :2], np.stack([u.start for u in t]), rtol=0, atol=1.0e-10
            )
            np.testing.assert_allclose(
                x[:, :, :2],
                np.stack([u.driver[:, :2, 1:] for u in t]),
                rtol=0,
                atol=1.0e-9,
            )
            receipts[k, h] = rec
    return receipts


def sign(folder, dev):
    return {
        "inputs": digest(folder / "inputs.json"),
        "nominal": digest(base(folder, dev, False) / "complete.json"),
    }


def issue(folder, dev):
    keys = boundary(folder, dev)
    verify_sim(folder, dev)
    token = sign(folder, dev)
    start = rig.clock()
    rig.history()
    archive = method.train()
    doc = {"source": token, "fit": rig.cost(start), "commitments": {}}
    for k in keys:
        path = folder / "issued" / (k + ".json")
        if not path.exists():
            start = rig.clock()
            t = rig.scene.paired.trials(folder, k)
            records = [
                b.commit()
                for b in method.produce(t, base(folder, dev, False) / k, archive)
            ]
            dump(
                path,
                {
                    "source": token,
                    "case": k,
                    "models": records,
                    "cost": rig.cost(start),
                },
            )
        proposal = read(path)
        if (
            proposal["source"] != token
            or proposal["case"] != k
            or [r["name"] for r in proposal["models"]] != list(method.MODELS)
        ):
            raise ValueError("Changed model list or source")
        doc["commitments"][k] = digest(path)
        print("Committed", k, flush=True)
    if token != sign(folder, dev) or keys != boundary(folder, dev):
        raise ValueError("Source changed during forecasting")
    dump(folder / "issued.json", doc)


def verify(folder, dev):
    keys = boundary(folder, dev)
    verify_sim(folder, dev)
    sig = sign(folder, dev)
    data = read(folder / "issued.json")
    if data["source"] != sig or sorted(data["commitments"]) != keys:
        raise ValueError("Incomplete forecast")
    # Recompute before test generation, including any interrupted prefix.
    rig.history()
    archive = method.train()
    for k in keys:
        file = folder / "issued" / (k + ".json")
        plan = read(file)
        t = rig.scene.paired.trials(folder, k)
        expected = [
            b.commit() for b in method.produce(t, base(folder, dev, False) / k, archive)
        ]
        if (
            data["commitments"][k] != digest(file)
            or plan["case"] != k
            or plan["source"] != sig
            or plan["models"] != expected
        ):
            raise ValueError("Changed forecast, policy or query")
    print("Reproduced", len(keys), "sets of plans", flush=True)
    return keys


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "stage",
        choices=(
            "freeze",
            "archive",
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
    cli.add_argument("--jobs", type=int, choices=(1, 2, 3), default=1)
    a = cli.parse_args()
    stage = a.stage
    dev = a.dev
    if stage == "freeze":
        if not LOCK.exists():
            dump(LOCK, freeze())
        if read(LOCK) != freeze():
            raise ValueError("Source lock differs")
        return
    if not dev and read(LOCK) != freeze():
        raise ValueError("Use the locked method")
    folder = a.root or rig.STUDY / ("dev" if dev else "study")
    if not folder.resolve().is_relative_to(DEFAULT.resolve()) or folder.resolve() in (
        DEV.resolve(),
        DEFAULT.resolve(),
        rig.source().resolve(),
    ):
        cli.error("Keep separate trials in a fresh work/ directory")
    if stage == "archive":
        if rig.source() == rig.HISTORY:
            cli.error("Earlier results found. Use that history directly")
        rig.batch(
            rig.source(),
            list(rig.scene.sim.specimens(*rig.previous.TEST)),
            rig.MODES,
            rig.OLD,
            rig.simulation_id(),
            a.jobs,
        )
        rig.history()
        return
    if stage == "practice":
        subject = next(rig.scene.sim.specimens(*rig.EXAMPLE))
        t = rig.scene.earlier.trials(subject, rig.MOVES)
        rig.batch(
            DEV / "nominal",
            [rig.nominal(t, 0)],
            rig.MODES,
            rig.MOVES,
            rig.simulation_id(),
            a.jobs,
        )
        rig.batch(
            DEV / "reference",
            [subject],
            rig.ALL,
            rig.MOVES,
            rig.simulation_id(),
            a.jobs,
        )
        return
    if stage in ("prepare", "nominal", "issue") and (
        (folder / "issued.json").exists() or (folder / "reference").exists()
    ):
        cli.error("Protect issued forecasts")
    if stage == "prepare":
        prepare(folder, dev)
    elif stage == "nominal":
        if dev:
            cli.error("Use practice for development")
        objects = [
            rig.nominal(rig.scene.paired.trials(folder, k), int(k))
            for k in boundary(folder, dev)
        ]
        rig.batch(
            folder / "nominal",
            objects,
            rig.MODES,
            rig.MOVES,
            owner(folder, dev, False),
            a.jobs,
        )
    elif stage == "issue":
        issue(folder, dev)
    else:
        verify(folder, dev)
        if stage == "simulate":
            if dev:
                cli.error("Use practice for development")
            # No call to the test outcome engine is allowed before this point.
            rig.batch(
                folder / "reference",
                list(rig.scene.sim.specimens(*TEST)),
                rig.ALL,
                rig.MOVES,
                owner(folder, dev, True),
                a.jobs,
            )
        elif stage == "score":
            from .score import score

            score(folder, dev)


if __name__ == "__main__":
    main()
