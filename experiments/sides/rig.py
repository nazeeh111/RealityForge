"""Pair grip programs under reflection. All geometric inputs are metric."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks.io import digest, dump, read, save
from experiments import fixture_data as sim
from experiments.clearance import rig as earlier
from experiments.clearance.run import LOCK, sources
from experiments.clearance.run import TEST as HISTORY
from experiments.touch import run as paired

HOME = earlier.HOME.parent / "sides"
OLD = earlier.NEW
BASE = earlier.HOME / "study"
NOMINAL = HOME / "history"
SIGNS = ("minus", "plus")
HOLDOUT = (*SIGNS, "absent")
EXAMPLE = (371, 1)
FLIP = np.array([1.0, -1.0, 1.0])


def opposite(command):
    name, x, y, z, u, v, w = command
    return name, x, -y, z, u, -v, w


def pair(name, values):
    return ((name + "-", *values), opposite((name + "+", *values)))


NEW = (
    OLD[1],
    *pair("test", OLD[2][1:]),
    *pair("sweep", (16, -83, -43, -23, -77, -62)),
    *pair("press", (40, -20, -45, -50, -38, -64)),
    *pair("twist", (14, -42, -35, -39, 40, -66)),
)


def known_shape(start):
    # Only the start is visible. The family of generated shapes is known.
    if start.shape != (2, 13, 3):
        raise ValueError("Expected two complete poses")
    x = start[1]
    obj = sim.Specimen(
        0,
        float(x[-1, 0]),
        float(x[0, 2]),
        float(x[0, 2] - x[6, 2]),
        float(x[3, 1]),
        0.1025,
        10.0 ** (-2.225),
        0.000135,
        0.0,
        0.435,
        0.0045,
        0.153,
        [0.0, 0.0, 0.116],
        0.050,
    )
    np.testing.assert_allclose(start, np.stack([obj.pose()] * 2), rtol=0, atol=1.0e-12)
    return obj


def config():
    if sources() != read(LOCK):
        raise ValueError("Earlier study changed")
    return {
        "reference": digest(paired.DRIVEN),
        "setup": digest(Path(__file__)),
        "lock": digest(LOCK),
    }


def scene(spec, program, side):
    if side not in HOLDOUT:
        raise ValueError("Choose a known configuration")
    if side == "plus":
        return replace(spec, twist=-spec.twist), tuple(map(opposite, program)), "rail"
    return spec, program, "rail" if side == "minus" else "none"


def generate(folder, spec, program, side, stamp):
    actual, commands, h = scene(spec, program, side)
    path = folder / "motion.npz"
    meta = folder / "receipt.json"
    identity = {
        "owner": stamp,
        "specimen": spec.design(),
        "side": side,
        "commands": [list(q) for q in program],
    }
    if meta.exists():
        doc = read(meta)
        if doc["identity"] != identity or digest(path) != doc["motion"]:
            raise ValueError("Changed simulation or receipt")
        return doc
    start = paired.clock()
    trials = earlier.trials(spec, program)
    x, f, e, version = sim.generate(
        actual, h, folder, commands, earlier.HOLD, paired.DRIVEN
    )
    if version.split()[:3] != ["MuJoCo", "3.1.6", "driven"] or f.min() < 0:
        raise ValueError("Unexpected instrument")
    residual = max(abs(float(v)) for v in version.split()[-2:])
    if not np.isfinite(residual):
        raise ValueError("Nonfinite acceleration")
    checks = earlier.diagnostics(actual, h, x, f, e, residual)
    checks["clearance_mm"] = min(map(earlier.margin, trials))
    if side == "plus":
        x = x * FLIP
    np.testing.assert_allclose(
        x[:, :2], np.stack([t.start for t in trials]), atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        x[:, :, :2],
        np.stack([t.driver[:, :2, 1:] for t in trials]),
        atol=1.0e-9,
        rtol=0,
    )
    if path.exists():
        with np.load(path, allow_pickle=False) as stored:
            for k, v in [("xyz", x), ("force", f), ("tracking", e)]:
                np.testing.assert_array_equal(stored[k], v)
    else:
        save(path, xyz=x, force=f, tracking=e)
    r = {
        "identity": identity,
        "motion": digest(path),
        "cost": paired.cost(start),
        "quality": checks,
    }
    dump(meta, r)
    return r


def completed(folder, record):
    if digest(folder / "receipt.json") != record:
        raise ValueError("Different case receipt")
    meta = read(folder / "receipt.json")
    if digest(folder / "motion.npz") != meta["motion"]:
        raise ValueError("Different trajectory")
    return meta


def original(k):
    if (BASE / "oracle/references.json").exists():
        return BASE / "oracle" / k / "rail"
    return HOME / "archive" / k


def original_task(spec):
    k = f"{spec.idx:03d}"
    d = HOME / "archive" / k
    generate(d, spec, OLD, "minus", {"history": True, **config()})
    return k, digest(d / "receipt.json")


def history():
    if not (BASE / "oracle/references.json").exists():
        keys = read(HOME / "archive/complete.json")
        if sorted(keys) != [f"{i:03d}" for i in range(HISTORY[1])]:
            raise ValueError("History incomplete")
        return keys
    receipt = read(BASE.parents[2] / "results/clearance/receipt.json")
    if receipt["responses"] != digest(BASE / "oracle/references.json"):
        raise ValueError("Use the preceding study's completed archive")
    records = read(BASE / "oracle/references.json")
    return {k: records[k + "/rail"] for k in [f"{i:03d}" for i in range(HISTORY[1])]}


def archive_task(args):
    k, token = args
    prior = original(k)
    ref = completed(prior, token)
    expected = list(sim.specimens(*HISTORY))[int(k)].design()
    if "identity" in ref:
        if ref["identity"] != {
            "owner": {"history": True, **config()},
            "specimen": expected,
            "side": "minus",
            "commands": [list(q) for q in OLD],
        }:
            raise ValueError("Unexpected regenerated case")
    elif ref["old"] or ref["surface"] != "rail" or ref["spec"] != expected:
        raise ValueError("Expected a historical rail")
    with np.load(prior / "motion.npz", allow_pickle=False) as r:
        s = known_shape(r["xyz"][0, :2])
    dest = NOMINAL / k
    generate(dest, s, OLD, "minus", {"source": token, **config()})
    return k, digest(dest / "receipt.json")


def group_task(args):
    folder, spec, side, stamp = args
    k = f"{spec.idx:03d}/{side}"
    generate(folder / k, spec, NEW, side, stamp)
    return k, digest(folder / k / "receipt.json")


def group(pool, folder, fn, items):
    receipts = {}
    for k, signature in pool.map(fn, items):
        receipts[k] = signature
        print("Verified simulation", k, flush=True)
    target = folder / "complete.json"
    if target.exists():
        if read(target) != receipts:
            raise ValueError("Group changed")
    else:
        dump(target, receipts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("archive", "history", "practice"))
    p.add_argument("--jobs", type=int, choices=(1, 2, 3), default=1)
    a = p.parse_args()
    with ProcessPoolExecutor(a.jobs) as pool:
        if a.stage == "archive":
            if (BASE / "oracle/references.json").exists():
                raise ValueError(
                    "Use history directly on the earlier released run or use a clean working directory"
                )
            group(pool, HOME / "archive", original_task, list(sim.specimens(*HISTORY)))
        elif a.stage == "history":
            group(pool, NOMINAL, archive_task, list(history().items()))
        else:
            folder = HOME / "practice"
            jobs = [
                (folder, s, side, config())
                for s in sim.specimens(*EXAMPLE)
                for side in HOLDOUT
            ]
            group(pool, folder, group_task, jobs)


if __name__ == "__main__":
    main()
