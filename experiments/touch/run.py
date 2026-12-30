"""Freeze, prepare, predict and only then simulate the new response bank."""

from __future__ import annotations

import argparse
import resource
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from benchmarks.io import digest, dump, freeze_files, read, save
from forge.sources import DEFAULT, ROOT
from forge.world import Trial

from .. import fixture_data as simulation
from .. import fixture_run as earlier
from . import library, method

LOCK = Path(__file__).with_name("lock.json")
BINARY = ROOT / "build/fixture"
DRIVEN = ROOT / "build/driven"
SOLVER = ROOT / "build/solver.so"
ARCHIVE = DEFAULT / "fixture"
K = 24
DEVELOPMENT = (371, 1)
TEST = (934817, K)
NEW = (
    *simulation.PROGRAMS[:3],
    ("rise", 8, -17, 49, -7, -16, 39),
    ("left_arc", 24, -73, -82, -35, -68, -101),
    ("reach_high", 26, 91, -109, -16, 41, -45),
    ("gather", 51, -11, -9, -53, 23, -30),
    ("tilt", 31, 64, -113, -19, -10, -47),
    ("draw", 31, -28, -83, -9, -27, -74),
)


def clock():
    sub = resource.getrusage(resource.RUSAGE_CHILDREN)
    return np.asarray((process_time(), sub.ru_utime + sub.ru_stime, perf_counter()))


def cost(start):
    return dict(
        zip(("cpu_s", "child_s", "wall_s"), (clock() - start).tolist(), strict=True)
    )


def fingerprints():
    if freeze_files() != read(
        ROOT / "benchmarks/lock.json"
    ) or earlier.freeze() != read(earlier.LOCK):
        raise ValueError("Earlier experiment changed")
    docs = [
        *LOCK.parent.glob("*.py"),
        ROOT / "docs/touch.md",
        ROOT / "forge/questions.py",
        ROOT / "examples/mujoco/driven.cpp",
        ROOT / "native/driven.mk",
        earlier.LOCK,
    ]
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(docs)}


def archive_records(base):
    # The same 12 specimens in both drive conditions, excluding rail. Receipts
    # are independent of this test. No new outcome is opened for fitting.
    refs = []
    for i in range(earlier.TEST[1]):
        for h in method.SURFACES:
            folder = base / "oracle" / f"{i:03d}" / h
            r = read(folder / "index.json")
            if (
                r["lock"] != digest(earlier.LOCK)
                or r["support"] != h
                or r["spec"]["idx"] != i
                or r["sim"] != digest(folder / "result.npz")
            ):
                raise ValueError("Different earlier observation")
            refs.append(r["sim"])
    for spec in simulation.specimens(*earlier.TEST):
        refs.extend(library.verify(base, spec, h)["digest"] for h in method.SURFACES)
    return refs


def build_prior(base):
    y = []
    flags = []
    matched = []
    events = []
    physical = []
    linear = []
    for spec in simulation.specimens(*earlier.TEST):
        t = [simulation.action(spec, c) for c in simulation.PROGRAMS]
        physical.append(method.average(method.simulate(t)))
        linear.append(method.linear(t))
        new_xyz = []
        new_contact = []
        ys = []
        zs = []
        for h in method.SURFACES:
            folder = base / "oracle" / f"{spec.idx:03d}" / h
            if read(folder / "index.json")["spec"] != spec.design():
                raise ValueError("Changed training case")
            with np.load(folder / "result.npz", allow_pickle=False) as f:
                x = f["xyz"]
                zs.append(f["force"] > 0.005)
            if x.shape != linear[-1].shape or not np.isfinite(x).all():
                raise ValueError("Missing training motion")
            np.testing.assert_allclose(x[:, :2], linear[-1][:, :2], rtol=0, atol=1e-10)
            ys.append(x)
            new_path = library.location(base, spec.idx, h) / "motion.npz"
            with np.load(new_path, allow_pickle=False) as f:
                actual = f["xyz"]
                new_contact.append(f["force"] > 0.005)
            if actual.shape != x.shape or not np.isfinite(actual).all():
                raise ValueError("Incomplete driven calibration")
            np.testing.assert_array_equal(actual[:, :2], x[:, :2])
            new_xyz.append(actual)
        matched.append(new_xyz)
        events.append(new_contact)
        y.append(ys)
        flags.append(zs)
    return method.Archive(*map(np.stack, (matched, events, physical, linear, y, flags)))


def prepare(root, base, dev):
    if root.exists() and any(root.iterdir()):
        raise ValueError("Choose an unused study folder")
    stamp = {
        "methods": fingerprints(),
        "dev": dev,
        "archive": archive_records(base),
        "binary": digest(BINARY),
        "driven": digest(DRIVEN),
        "solver": digest(SOLVER),
    }
    start = clock()
    subjects = {}
    for spec in simulation.specimens(*(DEVELOPMENT if dev else TEST)):
        t = [simulation.action(spec, c) for c in NEW]
        k = f"{spec.idx:03d}"
        path = root / "input" / (k + ".npz")
        save(
            path,
            start=np.stack([v.start for v in t]),
            driver=np.stack([v.driver for v in t]),
        )
        subjects[k] = digest(path)
    dump(
        root / "inputs.json",
        {"study": stamp, "subjects": subjects, "cost": cost(start)},
    )


def inputs(root, base, dev):
    d = read(root / "inputs.json")
    if d["study"] != {
        "methods": fingerprints(),
        "dev": dev,
        "archive": archive_records(base),
        "binary": digest(BINARY),
        "driven": digest(DRIVEN),
        "solver": digest(SOLVER),
    }:
        raise ValueError("Changed archive, methods or binaries")
    keys = [f"{i:03d}" for i in range(1 if dev else K)]
    if sorted(d["subjects"]) != keys:
        raise ValueError("Changed simulation cohort")
    for key in keys:
        if d["subjects"][key] != digest(root / "input" / (key + ".npz")):
            raise ValueError("Changed anonymous inputs")
    return keys


def trials(folder, k):
    with np.load(folder / "input" / (k + ".npz"), allow_pickle=False) as f:
        if set(f.files) != {"start", "driver"} or f["driver"].shape != (9, 161, 13, 4):
            raise ValueError("Invalid command package")
        t = [
            Trial([list(range(13))], simulation.DT, s, d, (0, 12))
            for s, d in zip(f["start"], f["driver"], strict=True)
        ]
    if any(
        v.fixed != list(simulation.GRIPS)
        or not np.array_equal(v.start, t[0].start)
        or v.driver[:, 2:12].any()
        for v in t
    ):
        raise ValueError("Responses must be withheld")
    return t


def forecast(root, base, dev):
    keys = inputs(root, base, dev)
    if (root / "reference").exists() or (root / "issued.json").exists():
        raise ValueError("Forecasting must precede simulated test outcomes")
    d = digest(root / "inputs.json")
    start = clock()
    bank = build_prior(base)
    meta = {"inputs": d, "fit": cost(start), "receipts": {}}
    for k in keys:
        target = root / "forecast" / (k + ".json")
        if target.exists():
            if read(target)["inputs"] != d:
                raise ValueError("Unrelated earlier forecast")
        else:
            t = trials(root, k)
            start = clock()
            methods = {name: info for name, info, _, _ in method.predict(t, bank)}
            dump(target, {"inputs": d, "outputs": methods, "cost": cost(start)})
        meta["receipts"][k] = digest(target)
        print("Issued", k, flush=True)
    inputs(root, base, dev)
    dump(root / "issued.json", meta)


def verify(root, base, dev):
    keys = inputs(root, base, dev)
    d = digest(root / "inputs.json")
    meta = read(root / "issued.json")
    if meta["inputs"] != d or sorted(meta["receipts"]) != keys:
        raise ValueError("Wrong prior or incomplete forecasts")
    for k in keys:
        target = root / "forecast" / (k + ".json")
        r = read(target)
        if (
            digest(target) != meta["receipts"][k]
            or r["inputs"] != d
            or set(r["outputs"]) != set(method.MODES)
        ):
            raise ValueError("Forecast changed")
    return keys


def simulate(args):
    spec, support, root, proof = args
    k = f"{spec.idx:03d}"
    home = root / "reference" / k / support
    dest = home / "receipt.json"
    path = home / "motion.npz"
    if dest.exists():
        stamp = read(dest)
        if (
            stamp["proof"] != proof
            or stamp["motion"] != digest(path)
            or stamp["case"] != k
            or stamp["support"] != support
        ):
            raise ValueError("Inconsistent simulated response")
        return k, support
    start = clock()
    x, f, e, version = simulation.generate(
        spec, support, home, programs=NEW, executable=DRIVEN
    )
    token = version.split()
    if token[:3] != ["MuJoCo", "3.1.6", "driven"] or len(token) != 5:
        raise ValueError("Unknown acceleration instrument")
    residual = max(abs(float(u)) for u in token[-2:])
    primary = cost(start)
    secondary = clock()
    old, flag, command, v = simulation.generate(
        spec, support, home, programs=NEW, executable=BINARY
    )
    if (
        min(f.min(), flag.min()) < 0
        or v != "MuJoCo 3.1.6 articulated reference"
        or not np.all(np.isfinite([float(u) for u in token[-2:]]))
    ):
        raise ValueError("Unexpected force, acceleration or MuJoCo release")
    reference = cost(secondary)
    t = trials(root, k)
    for j, c in enumerate(NEW):
        other = simulation.action(spec, c)
        np.testing.assert_array_equal(t[j].start, other.start)
        np.testing.assert_array_equal(t[j].driver, other.driver)
    values = {
        "xyz": x,
        "force": f,
        "tracking": e,
        "early_xyz": old,
        "early_force": flag,
        "early_tracking": command,
    }
    if path.exists():
        with np.load(path, allow_pickle=False) as stored:
            for name, arr in values.items():
                np.testing.assert_array_equal(stored[name], arr)
    else:
        save(path, **values)
    dump(
        dest,
        {
            "case": k,
            "support": support,
            "version": version,
            "accel_m_s2": residual,
            "driven": primary,
            "early": reference,
            "cost": cost(start),
            "proof": proof,
            "motion": digest(path),
            "max_error_mm": float(e.max() * 1000),
        },
    )
    return k, support


def generate(root, base, dev, jobs):
    verify(root, base, dev)
    proof = digest(root / "issued.json")
    tasks = [
        (spec, s, root, proof)
        for spec in simulation.specimens(*(DEVELOPMENT if dev else TEST))
        for s in simulation.SUPPORTS
    ]
    receipts = {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for k, h in pool.map(simulate, tasks):
            receipts[k + "/" + h] = digest(root / "reference" / k / h / "receipt.json")
            print("Simulated", k, h, flush=True)
    stamp = {"issued": proof, "responses": receipts}
    marker = root / "complete.json"
    if marker.exists():
        if read(marker) != stamp:
            raise ValueError("Reference manifest differs")
    else:
        dump(marker, stamp)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=("freeze", "prepare", "predict", "simulate", "verify", "score")
    )
    p.add_argument("--root", type=Path)
    p.add_argument("--base", type=Path, default=ARCHIVE)
    p.add_argument("--dev", action="store_true")
    p.add_argument("--jobs", type=int, default=1, choices=range(1, 5))
    args = p.parse_args()
    if args.stage == "freeze" and not LOCK.exists():
        dump(LOCK, fingerprints())
        return
    if not args.dev and fingerprints() != read(LOCK):
        raise ValueError("Different methods from the published test")
    root = args.root or DEFAULT / ("touch-dev" if args.dev else "touch")
    if not root.resolve().is_relative_to(DEFAULT.resolve()):
        p.error("Use a directory under work/")
    if args.stage == "prepare":
        prepare(root, args.base, args.dev)
    if args.stage == "predict":
        forecast(root, args.base, args.dev)
    if args.stage == "verify":
        print(
            "Verified", len(verify(root, args.base, args.dev)), "policies by specimen"
        )
    if args.stage == "simulate":
        generate(root, args.base, args.dev, args.jobs)
    if args.stage == "score":
        from .score import evaluate

        evaluate(root, args.base, args.dev)


if __name__ == "__main__":
    main()
