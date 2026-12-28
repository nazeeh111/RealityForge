"""Separated cross-engine study. All ground truth in this file is simulated."""

from __future__ import annotations

import resource
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from benchmarks.io import check_lane, digest, dump, read, save
from forge.engine import Timer, transport
from forge.identify import Calibration
from forge.learn import train
from forge.projection import project
from forge.sources import ROOT
from forge.support import FAMILIES, Fixture, candidates, losses, retain, trajectories
from forge.world import Trial

from .fixture_data import (
    DT,
    GRIPS,
    PROGRAMS,
    STEPS,
    SUPPORTS,
    action,
    generate,
    specimens,
)
from .fixture_decision import prepare_plans

SCENE = Fixture(0.153, (0.0, 0.0, 0.116), 0.050)
LOCK = ROOT / "experiments/lock.json"
CHANGES = (
    "examples/mujoco/fixture.cpp",
    "forge/support.py",
    "forge/certify.py",
    "native/probe.cpp",
    "native/experimental.mk",
    "experiments/fixture_data.py",
    "experiments/fixture_run.py",
    "experiments/fixture_score.py",
    "experiments/fixture_decision.py",
    "docs/fixture.md",
    "benchmarks/lock.json",
)
TRAIN = 3
DEV = (371, 1)
TEST = (409977, 12)


def freeze():
    return {p: digest(ROOT / p) for p in CHANGES}


def simulation(args):
    folder, spec, support, lock = args
    dest = folder / "oracle" / f"{spec.idx:03d}" / support
    path = dest / "result.npz"
    if (dest / "index.json").exists():
        old = read(dest / "index.json")
        if (
            old["lock"] != lock
            or old["spec"] != spec.design()
            or old["sim"] != digest(path)
            or old["binary"] != digest(Path("build/fixture"))
        ):
            raise ValueError("Reference scene or program changed")
        return dest
    timer = Timer()
    timer.start()
    start = resource.getrusage(resource.RUSAGE_CHILDREN)
    x, force, err, version = generate(spec, support, dest)
    end = resource.getrusage(resource.RUSAGE_CHILDREN)
    timer.stop("generator")
    timer.costs["generator"]["engine_cpu_s"] = (
        end.ru_stime + end.ru_utime - start.ru_stime - start.ru_utime
    )
    alignment = float(np.max(err) * 1e3)
    save(path, xyz=x, force=force, alignment=err)
    dump(
        dest / "index.json",
        {
            "spec": spec.design(),
            "support": support,
            "sim": digest(path),
            "version": version,
            "max_tip_mm": alignment,
            "binary": digest(Path("build/fixture")),
            "lock": lock,
            "cost": timer.costs,
        },
    )
    return dest


def prepare(folder, spec, lock):
    key = f"{spec.idx:03d}"
    dest = folder / "input" / key
    receipts = {}
    ts = [action(spec, a) for a in PROGRAMS]
    if (dest / "index.json").exists():
        old = read(dest / "index.json")
        if old["lock"] != lock or any(
            digest(dest / (key + ".npz")) != v for key, v in old["files"].items()
        ):
            raise ValueError("Observation package changed")
        return
    start = np.stack([t.start for t in ts])
    drivers = np.stack([t.driver for t in ts])
    save(dest / "drivers.npz", start=start, driver=drivers)
    receipts["drivers"] = digest(dest / "drivers.npz")
    # Anonymous source order. No support label or parameter travels downstream.
    ids = np.random.default_rng(49761 + spec.idx).permutation(len(SUPPORTS))
    manifest = []
    for i, j in enumerate(ids):
        src = folder / "oracle" / key / SUPPORTS[j]
        name = f"scene{i}"
        if digest(src / "result.npz") != read(src / "index.json")["sim"]:
            raise ValueError("Changed source")
        with np.load(src / "result.npz", allow_pickle=False) as data:
            y = data["xyz"][:TRAIN]
        save(dest / (name + ".npz"), y=y)
        receipts[name] = digest(dest / (name + ".npz"))
        manifest.append(SUPPORTS[j])
    dump(folder / "oracle" / key / "pairing.json", manifest)
    dump(dest / "index.json", {"lock": lock, "files": receipts})


def masked(folder):
    index = read(folder / "index.json")
    if set(index["files"]) != {
        "drivers",
        "scene0",
        "scene1",
        "scene2",
        "scene3",
    } or any(
        digest(folder / (name + ".npz")) != v for name, v in index["files"].items()
    ):
        raise ValueError("Invalid fixture observations")
    with np.load(folder / "drivers.npz", allow_pickle=False) as f:
        if set(f.files) != {"start", "driver"} or f["driver"].shape != (
            len(PROGRAMS),
            STEPS,
            13,
            4,
        ):
            raise ValueError("Wrong driver shapes")
        ts = [
            Trial([list(range(13))], DT, s, u, (0, 12))
            for s, u in zip(f["start"], f["driver"])
        ]
    if any(
        t.fixed != list(GRIPS) or not np.all(t.driver[:, :, 0] == t.driver[0, :, 0])
        for t in ts
    ):
        raise ValueError("Changed imposed indices")
    return ts


def mechanical_group(ts):
    # Run each independent candidate once for a given initial shape and action.
    bank = list(dict.fromkeys(m for family in FAMILIES for m in candidates(family)))
    indices = {f: np.asarray([bank.index(m) for m in candidates(f)]) for f in FAMILIES}
    z = [trajectories(t, SCENE, bank, flags=True) for t in ts]
    paths, hits = map(np.stack, zip(*z))
    return paths, hits, indices


def calibration(ts, observed):
    # The distal endpoint is actuated through a compliant simulator constraint.
    # The controller path is known, while its tracking error is diagnostic.
    y = observed.copy()
    for i, t in enumerate(ts):
        y[i][:, t.fixed] = t.driver[:, t.fixed, 1:]
    return Calibration.prepare(ts, list(y))


def forecasts(ts, y, paths, hits, indices):
    fit = ts[:TRAIN]
    cal = calibration(fit, y)
    result = {"rigid": np.array([transport(t) for t in ts[TRAIN:]])}
    direct, _ = train(cal)
    result["delay"] = np.array(
        [project(direct.predict(t), t, cal.geometry.rest) for t in ts[TRAIN:]]
    )
    diagnostics = {}
    for family in FAMILIES:
        opts = indices[family]
        bank = candidates(family)
        loss = losses(fit, cal.y, paths[:TRAIN, opts])
        keep, w = retain(loss, bank, count=4)
        cols = opts[keep]
        states = [(np.einsum("b,btnc->tnc", w, v[cols]), v[cols]) for v in paths]
        learner, info = train(cal, states[:TRAIN])
        diagnostics[family] = {
            "winner": asdict(bank[keep[0]]),
            "fit_mm": float(loss[keep[0]]),
            "weights": w.tolist(),
            "selected": keep.tolist(),
            "validation": info[0],
        }
        result[family] = paths[TRAIN:, cols[0]]
        result[family + "_contact"] = hits[TRAIN:, cols[0]]
        result[family + "_mean"] = np.stack([s[0] for s in states[TRAIN:]])
        result[family + "_hybrid"] = np.stack(
            [
                project(learner.predict(t, s), t, cal.geometry.rest)
                for t, s in zip(ts[TRAIN:], states[TRAIN:])
            ]
        )
    return result, diagnostics


def predict(job):
    src, dest, lock = job
    idx = digest(src / "index.json")
    if read(src / "index.json")["lock"] != lock:
        raise ValueError("Wrong input version")
    if (dest / "receipt.json").exists():
        check_receipt(src, dest, lock)
        return dest
    ts = masked(src)
    timer = Timer()
    timer.start()
    v, h, groups = mechanical_group(ts)
    timer.stop("physics")
    gap = float(np.max(np.abs(v[:, groups["switch"]] - v[:, groups["parked"]])))
    # Plan predictions depend only on the two starting poses and the program menu.
    save(dest / "unfitted.npz", x=v[:, groups["switch"]])
    files = {"unfitted": digest(dest / "unfitted.npz")}
    timer.start()
    policies = prepare_plans(v[:, groups["switch"]], ts[0])
    timer.stop("decision")
    dump(dest / "policies.json", policies)
    stats = {}
    for j in range(4):
        key = f"scene{j}"
        with np.load(src / (key + ".npz"), allow_pickle=False) as data:
            if set(data.files) != {"y"} or data["y"].shape != (TRAIN, STEPS, 13, 3):
                raise ValueError("Unexpected calibration")
            y = data["y"]
        timer.start()
        out, stats[key] = forecasts(ts, y, v, h, groups)
        timer.stop("fit_and_predict")
        save(dest / (key + ".npz"), **out)
        files[key] = digest(dest / (key + ".npz"))
    dump(
        dest / "receipt.json",
        {
            "files": files,
            "input": idx,
            "policies": digest(dest / "policies.json"),
            "cost": timer.costs,
            "lock": lock,
            "fits": stats,
            "parked_gap_m": gap,
        },
    )
    return dest


def check_receipt(src, dest, lock):
    r = read(dest / "receipt.json")
    if (
        r["input"] != digest(src / "index.json")
        or r["policies"] != digest(dest / "policies.json")
        or r["lock"] != lock
        or set(r["files"]) != {"unfitted", "scene0", "scene1", "scene2", "scene3"}
        or any(digest(dest / (name + ".npz")) != v for name, v in r["files"].items())
    ):
        raise ValueError("Fixture forecast changed")
    return r


def parallel(fn, jobs, targets):
    if jobs == 1:
        for dest in map(fn, targets):
            print(dest, flush=True)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for dest in pool.map(fn, targets):
                print(dest, flush=True)


def study(stage, folder, dev=False, jobs=1, report=None):
    design = DEV if dev else TEST
    if not dev:
        check_lane(folder, "test")
        if freeze() != read(LOCK):
            raise ValueError("Changed cross-engine code")
    lock = "development" if dev else digest(LOCK)
    fixtures = list(specimens(*design))
    if stage == "generate":
        parallel(
            simulation,
            jobs,
            [(folder, s, support, lock) for s in fixtures for support in SUPPORTS],
        )
        for s in fixtures:
            prepare(folder, s, lock)
    if stage == "predict":
        tasks = [
            (folder / "input" / f"{i:03d}", folder / "forecast" / f"{i:03d}", lock)
            for i in range(len(fixtures))
        ]
        parallel(predict, jobs, tasks)
        for args in tasks:
            check_receipt(*args)
        dump(
            folder / "sealed.json",
            {
                "lock": lock,
                "files": [digest(dest / "receipt.json") for _, dest, _ in tasks],
            },
        )
    if stage == "score":
        from .fixture_score import score_all

        score_all(folder, len(fixtures), lock, report or folder / "report")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("generate", "predict", "score"))
    p.add_argument("--dev", action="store_true")
    p.add_argument("--jobs", type=int, default=1, choices=range(1, 9))
    p.add_argument("--run", type=Path)
    p.add_argument("--report", type=Path)
    cfg = p.parse_args()
    study(
        cfg.stage,
        cfg.run or Path("work/fixture-dev" if cfg.dev else "work/fixture"),
        cfg.dev,
        cfg.jobs,
        cfg.report,
    )
