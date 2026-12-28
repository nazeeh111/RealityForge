"""Prepare, fit, forecast and only then score the 30 Hz double-fork test."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from benchmarks.io import check_lane, digest, dump, read, save
from forge.sources import DEFAULT
from scripts import markerless, replication

from .data import (
    GROUPS,
    LOCK,
    checked,
    elapsed,
    frozen,
    manifest,
    masked,
    now,
    read_np,
    stage,
)
from .fit import METHODS, PRIMARY
from .models import Features
from .sensor import Advisor, fit_advisor
from .topology import Chart, measured


def train(run):
    meta = manifest(run)
    commit = run / "fit.json"
    if commit.exists():
        verify_fit(run)
        print("Using committed fits")
        return
    heads = {}
    for g in GROUPS:
        start = now()
        fs, ys = [], []
        for row in meta["calibration"]:
            if row["group"] != g:
                continue
            y = read_np(run / "calibration" / (row["key"] + ".npz"), row["sha256"], "y")
            fs.append(Features.build(measured(row["chains"], y)))
            ys.append(y)
        cost = {"features": elapsed(start)}
        start = now()
        advisor = fit_advisor(fs, ys)
        cost["adaptation"] = elapsed(start)
        output = run / f"{g}.json"
        dump(output, advisor.write())
        heads[g] = {"file": digest(output), "cost": cost, "stats": advisor.stats}
        print(g, advisor.stats["slot"], cost, flush=True)
    dump(
        commit,
        {
            "heads": heads,
            "lock": digest(LOCK),
            "input": digest(run / "input/index.json"),
        },
    )


def verify_fit(run):
    meta = read(run / "fit.json")
    if (
        meta["input"] != digest(run / "input/index.json")
        or meta["lock"] != digest(LOCK)
        or meta["heads"].keys() != set(GROUPS)
    ):
        raise ValueError("Stale calibration")
    for group, row in meta["heads"].items():
        checked(run / f"{group}.json", row["file"])
        if head(run, group, row["file"]).stats != row["stats"]:
            raise ValueError("Sensor choice changed")
    return meta["heads"]


@lru_cache(maxsize=2)
def head(run, group, code):
    return Advisor.read(read(checked(run / f"{group}.json", code)))


def count_sites(group):
    return 4 if group == GROUPS[0] else 5


def names(mode, group):
    if mode == "open":
        return set(METHODS) | {"responses"}
    return (
        set(METHODS)
        | {"harmonic", "lag4", "placebo"}
        | {f"site_{j}" for j in range(count_sites(group))}
    )


def receipt(run, row, mode, model):
    k = row["key"]
    info = read(run / mode / (k + ".json"))
    if (
        info["model"] != model
        or info["key"] != k
        or info["input"] != row
        or info["lock"] != digest(LOCK)
        or info["mode"] != mode
    ):
        raise ValueError("Stale trajectory receipt")
    if "failure" not in info:
        p = checked(run / mode / (k + ".npz"), info["output"])
        with np.load(p, allow_pickle=False) as f:
            if set(f.files) != names(mode, row["group"]) or len(f.files) != len(
                set(f.files)
            ):
                raise ValueError("Incomplete set of saved predictions")
    return info


def open_loop(t, a):
    start = now()
    feats = Features.build(t)
    cost = {"mechanics": elapsed(start)}
    start = now()
    states, out = a.open_loop(feats)
    out["responses"] = np.stack([states[m] for m in METHODS])
    cost["readouts"] = elapsed(start)
    return out, cost


def with_sensor(run, row, t, a):
    # Restore only the mechanical displacement predictions, sealed before
    # this process can open a sensor file. The gain has already been fitted.
    start = now()
    c = Chart.build(t)
    f = Features(c, None, c.encode @ c.affine, {})
    key = row["key"]
    with np.load(run / "open" / (key + ".npz"), allow_pickle=False) as data:
        fields = dict(zip(METHODS, data["responses"], strict=True))
    label = a.stats["slot"]

    def trace(j):
        return read_np(
            run / "signal" / (key + f"-{j}.npz"), row["signals"][j], "history"
        )

    if len(c.sites) != count_sites(row["group"]):
        raise ValueError("Changed sensor roster")
    result = a.observe(f, fields, label, trace(label))
    costs = {"sensor": elapsed(start)}
    start = now()
    for j in range(len(c.sites)):
        result[f"site_{j}"] = (
            result[PRIMARY]
            if j == label
            else a.observe(f, fields, j, trace(j), False)[PRIMARY]
        )
    costs["policy_controls"] = elapsed(start)
    return result, costs


def record(opts):
    run, row, mode, model = opts
    key = row["key"]
    path = run / mode / (key + ".json")
    if path.exists():
        receipt(run, row, mode, model)
        return key
    meta = {
        "key": key,
        "lock": digest(LOCK),
        "model": model,
        "input": row,
        "mode": mode,
    }
    if "failure" in row:
        meta["failure"] = row["failure"]
    elif mode == "sensor" and "failure" in receipt(run, row, "open", model):
        meta["failure"] = "Open loop failed"
    else:
        t = masked(run, row)
        a = head(run, row["group"], model)
        try:
            data, costs = (
                open_loop(t, a) if mode == "open" else with_sensor(run, row, t, a)
            )
        except (FloatingPointError, np.linalg.LinAlgError, ArithmeticError) as e:
            meta["failure"] = str(e)[:160]
        else:
            if set(data) != names(mode, row["group"]):
                raise ValueError("Missing method")
            if not all(np.isfinite(x).all() for x in data.values()):
                raise ValueError("Nonfinite trajectory")
            p = run / mode / (key + ".npz")
            save(p, **data)
            meta.update(cost=costs, output=digest(p))
    dump(path, meta)
    receipt(run, row, mode, model)
    return key


def seal(run, mode, write=False):
    """Check every file before opening another channel of information."""
    rows = manifest(run)["targets"]
    h = verify_fit(run)
    codes = {}
    costs = {}
    for r in rows:
        d = receipt(run, r, mode, h[r["group"]]["file"])
        for name, q in d.get("cost", {}).items():
            costs.setdefault(name, Counter()).update(q)
        codes[r["key"]] = digest(run / mode / (r["key"] + ".json"))
    pkg = {"fit": digest(run / "fit.json"), "receipts": codes, "cost": costs}
    if mode == "sensor":
        pkg["open"] = digest(run / "open.json")
    dest = run / (mode + ".json")
    if write and not dest.exists():
        dump(dest, pkg)
    if pkg != read(dest):
        raise ValueError("Changed prediction manifest")
    return pkg


def apply(run, mode, jobs):
    if mode == "sensor":
        seal(run, "open")
    rows = manifest(run)["targets"]
    h = verify_fit(run)
    if (run / (mode + ".json")).exists():
        seal(run, mode)
        print("Verified previous forecasts", mode)
        return
    tasks = [(run, r, mode, h[r["group"]]["file"]) for r in rows]
    if jobs == 1:
        for i, k in enumerate(map(record, tasks), 1):
            if i == 1 or i % 10 == 0:
                print(mode, i, k, flush=True)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for i, k in enumerate(pool.map(record, tasks), 1):
                if i == 1 or i % 10 == 0:
                    print(mode, i, k, flush=True)
    print(mode, len(tasks), seal(run, mode, write=True)["cost"], flush=True)


def verify_lock(run):
    check_lane(run, "test")
    if (
        frozen() != read(LOCK)
        or markerless.frozen() != read(markerless.LOCK)
        or replication.freeze() != read(replication.LOCK)
    ):
        raise ValueError("Protocol changed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "train", "open", "sensor", "score"))
    p.add_argument("--run", type=Path, default=DEFAULT / "branches")
    p.add_argument("--source", type=Path, default=DEFAULT / "track-source")
    p.add_argument("--jobs", type=int, choices=range(1, 9), default=1)
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    run = a.run
    verify_lock(run)
    if a.stage == "prepare":
        stage(run, a.source)
    elif a.stage == "train":
        train(run)
    elif a.stage == "score":
        from .evaluate import evaluate

        dest = a.report or run / "scores"
        if dest.exists() and any(dest.iterdir()):
            raise FileExistsError("Choose an empty report directory")
        integrity = {m: seal(run, m) for m in ("open", "sensor")}
        evaluate(run, a.source, dest, integrity)
    else:
        apply(run, a.stage, a.jobs)


if __name__ == "__main__":
    main()
