"""Forecast from calibration, masked drives and one scheduled channel at a time."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from benchmarks.io import digest, dump, read, save
from forge.engine import Timer

from .data import fit_set, get_trial, manifest, packet
from .method import BASES, channels, methods, prepare
from .packet import scored
from .roster import LOCK, NAMES, verify


def prefix(model, t, base, stream, forecasts, code):
    """A missing suffix must have no effect. Check actual deployed histories."""
    n = len(t.driver)
    for k in (3, 19, 67, 208, 443):
        if k >= n:
            continue
        u = replace(t, driver=t.driver[:k].copy())
        if code is None:
            short = model.prior(u)
            ref = base
        else:
            count = len(channels(u)[code].index(u)[0])
            short = model.observe(
                u, {b: v[:k] for b, v in base.items()}, code, stream[:count]
            )
            ref = forecasts
        for m, val in short.items():
            np.testing.assert_allclose(val, ref[m][:k], atol=1e-9, rtol=0)


def checked(t, value):
    if (
        value.shape != t.driver.shape[:2] + (3,)
        or not np.isfinite(value).all()
        or np.abs(value).max() > 10
    ):
        raise FloatingPointError("Unstable estimate")
    if not np.allclose(value[:2], t.start, rtol=0, atol=1.0e-12) or not np.allclose(
        value[:, t.fixed], t.driver[:, t.fixed, 1:], atol=1e-10, rtol=0
    ):
        raise ValueError(
            "Initial or imposed position has changed by "
            + str(
                max(
                    np.abs(value[:2] - t.start).max(),
                    np.abs(value[:, t.fixed] - t.driver[:, t.fixed, 1:]).max(),
                )
            )
        )
    return value[:, scored(t)].astype("<f4")


def deposit(folder, kind, key, payload):
    f = folder / kind / (key + ".npz")
    save(f, **payload)
    return digest(f)


def do_object(run, name, meta, row):
    folder = run / name
    stamp = digest(run / "prepared.json")
    receipt = folder / "commitment.json"
    if receipt.exists():
        return verify_object(folder, row, stamp)
    timer = Timer()
    ts, ys = fit_set(folder, meta, row)
    system = prepare(ts, ys, name, timer)
    commits = {}
    first = None
    for i, item in enumerate(row["clips"]):
        key = item["key"]
        c = commits[key] = {"input": item.get("input")}
        if item.get("failure"):
            c["failure"] = item["failure"]
            continue
        t = get_trial(folder, meta, item)
        try:
            base = system.prior(t, timer)
            baseline = {
                k + ("_open" if k in BASES else ""): checked(t, v)
                for k, v in base.items()
            }
            if first is None:
                prefix(system, t, base, None, None, None)
            c["open"] = deposit(folder, "base", key, baseline)
            updates = {}
            if set(channels(t)) != set(item["streams"]):
                raise ValueError("Wrong streams")
            for code in channels(t):
                z = packet(folder, item, code)
                out = system.observe(t, base, code, z, timer)
                if first is None:
                    prefix(system, t, base, z, out, code)
                if set(out) & updates.keys():
                    raise ValueError("Duplicated output")
                updates.update({k: checked(t, v) for k, v in out.items()})
            if baseline.keys() | updates.keys() != set(methods(t)):
                raise ValueError("Incomplete readouts")
            c["sensor"] = deposit(folder, "predicted", key, updates)
            if first is None:
                first = key
        except FloatingPointError:
            c["failure"] = "nonfinite or unstable forecast"
        if (i + 1) % 10 == 0:
            print(name, i + 1, "predicted", flush=True)
    info = {
        "prepared": stamp,
        "lock": digest(LOCK),
        "commits": commits,
        "prefix_checked": first,
        "fit": system.details,
        "methods": methods(ts[0]),
        "cost": timer.costs,
    }
    dump(receipt, info)
    return verify_object(folder, row, stamp)


def verify_object(folder, row, stamp):
    p = folder / "commitment.json"
    data = read(p)
    if (
        data["prepared"] != stamp
        or data["lock"] != digest(LOCK)
        or data["commits"].keys() != {x["key"] for x in row["clips"]}
    ):
        raise ValueError("Inputs or forecast roster changed")
    expected = next(
        (
            r["key"]
            for r in row["clips"]
            if not data["commits"][r["key"]].get("failure")
        ),
        None,
    )
    if data["prefix_checked"] != expected:
        raise ValueError("Missing first usable prefix check")
    for item in row["clips"]:
        key = item["key"]
        c = data["commits"][key]
        if c["input"] != item.get("input"):
            raise ValueError("Wrong input identity")
        if not c.get("failure"):
            for f, k in (("base", "open"), ("predicted", "sensor")):
                if digest(folder / f / (key + ".npz")) != c[k]:
                    raise ValueError("Modified prediction")
    return digest(p)


def seal(run):
    m = manifest(run)
    stamp = digest(run / "prepared.json")
    return {
        "prepared": stamp,
        "lock": digest(LOCK),
        "commitments": {n: verify_object(run / n, m[n], stamp) for n in NAMES},
    }


def predict(run, jobs):
    roster = verify()
    index = manifest(run)
    dest = run / "sealed.json"
    if dest.exists():
        if read(dest) != seal(run):
            raise ValueError("Different sealed forecasts")
        print("Previously sealed forecasts verified")
        return
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        work = [pool.submit(do_object, run, n, roster[n], index[n]) for n in NAMES]
        for j, f in enumerate(work):
            print(NAMES[j], f.result(), flush=True)
    dump(dest, seal(run))
    print("Forecasts committed", digest(dest), flush=True)
