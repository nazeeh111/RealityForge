"""Custodian interface for a one-packet-per-tick comparison."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from benchmarks.audit import windows
from benchmarks.io import digest, dump, read, save
from benchmarks.split import load
from forge.sources import DEFAULT, acquire
from forge.world import Trial

from .method import channels
from .packet import scored, sites
from .roster import LOCK, NAMES, ROSTER, inventory, split, verify


def start():
    return perf_counter(), process_time()


def elapsed(s):
    return {"wall_s": perf_counter() - s[0], "cpu_s": process_time() - s[1]}


def files(path: Path, expected, fields):
    b = path.read_bytes()
    if hashlib.sha256(b).hexdigest() != expected:
        raise ValueError(f"Digest mismatch {path.name}")
    with np.load(io.BytesIO(b), allow_pickle=False) as data:
        if set(data.files) != set(fields):
            raise ValueError("Unexpected payload")
        return {k: data[k] for k in fields}


def trial(meta, **d):
    chain = meta["chains"]
    a, b = meta["grips"][0], meta["grips"][-1]
    t = Trial(chain, 0.01, frame=(a, b), **d)
    if (
        t.fixed != meta["grips"]
        or t.driver.shape != (500, meta["points"], 4)
        or not np.array_equal(
            t.driver[:, :, 0], np.broadcast_to(t.driver[0, :, 0], t.driver.shape[:2])
        )
    ):
        raise ValueError("Unexpected input boundary")
    return t


def prepare_object(run, root, name):
    stamp = start()
    a, b, c = split(name, root)
    folder = run / name
    fit = folder / "input/fit.npz"
    fit_data = {s.label: load(s)[1] for s in a}
    prior = set()
    for s in b:
        y = fit_data[s.label] if s.label in fit_data else load(s)[1]
        prior.update(windows(y))
    save(fit, y=np.stack(list(fit_data.values())))
    items = []
    other = set()
    for j, s in enumerate(c):
        key = f"{j:03d}"
        row = {"key": key, "label": s.label, "recording": s.digest()}
        items.append(row)
        try:
            t, y = load(s)
        except (ValueError, TypeError, OverflowError):
            row["failure"] = "source decode"
            continue
        new = windows(y)
        if prior.intersection(new):
            raise ValueError(f"Shared 25-frame window across the embargo for {name}")
        row["shared_25"] = len(other.intersection(new))
        other.update(new)
        x = folder / "input" / (key + ".npz")
        save(x, start=t.start, driver=t.driver)
        row["input"] = digest(x)
        row["streams"] = {}
        for code, plan in channels(t).items():
            p = folder / "signals" / code / (key + ".npz")
            z = y[plan.index(t)]
            save(p, z=z)
            row["streams"][code] = {"packets": len(z), "digest": digest(p)}
        p = folder / "outcomes" / (key + ".npz")
        save(p, y=y)
        row["truth"] = digest(p)
    ref = load(a[0])[0]
    return {
        "fit": digest(fit),
        "sources": [s.digest() for s in a],
        "clips": items,
        "sites": list(sites(ref)),
        "score": scored(ref).tolist(),
        "cost": elapsed(stamp),
    }


def manifest(run):
    roster = verify()
    m = read(run / "prepared.json")
    if m["lock"] != digest(LOCK) or set(m["index"]) != set(NAMES):
        raise ValueError("Unknown preparation")
    for g, row in m["index"].items():
        ref = roster[g]
        clips = row["clips"]
        if [q["label"] for q in clips] != ref["targets"] or [
            q["key"] for q in clips
        ] != [f"{j:03d}" for j in range(len(clips))]:
            raise ValueError("Mismatched trajectory identities")
    return m["index"]


def stage(run, root=DEFAULT):
    verify()
    if (run / "prepared.json").exists():
        manifest(run)
        print("Existing preparation receipt verified")
        return
    if run.exists() and any(run.iterdir()):
        raise ValueError("Use a fresh output directory")
    acquire(root)
    if inventory(root) != read(ROSTER):
        raise ValueError("Unexpected acquisition split")
    rows = {}
    for name in NAMES:
        rows[name] = prepare_object(run, root, name)
        print("Prepared", name, len(rows[name]["clips"]), flush=True)
    dump(run / "prepared.json", {"lock": digest(LOCK), "index": rows})


def get_trial(folder, meta, row):
    d = files(
        folder / "input" / (row["key"] + ".npz"), row["input"], ["start", "driver"]
    )
    return trial(meta, **d)


def fit_set(folder, meta, row):
    y = list(files(folder / "input/fit.npz", row["fit"], ["y"])["y"])
    ts = [Trial.measured(meta["chains"], meta["grips"], v) for v in y]
    if list(sites(ts[0])) != row["sites"] or scored(ts[0]).tolist() != row["score"]:
        raise ValueError("Different measurement set")
    return ts, y


def packet(folder, row, code):
    p = folder / "signals" / code / (row["key"] + ".npz")
    spec = row["streams"][code]
    z = files(p, spec["digest"], ["z"])["z"]
    if z.shape != (spec["packets"], 3):
        raise ValueError("Invalid one-channel file")
    return z
