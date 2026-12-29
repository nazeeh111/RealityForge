"""One operator simulates separate custody for the changed attachment test."""

from __future__ import annotations

import io
from time import perf_counter, process_time

import numpy as np

from benchmarks.audit import windows
from benchmarks.io import digest, dump, read, save
from benchmarks.split import load
from forge.partial import Paired, mask
from forge.sources import DEFAULT, ROOT, acquire
from forge.sources import clips as sources
from forge.world import Trial

from .models import SCALAR, masked_index
from .roster import LOCK, NAMES, ROSTER, inventory, split, verify

RUN = DEFAULT / "regrasp"


def clock():
    return perf_counter(), process_time()


def cost(begin):
    return {"cpu_s": process_time() - begin[1], "wall_s": perf_counter() - begin[0]}


def fetch(path, ref, fields):
    import hashlib

    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ref:
        raise ValueError("Payload differs from manifest")
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        if set(data.files) != set(fields):
            raise ValueError("Wrong observation fields")
        return {k: data[k] for k in fields}


def deposit(path, **payload):
    save(path, **payload)
    return digest(path)


def trial(meta, start, driver, observed):
    n = meta["points"]
    a, b, c = meta["grips"]
    if driver.shape != (500, n, 4) or not np.all(driver[:, :, 0] == driver[0, :, 0]):
        raise ValueError("Expected 500 samples and a fixed mask")
    t = Trial(meta["chains"], 0.01, start, driver, (a, c), observed)
    if t.fixed != [a, b, c]:
        raise ValueError("Unexpected grip layout")
    return t


def measure(prior, t):
    """Generate separately addressed frame-one queries from a clean mask."""
    j = masked_index(t)
    hidden = mask(t, j)
    post = prior.condition(hidden)
    vector, _ = post.proposal()
    return hidden, [np.array([t.start[1, j] @ v]) for v in (*np.eye(3), vector)]


def write_one(folder, record, t, y, prior):
    name = record["key"] + ".npz"
    hidden, scalars = measure(prior, t)
    record.update(
        visible=deposit(
            folder / "visible" / name,
            start=hidden.start,
            driver=hidden.driver,
            observed=hidden.observed,
        ),
        full=deposit(
            folder / "full" / name, start=t.start, driver=t.driver, observed=t.observed
        ),
        scalar={
            k: deposit(folder / "scalar" / k / name, reading=value)
            for k, value in zip(SCALAR, scalars, strict=True)
        },
        truth=deposit(folder / "outcomes" / name, y=y),
    )


def past(name, root, fitting, embargo):
    # The earlier sweep roster covers both published end-grasp tests, the
    # changed-grip development clips and the original fitting recordings.
    previous = read(ROOT / "experiments/sweep/roster.json")["objects"][name]
    ids = set(previous["embargo"] + previous["targets"])
    allowed = {
        v.label: v
        for v in fitting
        + embargo
        + sources(name, "train", root=root)
        + sources(name, "eval", root=root)
    }
    if not {v.label for v in fitting + embargo} <= ids:
        raise ValueError("Unexpected earlier recordings")
    return [allowed[k] for k in sorted(ids)]


def prepare(run=RUN, root=DEFAULT):
    verify()
    if (run / "prepared.json").is_file():
        manifest(run)
        print("Reusing preparation after verifying roster.")
        return
    if run.exists() and any(run.iterdir()):
        raise ValueError("Use a fresh path for preparation")
    acquire(root, ("DEFT",))
    if inventory(root) != read(ROSTER):
        raise ValueError("Changed source names")
    subjects = {}
    for name in NAMES:
        begin = clock()
        folder = run / name
        fitting, embargo, cases = split(name, root)
        ts, ys = zip(*(load(v) for v in fitting), strict=True)
        prior = Paired.fit(ts, ys)
        fit = deposit(folder / "calibration.npz", y=np.stack(ys))
        earlier = set()
        for src in past(name, root, fitting, embargo):
            earlier.update(windows(load(src)[1]))
        clips = []
        seen = set()
        for index, src in enumerate(cases):
            record = {
                "key": f"{index:03d}",
                "label": src.label,
                "recording": src.digest(),
            }
            clips.append(record)
            try:
                t, y = load(src)
            except (ValueError, TypeError, OverflowError):
                record["failure"] = "decode"
                continue
            codes = windows(y)
            record.update(
                shared_earlier=len(codes & earlier), shared_target=len(codes & seen)
            )
            seen.update(codes)
            if codes & earlier:
                record["failure"] = "embargo overlap"
                continue
            write_one(folder, record, t, y, prior)
        subjects[name] = {
            "fit": fit,
            "training": [v.digest() for v in fitting],
            "clips": clips,
            "cost": cost(begin),
        }
        print(name, len(clips), "prepared", flush=True)
    dump(run / "prepared.json", {"lock": digest(LOCK), "subjects": subjects})


def manifest(run):
    roster = verify()
    info = read(run / "prepared.json")
    if info["lock"] != digest(LOCK) or set(info["subjects"]) != set(NAMES):
        raise ValueError("Wrong preparation")
    for name, entry in info["subjects"].items():
        clips = entry["clips"]
        source = roster[name]
        if [r["label"] for r in clips] != source["targets"] or [
            r["key"] for r in clips
        ] != [f"{i:03d}" for i in range(len(clips))]:
            raise ValueError("Missing or reordered trajectories")
    return info["subjects"]


def fit_set(folder, meta, entry):
    ys = list(fetch(folder / "calibration.npz", entry["fit"], ["y"])["y"])
    if len(ys) != 8 or any(y.shape != (500, meta["points"], 3) for y in ys):
        raise ValueError("Expected eight complete fitting clips")
    ts = [Trial.measured(meta["chains"], meta["end"], y) for y in ys]
    return ts, ys


def inputs(folder, meta, row, mode):
    if mode not in ("full", "visible"):
        raise ValueError("Unknown initial observation policy")
    d = fetch(
        folder / mode / (row["key"] + ".npz"),
        row[mode],
        ["start", "driver", "observed"],
    )
    t = trial(meta, **d)
    obs = np.ones_like(t.observed, dtype=bool)
    if mode == "visible":
        j = masked_index(t)
        obs[:, j] = False
        if t.start[:, j].any():
            raise ValueError("Exposed a concealed value")
    if not np.array_equal(obs, t.observed):
        raise ValueError("Changed visibility metadata")
    return t


def observation(folder, row, code):
    if code not in SCALAR:
        raise ValueError("Wrong reading")
    v = fetch(
        folder / "scalar" / code / (row["key"] + ".npz"),
        row["scalar"][code],
        ["reading"],
    )["reading"]
    if v.shape != (1,) or not np.isfinite(v).all():
        raise ValueError("Expected a single finite projection")
    return float(v[0])
