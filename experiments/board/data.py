"""Recording custody and bounded observations for a repeated harness.

Separate custody is simulated by process and data boundaries on one host.
The predictor has no API for issuing requests for future responses.
"""

from __future__ import annotations

import hashlib
import io
import resource
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from benchmarks.io import digest, dump, read, save
from forge.optical import (
    Starts,
    angles,
    calibrate_curve,
    calibrate_marker,
    center,
    patch,
)
from forge.sources import DEFAULT, ROOT

from . import film, source
from .register import HERE, REGISTRY, ROLES

RUN = DEFAULT / "board"
LOCK = HERE / "lock.json"


def fingerprint():
    paths = [
        *HERE.glob("*.py"),
        REGISTRY,
        *[
            ROOT / "forge" / (p + ".py")
            for p in (
                "__init__",
                "world",
                "sources",
                "optical",
                "lead",
                "planar",
                "ribbon",
                "strip",
            )
        ],
        *[
            ROOT / "native" / p
            for p in (
                "planar.cpp",
                "planar.mk",
                "ribbon.cpp",
                "spring.cpp",
                "separation.cpp",
                "table.cpp",
                "table.mk",
            )
        ],
        *[ROOT / "benchmarks" / p for p in ("io.py", "neural.py")],
        ROOT / "docs/board.md",
        ROOT / "docs/board-split.md",
    ]
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}


def names(dev):
    rows = source.metadata()["records"]
    if (
        len(rows) != 36
        or list(rows) != sorted(rows)
        or list(rows)[11] != "20261021_170550"
    ):
        raise ValueError("Unexpected recording order")
    result = [[k for k in rows if rows[k]["role"] == r] for r in ROLES]
    if [len(z) for z in result] != [8, 3, 16, 9] or [
        k for subset in result for k in subset
    ] != list(rows):
        raise ValueError("Role mismatch")
    archive, practice, same, later = result
    return archive, practice if dev else same + later


def verify(dev, run):
    if not dev and read(LOCK) != fingerprint():
        raise ValueError("The evaluation must match the method freeze")
    marker = run / "context.json"
    if marker.exists() and read(marker) != context(dev):
        raise ValueError("Changed source or split. Use a new directory.")


def context(dev):
    return {"development": dev, "methods": fingerprint(), "inventory": digest(REGISTRY)}


def clock():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return np.array([perf_counter(), process_time(), usage.ru_utime + usage.ru_stime])


def elapsed(start):
    return dict(
        zip(("wall_s", "cpu_s", "child_s"), (clock() - start).tolist(), strict=True)
    )


def retrieve(path, ref, fields=None):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ref:
        raise ValueError(f"Payload changed: {path.name}")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        if fields is not None and sorted(fields) != sorted(z.files):
            raise ValueError("Unexpected observation fields")
        return {k: z[k] for k in z.files}


def deposit(path, **arrays):
    save(path, **arrays)
    return digest(path)


def new(run, stage):
    marker = run / (stage + ".json")
    if marker.exists():
        raise FileExistsError(
            f"{stage} already complete. Use the next stage or a clean destination."
        )
    return marker


def following(run, stage, dev):
    verify(dev, run)
    path = run / (stage + ".json")
    obj = read(path)
    _a, b = names(dev)
    if sorted(obj["records"]) != b or obj["context"] != digest(run / "context.json"):
        raise ValueError("Wrong manifest")
    return obj


def acquire(key, folder):
    for name in ("tracks", "videos"):
        spec = source.metadata()["records"][key][name]
        source.fetch(folder, spec["file"], spec)


def checked_track(key, folder):
    y, fps = source.read_track(key, folder)
    ref = source.metadata()["records"][key]["tracks"]
    with np.load(folder / ref["file"], allow_pickle=False) as z:
        seq = z["source_frames"]
        if (
            len(y) < 7
            or fps != 4
            or seq.shape != (len(y),)
            or int(z["t1"]) - int(z["t0"]) != len(y) - 1
            or not np.array_equal(seq, seq[0] + np.arange(len(y)))
            or z["reset"].shape != y.shape[:2]
        ):
            raise ValueError("Recording alignment cannot be established")
    return y


def windows(array, width=5):
    # Five full consecutive tracker observations. Membership is tested at
    # all offsets, within and across date groups.
    data = np.ascontiguousarray(array).view(np.uint8).reshape(len(array), -1)
    return {
        hashlib.sha256(data[i : i + width]).digest()
        for i in range(len(data) - width + 1)
    }


def check_overlap(keys, folder):
    seen = set()
    for key in keys:
        y = checked_track(key, folder)
        vec = windows(y)
        if seen & vec:
            raise ValueError("Duplicate five-frame tracking window between recordings")
        seen.update(vec)
    return len(seen)


def decode(key, ends, calibration, folder, ffmpeg):
    pick = (
        np.unique(np.rint(np.linspace(0, len(ends) - 1, 7)).astype(int))
        if calibration
        else [0]
    )
    images = []
    windows = []
    origins = []
    x = center(ends)
    for i, frame in enumerate(film.frames(key, len(x), 4.0, folder, ffmpeg)):
        if i in pick:
            images.append(frame.copy())
        z, u = patch(frame, x[i])
        windows.append(z)
        origins.append(u)
    return {
        "images": np.stack(images),
        "pick": np.array(pick),
        "patches": np.stack(windows),
        "origins": np.stack(origins),
    }


def reduced(run, key, ends, calibration, folder, ffmpeg):
    # An interrupted preparation may resume only from a verified local
    # reduction under the same source fingerprint, inventory and decoder.
    cache = run / "reduction"
    path = cache / (key + ".npz")
    stamp = cache / (key + ".json")
    keys = ("images", "pick", "patches", "origins")
    ref = {
        "context": digest(run / "context.json"),
        "calibration": calibration,
        "source": source.metadata()["records"][key],
        "decoder": ffmpeg,
    }
    if stamp.exists():
        mark = read(stamp)
        if mark["request"] != ref:
            raise ValueError("Incompatible reduction")
        return retrieve(path, mark["file"], keys), mark["cost"]
    begin = clock()
    z = decode(key, ends, calibration, folder, ffmpeg)
    h = deposit(path, **z)
    cost = elapsed(begin)
    dump(stamp, {"request": ref, "file": h, "cost": cost})
    return z, cost


def projections(archive, folder, run, ffmpeg):
    windows = []
    pairs = []
    starts = []
    costs = {}
    for key in archive:
        y = checked_track(key, folder)
        ends = y[:, :, [0, -1]]
        z, costs[key] = reduced(run, key, ends, True, folder, ffmpeg)
        windows.append(
            (center(ends[::13]), z["patches"][::13].copy(), z["origins"][::13])
        )
        pairs.extend(zip(y[z["pick"]], z["images"], strict=True))
        starts.append(y[:2])
        print("calibration", key, len(y), flush=True)
    begin = clock()
    marker = calibrate_marker(windows)
    plane = calibrate_curve(marker, pairs)
    prior = Starts.fit(starts, plane)
    ref = deposit(
        run / "maps.npz",
        marker=marker,
        plane=plane,
        offset=prior.offset,
        lengths=prior.lengths,
    )
    return ref, marker, costs, elapsed(begin)


def project(data, run):
    z = retrieve(
        run / "maps.npz", data["maps"], ("marker", "plane", "offset", "lengths")
    )
    return Starts(z["offset"], z["lengths"], z["plane"])


def prepare(run=RUN, folder=source.ROOT, dev=False, ffmpeg="ffmpeg"):
    run = Path(run)
    end = new(run, "observations")
    verify(dev, run)
    if not (run / "context.json").exists():
        if run.exists() and any(run.iterdir()):
            raise ValueError("Use a clean run directory")
        dump(run / "context.json", context(dev))
    archive, tests = names(dev)
    # Check all three previous development traces for overlap as well.
    enrolled = archive + names(True)[1] + ([] if dev else tests)
    start = clock()
    for k in enrolled:
        if k in archive + tests:
            acquire(k, folder)
        else:
            ref = source.metadata()["records"][k]["tracks"]
            source.fetch(folder, ref["file"], ref)
        print("verified", k, flush=True)
    count = check_overlap(enrolled, folder)
    costs = {"fetch_audit": elapsed(start)}
    m, h, decoding, costs["maps"] = projections(archive, folder, run, ffmpeg)
    cal = {}
    cases = {}
    sensor = {}
    for key in archive + tests:
        y = checked_track(key, folder)
        ends = y[:, :, [0, -1]].copy()
        z, decoding[key] = reduced(run, key, ends, key in archive, folder, ffmpeg)
        begin = clock()
        q, quality, health = angles(
            center(ends), z["patches"], z["origins"], h, diagnostics=True
        )
        # Independent cutoff check, including polar readout and translation.
        n = min(21, len(y) - 1)
        p, _ = angles(center(ends[:n]), z["patches"][:n], z["origins"][:n], h)
        if not np.allclose(q[:n], p, rtol=0.0, atol=1.0e-10):
            raise ValueError("Camera depends on suffix")
        sensor[key] = elapsed(begin)
        if key in archive:
            cal[key] = deposit(run / "archive" / (key + ".npz"), y=y, turns=q)
        else:
            # Free future positions stay with the pinned source. A separate
            # tape supplies the two true poses ONLY to the tracked-start arm.
            out = run / "inputs" / key
            cases[key] = {
                "n": len(y),
                "driver": deposit(out / "driver.npz", ends=ends),
                "image": deposit(out / "image.npz", frame=z["images"][0], ends=ends[0]),
                "turns": deposit(out / "turns.npz", turns=q),
                "start": deposit(out / "start.npz", start=y[:2]),
                "low_contrast": int((quality < 40.0).sum()),
                "health": health,
            }
        print("readout", key, len(y), flush=True)
    dump(
        end,
        {
            "context": digest(run / "context.json"),
            "maps": m,
            "archive": cal,
            "records": cases,
            "decoding": decoding,
            "sensing": sensor,
            "costs": costs,
            "unique_windows": count,
        },
    )


def training(obs, run, dev):
    archive = names(dev)[0]
    if sorted(obs["archive"]) != archive:
        raise ValueError("Calibration must cover exactly the registered eight clips")
    return [
        retrieve(run / "archive" / (k + ".npz"), obs["archive"][k], ("y", "turns"))
        for k in archive
    ]


def field(obs, run, key, name):
    fields = {
        "driver": ("ends",),
        "image": ("frame", "ends"),
        "turns": ("turns",),
        "start": ("start",),
    }
    return retrieve(
        run / "inputs" / key / (name + ".npz"), obs["records"][key][name], fields[name]
    )
