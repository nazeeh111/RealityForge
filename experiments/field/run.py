"""Issue exploratory predictions using only video-derived fixture measurements."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from benchmarks.io import digest, dump, read
from experiments.board import data, source
from experiments.video import run
from forge import field, recenter
from forge.sources import DEFAULT, ROOT

FOLDER = DEFAULT / "field-run"
PLAIN = ("joint", "rod", "average", "isolated")
ALL = (*PLAIN, *recenter.POLICIES, "legacy")


def fingerprint():
    method = run.fingerprint()
    extra = (
        "native/contrast.cpp",
        "native/contrast.mk",
        "forge/field.py",
        "forge/recenter.py",
        "forge/contrast.py",
        "experiments/field/run.py",
        "docs/field.md",
    )
    return {**method, **{p: digest(ROOT / p) for p in extra}}


def inputs(base, video, dev):
    report = read(video / "issued.json")
    if report["input"] != run.context(dev) or report["calibration"] != read(
        base / "prior.json"
    ):
        raise ValueError("Different movie archive")
    if sorted(report["records"]) != data.names(dev)[1]:
        raise ValueError("Missing cases")
    return report["records"]


def drivers(video, key, row):
    if row["failed"]:
        raise ValueError("Opening failed in the underlying movie study")
    a = data.retrieve(video / key / "camera.npz", row["inputs"], run.OBS)
    return a["ends"], a["turns"]


def record(cal, ends, turns, path, ffmpeg):
    wall = data.clock()
    with field.Owner(path, cal[1].map, ffmpeg) as film:
        shapes, notes = field.proposals(film.opening, ends[0], cal[1], cal[2])
        initial = data.elapsed(wall)
        wall = data.clock()
        prior = field.motion(shapes, ends, turns, cal[2])
        mechanisms = data.elapsed(wall)
        wall = data.clock()
        paths, tapes = recenter.follow(prior["joint"], film.read)
        film.finish(len(ends))
    paths["legacy"] = recenter.conditional(prior["joint"], cal[3], tapes[recenter.OPEN])
    sensors = data.elapsed(wall)
    wall = data.clock()
    field.check_prefix(prior, ends, turns, shapes, cal[2])
    field.check_tapes(prior["joint"], paths, tapes)
    all_paths = {**prior, **paths}
    if set(all_paths) != set(ALL):
        raise ValueError("Missing methods")
    costs = {
        "opening": initial,
        "prediction": mechanisms,
        "sensors": sensors,
        "audit": data.elapsed(wall),
    }
    return {**prior, **tapes}, {
        "costs": costs,
        "fallback": sum(notes["fallback"]),
        "digest": {k: field.path_hash(v) for k, v in all_paths.items()},
    }


def unpack(path, row, scatter):
    payload = data.retrieve(path, row["payload"], (*PLAIN, *recenter.POLICIES))
    paths = {k: payload.pop(k) for k in PLAIN}
    for k, tape in payload.items():
        paths[k] = recenter.replay(paths["joint"], k, tape)
    paths["legacy"] = recenter.conditional(
        paths["joint"], scatter, payload[recenter.OPEN]
    )
    if {k: field.path_hash(v) for k, v in paths.items()} != row["digest"]:
        raise ValueError("Forecast does not match original bytes")
    return paths, payload


def predict(base, video, folder, dest, dev, ffmpeg):
    marker = data.new(dest, "issued")
    wall = data.clock()
    rows = inputs(base, video, dev)
    cal = run.calibration(base)
    context = {
        "methods": fingerprint(),
        "prior": digest(base / "prior.json"),
        "development": dev,
        "issued": digest(video / "issued.json"),
        "ffmpeg": ffmpeg,
    }
    report = {"input": context, "records": {}, "setup": data.elapsed(wall)}
    dest.mkdir(exist_ok=True, parents=True)
    for k, row in rows.items():
        receipt = dest / (k + ".json")
        payload = dest / (k + ".npz")
        if receipt.exists():
            old = read(receipt)
            if old["input"] != context or old["record"]["payload"] != digest(payload):
                raise ValueError("Changed method, input or committed prediction")
            result = old["record"]
        else:
            if payload.exists():
                raise ValueError(
                    "Unsealed recording. Preserve it and use a new destination"
                )
            spec = source.metadata()["records"][k]["videos"]
            path = folder / spec["file"]
            source.cached(path, spec)
            ends, turns = drivers(video, k, row)
            fields, result = record(cal, ends, turns, path, ffmpeg)
            source.cached(path, spec)
            with payload.open("xb") as f:
                np.savez_compressed(f, **fields)
            result.update(payload=digest(payload), frames=len(ends))
            dump(receipt, {"input": context, "record": result})
        report["records"][k] = result
        print("Verified prediction", k, flush=True)
    if context["methods"] != fingerprint():
        raise ValueError("Methods changed")
    dump(marker, report)


def arguments(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--base", type=Path, default=data.RUN)
    p.add_argument("--video", type=Path, default=run.FOLDER)
    p.add_argument("--folder", type=Path, default=source.ROOT)
    p.add_argument("--dest", type=Path, default=FOLDER)
    p.add_argument("--development", action="store_true")
    return p


if __name__ == "__main__":
    p = arguments(__doc__)
    p.add_argument("--ffmpeg", default="ffmpeg")
    args = p.parse_args()
    if not args.dest.resolve().is_relative_to(DEFAULT.resolve()):
        p.error("Store private replays under work/")
    predict(
        args.base, args.video, args.folder, args.dest, args.development, args.ffmpeg
    )
