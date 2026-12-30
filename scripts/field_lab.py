"""Reconstruct a faint four-lead table movie and monitor it with one moving ray.

This exploratory application requires the same camera, rig and eight archived
takes as the video study. Nothing is uploaded. Forecast without a test track,
seal the prediction, then compare when a matching named recording exists.
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from benchmarks.io import digest, dump, read
from experiments.board import data, film, source
from experiments.field.run import fingerprint
from experiments.video import run
from forge import field, film_model, movie, optical, recenter, strip, table
from forge.planar import Trial
from forge.sources import DEFAULT, ROOT
from scripts import one_movie, table_lab


def forecast(path, cal, ffmpeg):
    marker, prior, archive, _, _ = cal
    measured, local, _ = movie.fixture_input(
        movie.frames(path, ffmpeg=ffmpeg), samples=()
    )
    ends = film_model.commands(measured, marker)
    turns = optical.rotations(measured["turns"], 1)
    if len(ends) < run.MIN:
        raise ValueError("Provide at least 22 frames")
    with field.Owner(path, prior.map, ffmpeg) as stream:
        shapes, notes = field.proposals(stream.opening, ends[0], prior, archive)
        paths = field.motion(shapes, ends, turns, archive)
        field.check_prefix(paths, ends, turns, shapes, archive)
        adjusted, tapes = recenter.follow(
            paths["joint"], stream.read, (recenter.CYCLE,)
        )
        stream.finish(len(ends))
    field.check_tapes(paths["joint"], adjusted, tapes)
    return dict(
        **paths,
        cycle=adjusted["cycle"],
        tape=tapes["cycle"],
        ends=ends,
        turns=turns,
        seen=measured["ok"],
        warning=run.fixture_errors(measured, local, marker),
        local=film_model.commands(local, marker),
        shapes=notes["bank"],
        weights=notes["weights"],
    )


def trace(tape):
    z = [None] * len(tape)
    for t, j in zip(*np.nonzero(tape[:, :, 0]), strict=True):
        if z[t] is not None:
            raise ValueError("More than one line in a tick")
        c, k = strip.ADDRESSES[j]
        _, x, y, nx, ny, d = tape[t, j].tolist()
        z[t] = {
            "cable": c,
            "node": k,
            "center": [x, y],
            "normal": [nx, ny],
            "mm": d if np.isfinite(d) else None,
        }
    return z


def document(payload, cal, key=None, reference=None):
    t = Trial(payload["joint"][:2], payload["ends"], payload["turns"])
    n = len(t.ends)
    doc = table.session(t, key or "Private table movie", "camera")
    if key:
        doc["split"] = source.metadata()["records"][key]["role"]
    scale = [film.WIDTH, film.HEIGHT]
    doc.update(
        turn_source="estimated from the previous frame",
        estimator="moving-line/1",
        plane=(cal[1].map / scale).tolist(),
        fixture=(cal[0] / scale).tolist(),
        warning=payload["warning"].tolist(),
        hypotheses=table.alternatives(payload["shapes"], payload["weights"]),
        paths={
            "joint": payload["joint"].tolist(),
            "recovery": payload["cycle"].tolist(),
        },
        trace={"recovery": trace(payload["tape"])},
    )
    if reference is not None:
        if reference.shape != (n, 4, 16, 2) or not np.isfinite(reference).all():
            raise ValueError("Unexpected reference")
        doc["observations"] = reference.tolist()
    return doc


def issue(path, cal, out, ffmpeg):
    source_info = {
        "movie": digest(path),
        "methods": fingerprint(),
        "prior": cal[-1],
        "entry": digest(Path(__file__)),
        "ffmpeg": ffmpeg,
    }
    receipt = out / "seal.json"
    target = out / "forecast.npz"
    if receipt.is_file():
        row = read(receipt)
        if row["source"] != source_info:
            raise ValueError("Choose a different destination for this source")
        payload = data.retrieve(target, row["forecast"])
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError("Choose an unused directory under work/")
        payload = forecast(path, cal, ffmpeg)
        if source_info["movie"] != digest(path):
            raise ValueError("The movie changed")
        out.mkdir(exist_ok=True, parents=True)
        with tempfile.NamedTemporaryFile(dir=out) as f:
            np.savez_compressed(f, **payload)
            f.flush()
            target.hardlink_to(f.name)
        dump(receipt, {"source": source_info, "forecast": digest(target)})
    print("Sealed camera-only estimate", digest(receipt), flush=True)
    return payload


def compare(key, folder, payload, out):
    paths = {name: payload[name] for name in ("joint", "rod")}
    paths["seen_cycle"] = payload["cycle"]
    reference, scores = one_movie.compare(key, folder, paths, payload)
    scores.update(seal=digest(out / "seal.json"), exploratory=True)
    dst = out / "score.json"
    if dst.exists():
        if read(dst) != scores:
            raise ValueError("Reference scores changed")
    else:
        dump(dst, scores)
    return reference


def main():
    p = argparse.ArgumentParser(description=__doc__)
    choose = p.add_mutually_exclusive_group(required=True)
    choose.add_argument("--case", help="Non-training published recording identifier")
    choose.add_argument(
        "--movie", type=Path, help="Private 1330 × 1000 board recording at 4 Hz"
    )
    p.add_argument("--base", type=Path, default=DEFAULT / "movie-prior")
    p.add_argument("--folder", type=Path, default=source.ROOT)
    p.add_argument("--out", type=Path, default=DEFAULT / "field-lab")
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument(
        "--no-video", action="store_true", help="Omit photographs from playback"
    )
    a = p.parse_args()
    for d in (a.out, a.base, a.folder):
        if not d.resolve().is_relative_to(DEFAULT.resolve()):
            p.error("Store generated files under work/")
    if (a.out / "replay").exists():
        p.error("A replay already exists. Choose a new output directory.")
    if a.case:
        spec = source.metadata()["records"].get(a.case)
        if not spec or spec["role"] == "calibration":
            p.error("Choose a recording outside the eight calibration takes")
        asset = spec["videos"]
        source.fetch(a.folder, asset["file"], asset)
        path = a.folder / asset["file"]
    else:
        path = a.movie
        if not path.is_file():
            p.error("Select a readable local movie")
    for manifest, targets in (
        ("planar", ("board",)),
        ("eye", ("eye", "trace")),
        ("contrast", ("contrast",)),
    ):
        subprocess.run(
            ["make", "-f", "native/" + manifest + ".mk", *targets], cwd=ROOT, check=True
        )
    try:
        cal = one_movie.archive(a.base, a.folder, a.ffmpeg)
        payload = issue(path, cal, a.out, a.ffmpeg)
        y = compare(a.case, a.folder, payload, a.out) if a.case else None
        doc = document(payload, cal, a.case, y)
        images = None
        if not a.no_video:
            images, size = table_lab.movie(path, len(payload["ends"]), a.ffmpeg)
            if (
                size != (film.WIDTH, film.HEIGHT)
                or digest(path) != read(a.out / "seal.json")["source"]["movie"]
            ):
                raise ValueError("Different movie in playback")
        table_lab.write(doc, images, a.out / "replay")
    except (ValueError, FileExistsError) as exc:
        p.error(str(exc))
    print(
        "Exploratory replay. No force or identity measurements. Check all five fixtures."
    )


if __name__ == "__main__":
    main()
