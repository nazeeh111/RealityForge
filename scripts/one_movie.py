"""Reconstruct a profiled four-lead board from one movie, then score if paired.

Only a named public test case can have a reference. A local movie never
receives a score by guessing its name. All user data stays under work/.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np

from benchmarks.io import digest, dump, read
from experiments.board import data, film, metrics, source, strip_score
from experiments.video import run, score
from forge import movie, optical, table
from forge.planar import Trial
from forge.sources import DEFAULT, ROOT
from scripts import table_lab


def archive(base, folder, ffmpeg):
    """Same eight-shot calibration as the full experiment, without a disk frame cache."""
    if (base / "prior.json").is_file():
        return run.calibration(base)
    if (base / "observations.json").is_file():
        run.prior(base)
        return run.calibration(base)
    if not base.resolve().is_relative_to(DEFAULT.resolve()) or (
        base.exists() and any(base.iterdir())
    ):
        raise ValueError(
            "Choose a new calibration folder under work/ or a completed archive"
        )
    keys = data.names(True)[0]
    windows = []
    shots = []
    starts = []
    observe = []
    for key in keys:
        data.acquire(key, folder)
        y = data.checked_track(key, folder)
        ends = y[:, :, [0, -1]]
        crop = data.decode(key, ends, True, folder, ffmpeg)
        c = optical.center(ends)
        windows.append((c[::13], crop["patches"][::13], crop["origins"][::13]))
        shots.extend(zip(y[crop["pick"]], crop["images"], strict=True))
        starts.append(y[:2])
        observe.append((key, y, c, crop["patches"], crop["origins"]))
        print("Calibration", key, len(y), "ticks", flush=True)
    marker = optical.calibrate_marker(windows)
    plane = optical.calibrate_curve(marker, shots)
    geometry = optical.Starts.fit(starts, plane)
    training = {}
    for key, y, c, patches, origins in observe:
        turns, _ = optical.angles(c, patches, origins, marker)
        training[key] = data.deposit(
            base / "archive" / (key + ".npz"), y=y, turns=turns
        )
    maps = data.deposit(
        base / "maps.npz",
        marker=marker,
        plane=plane,
        offset=geometry.offset,
        lengths=geometry.lengths,
    )
    dump(base / "prior.json", {"archive": training, "maps": maps})
    return run.calibration(base)


def document(key, cal, paths, state, reference=None):
    """Make the data sources explicit. Ground truth never supplies the program."""
    t = Trial(paths["joint"][:2], state["ends"], state["turns"])
    doc = table.session(t, key or "Local board movie", "camera")
    if key:
        doc["split"] = source.metadata()["records"][key]["role"]
    scale = [film.WIDTH, film.HEIGHT]
    doc.update(
        turn_source="inferred from the previous image",
        plane=(cal[1].map / scale).tolist(),
        fixture=(cal[0] / scale).tolist(),
        warning=state["warning"].tolist(),
        hypotheses=table.alternatives(state["shapes"], state["weights"]),
        paths={
            "joint": paths["joint"].tolist(),
            "recovery": paths["seen_cycle"].tolist(),
        },
        trace={
            "recovery": table_lab.trace(
                paths["joint"], state["sites"], state["responses"]
            )
        },
    )
    if reference is not None:
        if reference.shape != paths["joint"].shape or not np.isfinite(reference).all():
            raise ValueError("Reference clock or layout changed")
        doc["observations"] = reference.tolist()
    return doc


def issue(path, cal, out, ffmpeg):
    """Commit the response and only then expose an independent track."""
    src = {
        "input": digest(path),
        "methods": run.fingerprint(),
        "calibration": cal[-1],
        "ffmpeg": ffmpeg,
    }
    receipt = out / "seal.json"
    if receipt.exists():
        previous = read(receipt)
        if previous["source"] != src:
            raise ValueError("An existing issue has different inputs")
        row = previous["record"]
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError("Use a fresh output folder")
        paths, state, record = run.predict(path, cal, ffmpeg)
        if digest(path) != src["input"]:
            raise ValueError("The movie changed while decoding")
        row = {
            "predictions": data.deposit(out / "predictions.npz", **paths),
            "inputs": data.deposit(out / "camera.npz", **state),
            "failed": "",
            **record,
        }
        dump(receipt, {"source": src, "record": row})
    print("Sealed forecasts", digest(receipt), row["frames"], "ticks", flush=True)
    return run.issued(out.parent, out.name, row)


def compare(key, folder, paths, state):
    spec = source.metadata()["records"][key]["tracks"]
    source.fetch(folder, spec["file"], spec)
    y = data.checked_track(key, folder)
    if len(y) != len(paths["joint"]):
        raise ValueError("Track and movie lengths differ")
    known = metrics.before(y)
    marks = score.marks(y, state)
    results = {
        name: strip_score.response(paths[name], y, known)
        for name in ("rod", "joint", "seen_cycle")
    }
    for name, row in results.items():
        # Independent recomputation on the 56 free nodes and 36 unqueried ones.
        error = np.linalg.norm(paths[name][2:] - y[2:], axis=-1) * 1000.0
        free = error[:, :, 1:15].mean()
        other = error[:, :, [2, 3, 5, 6, 7, 9, 10, 12, 13]].mean()
        np.testing.assert_allclose(
            [free, other], [row["mm"], row["unread_mm"]], rtol=0, atol=1.0e-9
        )
        print(name, f"{free:.4f} mm free · {other:.4f} mm unqueried")
    print(
        "Fixture disagreement",
        round(marks["mean_mm"], 4),
        "mm · peak",
        round(marks["peak_mm"], 4),
        "mm",
    )
    return y, {"key": key, "fixtures": marks, "motion": results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source_args = p.add_mutually_exclusive_group()
    source_args.add_argument(
        "--case", help="Use a named development or held-out recording"
    )
    source_args.add_argument(
        "--movie",
        type=Path,
        help="Own 4 Hz 1330 by 1000 board profile without reference",
    )
    p.add_argument(
        "--base",
        type=Path,
        default=DEFAULT / "movie-prior",
        help="Calibration archive, or an existing board run",
    )
    p.add_argument("--folder", type=Path, default=source.ROOT)
    p.add_argument("--out", type=Path, default=DEFAULT / "one-movie")
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument(
        "--no-video", action="store_true", help="Omit JPEG playback to reduce disk use"
    )
    a = p.parse_args()
    out = a.out
    for dest in (out, a.base, a.folder):
        if not dest.resolve().is_relative_to(DEFAULT.resolve()):
            p.error("Use an output and cache under work/")
    if out.exists() and (
        (out / "replay").exists()
        or ((not (out / "seal.json").exists()) and any(out.iterdir()))
    ):
        p.error("Choose an unused --out under work/")
    key = None if a.movie else a.case or "20261021_170550"
    if key:
        trial = source.metadata()["records"].get(key)
        if not trial or trial["role"] == "calibration":
            p.error("Use a recording outside the eight calibration takes")
        run.context(trial["role"] == "development")
        spec = trial["videos"]
        source.fetch(a.folder, spec["file"], spec)
        path = a.folder / spec["file"]
    else:
        path = a.movie
        if not path.is_file():
            p.error("Use an existing local movie")
    for manifest, targets in (("planar", ["board"]), ("eye", ["eye", "trace"])):
        subprocess.run(
            ["make", "-f", "native/" + manifest + ".mk", *targets], cwd=ROOT, check=True
        )
    start = data.clock()
    cal = archive(a.base, a.folder, a.ffmpeg)
    print("Loaded eight-take archive", flush=True)
    try:
        paths, state = issue(path, cal, out, a.ffmpeg)
    except movie.OpeningFailure as error:
        p.error(
            f"Opening failed on {error.frames} frames. {error}. Use the matching five-fixture profile."
        )
    ref = None
    if key:
        ref, values = compare(key, a.folder, paths, state)
        result = out / "score.json"
        scorecard = {"seal": digest(out / "seal.json"), **values}
        if result.exists():
            if read(result) != scorecard:
                raise ValueError("Existing score changed")
        else:
            dump(result, scorecard)
    doc = document(key, cal, paths, state, ref)
    frames = None
    if not a.no_video:
        frames, size = table_lab.movie(path, len(state["ends"]), a.ffmpeg)
        if (
            size != (film.WIDTH, film.HEIGHT)
            or digest(path) != read(out / "seal.json")["source"]["input"]
        ):
            raise ValueError("Different video")
    table_lab.write(doc, frames, out / "replay")
    print(
        "This is conditional on visible fixture motion. No contact forces or future actions are measured."
    )
    print("Elapsed including calibration and scoring", data.elapsed(start))


if __name__ == "__main__":
    main()
