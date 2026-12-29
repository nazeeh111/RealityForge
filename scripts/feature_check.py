"""Development check on real footage. No test-set claims or manual resets."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np

from benchmarks.io import read
from experiments.board import data, source
from forge import eye, movie, optical, patch
from forge.sources import DEFAULT, ROOT


def infer(images):
    """Only the opening frame sees the plate detector. No feedback from labels."""
    positions = []
    alarms = []
    previous = None
    velocity = 0.0
    for frame in images:
        if previous is None:
            current = eye.ordered(eye.scan(frame))[:, :2]
        else:
            measure = patch.track(previous, frame, current, velocity)
            velocity = measure[:, :2] - current
            current = measure[:, :2]
            alarms.append(measure[:, 6] != 0.0)
        positions.append(current.copy())
        previous = frame
    return np.stack(positions), np.stack(alarms)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=DEFAULT / "movie-prior")
    p.add_argument("--folder", type=Path, default=source.ROOT)
    p.add_argument("--ffmpeg", default="ffmpeg")
    a = p.parse_args()
    for name in ("patch", "eye"):
        subprocess.run(["make", "-f", f"native/{name}.mk", name], cwd=ROOT, check=True)
    maps = data.retrieve(a.base / "maps.npz", read(a.base / "prior.json")["maps"])
    for key in data.names(True)[1]:
        record = source.metadata()["records"][key]
        if record["role"] != "development":
            raise ValueError("Development movies only")
        media = record["videos"]
        source.fetch(a.folder, media["file"], media)
        positions, flags = infer(
            movie.frames(a.folder / media["file"], ffmpeg=a.ffmpeg)
        )
        estimate = eye.unproject(positions, maps["marker"])
        track = record["tracks"]
        source.fetch(a.folder, track["file"], track)
        y = optical.center(data.checked_track(key, a.folder)[:, :, [0, -1]])
        if estimate.shape != y.shape:
            raise ValueError("Different clocks")
        e = np.linalg.norm(estimate - y, axis=-1) * 1000
        print(
            key,
            "mean mm",
            e.mean(0).round(2),
            "peak mm",
            e.max(0).round(2),
            "requested corrections",
            flags.sum(0),
            flush=True,
        )


if __name__ == "__main__":
    main()
