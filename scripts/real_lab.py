"""Build and verify a private standalone session from one pinned recording."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from forge.sources import DEFAULT, ROOT


def verify(run):
    import numpy as np

    from benchmarks.io import read
    from benchmarks.split import load, partition
    from forge.lab import replay, study

    doc = study(run)
    training, test = partition("DLO2", DEFAULT)
    if len(training) != 8 or len(test) != 14:
        raise ValueError("Different source split")
    truth, y = load(test[0])
    w = read(run / "quick/DLO2/000.world.json")
    if any(k in w for k in ("observation", "hybrid", "monitor", "outcome")):
        raise ValueError("A world must exclude the observation and predictions")
    t, z = replay(w)
    if truth.to_dict() != t.to_dict() or t.driver.shape[0] != 500:
        raise ValueError("Paired boundary inputs differ from the release")
    np.testing.assert_array_equal(y, doc["observation"])
    np.testing.assert_array_equal(z, doc["hybrid"])
    # Independently compute the mean Euclidean distance and the retrospective
    # scheduling regret from the original numeric recording.
    distance = np.linalg.norm((z - y)[2:, t.free], axis=2)
    error = float(distance.mean() * 1000)
    axis = t.start[1, t.frame[-1]] - t.start[1, t.frame[0]]
    side = np.array([-axis[1], axis[0], 0.0])
    marker = t.chains[0][len(t.chains[0]) // 2]
    station = (
        t.start[1, marker]
        + 0.10 * side / np.linalg.norm(side)
        + np.array([0.0, 0.0, -0.04])
    )
    frame = int(np.argmin(np.linalg.norm(z[50:, marker] - station, axis=1))) + 50
    actual = np.linalg.norm(y[:, marker] - station, axis=1)
    regret = float((actual[frame] - min(actual[50:])) * 1000)
    with (ROOT / "results/recorded/sequences.csv").open() as f:
        (row,) = [
            x
            for x in csv.DictReader(f)
            if (x["object"], x["clip"], x["method"])
            == ("DLO2", "000", "revision_hybrid")
        ]
    for metric, v in [("mm", error), ("trigger_mm", regret), ("trigger_frame", frame)]:
        if not math.isclose(v, float(row[metric]), abs_tol=0.001) or not math.isclose(
            v, doc["metrics"][metric], abs_tol=1.0e-9
        ):
            raise ValueError(
                f"{metric} differs from published score or independent calculation"
            )
    # Truncating the action cannot change outputs up to the cutoff.
    for k in (3, 43, 151, 377):
        shortened = {**w, "trial": {**w["trial"], "driver": w["trial"]["driver"][:k]}}
        np.testing.assert_allclose(replay(shortened)[1], z[:k], atol=1.0e-9, rtol=0)
    return (
        doc,
        z,
        {
            "calibration_motions": len(training),
            "scored_samples": len(z) - 2,
            "free_markers": len(t.free),
            "mm": error,
            "trigger_frame": frame,
            "trigger_mm": regret,
            "recording_sha256": doc["source"]["sha256"],
        },
    )


def keep(path, content):
    data = content.encode("utf-8")
    if path.exists():
        if path.is_symlink() or path.read_bytes() != data:
            raise FileExistsError(
                f"Preserve {path.name}. Choose a fresh --run directory."
            )
        return
    with path.open("xb") as f:
        f.write(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=DEFAULT / "real-lab")
    opts = p.parse_args()
    path = opts.run.resolve()
    work = DEFAULT.resolve()
    if work != ROOT / "work" or work == path or not path.is_relative_to(work):
        p.error("Use a fresh directory inside the checkout's ignored work/ folder")
    for k in (
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
    ):
        os.environ[k] = "1"
    subprocess.run(["make"], cwd=ROOT, check=True)
    data = path / "quick/DLO2/score.json"
    if not data.exists():
        subprocess.run(
            [sys.executable, "-m", "benchmarks.run", "smoke", "--run", str(path)],
            cwd=ROOT,
            check=True,
        )
    import numpy as np

    from benchmarks.io import check_lane
    from forge.lab import csv_write
    from scripts.bundle import bundle

    check_lane(path, "test")
    doc, y, stats = verify(path)
    session = path / "recording.json"
    keep(session, json.dumps(doc, allow_nan=False, separators=(",", ":")))
    file = path / "forecast.csv"
    if not file.exists():
        csv_write(file, y, doc["trial"]["dt"])
    stored = np.loadtxt(file, delimiter=",", skiprows=1)
    np.testing.assert_array_equal(stored[:, 1:], y.reshape(len(y), -1))
    np.testing.assert_allclose(
        stored[:, 0], np.arange(len(y)) * 0.01, rtol=0, atol=1.0e-12
    )
    lab = path / "RealityForge-DLO2.html"
    keep(lab, bundle(session))
    keep(path / "verified.json", json.dumps(stats, allow_nan=False, indent=2) + "\n")
    print(json.dumps(stats, indent=2))
    print("Verified recording. Keep this private:", lab)


if __name__ == "__main__":
    main()
