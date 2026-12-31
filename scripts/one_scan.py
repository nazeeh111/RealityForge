"""One registered DLO2 motion with a cycle of three delayed measurements.

Reproduce only after publication. Recalibrate from eight original takes,
stream one frame at a time through the C++ receiver and compare the output
with the full recording. Store private artifacts under work/.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import subprocess
from pathlib import Path

from scripts.real_lab import keep


def run(path, *, with_gaps=False):
    import numpy as np

    from benchmarks.audit import windows
    from benchmarks.io import digest, read
    from benchmarks.split import load
    from experiments.sweep.roster import split, verify
    from forge.capture import Capture
    from forge.check_scan import assess
    from forge.scan import deploy, program
    from forge.sources import DEFAULT, ROOT, acquire
    from forge.stream import compile_model, frames, prefix
    from scripts.bundle import bundle

    report = ROOT / "results/sweep"
    record = read(report / "receipts.json")["input"]["DLO2"]
    roster = verify()["DLO2"]
    if not path.is_relative_to(DEFAULT.resolve()) or path == DEFAULT.resolve():
        raise ValueError("Choose a new subdirectory of work/")
    path.mkdir(parents=True, exist_ok=True)
    for goal in (["make"], ["make", "-f", "native/stream.mk"]):
        subprocess.run(goal, cwd=ROOT, check=True)
    acquire(DEFAULT, ("DEFORM",))
    training, embargo, tests = split("DLO2")
    if [z.label for z in tests] != roster["targets"] or [
        z.digest() for z in training
    ] != record["sources"]:
        raise ValueError("Recorded inputs have changed")
    target = tests[0]
    if target.digest() != record["clips"][0]["recording"]:
        raise ValueError("Wrong recorded motion")
    clips = []
    for src in training:
        u, measured = load(src)
        clips.append(
            Capture(
                "Calibration", u.chains, u.fixed, u.dt, measured, {"kind": "recorded"}
            )
        )
    t, y = load(target)
    unused = windows(y)
    if any(windows(load(v)[1]) & unused for v in embargo):
        raise ValueError("Embargo violation")
    # deploy receives the masked Trial only. The human-readable program
    # records the grip drive. The runtime configuration omits the drive.
    d = deploy(clips, t, with_gaps=with_gaps)
    _, gain = program(d)

    def compact(d):
        return json.dumps(d, allow_nan=False, separators=(",", ":"))

    keep(path / "program.json", compact(d))
    keep(path / "start.json", compact(prefix(d)))
    model = path / "cable.rfs"
    keep(model, compile_model(d))
    ticks, ids = gain.plan.index(t)
    samples = y[ticks, ids]
    log = io.StringIO()
    out = csv.writer(log)
    out.writerow(["frame", "id", "x", "y", "z"])
    for tick, i, z in zip(ticks, ids, samples, strict=True):
        out.writerow([tick, i, *z])
    keep(path / "stream.csv", log.getvalue())
    binary = ROOT / "build/stream"
    for measurement, filename in [(None, "grips"), (samples, "cycle")]:
        action = "".join(frames(d, measurement))
        keep(path / (filename + ".txt"), action)
        cmd = [str(binary), str(model)]
        if measurement is None:
            cmd.append("--open")
        raw = subprocess.run(
            cmd, input=action, text=True, capture_output=True, check=True
        )
        keep(path / (filename + ".csv"), raw.stdout)
    scores = assess(
        d,
        samples,
        (path / "cycle.csv").read_bytes(),
        Capture("Motion", t.chains, t.fixed, t.dt, y, {"kind": "recorded"}),
    )
    with (report / "sequences.csv").open() as f:
        references = {
            r["method"]: r
            for r in csv.DictReader(f)
            if (r["object"], r["clip"]) == ("DLO2", "000")
        }
    for method, key in [
        ("revision_cycle", "supplied_log"),
        ("revision_open", "grips_only"),
    ]:
        obs = scores[key]
        for field, num in obs.items():
            if not np.isclose(
                num, float(references[method][field]), atol=0.001, rtol=0
            ):
                raise ValueError(f"Different {field} for {method}")
    before = np.loadtxt(path / "grips.csv", delimiter=",", skiprows=1)
    from forge.scan import forecast

    np.testing.assert_allclose(
        before[:, 1:], forecast(d).reshape(len(y), -1), atol=1e-8, rtol=0
    )
    doc = {
        **d,
        "label": "DLO2 · cycling sensor",
        "source": {
            **d["source"],
            "kind": "recorded",
            "label": "DLO2 · 100 Hz",
            "sha256": target.digest(),
            "note": "Grip pairs and scheduled readings come from the same recording. The complete reference is shown for scoring. One reading arrives per frame with 10 ms nominal delay. No physical switching hardware was evaluated.",
        },
        "observation": y.tolist(),
    }
    session = path / "session.json"
    keep(session, compact(doc))
    keep(path / "RealityForge-Cycle.html", bundle(session))
    receipt = {
        "source_sha256": target.digest(),
        "calibration": 8,
        "program_sha256": digest(model),
        "forecast_sha256": digest(path / "cycle.csv"),
        "evaluation": scores,
    }
    keep(path / "verified.json", json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(json.dumps(receipt, indent=2, allow_nan=False))
    print("Verified private session", path / "RealityForge-Cycle.html")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "work/one-scan",
    )
    p.add_argument(
        "--with-gaps",
        action="store_true",
        help="Include the optional calibration for simulated delivery loss or a separate timed log",
    )
    opt = p.parse_args()
    for k in (
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
    ):
        os.environ[k] = "1"
    run(opt.run.resolve(), with_gaps=opt.with_gaps)
