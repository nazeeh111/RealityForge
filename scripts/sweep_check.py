"""Round-trip the scheduled estimator on an already examined motion.

The check substitutes one previously used motion for a new evaluation
roster. It never calls the held-out preparation or scoring pipeline.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks.io import digest, dump, read
from benchmarks.split import partition
from experiments.sweep import data, evaluate, forecast
from experiments.sweep.roster import ROSTER
from forge.sources import DEFAULT, acquire


def exercise(path, name):
    if not path.resolve().is_relative_to(DEFAULT.resolve()):
        raise ValueError("Keep derived checks in work/")
    path.mkdir(parents=True, exist_ok=False)
    acquire(DEFAULT, ("DEFT",) if name.startswith("B") else ("DEFORM",))
    a, b = partition(name)
    meta = read(ROSTER)["objects"][name]
    case = (a, a, b[:1])
    print("Replay earlier target", name, case[-1][0].label, flush=True)
    with patch.object(data, "split", return_value=case):
        entry = data.prepare_object(path, DEFAULT, name)
    dump(path / "prepared.json", entry)
    # Use the roster digest for this isolated check. The corresponding
    # manifest is incompatible with a registered forecast.
    with patch.object(forecast, "LOCK", ROSTER):
        forecast.do_object(path, name, meta, entry)
        with patch.object(evaluate, "split", return_value=case):
            rows, receipt = evaluate.score_object(
                path / name, name, meta, entry, DEFAULT
            )
        # Substitute a self-consistent but wrong calibration package.
        from benchmarks.io import save

        fit = path / name / "input/fit.npz"
        raw = fit.read_bytes()
        try:
            with np.load(fit, allow_pickle=False) as archive:
                samples = archive["y"]
            save(fit, y=samples[::-1])
            with patch.object(evaluate, "split", return_value=case):
                try:
                    evaluate.score_object(
                        path / name, name, meta, {**entry, "fit": digest(fit)}, DEFAULT
                    )
                except ValueError as e:
                    if "Calibration content or order changed" not in str(e):
                        raise
                else:
                    raise AssertionError("Accepted a swapped calibration packet")
        finally:
            fit.write_bytes(raw)
        print(len(rows), "rows", len(receipt["methods"]), "readouts", flush=True)
        for x in rows:
            if x["method"].endswith(("cycle", "selected", "open")):
                print(
                    x["method"],
                    round(x["mm"], 4),
                    round(x["response_mm"], 4),
                    flush=True,
                )
        p = path / name / "predicted/000.npz"
        original = p.read_bytes()
        try:
            p.write_bytes(original[:-1])
            try:
                forecast.verify_object(
                    path / name, entry, digest(path / "prepared.json")
                )
            except ValueError as e:
                if str(e) != "Modified prediction":
                    raise
            else:
                raise AssertionError("Accepted a modified forecast")
        finally:
            p.write_bytes(original)
        forecast.verify_object(path / name, entry, digest(path / "prepared.json"))
    print("Prefix and modified forecast checks passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--name", choices=("DLO2", "BDLO6"), default="DLO2")
    opts = p.parse_args()
    exercise(opts.out, opts.name)
