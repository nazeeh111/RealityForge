"""Build a loaded-start model directly from a partial, metric capture.

Two starting poses may omit one free marker. Later rows have only the
driver positions. Blank cells represent missing data. No filling into
unobserved times or inference of grip locations is performed.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from benchmarks.io import read

from .capture import check_time
from .equilibrium import layout
from .loaded import BLIND, make, replay, write
from .world import Trial, check_tree


def build(spec, rows):
    chains = spec["chains"]
    n = len(chains[0]) + sum(len(q) - 1 for q in chains[1:])
    check_tree(chains, n)
    grips = spec["grips"]
    if (
        len(grips) != 3
        or any(type(v) is not int or not 0 <= v < n for v in grips)
        or sorted(set(grips)) != grips
    ):
        raise ValueError("List the near pin and final pair in trunk order")
    label = spec["label"]
    if not isinstance(label, str) or not label.strip():
        raise ValueError("Give the trial a name")
    if spec.get("up") != "z" or spec.get("units") not in ("m", "mm"):
        raise ValueError("Declare metres or millimetres and a positive Z up axis")
    factor = 0.001 if spec["units"] == "mm" else 1.0
    expected = ["time_s"] + [f"{i}.{v}" for i in range(n) for v in "xyz"]
    if next(rows, None) != expected:
        raise ValueError("Expected header " + ",".join(expected))
    obs = np.ones((2, n), dtype=bool)
    start = np.zeros((2, n, 3))
    values, times = [], []
    for f, row in enumerate(rows):
        if len(row) != len(expected) or f >= 20000:
            raise ValueError(f"Wrong field count or excessive length at line {f + 2}")
        times.append(float(row[0]))
        drive = np.zeros((n, 4))
        for i in range(n):
            parts = [v.strip() for v in row[1 + 3 * i : 4 + 3 * i]]
            if not any(parts):
                if i in grips:
                    raise ValueError("A driven position cannot be blank")
                if f < 2:
                    obs[f, i] = False
                continue
            if f >= 2 and i not in grips:
                raise ValueError(
                    "A future free measurement is present. Keep references separate."
                )
            if not all(parts):
                raise ValueError("Missing coordinates must cover all three axes")
            point = np.asarray(parts, dtype=float) * factor
            if not np.isfinite(point).all() or np.abs(point).max() > 100.0:
                raise ValueError("Coordinates must be finite and within 100 m")
            if f < 2:
                start[f, i] = point
            if i in grips:
                drive[i] = [1.0, *point]
        values.append(drive)
    t = Trial(
        chains, check_time(times), start, np.stack(values), (grips[0], grips[-1]), obs
    )
    layout(t)
    if obs.all():
        doc = make(t, label)
        replay(doc)
        return doc
    missing = np.flatnonzero(~obs[0])
    if (
        len(missing) != 1
        or missing[0] in t.material_frame
        or not np.array_equal(obs[0], obs[1])
    ):
        raise ValueError(
            "Omit just one free, non-endpoint landmark at both starting times"
        )
    return {
        "format": BLIND,
        "units": "m",
        "up": "z",
        "label": label,
        "trial": t.to_dict(),
    }


def export(t, folder, label):
    """Make a sharing packet without free outcomes or source annotations."""
    layout(t)
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=False)
    spec = {
        "label": label,
        "chains": t.chains,
        "grips": t.fixed,
        "units": "m",
        "up": "z",
    }
    write(path / "layout.json", spec)
    with (path / "samples.csv").open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["time_s"] + [f"{i}.{k}" for i in range(t.start.shape[1]) for k in "xyz"]
        )
        for j, frame in enumerate(t.driver):
            record = [j * t.dt]
            for i, command in enumerate(frame):
                if j < 2 and t.observed[j, i]:
                    record.extend(t.start[j, i])
                elif command[0]:
                    record.extend(command[1:])
                else:
                    record.extend(["", "", ""])
            writer.writerow(record)


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    sub = arg.add_subparsers(dest="command", required=True)
    a = sub.add_parser("build")
    a.add_argument("layout", type=Path)
    a.add_argument("samples", type=Path)
    a.add_argument("--out", type=Path, required=True)
    a = sub.add_parser("export")
    a.add_argument("program", type=Path)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--label", default="Trial")
    args = arg.parse_args()
    if args.command == "export":
        export(Trial.parse(read(args.program)["trial"]), args.out, args.label)
    else:
        with args.samples.open(newline="", encoding="utf-8-sig") as f:
            result = build(read(args.layout), csv.reader(f))
        write(args.out, result)
        print(result["format"])


if __name__ == "__main__":
    main()
