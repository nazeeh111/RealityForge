"""Portable 4 Hz cable-table captures and editable two-dimensional programs.

The simulator interface deliberately excludes reference arrays. A private
session can pair the issued program with measurements for visual replay.
Coordinates are in metres and turns are in radians relative to sample 1.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import lead, optical, ribbon
from .planar import Law, Trial, solve

PROGRAM = "rf-planar/1"
SESSION = "rf-planar-session/1"
HEADER = ("tick", "cable", "node", "x_m", "y_m")
CONTROLS = (*HEADER, "turn_rad")


def encoded(doc):
    return (
        json.dumps(doc, allow_nan=False, separators=(",", ":"), ensure_ascii=True)
        + "\n"
    )


def program(t, law=lead.BASE):
    if t.dt != 0.25 or t.start.shape not in ((2, 1, 16, 2), (2, 4, 16, 2)):
        raise ValueError("Use one or four 16-point curves at 4 Hz")
    law.row()
    return {
        "format": PROGRAM,
        "dt": t.dt,
        "start": t.start.tolist(),
        "ends": t.ends.tolist(),
        "turns": t.angle.tolist(),
        "law": asdict(law),
    }


def parse(doc):
    if (
        not isinstance(doc, dict)
        or set(doc) != {"format", "dt", "start", "ends", "turns", "law"}
        or doc["format"] != PROGRAM
        or doc["dt"] != 0.25
    ):
        raise ValueError("Choose an rf-planar/1 simulator export, without observations")
    if not isinstance(doc["law"], dict) or set(doc["law"]) != set(asdict(lead.BASE)):
        raise ValueError("Incomplete planar material")
    law = Law(**doc["law"])
    law.row()
    t = Trial(
        np.asarray(doc["start"], float),
        np.asarray(doc["ends"], float),
        np.asarray(doc["turns"], float),
        doc["dt"],
    )
    if t.start.shape not in ((2, 1, 16, 2), (2, 4, 16, 2)):
        raise ValueError("Use one or four 16-point curves")
    return t, law


def read_capture(path):
    """Read either complete measured paths or two starts plus drivers.

    No interpolation of missing values, guessed clock or shareable file
    paths. An optional turn value belongs only on prescribed endpoints.
    """
    x = {}
    angles = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as raw:
        rd = csv.reader(raw)
        header = tuple(next(rd, ()))
        if header not in (HEADER, CONTROLS):
            raise ValueError(
                "Expected " + ",".join(CONTROLS) + " or omit the final field"
            )
        for line, row in enumerate(rd, 2):
            if len(row) != len(header):
                raise ValueError(f"Unexpected column count on line {line}")
            i, c, j = (int(r) for r in row[:3])
            pos = (i, c, j)
            if not (0 <= i < 3000 and 0 <= c < 4 and 0 <= j < 16 and pos not in x):
                raise ValueError(f"Duplicate or invalid address on line {line}")
            point = np.asarray(row[3:5], dtype=float)
            if not (np.isfinite(point).all() and np.abs(point).max() < 100.0):
                raise ValueError(f"Invalid position on line {line}")
            x[pos] = point
            if len(row) == 6 and row[-1].strip():
                if j not in (0, 15):
                    raise ValueError("Specify turns at the fixtures only")
                angles[pos] = float(row[-1])
    frames = max((k[0] for k in x), default=-1) + 1
    wires = max((k[1] for k in x), default=-1) + 1
    if (
        wires not in (1, 4)
        or frames < 3
        or len(x) not in (frames * wires * 16, wires * (32 + 2 * (frames - 2)))
    ):
        raise ValueError(
            "Supply two starts, all drivers, and either complete or no later observations"
        )
    if header == CONTROLS and len(angles) != frames * wires * 2:
        raise ValueError("Supply every fixture turn, including two initial samples")
    values = np.full((frames, wires, 16, 2), np.nan)
    q = np.zeros((frames, wires, 2))
    for idx, value in x.items():
        values[idx] = value
    for (i, c, j), value in angles.items():
        q[i, c, int(j == 15)] = value
    t = Trial.measured(values, q)
    return t, (values if len(x) == frames * wires * 16 else None), bool(angles)


def write_tracks(path, points, turns=None):
    with Path(path).open("x", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(HEADER if turns is None else CONTROLS)
        for k, c, j in np.ndindex(points.shape[:-1]):
            row = [k, c, j, *points[k, c, j]]
            if turns is not None:
                row.append(turns[k, c, int(j == 15)] if j in (0, 15) else "")
            w.writerow(row)


def camera(path, width, height):
    """Quadratic map in normalized image coordinates from measured targets."""
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        if tuple(next(rd, ())) != ("x_m", "y_m", "u_px", "v_px"):
            raise ValueError("Use x_m,y_m,u_px,v_px for board targets")
        values = np.asarray(list(rd), float)
    if (
        values.ndim != 2
        or values.shape[1] != 4
        or len(values) < 8
        or not np.isfinite(values).all()
    ):
        raise ValueError("Supply at least eight distinct measured board targets")
    matrix = optical.design(values[:, :2])
    pixels = values[:, 2:]
    if ((pixels < 0) | (pixels >= [width, height])).any():
        raise ValueError("Pixel measurements outside frame")
    fit, _, rank, _ = np.linalg.lstsq(matrix, pixels, rcond=None)
    if rank != 6 or np.linalg.cond(matrix) > 1.0e6:
        raise ValueError("Targets must span the plane")
    error = np.linalg.norm(matrix @ fit - pixels, axis=1)
    return fit / [width, height], float(np.sqrt(np.square(error).mean()))


def session(t, label, kind, tracked=None, law=lead.BASE):
    doc = {
        "format": SESSION,
        "title": label,
        "kind": kind,
        "program": program(t, law),
        "paths": {},
        "trace": {},
        "hypotheses": None,
        "plane": None,
        "fixture": None,
        "projection_rms": None,
        "turn_source": "assumed zero",
        "observations": None,
    }
    if tracked is not None:
        y = np.asarray(tracked)
        if (
            y.shape != (len(t.ends), t.ends.shape[1], 16, 2)
            or not np.isfinite(y).all()
            or not np.array_equal(y[:2], t.start)
            or not np.allclose(y[:, :, [0, -1]], t.ends, rtol=0.0, atol=1.0e-10)
        ):
            raise ValueError("Unexpected reference")
        doc["observations"] = y.tolist()
    return doc


def alternatives(bank, weight):
    weight = np.asarray(weight, float)
    if (
        bank.shape != (len(weight), 4, 16, 2)
        or not np.isfinite(bank).all()
        or not np.all(weight > 0.0)
        or not np.isclose(weight.sum(), 1.0)
    ):
        raise ValueError("Invalid hypothesis set")
    i, j, gain = ribbon.suggestion(bank, weight)
    return {
        "shapes": bank.tolist(),
        "weight": weight.tolist(),
        "query": [i, j],
        "reduction_mm2": float(gain[i, j - 1] * 1.0e6),
    }


def demo():
    """Original, procedural example. No released image or recorded shape."""
    n = 100
    z = np.linspace(0.0, 1.0, 257)
    hub = np.array([0.16, 0.438])
    plugs = np.array([[0.87, 0.159], [1.072, 0.402], [0.969, 0.63], [0.755, 0.784]])
    offsets = np.array(
        [[-0.006, -0.024], [0.008, -0.008], [0.008, 0.008], [-0.006, 0.024]]
    )
    anchor = hub + offsets
    base = anchor[:, None] * (1.0 - z[:, None]) + plugs[:, None] * z[:, None]
    amp = np.array([-0.128, -0.055, 0.019, 0.085])
    base[..., 1] += np.outer(amp, np.sin(np.pi * z))
    base[..., 0] += np.outer([0.037, 0.008, -0.014, -0.071], np.sin(2 * np.pi * z))
    # Distribute markers by arc length so even a tight bend near a
    # fixture has a comparable resolution to every other part of a lead.
    z = np.linspace(0.0, 1.0, 16)
    samples = []
    for curve in base:
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
        samples.append(
            np.column_stack([np.interp(z * arc[-1], arc, v) for v in curve.T])
        )
    base = np.stack(samples)
    phase = np.maximum(0, np.arange(n) - 1) * 2 * np.pi / (n - 2)
    drivers = np.broadcast_to(base[:, [0, -1]], (n, 4, 2, 2)).copy()
    drivers[:, :, 0, 0] += 0.033 * (1 - np.cos(phase[:, None]))
    drivers[:, :, 0, 1] += 0.062 * np.sin(phase[:, None])
    drivers[:, :, 1, 0] += np.outer(np.sin(phase), [-0.07, -0.034, -0.052, -0.09])
    drivers[:, :, 1, 1] += np.outer(np.sin(2 * phase), [0.047, 0.017, -0.056, -0.022])
    # Limit the prescribed reach before simulation. This is part of the
    # synthetic action generator, never applied to a user's measurements.
    delta = drivers[:, :, 1] - drivers[:, :, 0]
    distance = np.linalg.norm(delta, axis=2)
    length = np.linalg.norm(np.diff(base, axis=1), axis=2).sum(1)
    reach = 0.4 * length + 0.6 * distance[1]
    drivers[2:, :, 1] = (
        drivers[2:, :, 0] + delta[2:] * np.minimum(1.0, reach / distance[2:])[..., None]
    )
    angles = np.zeros((n, 4, 2))
    angles[:, :, 0] = 0.35 * np.sin(phase[:, None])
    angles[:, :, 1] = np.outer(1 - np.cos(phase), [-0.32, 0.24, -0.26, 0.31])
    t = Trial(np.stack((base, base)), drivers, angles)
    truth = Law(
        law="slider",
        drag=0.031,
        stretch=56.0,
        hub=7.0,
        plug=4.0,
        rounding=0.17,
        memory=0.93,
        iterations=16,
    )
    y = solve(t, truth)[0]
    doc = session(t, "Four leads on a table", "synthetic", y)
    doc["turn_source"] = "simulated"
    bank = np.repeat(base[None], 4, axis=0)
    for i, change in enumerate((0.037, -0.05, 0.009, -0.011)):
        bank[i, 1, :, 1] += change * np.sin(np.pi * z) ** 2
        bank[i, 3, :, 0] -= 0.6 * change * np.sin(2 * np.pi * z)
    doc["hypotheses"] = alternatives(bank, np.array([0.43, 0.31, 0.22, 0.04]))
    return doc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("program", type=Path, help="model JSON with no observation data")
    p.add_argument("--out", required=True, type=Path, help="new forecast CSV")
    a = p.parse_args()
    doc = json.loads(a.program.read_text())
    if isinstance(doc, dict) and doc.get("format") == "rf-planar/2":
        from . import buckle

        t, law, sides = buckle.parse(doc)
        x, stats, report = buckle.rollout(t, law, sides)
        print("Steps with two descents", int((report["status"] == 3).sum()))
    else:
        t, law = parse(doc)
        x, stats = solve(t, law)
    write_tracks(a.out, x)
    print(len(x), "ticks, peak simulated edge strain", float(stats[:, :, 4].max()))


if __name__ == "__main__":
    main()
