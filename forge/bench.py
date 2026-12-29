"""Export and stream non-phase response models of the reference cable bench.

Angles use degrees, force newtons and moment newton-metres. The model
assumes the original sensor frame and history since reset at sample 0.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from .wrench import NOISE, Adapter, Drive, Library, compile_profiles, schedule

LAWS = ("fixed", "bank", "choose")
HEADER = ("angle_deg", "fx_N", "fy_N", "fz_N", "mx_Nm", "my_Nm", "mz_Nm")
FORMAT = "realityforge.response/1"
DESCRIPTION = "Effective transducer, fixed mounting and load. Phase replay is excluded. No local contact force, pose or safety inference."


def read_capture(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = csv.reader(stream)
        if next(rows, None) != list(HEADER):
            raise ValueError(f"Expected {','.join(HEADER)}")
        values = []
        for i, row in enumerate(rows):
            if i >= 5000 or len(row) != 7:
                raise ValueError("Use exactly 5000 rows with seven fields")
            angle, *sensors = map(float, row)
            values.append([*sensors, angle])
    return np.array(values)


def session(data, reference, grams, tag):
    """Private replay document. All held-out measurements are visible in this file."""
    if (
        data.shape != (4, 5000, 7)
        or reference.shape != (5000, 7)
        or not 5 <= grams <= 15
    ):
        raise ValueError(
            "Expected four training and one test period at 50 Hz and a load of 5–15 g"
        )
    for v in (data, reference):
        if (
            not np.isfinite(v).all()
            or np.max(abs(v[..., :6])) > 100
            or np.max(abs(v[..., 6])) > 60
        ):
            raise ValueError(
                "Use measured signals and nominal angles within ±60 degrees"
            )
    if any(np.array_equal(y[:, :6], reference[:, :6]) for y in data):
        raise ValueError("Use a separate reference run")
    lib = Library.learn(data)
    u = reference[:, 6]
    params = compile_profiles(lib)
    laws = {}
    for law in LAWS:
        full = params[law]
        if np.any(full[:, 35:235]):
            raise ValueError("Unrecognized feature columns")
        laws[law] = full[:, np.r_[0:35, 235]].copy()
    return {
        "format": "realityforge.bench/1",
        "label": tag,
        "grams": grams,
        "dt": 0.02,
        "cutoff": 1000,
        "noise": NOISE,
        "angle": u,
        "observed": reference[:, :6],
        "schedules": schedule(u[:2], lib, grams),
        "laws": laws,
        "phase": lib.phase_profiles(u[:2], len(u)),
    }


def encoded(doc):
    return json.dumps(
        doc, allow_nan=False, separators=(",", ":"), default=lambda a: a.tolist()
    )


def regressors(angles):
    drive = Drive()
    return np.stack([drive.step(a) for a in angles])[:, np.r_[0:35, 235]]


def profiles(doc, law):
    if law == "phase":
        return np.asarray(doc["phase"])
    if law not in LAWS:
        raise ValueError("Unknown response operator")
    return regressors(doc["angle"]) @ np.asarray(doc["laws"][law])


def compile_response(doc, law, plan, extra=()):
    """Compile only profile parameters, the angle prefix and chosen sensor values."""
    if law not in LAWS:
        raise ValueError("Select a non-phase transfer model")
    cutoff = doc["cutoff"]
    window = np.array(sorted([*doc["schedules"][plan], *extra]))
    if (
        window.dtype.kind not in ("u", "i")
        or (window < 0).any()
        or (window >= cutoff).any()
        or len(set(window)) != len(window)
    ):
        raise ValueError("Repeated or unavailable calibration time")
    matrices = np.asarray(doc["laws"][law])
    prefix = regressors(doc["angle"][:cutoff]) @ matrices
    fit = Adapter.learn(
        prefix[:, window], doc["grams"], np.asarray(doc["observed"])[window], "joint"
    )
    matrix = np.einsum("pdc,pc->dc", matrices, fit.weights)
    matrix[-1] += fit.offset
    return {
        "format": FORMAT,
        "law": law,
        "dt": 0.02,
        "load_g": doc["grams"],
        "after": cutoff,
        "reading_ticks": window.tolist(),
        "coefficients": matrix.tolist(),
        "note": DESCRIPTION,
    }


class Receiver:
    def __init__(self, model):
        self.weights = np.asarray(model["coefficients"], dtype=float)
        if (
            model.get("format") != FORMAT
            or model.get("dt") != 0.02
            or model["law"] not in LAWS
            or self.weights.shape != (36, 6)
            or not np.isfinite(self.weights).all()
            or abs(self.weights).max() > 1.0e8
            or not 5 <= model["load_g"] <= 15
            or model.get("after") != 1000
        ):
            raise ValueError("Invalid 50 Hz response model")
        self.drive = Drive()

    def step(self, angle):
        if not np.isfinite(angle) or abs(angle) > 60:
            raise ValueError("Expected finite degrees in the interval [-60,60]")
        x = self.drive.step(angle)
        prediction = x[:35] @ self.weights[:35] + self.weights[35]
        if self.drive.t <= 1000:
            return None  # the calibration window is never an evaluated forecast
        if not np.isfinite(prediction).all() or abs(prediction).max() > 100:
            raise ValueError("Unstable out-of-range response")
        return prediction


def replay(model, source, destination):
    receiver = Receiver(model)
    rows = csv.reader(source)
    if next(rows, None) != ["angle_deg"]:
        raise ValueError("Start with a single angle_deg header")
    out = csv.writer(destination, lineterminator="\n")
    out.writerow(["tick", *HEADER])
    total = 0
    for tick, row in enumerate(rows):
        if len(row) != 1 or tick >= 5000:
            raise ValueError(
                "Send one command per tick over a single 100-second period"
            )
        u = float(row[0])
        pred = receiver.step(u)
        if pred is not None:
            out.writerow([tick, u, *pred])
            destination.flush()
        total += 1
    if total != 5000:
        raise ValueError("Incomplete stream. Discard the partial response.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument(
        "--angles", type=Path, help="One angle_deg column or use standard input"
    )
    p.add_argument("--out", type=Path, help="CSV path or use standard output")
    args = p.parse_args()
    from contextlib import ExitStack

    with ExitStack() as stack:
        source = (
            stack.enter_context(args.angles.open(newline="", encoding="utf-8-sig"))
            if args.angles
            else sys.stdin
        )
        destination = (
            stack.enter_context(args.out.open("x", newline=""))
            if args.out
            else sys.stdout
        )
        replay(json.loads(args.model.read_text()), source, destination)


if __name__ == "__main__":
    main()
