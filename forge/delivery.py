"""Causal replay of scheduled XYZ readings with gaps and variable arrival times.

The estimator uses a registered receiver's features. A reduced linear solve
omits absent readings from the calibration equations at each forecast tick.
The implementation never replaces a packet in the observation log.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from experiments.sweep.evaluate import metric
from experiments.sweep.packet import scored, training
from forge.check_scan import parse_csv
from forge.lab import csv_write
from forge.projection import project
from forge.readout import covariance
from forge.scan import forecast, load_capture, program, write
from forge.world import axes

HEADER = ("arrival", "frame", "id", "x", "y", "z")
LAGS = (0, 1, 3, 8)


def transform(k):
    """From raw local displacements to the original finite differences."""
    return np.kron(
        np.array([[1, 1, 0, 0], [0, -1, 1, 0], [0, 0, -1, 1], [0, 0, 0, -1]]),
        np.eye(3 * k),
    )


def precision(residuals, plan, sd=0.0):
    """Scaled inverse regularized second moment in raw XYZ coordinates.

    sd is a per-coordinate noise standard deviation in metres. The original
    phase fit and its prior remain intact. No pilot data enter at replay.
    """
    if not 0 <= sd <= 0.1 or plan.kind != "cycle" or plan.delay != 1:
        raise ValueError("Expected a one-tick cycle and a finite sensor deviation")
    sizes = [len(e) for e in residuals]
    k = plan.k
    basis = transform(k)
    reg = np.repeat([0.001, 0.0015, 0.0025, 0.0035], k * 3) ** 2
    out = []
    for phase in range(k):
        age, ids = plan.phase(phase)
        x, _ = training(residuals, age, ids)
        gram = x.T @ x / len(x) + np.diag(reg) + sd**2 * covariance(age, sizes)
        raw = basis @ np.linalg.solve(gram, basis.T)
        out.append((raw + raw.T) * (0.5 / np.max(raw)))
    return validate(out, k)


def validate(raw, k):
    p = np.asarray(raw, float)
    if (
        p.shape != (k, 12 * k, 12 * k)
        or not np.isfinite(p).all()
        or np.max(np.abs(p)) > 1.00000001
        or not np.allclose(p, p.transpose(0, 2, 1), rtol=0, atol=1e-12)
    ):
        raise ValueError("Require symmetric calibration matrices. Fit with --with-gaps")
    try:
        if np.min(np.diagonal(np.linalg.cholesky(p), axis1=1, axis2=2)) <= 1e-7:
            raise ValueError("Degenerate calibration")
    except np.linalg.LinAlgError as e:
        raise ValueError("Calibration must be positive definite") from e
    return p


def matrices(doc, k):
    return validate(doc["scan"].get("precision", []), k)


@dataclass
class Deliveries:
    """Indexed by acquisition tick minus two. -1 means no arrival in this trial."""

    arrival: np.ndarray
    xyz: np.ndarray

    def check(self, n):
        j = np.arange(n - 3)
        a, x = self.arrival, self.xyz
        if (
            a.shape != (n - 3,)
            or a.dtype.kind != "i"
            or np.any((a != -1) & ((a < j + 3) | (a >= n)))
            or x.shape != (n - 3, 3)
            or not np.isfinite(x).all()
            or np.any(np.abs(x) > 100.0)
            or np.any(x[a == -1] != 0.0)
        ):
            raise ValueError("Invalid arrival schedule or position")
        return self

    def packets(self, k):
        """The C++ receiver keeps only the nine-cycle history it can use."""
        self.check(len(self.arrival) + 3)
        groups = [[] for _ in range(len(self.arrival) + 3)]
        for j, a in enumerate(self.arrival):
            if a != -1 and a - j - 2 <= 9 * k:
                groups[a].append(j)
        return groups


def parse(doc, content):
    t, h = program(doc)
    order = h.plan.order
    n = len(t.driver)
    b = Deliveries(np.full(n - 3, -1, dtype=int), np.zeros((n - 3, 3)))
    reader = csv.reader(io.StringIO(content.decode("utf-8-sig")), strict=True)
    if tuple(next(reader, ())) != HEADER:
        raise ValueError("Expected arrival,frame,id,x,y,z (ticks and metres)")
    last = 2
    for row in reader:
        if len(row) != 6 or not all(v.isascii() and v.isdigit() for v in row[:3]):
            raise ValueError("Missing or misordered delivery columns")
        a, s, marker = map(int, row[:3])
        if not 2 <= s < a < n or a < last:
            raise ValueError(
                "Arrival times must be ordered, in range and after acquisition"
            )
        j = s - 2
        if b.arrival[j] >= 0 or marker != order[j % len(order)]:
            raise ValueError("Duplicate or incorrectly addressed packet")
        if not all(
            re.fullmatch(
                r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", v.strip()
            )
            for v in row[3:]
        ):
            raise ValueError("Expected decimal XYZ coordinates in metres")
        b.arrival[j] = last = a
        b.xyz[j] = [float(v) for v in row[3:]]
    return b.check(n)


def restrict(raw, missing, p):
    """Evaluate the calibrated linear map using only its observed inputs.

    Missing raw coordinates are zero on entry. Solve one principal system
    per distinct count of missing coordinates using a batch of matrices.
    """
    m, d = raw.shape
    if missing.shape != (m, d) or np.any(raw[missing] != 0):
        raise ValueError("Unobserved values cannot enter the solve")
    result = raw.copy()
    counts = missing.sum(1)
    for r in np.unique(counts):
        if r in (0, d):
            continue
        rows = np.flatnonzero(counts == r)
        cols = np.nonzero(missing[rows])[1].reshape(-1, r)
        a = p[rows % len(p), :, :]
        block = a[np.arange(len(a))[:, None, None], cols[:, :, None], cols[:, None, :]]
        rhs = a[np.arange(len(a))[:, None], cols] @ raw[rows, :, None]
        result[rows[:, None], cols] = -np.linalg.solve(block, rhs)[..., 0]
    return result


@dataclass
class History:
    """Feature slots retain their acquisition frame even after delayed delivery."""

    raw: np.ndarray
    missing: np.ndarray
    used: np.ndarray
    report: dict


def history(t, h, base, received):
    n = len(base)
    received.check(n)
    k = h.plan.k
    ticks, ids = h.plan.index(t)
    clock = np.arange(n)[:, None]
    age = (1 + np.arange(k) + np.asarray(LAGS)[:, None] * k).ravel()
    index = clock - age - 2
    due = index >= 0
    idx = np.maximum(index, 0)
    arrival = received.arrival
    arrived = due & (arrival[idx] >= 0) & (arrival[idx] <= clock)
    by_tick = arrived.sum(axis=1)
    rotation = axes(t.driver[:, :, 1:], t.frame)
    diff = np.einsum("ti,tij->tj", received.xyz - base[ticks, ids], rotation[ticks])
    samples = np.where(arrived[:, :, None], diff[idx], 0.0)
    late = arrival - ticks
    received_at = np.flatnonzero(arrival >= 0)
    useful = np.unique(index[arrived])
    report = {
        "scheduled": len(ticks),
        "delivered": len(received_at),
        "lost": int((arrival < 0).sum()),
        "delayed": int((late > 1).sum()),
        "expired": int((late > 9 * k).sum()),
        "used_packets": len(useful),
        "partial_ticks": int(((by_tick > 0) & (by_tick < due.sum(1))).sum()),
        "grips_only_ticks": int((by_tick[2:] == 0).sum()),
        "first_tick_with_data": int(np.argmax(by_tick > 0)) if useful.size else None,
    }
    return History(
        samples.reshape(n, 12 * k),
        np.repeat(due & ~arrived, 3, axis=1),
        by_tick,
        report,
    )


def estimate(t, h, base, features, p, *, reduced=True, raw=None):
    """Apply the complete or restricted map, then the original metric projection."""
    k = h.plan.k
    if raw is None:
        raw = features.raw
    if reduced:
        raw = restrict(raw, features.missing, p)
    x = raw @ transform(k)
    offset = np.empty_like(base)
    for j in range(k):
        offset[j::k] = (x[j::k] @ h.coef[j]).reshape(-1, base.shape[1], 3)
    cap = np.maximum(1.0, np.linalg.norm(offset, axis=2, keepdims=True) / 0.20)
    rotation = axes(t.driver[:, :, 1:], t.frame)
    xyz = base + (offset / cap) @ rotation.transpose(0, 2, 1)
    xyz[:2] = t.start
    xyz[:, t.fixed] = base[:, t.fixed]
    result = project(xyz, t, h.rest)
    # No second projection when no reading has arrived, including tick 2.
    fallback = np.flatnonzero(features.used == 0)
    result[fallback] = base[fallback]
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite prediction")
    return result


def run(doc, arrivals):
    if "observation" in doc or "stream" in doc or "arrivals" in doc:
        raise ValueError("Use only a pre-measurement program")
    t, h = program(doc)
    p = matrices(doc, h.plan.k)
    base = forecast(doc)
    features = history(t, h, base, arrivals)
    return estimate(t, h, base, features, p), base, features.report


def independent(calibration, reference):
    """Custodian check only. Overlap can also indicate long stationary holds."""
    from benchmarks.audit import windows

    if len(calibration) != 8:
        raise ValueError("Check all eight calibration captures")
    stamps = set()
    shared = windows(reference.xyz)
    trial = reference.trial()
    for c in calibration:
        u = c.trial()
        if (
            u.chains != trial.chains
            or u.fixed != trial.fixed
            or abs(u.dt - trial.dt) > 1e-10
        ):
            raise ValueError("Mismatched calibration layout or clock")
        if shared.intersection(windows(c.xyz)):
            raise ValueError(
                "Shared 25-frame window with calibration. Check for repeated footage."
            )
        stamps.add(hashlib.sha256(np.ascontiguousarray(c.xyz, dtype="<f8")).hexdigest())
    if len(stamps) != 8:
        raise ValueError("Duplicate calibration")
    return sorted(stamps)


def assess(doc, arrivals, data, reference):
    prediction, base, status = run(doc, arrivals)
    t, h = program(doc)
    saved = parse_csv(data, t)
    if not np.allclose(saved, prediction, atol=1e-8, rtol=0):
        raise ValueError(
            "Submitted estimate disagrees with the program and arrival log"
        )
    if reference.trial().to_dict() != t.to_dict():
        raise ValueError("Starting poses, grip motion or clock changed")
    y = reference.xyz
    usable = arrivals.arrival >= 0
    drift = 1000 * np.linalg.norm((arrivals.xyz - y[h.plan.index(t)])[usable], axis=1)
    mask = scored(t)
    return {
        "delivery": status,
        "scored": mask.tolist(),
        "sensor_reference_mean_mm": float(np.mean(drift)) if drift.size else None,
        "grips_only": metric(t, y, base[:, mask]),
        "received": metric(t, y, saved[:, mask]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("replay", "frames", "score"))
    p.add_argument("program", type=Path)
    p.add_argument("arrivals", type=Path)
    p.add_argument("--forecast", type=Path)
    p.add_argument("--forecast-hash")
    p.add_argument("--reference", type=Path)
    p.add_argument(
        "--calibrate",
        type=Path,
        nargs=8,
        help="Optional custodian check for exact overlap with the eight original calibrations",
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a new output name")
    scoring = (a.forecast, a.forecast_hash, a.reference)
    if (a.mode == "score" and not all(scoring)) or (a.mode != "score" and any(scoring)):
        p.error("Only score needs --forecast, --forecast-hash and --reference")
    if a.calibrate and a.mode != "score":
        p.error("Only the custodian uses --calibrate at scoring")
    raw = a.program.read_bytes()
    log = a.arrivals.read_bytes()
    doc = json.loads(raw)
    if "observation" in doc or "stream" in doc or "arrivals" in doc:
        p.error("Load the sensor program without any reference or log")
    arrivals = parse(doc, log)
    if a.mode == "score":
        payload = a.forecast.read_bytes()
        if hashlib.sha256(payload).hexdigest() != a.forecast_hash:
            raise ValueError("Submitted file changed")
        reference = load_capture(a.reference)
        report = assess(doc, arrivals, payload, reference)
        report["calibration_identity_check"] = (
            {
                "position_sha256": independent(
                    [load_capture(path) for path in a.calibrate], reference
                ),
                "overlap_25_frames": False,
            }
            if a.calibrate
            else None
        )
        report["commitments"] = {
            "forecast": a.forecast_hash,
            "program": hashlib.sha256(raw).hexdigest(),
            "arrivals": hashlib.sha256(log).hexdigest(),
        }
        write(a.out, report)
        print(json.dumps(report, indent=2))
    elif a.mode == "replay":
        y, _, status = run(doc, arrivals)
        csv_write(a.out, y, doc["trial"]["dt"])
        print(json.dumps(status, indent=2))
        print("Forecast SHA-256", hashlib.sha256(a.out.read_bytes()).hexdigest())
    else:
        from forge.stream import frames

        matrices(doc, program(doc)[1].plan.k)
        output = "".join(frames(doc, arrivals=arrivals))
        with a.out.open("x") as out:
            out.write(output)


if __name__ == "__main__":
    main()
