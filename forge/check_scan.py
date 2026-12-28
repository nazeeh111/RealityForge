"""Evaluate a committed one-channel estimate against a separate recording.

All metrics exclude the imposed points and every eligible sensor location.
The external prediction file, schedule, initial state, action, sample clock
and reference must agree. No hardware synchronization is inferred.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from experiments.sweep.evaluate import metric
from experiments.sweep.packet import scored
from forge.capture import Capture
from forge.scan import forecast, program, signal, write


def parse_csv(content, t):
    source = io.StringIO(content.decode("utf-8"))
    n = t.start.shape[1]
    expected = ["time_s"] + [f"{i}.{k}" for i in range(n) for k in "xyz"]
    rows = csv.reader(source)
    if next(rows, None) != expected:
        raise ValueError("Wrong column schema or marker order")
    values = np.asarray(list(rows), dtype=float)
    if (
        values.shape != (len(t.driver), 1 + 3 * n)
        or not np.isfinite(values).all()
        or not np.allclose(
            values[:, 0], np.arange(len(t.driver)) * t.dt, atol=1e-9, rtol=0
        )
    ):
        raise ValueError("Missing frame, invalid position or inconsistent sample clock")
    return values[:, 1:].reshape(len(t.driver), n, 3)


def assess(doc, packets, committed, reference):
    if doc.get("observation") is not None or doc.get("stream") is not None:
        raise ValueError("Use the pre-measurement program")
    t, g = program(doc)
    pred = parse_csv(committed, t)
    # Verify against the transmitted channel before consulting full reference.
    check = forecast(doc, packets)
    if not np.allclose(pred, check, atol=1e-8, rtol=0):
        raise ValueError("Submitted estimates disagree with the program and log")
    other = reference.trial()
    if t.to_dict() != other.to_dict():
        raise ValueError("Expected identical starts, imposed drive and clock")
    y = reference.xyz
    drift = np.linalg.norm(y[g.plan.index(t)] - packets, axis=1) * 1000
    mask = scored(t)
    base = forecast(doc)
    return {
        "scope": "conditional response to a recorded action",
        "scored_markers": mask.tolist(),
        "readings": len(packets),
        "samples": len(pred) - 2,
        "sensor_reference_mean_mm": float(drift.mean()),
        "sensor_reference_max_mm": float(drift.max()),
        "estimate_difference_max_m": float(abs(pred - check).max()),
        "grips_only": metric(t, y, base[:, mask]),
        "supplied_log": metric(t, y, pred[:, mask]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("program", "sensor", "forecast", "reference"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--forecast-hash", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--overlay", type=Path)
    a = p.parse_args()
    paths = {n: getattr(a, n) for n in ("program", "sensor", "forecast", "reference")}
    if a.out.exists() or (
        a.overlay and (a.overlay.exists() or a.overlay.resolve() == a.out.resolve())
    ):
        p.error("Preserve previous receipts and overlays. Use new paths")
    content = {k: v.read_bytes() for k, v in paths.items()}
    hashes = {k: hashlib.sha256(b).hexdigest() for k, b in content.items()}
    if hashes["forecast"] != a.forecast_hash:
        raise ValueError("Changed submitted forecast")
    model = json.loads(content["program"])
    packets = signal(model, a.sensor)
    if a.sensor.read_bytes() != content["sensor"]:
        raise ValueError("Changed sensor log")
    reference = Capture.parse(json.loads(content["reference"]))
    result = assess(model, packets, content["forecast"], reference)
    if a.overlay:
        d = {
            **model,
            "stream": packets.tolist(),
            "observation": reference.xyz.tolist(),
            "source": {
                **model["source"],
                "separate_sensor": True,
                "note": "The violet reading comes from the supplied log. The reference supplies scoring only. Physical instrument independence is unverified.",
            },
        }
        write(a.overlay, d)
        hashes["overlay"] = hashlib.sha256(a.overlay.read_bytes()).hexdigest()
    write(a.out, {"sha256": hashes, "metrics": result})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
