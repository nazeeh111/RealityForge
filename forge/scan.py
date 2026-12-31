"""Build a private interleaved-sensor program, issue its schedule and replay it.

Original capture units are metres and timestamps are 100 Hz. At prediction
time the program requires only an imposed grip motion, two starting poses
and, optionally, the addressed stream. It is never fitted to test readings.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmarks.io import digest, read
from experiments.sweep.method import prepare
from experiments.sweep.packet import Filter, Plan, scored, sites

from .capture import Capture
from .lab import csv_write, replay
from .sources import DEFAULT
from .world import Trial


def check(t):
    n = len(t.start[1])
    if (
        not 10 <= n <= 36
        or not 50 <= len(t.driver) <= 1200
        or not np.all(t.observed)
        or abs(t.dt - 0.01) > 1e-8
        or len(sites(t)) > 6
        or not np.all(t.driver[:, :, 0] == t.driver[0, :, 0])
    ):
        raise ValueError(
            "Use two complete poses, 10–36 points, up to three arms and 50–1200 frames at 100 Hz"
        )
    trunk = t.chains[0]
    if t.fixed != sorted([*trunk[:2], *trunk[-2:]]) or t.frame != (trunk[0], trunk[-1]):
        raise ValueError("Use the two end pairs on the trunk, in order")
    if any(p[0] not in trunk for p in t.chains[1:]):
        raise ValueError("Use side branches attached directly to the trunk")
    return t


def load_capture(path):
    c = Capture.parse(read(path))
    check(c.trial())
    return c


def make(t, system, base="revision"):
    check(t)
    if base not in ("preload", "revision"):
        raise ValueError("Unknown physical model family")
    source, gain = system.heads[base]["cycle"]
    if source != "cycle" or gain.plan != Plan(sites(t)):
        raise ValueError("Incompatible address schedule")
    world = system.models[base].portable(t)
    return {
        "format": "realityforge.world/1",
        "label": "Rotating sensor",
        "units": "m",
        "up": "z",
        "trial": t.to_dict(),
        "world": world,
        "source": {
            "kind": "scan",
            "label": "Addressed XYZ observations",
            "calibration_count": 8,
            "note": "Two initial poses and the four grip paths drive the hybrid. The correction uses one point per sample, delayed 10 ms. Only other points are scored. No independent sensor or force validation.",
        },
        "scan": {
            "sites": list(gain.plan.order),
            "score_ids": scored(t).tolist(),
            "delay": 1,
            "coef": gain.coef.tolist(),
        },
    }


def program(doc):
    # Program export is independent of every measured position after frame 1.
    t = check(Trial.parse(doc["trial"]))
    scan = doc["scan"]
    sd = scan.get("sensor_sd_mm", 0.0)
    if type(sd) not in (float, int) or not 0 <= sd <= 100:
        raise ValueError("Expected a finite standard deviation of 0–100 mm per axis")
    if not (
        scan["sites"] == list(sites(t))
        and scan["score_ids"] == scored(t).tolist()
        and scan["delay"] == 1
        and doc["world"].get("correction")
    ):
        raise ValueError("Unknown filter or altered scoring mask")
    k = len(sites(t))
    a = np.asarray(scan["coef"], float)
    if (
        a.shape != (k, 12 * k, 3 * t.start.shape[1])
        or not np.isfinite(a).all()
        or np.abs(a).max() > 1000
    ):
        raise ValueError("Invalid phase coefficients")
    return t, Filter(Plan(sites(t)), a, np.array(doc["world"]["rest"]))


def fingerprint(doc):
    content = {k: doc[k] for k in ("trial", "world", "scan")}
    return hashlib.sha256(
        json.dumps(content, allow_nan=False, sort_keys=True).encode()
    ).hexdigest()


def deploy(calibration, trial, base="revision", *, sensor_sd_mm=0.0, with_gaps=False):
    if not 0 <= sensor_sd_mm <= 100:
        raise ValueError("Expected a finite standard deviation of 0–100 mm per axis")
    t = check(trial)
    clips = [c.trial() for c in calibration]
    for u in clips:
        check(u)
        if u.chains != t.chains or u.fixed != t.fixed or u.frame != t.frame:
            raise ValueError("Calibration topology or grip order changed")
    samples = [c.xyz for c in calibration]
    stamps = {
        hashlib.sha256(np.asarray(v, dtype="<f8").tobytes()).digest() for v in samples
    }
    if len(stamps) != len(samples) or any(
        np.array_equal(t.start, y[:2]) and np.array_equal(t.driver, u.driver)
        for u, y in zip(clips, samples, strict=True)
    ):
        raise ValueError("Duplicate calibration motion or repeated target")
    system = prepare(clips, samples, "personal")
    doc = make(t, system, base)
    if sensor_sd_mm or with_gaps:
        from experiments.sweep.packet import residual

        from .readout import fit_family

        sd = sensor_sd_mm / 1000.0
        model = system.models[base]
        errors = [
            residual(u, model.forecast(u)[0]["hybrid"], y)
            for u, y in zip(clips, samples, strict=True)
        ]
        if sensor_sd_mm:
            gain = fit_family(clips, errors, model.geometry.rest, [sd])[sd]
            doc["scan"]["coef"] = gain.coef.tolist()
            doc["scan"]["sensor_sd_mm"] = sensor_sd_mm
            doc["source"]["note"] += (
                f" Additional noise assumed independent at {sensor_sd_mm:g} mm per axis. Exploratory correction."
            )
        if with_gaps:
            from .delivery import precision

            doc["scan"]["precision"] = precision(errors, Plan(sites(t)), sd).tolist()
            doc["source"]["note"] += (
                " Optional arrival model. Use forge.delivery for late or missing readings."
            )
    return doc


def log(doc, path, y=None):
    t, g = program(doc)
    ticks, ids = g.plan.index(t)
    with path.open("x", newline="") as f:
        out = csv.writer(f)
        out.writerow(["frame", "id", "x", "y", "z"])
        for k, i in zip(ticks, ids, strict=True):
            out.writerow([k, i, *(y[k, i] if y is not None else ["", "", ""])])


def signal(doc, path):
    t, g = program(doc)
    ticks, ids = g.plan.index(t)
    with path.open(newline="") as f:
        lines = csv.reader(f)
        if next(lines, None) != ["frame", "id", "x", "y", "z"]:
            raise ValueError("Use the original CSV schedule")
        vals = []
        for k, i in zip(ticks, ids, strict=True):
            row = next(lines, None)
            if row is None or len(row) != 5 or row[:2] != [str(k), str(i)]:
                raise ValueError(f"Missing or mismatched reading at {k}")
            vals.append([float(x) for x in row[2:]])
        if next(lines, None) is not None:
            raise ValueError("Unexpected additional readings")
    z = np.array(vals)
    if not np.isfinite(z).all() or np.abs(z).max() > 100:
        raise ValueError("Invalid sensor position")
    return z


def forecast(doc, packets=None):
    t, g = program(doc)
    _, base = replay(doc)
    return base if packets is None else g.apply(t, base, packets)


def paired(doc, y):
    t, g = program(doc)
    fresh = Trial.measured(t.chains, t.fixed, y, t.dt)
    if fresh.to_dict() != t.to_dict():
        raise ValueError("Recorded action and initialization must match the program")
    result = forecast(doc, y[g.plan.index(t)])
    loss = float(1000 * np.linalg.norm((result - y)[2:, scored(t)], axis=2).mean())
    return {**doc, "observation": y.tolist()}, loss


def reviewed(run, name, clip, base):
    from experiments.sweep.data import files, fit_set, get_trial, manifest, packet
    from experiments.sweep.forecast import seal
    from experiments.sweep.roster import verify

    if read(run / "sealed.json") != seal(run):
        raise ValueError("Invalid study commitments")
    meta = verify()[name]
    folder = run / name
    row = manifest(run)[name]
    receipt = read(folder / "commitment.json")["commits"][clip]
    if receipt.get("failure"):
        raise ValueError("No forecast was available for this clip")
    (item,) = [u for u in row["clips"] if u["key"] == clip]
    ts, ys = fit_set(folder, meta, row)
    t = get_trial(folder, meta, item)
    d = make(t, prepare(ts, ys, name), base)
    p = folder / "predicted" / (clip + ".npz")
    if digest(p) != receipt["sensor"]:
        raise ValueError("Changed prediction file")
    q = packet(folder, item, "cycle")
    y = files(folder / "outcomes" / (clip + ".npz"), item["truth"], ["y"])["y"]
    if not np.array_equal(q, y[Plan(sites(t)).index(t)]):
        raise ValueError("Mismatched stream")
    with np.load(p, allow_pickle=False) as data:
        np.testing.assert_allclose(
            data[base + "_cycle"], forecast(d, q)[:, scored(t)], rtol=0, atol=1.0e-6
        )
    doc, loss = paired(d, y)
    return {
        **doc,
        "label": name + " · cycling sensor",
        "source": {**doc["source"], "kind": "recorded", "sha256": item["recording"]},
    }, loss


def write(path, data):
    content = json.dumps(data, allow_nan=False, separators=(",", ":"))
    with path.open("x") as f:
        f.write(content)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(required=True, dest="cmd")
    for name in ("fit", "schedule", "replay", "pair", "study"):
        q = commands.add_parser(name)
        if name in ("schedule", "replay", "pair"):
            q.add_argument("program", type=Path)
        if name == "fit":
            q.add_argument(
                "boundary",
                type=Path,
                help="World with two poses and a drive, or capture for retrospective evaluation",
            )
            q.add_argument(
                "--with-gaps",
                action="store_true",
                help="Also fit an arrival-aware filter for forge.delivery",
            )
            q.add_argument("--calibrate", nargs=8, required=True, type=Path)
            q.add_argument(
                "--sensor-sd-mm",
                type=float,
                default=0.0,
                help="Optional added independent standard deviation per XYZ axis in mm",
            )
        if name == "study":
            q.add_argument("--run", type=Path, default=DEFAULT / "sweep")
            q.add_argument("--object", required=True)
            q.add_argument("--clip", required=True)
        if name in ("study", "fit"):
            q.add_argument(
                "--base", choices=["revision", "preload"], default="revision"
            )
        if name == "replay":
            q.add_argument("--sensor", type=Path)
        if name == "pair":
            q.add_argument("capture", type=Path)
        q.add_argument("--out", type=Path, required=True)
    o = p.parse_args()
    if o.cmd == "study":
        doc, loss = reviewed(o.run, o.object, o.clip, o.base)
        write(o.out, doc)
        print(loss, "mm on unsensed points")
        return
    if o.cmd == "fit":
        raw = read(o.boundary)
        if raw["format"] == "realityforge.capture/1":
            t = Capture.parse(raw).trial()
        elif (raw["format"], raw["units"], raw["up"]) == (
            "realityforge.world/1",
            "m",
            "z",
        ):
            t = Trial.parse(raw["trial"])
        else:
            p.error("Supply a metric capture or world")
        doc = deploy(
            [load_capture(z) for z in o.calibrate],
            t,
            o.base,
            sensor_sd_mm=o.sensor_sd_mm,
            with_gaps=o.with_gaps,
        )
        write(o.out, doc)
        print("Address order", sites(t), "program", fingerprint(doc))
        return
    doc = read(o.program)
    if o.cmd == "schedule":
        log(doc, o.out)
    if o.cmd == "replay":
        data = signal(doc, o.sensor) if o.sensor else None
        csv_write(o.out, forecast(doc, data), doc["trial"]["dt"])
    if o.cmd == "pair":
        doc, loss = paired(doc, load_capture(o.capture).xyz)
        write(o.out, doc)
        print(loss, "mm on unsensed points")


if __name__ == "__main__":
    main()
