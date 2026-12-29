"""Portable loaded-start programs and deliberately separate measurements."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from benchmarks.io import read
from benchmarks.metrics import mean_mm, score, trigger

from .capture import Capture
from .equilibrium import DEFAULT, Settings, layout, lengths, solve, uncertainty
from .lab import csv_write
from .partial import Distribution, Paired, mask
from .roll import select, station
from .world import Trial, checked

FORMAT = "realityforge.equilibrium/1"
BLIND = "realityforge.missing/1"
CAMERA = "realityforge.roll-camera/1"


def write(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(doc, allow_nan=False, separators=(",", ":"))
    with path.open("x") as f:
        f.write(payload + "\n")


def make(t, label, *, source=None, settings=DEFAULT, metric=None):
    layout(t)
    if not isinstance(label, str) or not label:
        raise ValueError("Name the experiment")
    return {
        "format": FORMAT,
        "units": "m",
        "up": "z",
        "trial": t.to_dict(),
        "label": label,
        "source": source
        or {"kind": "import", "label": "User-supplied start and grip paths"},
        "config": asdict(settings),
        "lengths": lengths(t).tolist() if metric is None else list(metric),
        "half_angle_deg": 20.0,
        "reading_bound_mm": 3.0,
    }


def bounds(doc):
    angle = doc["half_angle_deg"]
    eps = doc["reading_bound_mm"]
    if not 0 < angle <= 80 or not 0 <= eps <= 100:
        raise ValueError(
            "Use half angle in (0,80] degrees, reading bounds in [0,100] mm"
        )
    return float(np.deg2rad(angle)), eps


def parse(doc):
    if (doc.get("format"), doc.get("units"), doc.get("up")) != (FORMAT, "m", "z"):
        raise ValueError("Expected a metric, z-up equilibrium program")
    if set(doc["config"]) != set(asdict(DEFAULT)):
        raise ValueError("Unexpected equilibrium settings")
    settings = Settings(**doc["config"])
    settings.values()
    t = Trial.parse(doc["trial"])
    layout(t)
    if t.frame != (t.fixed[0], t.fixed[-1]):
        raise ValueError("Put the near pin first, followed by the terminal pair")
    metric = checked(doc["lengths"], (len(t.chains[0]) - 1,), "trunk lengths")
    if np.any(metric < 0.001) or np.any(metric > 3.0):
        raise ValueError("Lengths must be 1 mm to 3 m")
    bounds(doc)
    return t, settings, metric


def replay(doc):
    t, settings, metric = parse(doc)
    x, trace = solve(t, settings, metric=metric)
    return t, x, trace


def camera(doc, vertex=None):
    t, x, _ = replay(doc)
    if doc["config"]["transport"] == "translate":
        raise ValueError("Select a rotating attachment for roll-aware scheduling")
    j, target = trigger(t)
    if vertex is not None:
        if vertex not in t.free:
            raise ValueError("Choose a free side branch point")
        target = target + t.start[1, vertex] - t.start[1, j]
        j = vertex
    h, eps = bounds(doc)
    first = max(3, round(0.5 / t.dt))
    policy = station(t, x, j, target, first, half_angle=h, error_mm=eps)
    return {"format": CAMERA, "dt_s": t.dt, "label": doc["label"], "policy": policy}


def redact(capture, point):
    t = mask(capture.trial(), point)
    layout(t)
    return {
        "format": BLIND,
        "units": "m",
        "up": "z",
        "label": capture.label,
        "trial": t.to_dict(),
    }


def describe(p):
    v, g = p.proposal()
    return {
        "index": p.index,
        "mean": p.mean.tolist(),
        "covariance": p.cov.tolist(),
        "points": p.points().tolist(),
        "axis": v.tolist(),
        "expected_mm2": g * 1e6,
        "distance": p.fit_distance,
    }


def complete(blind, prior):
    if (blind.get("format"), blind.get("units"), blind.get("up")) != (
        BLIND,
        "m",
        "z",
    ) or "observation" in blind:
        raise ValueError("Expected a redacted metric start, without a recording")
    t = Trial.parse(blind["trial"])
    if t.start[~t.observed].any():
        raise ValueError("Zero out both hidden vectors")
    p = prior.condition(t)
    doc = make(
        p.trial(t),
        blind["label"],
        source={"kind": "inferred", "label": "Paired completion from calibration"},
    )
    doc["completion"] = describe(p)
    return doc


def distribution(doc):
    t, _, _ = parse(doc)
    info = doc["completion"]
    i = info["index"]
    if (
        type(i) is not int
        or i not in t.free
        or i in t.material_frame
        or t.observed[:, i].any()
        or (~t.observed).sum() != 2
    ):
        raise ValueError("Expected one generated free interior position in both frames")
    mean = checked(info["mean"], (2, 3), "paired start")
    cov = checked(info["covariance"], (6, 6), "conditional covariance")
    if (
        not np.allclose(cov, cov.T, atol=1e-12, rtol=0)
        or np.linalg.eigvalsh(cov).min() < -1e-12
        or not np.array_equal(t.start[:, i], mean)
    ):
        raise ValueError("Inconsistent completion")
    p = Distribution(mean, cov, i, float(info["distance"]))
    points = checked(info["points"], (12, 2, 3), "paired hypotheses").reshape(12, 6)
    if not (
        np.allclose(points.mean(0), mean.ravel(), atol=1e-9, rtol=0)
        and np.allclose(np.cov(points.T, bias=True), cov, atol=1e-10, rtol=0)
    ):
        raise ValueError("Conditional points fail moment check")
    return t, p


def update(doc, mm):
    t, p = distribution(doc)
    if "observation" in doc or "reading" in doc:
        raise ValueError("Use a prediction-only program before updating it")
    v, _ = p.proposal()
    q, innovation = p.update(v, mm / 1000.0)
    trial = q.trial(t)
    return {
        **doc,
        "trial": trial.to_dict(),
        "lengths": lengths(trial).tolist(),
        "completion": describe(q),
        "reading": {"mm": mm, "axis": v.tolist(), "standardized": float(innovation)},
    }


def confirm(t, capture):
    u = capture.trial()
    if (
        t.chains != u.chains
        or t.fixed != u.fixed
        or t.driver.shape != u.driver.shape
        or abs(t.dt - u.dt) > 1e-10
    ):
        raise ValueError("Clock or topology differs")
    for a, b in [(t.start[t.observed], u.start[t.observed]), (t.driver, u.driver)]:
        if not np.allclose(a, b, atol=1.0e-9, rtol=0):
            raise ValueError("A starting observation or driver differs")


def compare(doc, capture):
    t, x, trace = replay(doc)
    confirm(t, capture)
    y = capture.xyz
    ids = t.free[t.free > t.fixed[0] + 1]
    stats = score(t, x, y)
    stats["downstream_mm"] = mean_mm((x[2:] - y[2:])[:, ids])
    stats["highest_active_strain"] = float(trace[:, 3].max())
    if (~t.observed).any():
        stats["generated_start_mm"] = mean_mm((x[:2] - y[:2])[~t.observed])
    if doc["config"]["transport"] != "translate":
        stats["largest_roll_radius_mm"] = float(
            1000 * uncertainty(t, x, bounds(doc)[0]).max()
        )
    return stats


def session(doc, capture):
    confirm(parse(doc)[0], capture)
    return {**doc, "observation": capture.xyz.tolist()}


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    cmds = arg.add_subparsers(dest="cmd", required=True)
    for k in (
        "build",
        "mask",
        "complete",
        "update",
        "replay",
        "camera",
        "choose",
        "compare",
    ):
        cmd = cmds.add_parser(k)
        cmd.add_argument("input", type=Path)
        if k != "choose":
            cmd.add_argument("--out", type=Path, required=True)
        if k == "mask":
            cmd.add_argument("--point", type=int, required=True)
        if k == "complete":
            cmd.add_argument("--calibration", type=Path, nargs="+", required=True)
        if k == "update":
            cmd.add_argument("--mm", type=float, required=True)
        if k == "compare":
            cmd.add_argument("--capture", type=Path, required=True)
        if k == "camera":
            cmd.add_argument("--point", type=int)
        if k == "choose":
            cmd.add_argument("--answer", choices=("high", "low"))
            cmd.add_argument(
                "--rule",
                choices=("guard", "nominal", "sign", "optimized"),
                default="optimized",
            )
    a = arg.parse_args()
    doc = read(a.input)
    if a.cmd in ("build", "mask"):
        cap = Capture.parse(doc)
        out = make(cap.trial(), cap.label) if a.cmd == "build" else redact(cap, a.point)
        if a.cmd == "build":
            replay(out)
    elif a.cmd == "complete":
        caps = [Capture.parse(read(p)) for p in a.calibration]
        prior = Paired.fit([c.trial() for c in caps], [c.xyz for c in caps])
        out = complete(doc, prior)
        replay(out)
        print(json.dumps({"direction_xyz": out["completion"]["axis"], "frame": 1}))
    elif a.cmd == "update":
        out = update(doc, a.mm)
        replay(out)
    elif a.cmd == "camera":
        out = camera(doc, a.point)
    elif a.cmd == "choose":
        if doc.get("format") != CAMERA:
            raise ValueError("Expected a camera policy")
        frame = select(
            doc["policy"], a.rule, None if a.answer is None else a.answer == "high"
        )
        print(json.dumps({"frame": frame, "seconds": frame * doc["dt_s"]}))
        return
    elif a.cmd == "compare":
        cap = Capture.parse(read(a.capture))
        print(json.dumps(compare(doc, cap), allow_nan=False))
        out = session(doc, cap)
    else:
        t, x, _ = replay(doc)
        csv_write(a.out, x, t.dt)
        return
    write(a.out, out)


if __name__ == "__main__":
    main()
