"""Audit a repeat recording without fitting any new model.

Replay a previously exported world four times with and without replacing the
initial pose and relative grip travel. Score only after making forecasts.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .capture import Capture
from .lab import replay
from .world import Trial, edges

FORMAT = "realityforge.repeat/1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def frozen(d):
    require(
        d["format"] == "realityforge.world/1" and d["up"] == "z" and d["units"] == "m",
        "Expected a metric world",
    )
    return {
        **{n: d[n] for n in ("format", "up", "units", "world", "trial")},
        "label": "Repeat forecast",
        "source": {"kind": "intervention", "note": "Saved forecast inputs only."},
    }


def relocate(m, change):
    model = m["model"]
    if model.get("latent") is None:
        return m
    n = change.shape[1]
    v = np.array(model["latent"], dtype=float)
    if not v.size:
        return m
    require(v.shape == (2, len(model["mass"]) - n, 3), "Missing generated starts")
    for k in range(v.shape[1]):
        parents = set()
        for a, b, _, _, kind in model["links"]:
            if kind == 2:
                continue
            if a == n + k:
                parents.add(int(b))
            if b == n + k:
                parents.add(int(a))
        require(
            len(parents) == 2 and min(parents) >= 0 and max(parents) < n,
            "Expected a subdivided link with two visible endpoints",
        )
        v[:, k] += change[:, sorted(parents)].mean(1)
    return {**m, "model": {**model, "latent": v.tolist()}}


def programs(base, capture):
    a = Trial.parse(base["trial"])
    b = capture.trial()
    require(a.chains == b.chains and a.fixed == b.fixed, "Different tree or grips")
    require(
        a.driver.shape == b.driver.shape
        and abs(a.dt - b.dt) <= min(1.0e-7, 0.1 * a.dt / (len(a.driver) - 1)),
        "Use equal length and synchronized timing",
    )
    require(
        np.all(a.driver[..., 0] == a.driver[0, :, 0]), "A repeat needs constant grips"
    )
    index = a.fixed
    for reset, path in ((a, a), (b, a), (a, b), (b, b)):
        u = path.driver.copy()
        if reset is not path:
            u[:2] = reset.driver[:2]
            u[2:, index, 1:] = reset.start[1, index] + (
                u[2:, index, 1:] - path.start[1, index]
            )
        t = replace(a, start=reset.start, observed=reset.observed, driver=u)
        members = base["world"]["members"]
        if reset is b:
            members = [relocate(v, b.start - a.start) for v in members]
        yield {
            **base,
            "world": {**base["world"], "members": members},
            "trial": t.to_dict(),
        }


def metrics(t, y, x, lag):
    e = (x[2:] - y[2:]) * 1000
    a, b = edges(t.chains).T
    free = e[:, t.free]
    dist = np.linalg.norm(free, axis=2)
    i, j = np.unravel_index(int(dist.argmax()), dist.shape)
    return {
        "mm": float(dist.mean()),
        "edge_mm": float(np.linalg.norm(e[:, a] - e[:, b], axis=-1).mean()),
        "change_mm": float(np.linalg.norm(free[lag:] - free[:-lag], axis=-1).mean())
        if len(e) > lag
        else None,
        "late_mm": float(dist[len(dist) * 3 // 4 :].mean()),
        "peak_mm": float(dist.max()),
        "tick": int(i + 2),
        "point": int(t.free[j]),
    }


def compare(world, reading):
    base = frozen(world)
    cap = Capture.parse(reading)
    t = Trial.parse(base["trial"])
    versions = list(programs(base, cap))
    paths = [replay(v)[1] for v in versions]
    lag = max(1, int(0.1 / t.dt + 0.5))
    details = [metrics(t, cap.xyz, x, lag) for x in paths]
    mean = np.linalg.norm(paths[0][2:, t.free] - cap.xyz[2:, t.free], axis=2).mean(1)
    e = (t.driver[:, t.fixed, 1:] - cap.xyz[:, t.fixed]) * 1000
    travel = np.linalg.norm(e[2:] - e[1], axis=2)
    a, b, c, h = [v["mm"] for v in details]
    report = {
        "steps": len(mean) + 2,
        "free": t.free.tolist(),
        "grips": t.fixed,
        "lag": lag,
        "peak_frame": int(mean.argmax() + 2),
        "imputed": int((~t.observed).sum()),
        "start_max_mm": float(
            np.linalg.norm((t.start - cap.xyz[:2]) * 1000, axis=-1).max()
        ),
        "grip_max_mm": float(np.linalg.norm(e, axis=-1).max()),
        "travel_max_mm": float(travel.max()),
        "travel_mean_mm": float(travel.mean()),
        "entries": details,
        "contributions": {
            "reset_mm": (a - b + c - h) / 2,
            "motion_mm": (a - c + b - h) / 2,
            "remaining_mm": h,
        },
        "interaction_mm": a - b - c + h,
    }
    packet = {"format": FORMAT, "program": base, "capture": reading, "report": report}
    replayed = {
        **versions[-1],
        "observation": reading["xyz"],
        "label": "Recorded boundary replay",
        "source": {
            **cap.source,
            "note": "Retrospective replay using measured starts and grips. Model held fixed.",
        },
    }
    return packet, replayed


def verify(saved, actual):
    """Use 0.00001 mm tolerance for a cross-runtime comparison."""
    if isinstance(actual, dict):
        require(
            isinstance(saved, dict) and saved.keys() == actual.keys(),
            "Inconsistent report fields",
        )
        for k, q in actual.items():
            verify(saved[k], q)
    elif isinstance(actual, list):
        require(
            isinstance(saved, list) and len(saved) == len(actual),
            "Incorrect number of results",
        )
        for a, b in zip(saved, actual, strict=True):
            verify(a, b)
    elif isinstance(actual, float):
        require(
            type(saved) in (int, float) and abs(saved - actual) <= 1.0e-5,
            "Scores differ",
        )
    else:
        require(
            type(saved) is type(actual) and saved == actual,
            "Different point, tick or condition",
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="A world or a saved private comparison")
    p.add_argument(
        "capture", nargs="?", type=Path, help="New metric follow-up for a world"
    )
    p.add_argument("--out", type=Path, help="New private comparison with recording")
    p.add_argument(
        "--replay", type=Path, help="New 3D world using measured boundary and recording"
    )
    args = p.parse_args()
    d = json.loads(args.input.read_bytes())
    if d.get("format") == FORMAT:
        if args.capture:
            p.error("A saved comparison includes the repeat already")
        packet, replayed = compare(d["program"], d["capture"])
        verify(d["report"], packet["report"])
    else:
        if not args.capture:
            p.error("Provide the paired capture")
        packet, replayed = compare(d, json.loads(args.capture.read_bytes()))
    targets = [q.resolve() for q in [args.out, args.replay] if q]
    if len(set(targets)) != len(targets) or any(q.exists() for q in targets):
        p.error("Choose separate, unused output names")
    for path, value in [(args.out, packet), (args.replay, replayed)]:
        if path:
            with path.open("x") as stream:
                json.dump(value, stream, allow_nan=False, separators=(",", ":"))
    print(json.dumps(packet["report"], allow_nan=False, indent=2))
    print(
        "Retrospective comparison. Check identity, units, alignment and synchronization separately."
    )


if __name__ == "__main__":
    main()
