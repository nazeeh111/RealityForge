"""Replay an instrument comparison and export a verified branch to the 3D lab.

The time horizon, initial geometry, sensor limits, objective and model list
remain assumptions. This checks their consequences, not their provenance.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .banks import decide
from .endpoint_lab import boundary
from .world import Model, Trial, solve


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def same(x, y):
    a, b = np.asarray(x, float), np.asarray(y, float)
    require(
        a.shape == b.shape
        and np.all(np.isfinite(a))
        and np.all(np.isfinite(b))
        and np.allclose(a, b, rtol=0, atol=1.0e-5),
        "Replayed values disagree",
    )


def program(t, index):
    data = t["reset"]
    steps = t["steps"]
    dt = t["dt"]
    require(
        type(steps) is int and 3 <= steps <= 20000 and 0.0001 <= dt <= 0.1,
        "Invalid step count",
    )
    require(
        len(data["driver"]) == 2 and len(data["start"]) == 2,
        "Provide only the starting poses",
    )
    same(t["duration"], min((steps - 2) * dt, 1.6))
    require(t["duration"] > 0, "Missing move duration")
    start = np.array(data["start"], float)
    require(start.ndim == 3 and start.shape[1] <= 96, "Bad start")
    driver = np.zeros((steps, start.shape[1], 4))
    driver[:2] = data["driver"]
    active = np.flatnonzero(driver[1, :, 0])
    require(
        np.all(driver[0, :, 0] == driver[1, :, 0]) and len(active) >= 1, "Changed grips"
    )
    driver[2:, active] = driver[1, active]
    grip = t["grip"]
    require(
        grip
        and all(type(i) is int and i in active for i in grip)
        and len(set(grip)) == len(grip),
        "Not a loaded grip",
    )
    delta = np.asarray(t["moves"][index]["delta"], float)
    require(
        delta.shape == (3,) and np.max(abs(delta)) <= 85.0, "Invalid grip displacement"
    )
    alpha = np.minimum(1.0, np.arange(1, steps - 1) * dt / t["duration"])
    driver[2:, grip, 1:] += (
        (0.5 - 0.5 * np.cos(np.pi * alpha))[:, None, None] * delta / 1000
    )
    return Trial(
        data["chains"],
        dt,
        start,
        driver,
        tuple(data["frame"]),
        np.array(data["observed"]),
    )


def models(t, scope):
    w = np.asarray(t["prior"], float)
    members = t["reset"]["members"]
    require(
        1 <= len(members) <= 12
        and w.shape == (len(members),)
        and w.min() >= 0
        and abs(w.sum() - 1.0) <= 1e-7,
        "Invalid prior",
    )
    kinds = [m["surface"] for m in members]
    require(
        kinds == t["supports"]
        and all(k in ("ball", "plane", "none", "both", "user", "model") for k in kinds),
        "Changed supports",
    )
    if scope == "loaded":
        return ["Loaded weights"], w[None]
    require(scope in ("member", "support"), "Unknown grouping")
    labels = (
        kinds if scope == "support" else [f"Model {j + 1}" for j in range(len(members))]
    )
    names = list(dict.fromkeys(name for j, name in enumerate(labels) if w[j] > 0))
    u = w[None] * (np.array(labels)[None] == np.array(names)[:, None])
    return names, u / u.sum(axis=1, keepdims=True)


def replay_all(t):
    """Regenerate both loss terms and every allowed probe from native mechanics."""
    mark = t["mark"]
    require(
        1 <= len(t["moves"]) <= 8 and len(t["queries"]) == 9 * len(t["moves"]),
        "Incomplete alternatives",
    )
    members = t["reset"]["members"]
    ready = [Model.parse(m["model"]) for m in members]
    for i, m in enumerate(t["moves"]):
        u = program(t, i)
        require(type(mark) is int and mark in u.free, "Choose a free point")
        require(len(t["goal"]) == 3, "Need a 3D target")
        same(u.start[1, mark, :2] * 1000, t["goal"][:2])
        final = max(1, int(0.12 / t["dt"] + 0.5))
        runs = [
            solve(model, boundary(u, member), include_generated=True)
            for model, member in zip(ready, members, strict=True)
        ]
        same(
            m["distance"],
            [
                np.linalg.norm(1000 * x[-final:, mark] - t["goal"], axis=1).mean()
                for x, _ in runs
            ],
        )
        same(
            m["contact"],
            [np.any(flags[-final:] & 6, axis=1).mean() for _, flags in runs],
        )
        for k, frac in enumerate((0.36, 0.7, 1.0)):
            frame = min(
                t["steps"] - 1,
                1
                + int(
                    0.5
                    + frac
                    * (
                        min(1.6, (t["steps"] - 2) * t["dt"])
                        / ((t["steps"] - 2) * t["dt"])
                    )
                    * (t["steps"] - 2)
                ),
            )
            for axis in range(3):
                q = t["queries"][9 * i + 3 * k + axis]
                require(
                    (q["move"], q["axis"], q["frame"]) == (i, axis, frame),
                    "Different measurement request",
                )
                same(q["read"], [x[frame, mark, axis] * 1000 for x, _ in runs])


def verify(doc):
    require(doc["format"] == "realityforge.instrument/1", "Unrecognized comparison")
    t, opt = doc["table"], doc["options"]
    heads, w = models(t, opt["scope"])
    require(doc["names"] == heads, "Unexpected grouping")
    same(doc["weights"], w)
    replay_all(t)
    restrict = opt["restrict"]
    require(
        type(restrict) is int and -1 <= restrict < len(t["moves"]), "Unrecognized probe"
    )
    queries = [r for r in t["queries"] if restrict < 0 or r["move"] == restrict]
    require(
        0 <= opt["fee"] <= 1000
        and 0.1 <= opt["width"] <= 1000
        and 0 <= opt["bias"] <= 1000
        and 0 <= opt["price"] <= 1000,
        "Missing instrument settings",
    )
    cost = [
        np.array(x["distance"]) + opt["fee"] * np.array(x["contact"])
        for x in t["moves"]
    ]
    # Use the archived unrounded values for tie-breaking after cross-engine
    # checks. A replayed distance difference near a tie may reorder actions.
    found = decide(
        w,
        cost,
        [q["read"] for q in queries],
        width=opt["width"],
        bias=opt["bias"],
        price=opt["price"],
    )
    p = doc["policy"]
    for key in ("site", "measure", "base", "no", "yes"):
        require(
            p[key] == found[key] and type(p[key]) is type(found[key]), "Policy differs"
        )
    for key in (
        "fixed",
        "best",
        "risk",
        "lower",
        "upper",
        "cut",
        "mix",
        "dual",
        "worst",
    ):
        same(p[key], found[key])
    q = None if p["site"] < 0 else queries[p["site"]]
    require(q == doc["query"], "Changed question")
    a = doc["answer"]
    if a is None:
        return None if p["measure"] else p["base"]
    require(
        p["measure"]
        and a["source"] in ("manual", "example")
        and np.isfinite(a["value"]),
        "Invalid answer",
    )
    if a["source"] == "example":
        same(a["value"], q["read"][next(i for i, v in enumerate(t["prior"]) if v > 0)])
    valid = any(
        v > 0 and abs(r - a["value"]) <= opt["width"] + opt["bias"] + 1.0e-8
        for r, v in zip(q["read"], t["prior"], strict=True)
    )
    move = (p["yes"] if a["value"] > p["cut"] else p["no"]) if valid else None
    require(move == a["move"], "Unexpected reading branch")
    return move


def export(t, index):
    return {
        "format": "realityforge.world/1",
        "units": "m",
        "up": "z",
        "source": {
            "kind": "intervention",
            "note": "Simulated reset. The instrument selects a move only. Prior weights retained.",
        },
        "label": "Checked reset move",
        "trial": program(t, index).to_dict(),
        "world": {
            "family": "support"
            if set(t["supports"]) <= {"plane", "ball", "none", "both"}
            else "mechanics",
            "weights": t["prior"],
            "members": t["reset"]["members"],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    parser.add_argument(
        "--out", type=Path, help="Write an editable world for the chosen move"
    )
    parser.add_argument(
        "--probe", action="store_true", help="Export the test motion instead"
    )
    args = parser.parse_args()
    doc = json.loads(args.comparison.read_text())
    move = verify(doc)
    r = doc["policy"]
    print("Worst expected avoidable costs in mm")
    print(
        "One move", r["fixed"], "Free mixture", r["upper"], "Selected rule", r["risk"]
    )
    if args.probe:
        if not r["measure"]:
            parser.error("This policy skips the reading")
        move = doc["query"]["move"]
    if move is None:
        if args.out:
            parser.error("Check the measurement before exporting a move")
        print("No supported choice yet")
    else:
        print("Test move" if args.probe else "Reset move", move)
        if args.out:
            with args.out.open("x") as stream:
                json.dump(
                    export(doc["table"], move),
                    stream,
                    allow_nan=False,
                    separators=(",", ":"),
                )


if __name__ == "__main__":
    main()
