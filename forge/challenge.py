"""Check two components of displacement against a whole menu and a surveyed plane.

No search over plane height is performed. Only a separate, user-supplied
hypothesis or the explicitly simulated example can extend the menu.
"""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from .endpoint_lab import boundary
from .instrument import export, models, program, replay_all, require
from .offset import match
from .world import Model, solve


def consistent(predictions, delta, tolerance):
    """Each component is a change from the second initial pose, in mm."""
    q = np.asarray(predictions, float)
    z = np.asarray(delta, float)
    require(
        q.ndim == 2
        and q.shape[1] == 2
        and len(q) > 0
        and z.shape == (2,)
        and np.isfinite(z).all()
        and np.isfinite(q).all()
        and np.abs(z).max() <= 1.0e6
        and type(tolerance) in (int, float)
        and 0 <= tolerance <= 1000,
        "Use two changes in millimetres and a tolerance from 0 to 1,000 mm",
    )
    err = np.max(np.abs(q - z), axis=1)
    return {
        "gap": err.tolist(),
        "keep": np.flatnonzero(err <= tolerance + 1.0e-8).tolist(),
    }


def candidate(t, member, level):
    """A horizontal plane can only raise a pre-existing floor."""
    c = deepcopy(member)
    x = c["model"]
    frame = boundary(t, c)
    radius = x["settings"][6]
    low = min(
        t.start[..., 2].min(), frame.driver[:, :, 3][frame.driver[:, :, 0] > 0].min()
    )
    if x.get("latent") is not None:
        low = min(low, np.asarray(x["latent"])[..., 2].min())
    limit = float((low - radius) * 1000.0)
    if level is not None:
        require(
            type(level) in (int, float)
            and abs(level) <= 1.0e5
            and level <= limit + 1.0e-8,
            "The plane interferes with a starting point or an imposed position",
        )
        x["settings"][4] = max(x["settings"][4], level / 1000.0)
        c["surface"] = "both" if x["settings"][7] > 0 else "plane"
    return c, limit


def follow_plan(table, j, result, proposals, tolerance, level):
    """Find a different reset separating original from surviving plane models."""
    old = result["active"]
    passing = result["after"]["keep"] if proposals else []
    if not passing or len(passing) + len(result["before"]["keep"]) > 12:
        return None
    k = table["mark"]
    best = None
    for move in range(len(table["moves"])):
        if move == j:
            continue
        t = program(table, move)
        limit = min(candidate(t, table["reset"]["members"][i], None)[1] for i in old)
        if level > limit + 1.0e-8:
            continue
        tracks = []
        for i in passing:
            member = proposals[i]
            tracks.append(solve(Model.parse(member["model"]), boundary(t, member))[0])
        start = t.start[1, k, 1:]
        for g in range(3):
            q = table["queries"][9 * move + 3 * g + 1 : 9 * move + 3 * g + 3]
            frame = q[0]["frame"]
            if frame < 2:
                continue
            earlier = np.asarray([u["read"] for u in q]).T[old] - 1000 * start
            new = (np.stack([v[frame, k, 1:] for v in tracks]) - start) * 1000
            distances = np.abs(earlier[:, None] - new).max(axis=-1)
            gap = np.inf
            for a, b in np.ndindex(distances.shape):
                d = float(distances[a, b])
                if d < gap - 1.0e-7:
                    pair = [a, b]
                gap = min(gap, d)
            if best is None or gap > best["gap"] + 1.0e-7:
                best = {
                    "move": move,
                    "frame": frame,
                    "gap": gap,
                    "disjoint": gap > 2 * (tolerance + 1.0e-8),
                    "pair": pair,
                    "old": earlier.tolist(),
                    "added": new.tolist(),
                }
    return best


def follow_answer(doc, result, plan):
    answer = doc["follow"]
    require(plan is not None, "No different move is available")
    source = doc["answer"]["source"]
    value = answer["change"]
    require(
        type(value) is list
        and len(value) == 2
        and all(type(v) in (int, float) for v in value),
        "Missing repeat",
    )
    if source == "example":
        match(value, plan["added"][result["after"]["keep"].index(0)])
    old = consistent(plan["old"], value, doc["tolerance"])["keep"]
    added = consistent(plan["added"], value, doc["tolerance"])["keep"]
    original = result["before"]["keep"]
    live = [i for i, a in enumerate(original) if a in old] + [
        len(original) + i for i in added
    ]
    repeat = {
        "source": source,
        "change": value,
        "old": old,
        "added": added,
        "live": live,
    }
    match(answer, repeat)
    return repeat


def verify(doc):
    require(doc["format"] == "realityforge.challenge/1", "Not a support check")
    table = doc["table"]
    replay_all(table)
    _, prior = models(table, "loaded")
    active = np.flatnonzero(prior[0] > 0).tolist()
    j = doc["move"]
    require(type(j) is int and 0 <= j < len(table["moves"]), "Unknown diagnostic")
    t = program(table, j)
    k = table["mark"]
    qs = table["queries"][9 * j + 7 : 9 * j + 9]
    f = qs[0]["frame"]
    first = t.start[1, k, 1:] * 1000
    old = np.array([r["read"] for r in qs]).T[active] - first
    level = doc["plane_mm"]
    members = table["reset"]["members"]
    proposals = []
    changes = []
    limits = []
    track = None
    for i in active:
        c, limit = candidate(t, members[i], level)
        limits.append(limit)
        if level is None:
            continue
        y = solve(Model.parse(c["model"]), boundary(t, c))[0]
        changes.append((y[f, k, 1:] - t.start[1, k, 1:]) * 1000)
        proposals.append(c)
        if track is None:
            track = y
    value = doc["answer"]
    require(
        value["source"] in ("example", "manual")
        and type(value["change"]) is list
        and len(value["change"]) == 2
        and all(type(v) in (int, float) for v in value["change"]),
        "Missing source or displacement",
    )
    change = value["change"]
    if value["source"] == "example":
        require(
            level is not None and level == np.floor(min(limits) - 2),
            "Different simulated plane",
        )
        match(change, changes[0].tolist())
    before = consistent(old, change, doc["tolerance"])
    after = None if level is None else consistent(changes, change, doc["tolerance"])
    unchanged = (
        []
        if level is None
        else [
            z
            for z, i in enumerate(active)
            if members[i]["model"]["settings"][4] * 1000 >= level - 1e-8
        ]
    )
    if after:
        require(
            value["source"] != "example" or 0 not in unchanged,
            "Example plane already present",
        )
        after["keep"] = [z for z in after["keep"] if z not in unchanged]
    result = {
        "unchanged": unchanged,
        "active": active,
        "before": before,
        "after": after,
        "frame": f,
        "upper": min(limits),
    }
    match(doc["result"], result)
    kept = [(members[active[i]], float(prior[0, active[i]])) for i in before["keep"]]
    if after:
        kept.extend((proposals[i], float(prior[0, active[i]])) for i in after["keep"])
    plan = follow_plan(table, j, result, proposals, doc["tolerance"], level)
    match(doc["next"], plan)
    # A different reading cannot resurrect an already rejected explanation.
    result["next"] = plan
    if "follow" in doc:
        result["follow"] = follow_answer(doc, result, plan)
        kept = [kept[i] for i in result["follow"]["live"]]
    if not kept or len(kept) > 12:
        return result, None
    world = export(table, j)
    den = sum(w for _, w in kept)
    world["world"] = {
        "family": "support",
        "weights": [w / den for _, w in kept],
        "members": [c for c, _ in kept],
    }
    synthetic = value["source"] == "example"
    world["label"] = (
        "Shelf simulation" if synthetic else "Conditional support hypotheses"
    )
    world["source"] = {
        "kind": "simulation" if synthetic else "intervention",
        "synthetic": synthetic,
        "support_uncertain": len(kept) > 1,
        "note": "Consistent with two changes from one reset, conditional on tolerances. The original fit weights are reused equally across support menus. These are not calibrated probabilities.",
    }
    if "follow" in doc:
        world["source"]["note"] = (
            "Compatible with changes on two different reset movements. The displayed trial is the first movement. Surviving weights are assumptions, not calibrated probabilities."
        )
    if synthetic:
        # Preserve visible imposed data even if a solver refines hidden nodes.
        world["observation"] = track.tolist()
    return result, world


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument(
        "--out", type=Path, help="Write the compatible models for inspection"
    )
    cfg = p.parse_args()
    result, world = verify(json.loads(cfg.file.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
    if cfg.out:
        if world is None:
            p.error("Need 1–12 surviving alternatives to open a 3D comparison")
        with cfg.out.open("x") as f:
            json.dump(world, f, allow_nan=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
