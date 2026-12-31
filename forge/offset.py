"""Set-valued experiment design for a sensor with a stable unknown zero.

Each reading is one coordinate in mm after a separate reset. The offset
belongs to [-bias,bias]. All other errors, including model and setup
error, must stay within [-width,width] per reading. No statistical model
of those errors is required for the overlap test.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from .instrument import export, models, replay_all, require, same

TOL = 1.0e-8


def limits(width, bias):
    for x in (width, bias):
        require(type(x) in (float, int) and 0 <= x <= 1000, "Use bounds in 0–1000 mm")


def radius(delta, bias, shared=True):
    """Minimum per-reading half-width giving a common possible observation."""
    low, high = np.min(delta, axis=0), np.max(delta, axis=0)
    spread = (high - low) * 0.5 if shared else np.zeros_like(low)
    return 0.5 * np.maximum.reduce([spread, high - 2 * bias, -low - 2 * bias])


def feasible(pred, values, width, bias, *, shared=True):
    """Intersect possible offsets for each physical explanation."""
    limits(width, bias)
    x = np.asarray(pred, float)
    z = np.asarray(values, float)
    require(
        x.ndim == 2
        and 1 <= len(x) <= 2
        and z.shape == (len(x),)
        and np.isfinite(x).all()
        and np.isfinite(z).all(),
        "One or two finite readings required",
    )
    offsets = z[:, None] - x
    lo = np.maximum(-bias, offsets - width)
    hi = np.minimum(bias, offsets + width)
    if not shared:
        return np.flatnonzero((lo <= hi + TOL).all(0))
    return np.flatnonzero(lo.max(0) <= hi.min(0) + TOL)


def design(readings, actions, axes, distances, width, bias, count=2, *, shared=True):
    """Minimize the worst unresolved pairwise discrepancy. Enumerate all choices."""
    limits(width, bias)
    x = np.asarray(readings, float)
    d = np.asarray(distances, float)
    require(
        x.ndim == 2
        and 1 <= len(x) <= 128
        and 2 <= x.shape[1] <= 32
        and np.isfinite(x).all()
        and np.abs(x).max() <= 1e6,
        "Invalid forecast matrix",
    )
    n = x.shape[1]
    require(
        d.shape == (n, n)
        and np.isfinite(d).all()
        and np.allclose(d, d.T, atol=1e-9, rtol=0)
        and np.allclose(d.diagonal(), 0, atol=1e-9, rtol=0)
        and d.min() >= 0
        and d.max() <= 1e6,
        "Expected nonnegative pairwise distances",
    )
    require(
        len(actions) == len(axes) == len(x) and count in (1, 2),
        "Require addresses for every reading",
    )
    ids = list(combinations(range(n), 2))
    a, b = np.array(ids).T
    dist = d[a, b]
    delta = x[:, a] - x[:, b]
    winner = None
    best = None
    queries = (
        [(i,) for i in range(len(x))]
        if count == 1
        else [
            (i, j)
            for i, j in combinations(range(len(x)), 2)
            if actions[i] != actions[j] and axes[i] == axes[j]
        ]
    )
    for choice in queries:
        gap = delta[list(choice)]
        r = radius(gap, bias, shared)
        unclear = 2 * r <= 2 * width + TOL
        left = np.where(unclear, dist, 0.0)
        # The final tie is the original question order. Radius = 0
        # includes a collision even at exact readout precision.
        diameter = float(left.max())
        key = tuple(
            round(float(v), 7) for v in (diameter, left.sum(), -r.min(), -r.sum())
        )
        if best is not None and key >= best:
            continue
        best = key
        witness = None
        if diameter > 0:
            j = int(left.argmax())
            pair = list(ids[j])
            u, v = gap[:, j].min(), gap[:, j].max()
            db = float(np.clip((u + v) * 0.5, -2 * bias, 2 * bias))
            read = x[list(choice)][:, pair].mean(1)
            witness = {"pair": pair, "values": read.tolist()}
            if shared:
                witness["offsets"] = [-db * 0.5, db * 0.5]
        winner = {
            "indices": list(choice),
            "before": float(dist.max()),
            "diameter": diameter,
            "remaining": int(unclear.sum()),
            "pairs": len(ids),
            "radius": float(r.min()),
            "witness": witness,
        }
    require(winner is not None, "Use two distinct moves and one common axis")
    return winner


def decision(costs, ids):
    """A deterministic minimax action among surviving models."""
    if not ids:
        return None
    c = np.asarray(costs, float)[:, ids]
    worst = (c - c.min(0)).max(1)
    i = int(worst.round(7).argmin())
    return {"move": i, "regret": float(worst[i])}


def solve(table, width, bias, fee, values=None):
    """Recreate the editor's design from its mechanical comparison table."""
    limits(width, bias)
    require(type(fee) in (float, int) and 0 <= fee <= 1000, "Invalid contact price")
    _, w = models(table, "loaded")
    keep = np.flatnonzero(w[0] > 0)
    require(len(keep) >= 2, "At least two active physical explanations required")
    costs = np.stack(
        [
            np.asarray(m["distance"], float) + fee * np.asarray(m["contact"], float)
            for m in table["moves"]
        ]
    )
    r = (costs - costs.min(0))[:, keep]
    dist = np.abs(r[:, :, None] - r[:, None, :]).max(0)
    qs = table["queries"]
    x = np.array([q["read"] for q in qs], float)[:, keep]
    actions = [q["move"] for q in qs]
    axes = [q["axis"] for q in qs]
    best = [design(x, actions, axes, dist, width, bias, c) for c in (1, 2)]
    remaining = keep.tolist()
    if values is not None:
        require(
            type(values) is list
            and len(values) == 2
            and all(type(v) in (int, float) and abs(v) <= 1e6 for v in values),
            "Invalid paired reading",
        )
        possible = feasible(x[best[1]["indices"]], values, width, bias)
        remaining = keep[possible].tolist()
    return {
        "active": keep.tolist(),
        "single": best[0],
        "pair": best[1],
        "retained": remaining,
        "choice": decision(costs, remaining),
    }


def match(saved, fresh):
    if isinstance(fresh, dict):
        require(isinstance(saved, dict) and set(saved) == set(fresh), "Fields differ")
        for k, u in fresh.items():
            match(saved[k], u)
    elif isinstance(fresh, list):
        require(
            isinstance(saved, list) and len(saved) == len(fresh), "Wrong list length"
        )
        for x, y in zip(saved, fresh, strict=True):
            match(x, y)
    elif isinstance(fresh, float):
        require(type(saved) in (int, float), "Expected a number")
        same(saved, fresh)
    else:
        require(
            type(saved) is type(fresh) and saved == fresh,
            "Different selected model or question",
        )


def verify(doc):
    require(doc["format"] == "realityforge.offset/1", "Unknown comparison")
    t = doc["table"]
    replay_all(t)
    a = doc["answer"]
    if a is not None:
        require(a["source"] in ("manual", "example"), "Specify the reading source")
    fresh = solve(t, **doc["options"], values=None if a is None else a["values"])
    match(doc["result"], fresh)
    if a is not None and a["source"] == "example":
        k = a["model"]
        require(type(k) is int and k in fresh["active"], "Unknown simulated source")
        same(
            a["values"], [t["queries"][j]["read"][k] for j in fresh["pair"]["indices"]]
        )
    return fresh


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("comparison", type=Path)
    p.add_argument("--out", type=Path, help="Write a world for manual review")
    p.add_argument("--motion", choices=("first", "second", "move"), default="move")
    a = p.parse_args()
    doc = json.loads(a.comparison.read_bytes())
    r = verify(doc)
    print(json.dumps(r, indent=2, allow_nan=False))
    print(
        "Conditional on the finite menu, common zero, repeatability and error bounds. No hardware commands."
    )
    if a.out:
        if a.motion == "move":
            if not r["choice"]:
                p.error(
                    "Every active explanation conflicts. Check the setup before proposing another move"
                )
            move = r["choice"]["move"]
        else:
            k = r["pair"]["indices"][int(a.motion == "second")]
            move = doc["table"]["queries"][k]["move"]
        world = export(doc["table"], move)
        world["source"]["note"] = (
            "Proposed reset. Original physical alternatives and weights retained."
        )
        with a.out.open("x") as f:
            json.dump(world, f, separators=(",", ":"), allow_nan=False)


if __name__ == "__main__":
    main()
