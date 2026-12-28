"""Rank hypotheses for a tracker that lists one unattached interior point.

This limited repair cannot infer a branch, change which leaves are driven,
or resolve an occlusion. Always retain the original connectivity.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def insertions(start, edges):
    x = np.asarray(start, float)
    e = np.asarray(edges)
    if (
        x.ndim != 3
        or x.shape[0] != 2
        or x.shape[2] != 3
        or not np.isfinite(x).all()
        or not 4 <= x.shape[1] <= 96
    ):
        raise ValueError("Use two complete 3-D poses of 4–96 points")
    n = x.shape[1]
    if (
        e.shape != (n - 2, 2)
        or e.dtype.kind not in "iu"
        or np.min(e) < 0
        or np.max(e) >= n
    ):
        raise ValueError("Expected integer pairs connecting all but one point")
    adjacent = [set() for _ in range(n)]
    for i, j in e.tolist():
        if i == j or j in adjacent[i]:
            raise ValueError("Self-loop or repeated span")
        adjacent[i].add(j)
        adjacent[j].add(i)
    missing = [i for i, z in enumerate(adjacent) if not z]
    if len(missing) != 1:
        raise ValueError("Expected a single disconnected point")
    seen = set()
    todo = [int(e[0, 0])]
    while todo:
        i = todo.pop()
        seen.add(i)
        todo.extend(adjacent[i] - seen)
    if len(seen) != n - 1:
        raise ValueError("More than one component in the remaining tree")
    j = missing[0]
    l = x[:, e[:, 0]]
    v = x[:, e[:, 1]] - l
    w = x[:, j : j + 1] - l
    r = (v * v).sum(-1)
    if np.min(r) < 1.0e-12:
        raise ValueError("Collapsed candidate span")
    u = np.clip((w * v).sum(-1) / r, 0.0, 1.0)
    score = np.linalg.norm(w - v * u[..., None], axis=-1).mean(0) * 1000.0
    ranked = []
    raw = e.tolist()
    for k in np.argsort(score, kind="stable").tolist():
        a, b = raw[k]
        ranked.append(
            {
                "span": [a, b],
                "offset_mm": float(score[k]),
                "fraction": u[:, k].tolist(),
                "edges": raw[:k] + [[a, j], [j, b]] + raw[k + 1 :],
            }
        )
    # Distance to a segment changes by at most 2 epsilon if every
    # endpoint and the query point moves by at most epsilon.
    radius = (ranked[1]["offset_mm"] - ranked[0]["offset_mm"]) / 4.0
    return {"point": j, "ranking_radius_mm": radius, "alternatives": ranked}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "graph", type=Path, help="JSON with start and edges arrays in metres"
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    d = json.loads(args.graph.read_text())
    if d.get("units") != "m":
        p.error("Expected units=m")
    q = insertions(d["start"], d["edges"])
    with args.out.open("x") as stream:
        json.dump(q, stream, allow_nan=False, indent=2)
    print("Insertion hypotheses only. Verify identity before using them.")
