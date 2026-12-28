"""Audit a static fit under alternative target correspondences after scoring.

Store all witnesses and alternative worlds locally. The public summary
contains diagnostics only. A change of yaw or correspondence changes the
task and cannot improve any original result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from copy import deepcopy
from pathlib import Path

import numpy as np

from benchmarks.io import dump, read
from forge.reach import verify
from forge.sources import DEFAULT, ROOT
from forge.world import Model, Trial, solve


def alternate(d, reverse, rotate):
    if not (reverse or rotate):
        return d
    x = np.asarray(d["trial"]["start"][1])
    y = np.asarray(d["shape_goal"])[:: -1 if reverse else 1]

    def angle(v):
        return math.atan2(v[1], v[0])

    beta = angle(x[-1] - x[0]) - angle(y[-1] - y[0]) if rotate else 0.0
    a, b = math.cos(beta), math.sin(beta)
    z = deepcopy(d)
    z["shape_goal"] = (
        (y - y[0]) @ np.array([[a, b, 0], [-b, a, 0], [0, 0, 1]]) + x[0]
    ).tolist()
    z.pop("shape_search")
    z["label"] = "Alternate registration"
    change = " ".join(
        [
            "Reversed endpoints." if reverse else "Original endpoints.",
            "Aligned horizontal endpoint directions."
            if rotate
            else "Original camera axes.",
        ]
    )
    z["source"]["note"] = (
        change
        + " New hypothetical target. The loaded path still refers to the original task. "
        + z["source"]["note"]
    )
    return z


def load_world(path):
    payload = path.read_bytes()
    return json.loads(payload), hashlib.sha256(payload).hexdigest()


def sensitivity(d):
    """Preserve the selected action under explicit horizontal support hypotheses."""
    from dataclasses import replace

    t = Trial.parse(d["trial"])
    goal = np.asarray(d["shape_goal"])
    rest = np.linalg.norm(np.diff(t.start[1], axis=0), axis=1)
    rows = []
    radius = d["source"]["inferred_radius_mm"] / 1000
    base = float(t.start[1, :, 2].min() - radius)
    # Include an intentionally conflicting plane through the initial tube.
    for label, height in [
        ("off", None),
        ("fitted", 0.0),
        ("tangent", base),
        ("lower", base - 0.02),
    ]:
        z = []
        for member in d["world"]["members"]:
            model = Model.parse(member["model"])
            settings = list(model.settings)
            settings[4] = height if height is not None else -1000
            pred, flags = solve(replace(model, settings=tuple(settings)), t)
            delta = pred[-10:, t.free] - goal[t.free]
            surface = pred[2:, :, 2] - radius
            z.append(
                {
                    "error_mm": float(1000 * np.linalg.norm(delta, axis=-1).mean()),
                    "peak_extension": float(
                        (np.linalg.norm(np.diff(pred, axis=1), axis=2) / rest).max()
                        - 1.0
                    ),
                    "lowest_free_mm": float(1000 * surface[:, t.free].min()),
                    "lowest_driven_mm": float(1000 * surface[:, t.fixed].min()),
                    "free_plane_samples": int(np.count_nonzero(flags[2:, t.free] & 2)),
                    "friction": float(settings[5]),
                }
            )
        rows.append(
            {
                "label": label,
                "height_mm": None if height is None else height * 1000,
                "worst_mm": max(q["error_mm"] for q in z),
                "members": z,
            }
        )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--world", type=Path, default=DEFAULT / "rope-depth/reach.world.json"
    )
    p.add_argument("--out", type=Path, default=DEFAULT / "geometry-limits")
    opt = p.parse_args()
    if not opt.out.resolve().is_relative_to(DEFAULT.resolve()):
        p.error("Keep witnesses and inferred poses local to work/")
    opt.out.mkdir(parents=True, exist_ok=False)
    d, identity = load_world(opt.world)
    r = d["shape_search"]["virtual_radius_m"]
    report = {
        "world_sha256": identity,
        "same_path": sensitivity(d),
        "post_hoc": True,
        "cases": {},
    }
    for name, flip, turn in (
        ("original", False, False),
        ("reverse", True, False),
        ("yaw", False, True),
        ("both", True, True),
    ):
        doc = alternate(d, flip, turn)
        target = opt.out / (name + ".world.json")
        dump(target, doc)
        cases = []
        for i, cap in enumerate(
            [None, 0, 200, 300, 500] if name == "original" else [r * 1000]
        ):
            proof = opt.out / f"{name}-{i}.json"
            subprocess.run(
                [
                    "node",
                    str(ROOT / "scripts/reach.cjs"),
                    str(target),
                    str(proof),
                    *([str(cap)] if cap is not None else []),
                ],
                check=True,
            )
            stats = verify(doc, read(proof))
            if not math.isclose(stats["radius_m"], r if cap is None else cap / 1000):
                raise ValueError("Unexpected displacement cap")
            start = doc["trial"]["start"][1]
            goal = doc["shape_goal"]
            stats["grip_miss_lower_mm"] = 1000 * max(
                0,
                max(
                    math.dist(start[j], goal[j]) - (0 if j < 2 else stats["radius_m"])
                    for j in (0, 1, len(start) - 2, len(start) - 1)
                ),
            )
            cases.append(stats)
        report["cases"][name] = cases
    dump(opt.out / "summary.json", report)


if __name__ == "__main__":
    main()
