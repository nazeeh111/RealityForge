"""Reconstruct a rope from a registered mask and one depth map.

A second static reconstruction may serve as a geometric goal. The search
evaluates simulated moves only. No unobserved trajectory is a label.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from .depth import reconstruct_depth
from .geometry import Law, compile_model, reconstruct
from .lab import single
from .world import Trial, solve

N = 91
DT = 1 / 60
RULES = ("axis", "ray_shift", "surface", "recentered")


def load(folder, scale, up=None, count=19):
    from PIL import Image

    masked = folder / "mask.png"
    if any(
        (folder / name).stat().st_size > 40_000_000
        for name in ("mask.png", "depth.npy", "intrinsics.npy")
    ):
        raise ValueError("Depth or mask file too large")
    with Image.open(masked) as source:
        if (
            source.format != "PNG"
            or source.width * source.height > 4_500_000
            or source.mode not in ("1", "L")
        ):
            raise ValueError("Provide a binary grayscale PNG silhouette")
        m = np.asarray(source)

    def read(name):
        z = np.load(folder / name, allow_pickle=False, mmap_mode="r")
        if not isinstance(z, np.ndarray) or z.size > 4_500_000:
            raise ValueError("Expected one numeric NPY array")
        return z

    return reconstruct_depth(
        read("depth.npy"), read("intrinsics.npy"), m, scale, up, count
    )


def upward(q):
    # A world convention, not verified physical endpoint identity.
    return q[::-1].copy() if q[-1, 2] < q[0, 2] else q.copy()


def trajectory(start, middle, end):
    """Lower pair fixed, upper pair follows two smooth translations."""
    s = np.maximum(0.0, np.arange(N) - 1) / (N - 2)
    a = 0.5 - 0.5 * np.cos(np.pi * np.clip(s / 0.44, 0, 1))
    b = 0.5 - 0.5 * np.cos(np.pi * np.clip((s - 0.44) / 0.38, 0, 1))
    xyz = np.repeat(start[None], N, axis=0)
    xyz[:, -2:] += ((a - b)[:, None] * middle + b[:, None] * end)[:, None]
    n = len(start)
    u = Trial.measured([list(range(n))], [0, 1, n - 2, n - 1], xyz, DT)
    # Only the four imposed positions are supplied to the simulator as
    # anchors. These are virtual pins on inferred geometry, not measured hands.
    visibility = u.driver[:2, :, 0].astype(bool)
    return replace(u, observed=visibility)


def family(t, radius):
    g = reconstruct(t.chains, t.material_frame, [t.start])
    laws = [
        Law(bend=1600.0, drag=2.0, memory=0.8, material="set", contact="socket"),
        Law(bend=16000.0, drag=4.0, memory=0.45, material="set", contact="elastic"),
        Law(bend=7200.0, drag=1.8, material="straight", contact="pivot"),
        Law(bend=440.0, drag=3.0, material="cord", contact="elastic"),
    ]
    models = []
    for law in laws:
        m = compile_model(g, law, t, substeps=4, sweeps=15)
        settings = list(m.settings)
        settings[6] = radius
        models.append((law, replace(m, settings=tuple(settings))))
    return models


def search(x, y, models):
    """A bounded, deterministic full-trajectory comparison of two-waypoint moves."""
    length = float(np.linalg.norm(np.diff(x, axis=0), axis=1).sum())
    radius = min(0.15, length * 0.34)
    separation = np.linalg.norm(x[-2] - x[1])
    stretch = max(separation, np.linalg.norm(np.diff(x[1:-1], axis=0), axis=1).sum())

    def limit(v):
        start = x[-2] - x[1]
        # Projection onto a chord-length ball containing the starting point.
        q = v + start
        q *= min(1.0, stretch / max(np.linalg.norm(q), 1.0e-9))
        v = q - start
        return v * min(1.0, radius / max(np.linalg.norm(v), 1.0e-9))

    seen = {}

    def evaluate(a, b):
        a, b = limit(a), limit(b)
        key = tuple(np.round(np.r_[a, b], 8).tolist())
        if key in seen:
            return seen[key]
        t = trajectory(x, a, b)
        costs = []
        for _, m in models:
            z = solve(m, t)[0]
            costs.append(
                float(1000 * np.linalg.norm((z[-10:] - y)[:, t.free], axis=2).mean())
            )
        value = (float(max(costs)), a, b, costs, t)
        seen[key] = value
        return value

    stop = evaluate(np.zeros(3), np.zeros(3))
    v = limit(y[-1] - x[-1])
    direct = evaluate(0.5 * v, v)
    current = min((stop, direct), key=lambda a: a[0])
    for factor in (0.55, 0.275, 0.1375, 0.06875):
        for waypoint in (2, 1):
            a, b = current[1:3]
            options = [current]
            for step in np.r_[np.eye(3), -np.eye(3)] * factor * radius:
                options.append(
                    evaluate(
                        a + step if waypoint == 1 else a,
                        b + step if waypoint == 2 else b,
                    )
                )
            current = min(options, key=lambda a: a[0])

    def summary(p):
        return {
            "max_mm": p[0],
            "member_mm": p[3],
            "middle_m": p[1].tolist(),
            "end_m": p[2].tolist(),
        }

    return current[-1], {
        "actions": len(seen),
        "virtual_radius_m": radius,
        "hold": summary(stop),
        "direct": summary(direct),
        "searched": summary(current),
    }


def physical_checks(t, models, goal, unaligned, start_radius, goal_radius, decision):
    x = t.start[1]
    lengths = np.linalg.norm(np.diff(x, axis=0), axis=1)
    goal_length = np.linalg.norm(np.diff(goal, axis=0), axis=1).sum()
    rows = []
    for (_, m), loss in zip(models, decision["searched"]["member_mm"], strict=True):
        pred, _ = solve(m, t)
        actual = 1000 * np.linalg.norm((pred[-10:] - goal)[:, t.free], axis=2).mean()
        if abs(actual - loss) > 1.0e-8:
            raise ValueError("Final replay differs from selected command")
        stretch = np.linalg.norm(np.diff(pred, axis=1), axis=2) / lengths
        diff = np.linalg.norm(pred[:, t.fixed] - t.driver[:, t.fixed, 1:], axis=2)
        rows.append(
            {
                "worst_grip_error_mm": float(1000 * diff.max()),
                "peak_stretch_fraction": float(stretch.max() - 1.0),
                "peak_compression_fraction": float(1.0 - stretch.min()),
                "lowest_surface_mm": float(1000 * (pred[:, :, 2].min() - start_radius)),
            }
        )
    return {
        "start_clearance_mm": float(1000 * (x[:, 2].min() - start_radius)),
        "goal_before_mm": float(1000 * (unaligned[:, 2].min() - goal_radius)),
        "goal_aligned_mm": float(1000 * (goal[:, 2].min() - goal_radius)),
        "length_gap_mm": float(1000 * (goal_length - lengths.sum())),
        "length_gap_fraction": float(goal_length / lengths.sum() - 1),
        "final_anchor_to_goal_mm": float(
            np.linalg.norm(t.driver[-1, t.fixed, 1:] - goal[t.fixed], axis=1).max()
            * 1000
        ),
        "members": rows,
    }


def scene(shape, goal=None, choice="axis"):
    if choice not in RULES:
        raise ValueError("Select an available geometric hypothesis")
    x = upward(getattr(shape, choice))
    t = trajectory(x, np.zeros(3), np.zeros(3))
    models = family(t, shape.radius)
    y = None
    details = {
        "geometry": choice,
        "radius_mm": shape.radius * 1.0e3,
        "first_pose": shape.report,
    }
    if goal is not None:
        y = upward(getattr(goal, choice))
        if y.shape != x.shape:
            raise ValueError("Use the same landmark count on each reconstruction")
        before = y.copy()
        y += x[0] - y[0]
        t, decision = search(x, y, models)
        decision["checks"] = physical_checks(
            t, models, y, before, shape.radius, goal.radius, decision
        )
        details.update(goal_pose=goal.report, decision=decision)
    source = {
        "kind": "depth",
        "calibration_count": 0,
        "label": "Depth and mask",
        "note": "The entire centerline is inferred. Grip pairs, zero initial velocity and material are assumed. The two starts repeat one pose. No support force, grip action or response was measured.",
        "geometry": choice,
        "orientation": shape.report["orientation"],
        "inferred_radius_mm": shape.radius * 1000.0,
    }
    doc = single("Depth reconstruction", t, models, source)
    if y is not None:
        doc.update(
            label="Reach a reconstructed shape",
            shape_goal=y.tolist(),
            shape_search=decision,
        )
    return doc, details


def write_new(path, d):
    data = json.dumps(d, allow_nan=False, separators=(",", ":"))
    with path.open("x") as f:
        f.write(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "folder", type=Path, help="Folder with depth.npy, intrinsics.npy, mask.png"
    )
    p.add_argument("--target", type=Path)
    p.add_argument(
        "--scale", type=float, required=True, help="Metres per stored depth unit"
    )
    p.add_argument(
        "--up", nargs=3, type=float, help="Optional camera-coordinate up direction"
    )
    p.add_argument("--points", type=int, default=19)
    p.add_argument("--geometry", choices=RULES, default="axis")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    start = process_time(), perf_counter()

    def read(d):
        return load(d, a.scale, a.up, a.points)

    doc, summary = scene(
        read(a.folder), read(a.target) if a.target else None, a.geometry
    )
    write_new(a.out, doc)
    print(json.dumps(summary, indent=2))
    print("CPU and wall seconds", process_time() - start[0], perf_counter() - start[1])


if __name__ == "__main__":
    main()
