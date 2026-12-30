"""Safer simulated grip programs and an independent archive of past responses."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks.io import digest, dump, read, save
from experiments import fixture_data as sim
from experiments.touch import run as paired
from forge.sources import DEFAULT

HOME = DEFAULT / "clearance"
ARCHIVE = HOME / "library"
# Only these ten earlier virtual specimens enter the library.
HISTORY = (409977, 10)
DEV = (371, 1)
KNOWN = ("none", "plane", "ball")
STRESS = "rail"
# All displacements are in mm. P0 and P1 move as one.
TEST_MOVES = (
    ("settle", 0, 0, 0, 0, 0, 0),
    ("compress", 44, 0, -43, -46, 0, -60),
    ("across", 22, -64, -44, -24, -70, -60),
)
OLD = (
    *TEST_MOVES,
    ("keep", 8, 0, -16, -6, 0, -24),
    ("down", 32, 4, -41, -29, 7, -63),
    ("side", 36, 62, -43, -25, 74, -60),
    ("back", 24, -84, -42, -32, -82, -61),
    ("roll", 18, -32, -43, -42, 21, -55),
    ("raise", 22, 32, 24, -9, 41, 29),
)
NEW = (
    *TEST_MOVES,
    ("keep", 12, 4, -15, -9, 5, -28),
    ("down", 28, 3, -44, -33, -3, -66),
    ("side", 37, 78, -38, -27, 71, -68),
    ("back", 20, -71, -42, -39, -84, -54),
    ("roll", 24, -50, -40, -38, 36, -66),
    ("raise", 20, 38, 31, -15, 44, 26),
)
HOLD = 20


def margin(t):
    """Conservative swept plane clearance of the two end links.

    The half cosine never overshoots. Lower bound with plane at 162 mm,
    6 mm cable radius and 5 mm tracking slack. Adjacent links rotate freely.
    All other fixtures lie far enough inside the span to use an x screen.
    """
    x = t.start[1] * 1000
    u = t.driver[:, [1, 12], 1:] * 1000
    spans = np.linalg.norm(x[[1, 12]] - x[[2, 11]], axis=1)
    gap_z = (u[:, :, 2].min(0) - 162.0 - spans - 6.0 - 5.0).min()
    # Lower bounds from the independent minima of horizontal and
    # vertical separation. The rail axis is at most 138 mm high.
    lateral = np.abs(u[:, :, 0]).min(0)
    rail = (
        np.hypot(
            np.maximum(lateral - 120.0, 0.0), np.maximum(u[:, :, 2].min(0) - 138.0, 0.0)
        )
        - 37.0
    )
    sphere = lateral - 9.0 - 55.0
    gap_x = (np.minimum(rail, sphere) - spans - 6.0 - 5.0).min()
    if not (np.all(u[:, 0, 0] < 0.0) and np.all(u[:, 1, 0] > 0.0)):
        raise ValueError("Crossed end regions")
    return float(min(gap_z, gap_x))


def trials(spec, program):
    data = [sim.action(spec, m) for m in program]
    if min(map(margin, data)) <= 0:
        raise ValueError("End-link clearance screen failed")
    return data


def identity():
    return {
        "programs": digest(Path(__file__)),
        "reference": digest(paired.DRIVEN),
        "old_lock": digest(paired.LOCK),
    }


def simulate(args):
    spec, h, base, old, stamp = args
    dir = base / f"{spec.idx:03d}" / h
    receipt = dir / "receipt.json"
    file = dir / "motion.npz"
    if receipt.is_file():
        r = read(receipt)
        if (
            r["stamp"] != stamp
            or r["spec"] != spec.design()
            or r["motion"] != digest(file)
            or r["surface"] != h
            or r["old"] != old
        ):
            raise ValueError("Reference changed")
        return spec.idx, h, digest(receipt)
    commands = OLD if old else NEW
    start = paired.clock()
    data = trials(spec, commands)
    x, f, e, version = sim.generate(spec, h, dir, commands, HOLD, paired.DRIVEN)
    if version.split()[:3] != ["MuJoCo", "3.1.6", "driven"] or np.min(f) < 0:
        raise ValueError("Invalid instrument")
    residual = max(abs(float(v)) for v in version.split()[-2:])
    if not np.isfinite(residual):
        raise ValueError("Nonfinite residual")
    info = diagnostics(spec, h, x, f, e, residual)
    info["clearance_mm"] = min(map(margin, data))
    arrays = {"xyz": x, "force": f, "tracking": e}
    if file.exists():
        with np.load(file, allow_pickle=False) as r:
            for name, value in arrays.items():
                np.testing.assert_array_equal(r[name], value)
    else:
        save(file, **arrays)
    dump(
        receipt,
        {
            "stamp": stamp,
            "spec": spec.design(),
            "surface": h,
            "old": old,
            "quality": info,
            "motion": digest(file),
            "cost": paired.cost(start),
        },
    )
    return spec.idx, h, digest(receipt)


def diagnostics(spec, h, x, f, e, residual):
    # Exact min distance between line segment and point for the sphere.
    # For a finite x rail also test the two ends and the infinite axis.
    depths = np.zeros(f.shape)
    if h == "plane":
        depths = spec.height + spec.radius - x[..., 2].min(-1)
    if h in ("ball", "rail"):
        if h == "ball":
            centers = np.array([spec.center])
            radius = spec.radius + spec.ball
        else:
            centers = np.array(
                [[a, -0.044, spec.height - 0.024] for a in (-0.12, 0.12)]
            )
            radius = spec.radius + 0.037
        d = np.diff(x, axis=2)
        denom = (d * d).sum(-1)
        if h == "rail":
            z = x[:, :, :-1] - centers[0]
            s = d[..., 1:]
            v = np.clip(
                -(z[..., 1:] * s).sum(-1) / np.maximum(1.0e-24, (s * s).sum(-1)), 0, 1
            )
            r = z + v[..., None] * d
            r[..., 0] -= np.clip(r[..., 0], 0, 0.24)
            depths = np.maximum(depths, radius - np.linalg.norm(r, axis=-1).min(-1))
        for c in centers:
            z = x[:, :, :-1] - c
            v = np.clip(-(z * d).sum(-1) / denom, 0, 1)
            depths = np.maximum(
                depths, radius - np.linalg.norm(z + v[..., None] * d, axis=-1).min(-1)
            )
    return {
        "peak_N": float(f.max()),
        "tracking_mm": float(e.max() * 1000),
        "accel_m_s2": residual,
        "depth_mm": float(1000 * max(0, depths.max())),
    }


def generate(base, seed, old, surfaces, stamp, jobs):
    specs = list(sim.specimens(*seed))
    jobspec = [(s, h, base, old, stamp) for s in specs for h in surfaces]
    rows = {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for j, h, d in pool.map(simulate, jobspec):
            rows[f"{j:03d}/{h}"] = d
            print("Generated", j, h, flush=True)
    marker = base / "references.json"
    if marker.exists():
        if rows != read(marker):
            raise ValueError("Reference mismatch")
    else:
        dump(marker, rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("calibration", "practice"))
    p.add_argument("--jobs", type=int, choices=(1, 2, 3), default=1)
    a = p.parse_args()
    if paired.fingerprints() != read(paired.LOCK):
        raise ValueError("Simulation source changed")
    if a.stage == "calibration":
        generate(ARCHIVE, HISTORY, True, KNOWN, identity(), a.jobs)
    else:
        generate(HOME / "practice", DEV, False, (*KNOWN, STRESS), identity(), a.jobs)


if __name__ == "__main__":
    main()
