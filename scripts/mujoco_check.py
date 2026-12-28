"""Optional external simulator consistency check. No fit uses this trajectory."""

import argparse
import json
from pathlib import Path

import numpy as np

from forge.endpoint_lab import boundary
from forge.world import Model, Trial, solve


def verify(world, csv, member=0):
    a = np.loadtxt(csv, delimiter=",", skiprows=1)
    d = json.loads(world.read_text())
    t = boundary(Trial.parse(d["trial"]), d["world"]["members"][member])
    y = a[:, 1:].reshape(-1, t.start.shape[1], 3)
    m = Model.parse(d["world"]["members"][member]["model"])
    z = solve(m, t)[0]
    if y.shape != z.shape or not np.isfinite(y).all():
        raise ValueError("Incomplete external motion")
    np.testing.assert_allclose(a[:, 0], np.arange(len(a)) * t.dt, rtol=0, atol=1.0e-9)
    np.testing.assert_allclose(y[:2], t.start, rtol=0, atol=1.0e-9)
    np.testing.assert_allclose(y[:, t.fixed], z[:, t.fixed], rtol=0, atol=1.0e-9)
    return {
        "frames": len(y),
        "points": y.shape[1],
        "member": member,
        "mean_free_difference_mm": float(
            np.mean(np.linalg.norm(y[:, t.free] - z[:, t.free], axis=-1)) * 1000
        ),
        "max_grip_difference_m": float(np.abs(y[:, t.fixed] - z[:, t.fixed]).max()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("world", type=Path)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--member", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(verify(args.world, args.csv, args.member), indent=2))
