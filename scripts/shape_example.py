"""Generate both inputs to the public shape lab from analytic depth rays."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from forge.depth import first_depth, rays, reconstruct_depth
from forge.depth_lab import scene, write_new


def synthesize(goal):
    # The axis is used only in this synthetic camera. Recovery receives
    # the first visible depth, the binary mask and the intrinsics.
    k = np.array([[350, 0, 159.5], [0, 350, 119.5], [0, 0, 1]])
    v, u = np.indices((240, 320))
    s = np.linspace(0, 1, 45)
    x = 0.36 * (s - 0.5)
    y = 0.031 * np.sin(2 * np.pi * s)
    z = 0.76 - 0.06 * s
    if goal:
        x -= 0.029 * s
        y += 0.070 * s**2
        z += 0.066 * np.sin(np.pi * s) + 0.025 * s
    path = np.column_stack([x, y, z])
    camera = rays(v.ravel(), u.ravel(), k)
    front = first_depth(camera, path, 0.009).reshape(v.shape)
    mask = np.isfinite(front)
    rng = np.random.default_rng(7109 + int(goal))
    depth = np.where(mask, front + rng.normal(0, 0.0005, v.shape), 1.1)
    return reconstruct_depth(depth, k, mask, 1.0)


def example():
    doc, _ = scene(synthesize(False), synthesize(True))
    doc["source"].update(
        synthetic=True,
        label="Synthetic depth",
        note=(
            "Two generated depth images of a circular tube. "
            "Both centerlines are inferred. No measured motion. The assumed "
            "grip pairs, zero initial speed and four models are illustrative."
        ),
    )
    return doc


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    write_new(args.out, example())
