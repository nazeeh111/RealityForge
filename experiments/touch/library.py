"""Rerun only previous training inputs under the new grip convention."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks.io import digest, dump, read, save
from forge.sources import DEFAULT, ROOT

from .. import fixture_data as fd
from .. import fixture_run as old

NAME = "touch-calibration"
EXE = ROOT / "build/driven"


def location(base, i, h):
    return base.parent / NAME / f"{i:03d}" / h


def identity(spec, h):
    return {
        "spec": spec.design(),
        "support": h,
        "driver": digest(EXE),
        "earlier": digest(old.LOCK),
        "source": digest(Path(__file__)),
    }


def verify(base, spec, h):
    dest = location(base, spec.idx, h)
    r = read(dest / "receipt.json")
    if (
        r["source"] != identity(spec, h)
        or r["digest"] != digest(dest / "motion.npz")
        or not 0 <= r["residual"] <= 0.01
        or not 0 <= r["tip_mm"] <= 5
    ):
        raise ValueError("Different or invalid driven calibration")
    return r


def prepare(item):
    base, spec, h = item
    dest = location(base, spec.idx, h)
    receipt = dest / "receipt.json"
    path = dest / "motion.npz"
    if not receipt.exists():
        import resource
        import time

        def timing():
            c = resource.getrusage(resource.RUSAGE_CHILDREN)
            return np.array(
                [time.process_time(), c.ru_utime + c.ru_stime, time.perf_counter()]
            )

        start = timing()
        x, f, e, v = fd.generate(spec, h, dest, executable=EXE)
        t = v.split()
        if t[:3] != ["MuJoCo", "3.1.6", "driven"] or len(t) != 5 or min(f.ravel()) < 0:
            raise ValueError("Invalid calibration instrument")
        peak = max(map(float, t[3:]))
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                np.testing.assert_array_equal(z["xyz"], x)
                np.testing.assert_array_equal(z["force"], f)
        else:
            save(path, xyz=x, force=f)
        cost = dict(
            zip(
                ("cpu_s", "child_s", "wall_s"), (timing() - start).tolist(), strict=True
            )
        )
        dump(
            receipt,
            {
                "source": identity(spec, h),
                "digest": digest(path),
                "cost": cost,
                "residual": peak,
                "tip_mm": float(1000 * e.max()),
            },
        )
    r = verify(base, spec, h)
    return spec.idx, h, r["digest"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, default=DEFAULT / "fixture")
    cli.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    args = cli.parse_args()
    if not args.base.resolve().parent.is_relative_to(DEFAULT.resolve()):
        cli.error("Keep the reference bank inside work/")
    if old.freeze() != read(old.LOCK):
        raise ValueError("Build the pinned earlier fixture experiment first")
    jobs = [
        (args.base, s, h)
        for s in fd.specimens(*old.TEST)
        for h in ("none", "plane", "ball")
    ]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i, h, z in pool.map(prepare, jobs):
            print("Verified training case", i, h, z[:12], flush=True)


if __name__ == "__main__":
    main()
