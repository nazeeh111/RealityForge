"""Train the cross-study predictor on two previously used development objects."""

import hashlib
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks.io import digest, dump, read
from benchmarks.split import partition
from forge.balance import shape
from forge.endpoint import MENUS, Time, normal_equations, train
from forge.sources import DEFAULT, REVS, acquire
from forge.world import Trial


def adapted(y):
    # 100 Hz to nominal 30 Hz. Left samples avoid endpoint lookahead.
    x = y[np.arange(150) * 10 // 3].copy()
    n = x.shape[1]
    return Trial.measured([list(range(n))], [0, n - 1], x, 1.0 / 30), x


def prepare(source):
    t, y = adapted(source.read())
    return normal_equations(t, shape(t), y)


def check_training(spec):
    # Development artifact signature. Small least-squares roundoff is irrelevant.
    c = spec["coef"]
    values = np.asarray([x for key in sorted(c) for x in c[key]])
    rounded = np.rint(values * 1.0e5).astype("<i8")
    if (
        not np.isfinite(values).all()
        or hashlib.sha256(rounded.tobytes()).hexdigest()
        != "2a4f48cd5005fdf11ad4d38f282e1e95df59da9e1ec10ed169c50714957a624f"
    ):
        raise ValueError(
            "Unexpected transfer fit. Compare inputs and numerical libraries."
        )
    if set(c) != {
        "delay",
        *(n + "_" + a for n in MENUS for a in ("transfer", "direct")),
    }:
        raise ValueError("Unexpected predictor roster")


def fit(path, data=DEFAULT, jobs=1):
    acquire(data, ("DEFORM",))
    sources = [
        source for name in ("DLO1", "DLO4") for source in partition(name, data)[0]
    ]
    receipt = [{"path": s.label, "sha256": s.digest()} for s in sources]
    if path.exists():
        old = read(path)
        if old.get("sources") != receipt or old.get("rev") != REVS["DEFORM"]:
            raise ValueError("Existing training inputs are different")
        check_training(old)
        print("Reusing trained heads", digest(path))
        return
    tm = Time()
    if jobs == 1:
        outputs = list(map(prepare, sources))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            outputs = list(pool.map(prepare, sources))
    tm.add("pooled_examples_parent")
    equations, stats = zip(*outputs)
    learned = train(equations)
    tm.add("fit")
    spec = {
        "sources": receipt,
        "rev": REVS["DEFORM"],
        "coef": {k: v.tolist() for k, v in learned.items()},
        "costs": tm.times,
        "per_clip": stats,
    }
    check_training(spec)
    dump(path, spec)
    print(
        "trained",
        len(learned),
        "policies on",
        len(receipt),
        "calibration clips",
        digest(path),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT)
    p.add_argument("--out", type=Path, default=DEFAULT / "markerless/heads.json")
    p.add_argument("--jobs", type=int, choices=range(1, 9), default=1)
    args = p.parse_args()
    fit(args.out, args.data, args.jobs)
