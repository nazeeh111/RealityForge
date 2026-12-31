"""Private simulation batches for testing a common sensor zero."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks.io import digest, dump, read, save
from experiments.sides import rig as scene
from experiments.sides import run as previous
from forge.sources import DEFAULT, ROOT

clock = scene.paired.clock
cost = scene.paired.cost
STUDY = DEFAULT / "offset"
HISTORY = scene.HOME / "study/reference"
MODES = scene.HOLDOUT
ALL = (*MODES, "ball")
EXAMPLE = scene.EXAMPLE
OLD = scene.NEW
MOVES = (
    *OLD[:3],
    *scene.pair("reach", (26, -81, -40, -29, -78, -65)),
    *scene.pair("under", (39, -20, -45, -43, -30, -63)),
    *scene.pair("turn", (12, -42, -37, -43, 38, -60)),
)


def simulation_id():
    if previous.freeze() != read(previous.LOCK):
        raise ValueError("Changed apparatus or history")
    return {
        "simulation": scene.config(),
        "file": digest(Path(__file__)),
        "protocol": digest(previous.LOCK),
    }


def generate(task):
    folder, subject, side, commands, owner = task
    key = f"{subject.idx:03d}/{side}"
    home = folder / key
    meta = home / "receipt.json"
    if side in MODES:
        scene.generate(home, subject, commands, side, owner)
    elif side == "ball":
        identity = {
            "owner": owner,
            "specimen": subject.design(),
            "side": side,
            "commands": [list(q) for q in commands],
        }
        file = home / "motion.npz"
        if meta.exists():
            r = read(meta)
            if r["identity"] != identity or digest(file) != r["motion"]:
                raise ValueError("Changed stress simulation")
        else:
            start = clock()
            trials = scene.earlier.trials(subject, commands)
            x, f, err, v = scene.sim.generate(
                subject, side, home, commands, scene.earlier.HOLD, scene.paired.DRIVEN
            )
            if v.split()[:3] != ["MuJoCo", "3.1.6", "driven"] or f.min() < 0:
                raise ValueError("Unexpected stress engine")
            residual = max(abs(float(t)) for t in v.split()[-2:])
            quality = scene.earlier.diagnostics(subject, side, x, f, err, residual)
            quality["clearance_mm"] = min(map(scene.earlier.margin, trials))
            arrays = {"xyz": x, "force": f, "tracking": err}
            if file.exists():
                with np.load(file, allow_pickle=False) as stored:
                    for k, y in arrays.items():
                        np.testing.assert_array_equal(stored[k], y)
            else:
                save(file, **arrays)
            dump(
                meta,
                {
                    "motion": digest(file),
                    "identity": identity,
                    "quality": quality,
                    "cost": cost(start),
                },
            )
    else:
        raise ValueError("Unknown fixture")
    return key, digest(meta)


def batch(folder, subjects, sides, commands, owner, jobs):
    tasks = [(folder, s, h, commands, owner) for s in subjects for h in sides]
    with ProcessPoolExecutor(jobs) as pool:
        scene.group(pool, folder, generate, tasks)


def source():
    if (HISTORY / "complete.json").exists():
        if (
            digest(HISTORY / "complete.json")
            != read(ROOT / "results/sides/receipt.json")["outcomes"]
        ):
            raise ValueError("Use the released earlier run or a fresh archive")
        return HISTORY
    return STUDY / "history"


def history():
    folder = source()
    rows = read(folder / "complete.json")
    expected = {f"{j:03d}/{h}" for j in range(previous.TEST[1]) for h in MODES}
    if set(rows) != expected:
        raise ValueError("Incomplete earlier history")
    for s in scene.sim.specimens(*previous.TEST):
        for h in MODES:
            k = f"{s.idx:03d}/{h}"
            r = scene.completed(folder / k, rows[k])
            key = r["identity"]
            if (
                key["specimen"] != s.design()
                or key["side"] != h
                or key["commands"] != [list(v) for v in OLD]
            ):
                raise ValueError("Wrong archived motion")
            if folder != HISTORY and key["owner"] != simulation_id():
                raise ValueError("Different calibration program")
    return rows


def nominal(t, j):
    """Obtain a numerical object ID only for storage. Infer geometry from starts."""
    from dataclasses import replace

    spec = replace(scene.known_shape(t[0].start), idx=j)
    check_inputs(t, spec)
    return spec


def check_inputs(t, spec):
    for a, b in zip(t, scene.earlier.trials(spec, MOVES), strict=True):
        np.testing.assert_allclose(a.driver, b.driver, rtol=0, atol=1.0e-12)
        np.testing.assert_allclose(a.start, b.start, rtol=0, atol=1.0e-12)
