"""Falsification and contact-menu expansion on an already examined stress set.

Every design decision in this file was made after seeing the paired test.
Only the three extra intervention estimates are new. All sources and
outcomes are simulated. A surviving candidate is not a verified fixture.
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from benchmarks.io import digest, read
from experiments.clearance.score import write
from experiments.offset import method, rig, run, score
from forge.sources import DEFAULT
from scripts import support_replay as extra
from scripts.check_board import indexed, require, table

TIMES = (65, 105, 145)
ERROR = np.array(list(product((-2.0, 0.0, 2.0), repeat=4)))
NOISE = ERROR[:, 2:] - ERROR[:, :2]
LIMIT = 10.0
METRICS = score.COLUMNS


def box_lower(actual, candidates):
    """Distance to a coordinate box containing every convex mixture, per marker and tick."""
    low = candidates.min(0)
    high = candidates.max(0)
    return float(np.linalg.norm(actual - np.clip(actual, low, high), axis=-1).mean())


def readings(poses, t):
    x = np.asarray(poses)
    return 1000 * (x[..., 0, t, 6, 1:] - x[..., 0, 1, 6, 1:])


def fits(gaps, axis):
    return (
        np.abs(gaps[None, :, :] + NOISE[:, None, :])[:, :, axis] <= LIMIT + 1e-8
    ).all(-1)


def check_point(k, h, x, old, frame):
    delta = readings(x, frame) - readings(old, frame)
    answers = {"case": k, "side": h, "frame": frame}
    for j, label in enumerate(("y", "z")):
        for i in range(3):
            answers[f"{label}{i}"] = float(delta[i, j])
    for name, axis in (("y", [0]), ("z", [1]), ("both", [0, 1])):
        answers[name + "_reject"] = int((~fits(delta, axis).any(1)).sum())
        answers[name + "_min"] = float(np.abs(delta[:, axis]).max(1).min())
    return answers, delta


def weights(old, new):
    """Count subsets of new proposals. Zero retains the old prediction."""
    fail = ~fits(old, [0, 1]).any(1)
    live = fits(new, [0, 1])
    err = np.abs(new[None] + NOISE[:, None, :]).max(2)
    nearest = err <= err.min(1, keepdims=True) + 1e-8
    subset = live.astype(int) @ [1, 2, 4]
    closest = nearest.astype(int) @ [1, 2, 4]
    policies = {
        "initial": np.zeros(len(NOISE), int),
        "center": np.where(fail, 2, 0),
        "closest": np.where(fail, closest, 0),
        "survivors": np.where(fail, subset, 0),
    }
    return {key: np.bincount(v, minlength=8) for key, v in policies.items()}


def subset_examples(path, k):
    states = [method.extract(path / str(v) / k / "ball") for v in extra.SHIFTS]
    x = np.stack([v[0] for v in states])
    f = np.stack([v[1] for v in states])
    return x, method.Forecast(
        "spheres", method.scalars(x), 1000 * x[:, 3:, 2:, 2:12], f[:, 3:, 2:], {}
    )


def conduct(root, source, dest):
    origin = root / "results"
    keys = run.verify(root, False)
    run.verify_sim(root, False, True)
    receipt = read(origin / "receipt.json")
    require(
        not receipt["dev"]
        and receipt["predictions"] == digest(root / "issued.json")
        and receipt["reference"] == digest(root / "reference/complete.json"),
        "Changed original study",
    )
    proposals = extra.verify(root, source)
    trials = indexed(table(origin / "motion.csv"), "case", "side", "rule")
    stats = []
    for (k, mm), v in proposals.items():
        stats.append({"case": k, "shift": mm, **v["quality"], **v["cost"]})
    start = rig.clock()
    archive = method.train()
    lower, signals, subsets, new_gaps, results = [], [], [], [], []
    for k in keys:
        t = rig.scene.paired.trials(root, k)
        forecasts = list(method.produce(t, root / "nominal" / k, archive))
        require(
            [v.commit() for v in forecasts]
            == read(root / "issued" / (k + ".json"))["models"],
            "Old plan did not reproduce",
        )
        old = np.stack([method.extract(root / "nominal" / k / h)[0] for h in rig.MODES])
        proposed, model = subset_examples(source, k)
        for batch in (old, proposed):
            for v in batch:
                np.testing.assert_allclose(
                    v[:, :2], np.stack([u.start for u in t]), rtol=0, atol=1e-10
                )
        free, _ = method.extract(root / "reference" / k / "absent")
        for h in rig.ALL:
            x, f = method.extract(root / "reference" / k / h)
            for time in TIMES:
                check, gap = check_point(k, h, x, old, time)
                signals.append(check)
            other = readings(x, TIMES[-1]) - readings(proposed, TIMES[-1])
            new_gaps.append(
                {
                    "case": k,
                    "side": h,
                    **{
                        axis + str(j): float(other[j, i])
                        for j in range(3)
                        for i, axis in enumerate(("y", "z"))
                    },
                }
            )
            if h == "ball":
                ids = forecasts[0].plans["joint"]["indices"]
                change = method.scalars(x)[ids] - method.scalars(free)[ids]
                diff = 1000 * np.linalg.norm(
                    x[3:, 2:, 2:12] - free[3:, 2:, 2:12], axis=-1
                )
                measured = 1000 * x[3:, 2:, 2:12]
                rows = np.concatenate([v.target for v in forecasts])
                lower.append(
                    {
                        "case": k,
                        "gap0": float(change[0]),
                        "gap1": float(change[1]),
                        "trajectory_mm": float(diff.mean()),
                        "max_mm": float(diff.max()),
                        "event_rate": float(f[3:, 2:].mean()),
                        "box_mm": box_lower(measured, forecasts[0].target),
                        "all_box_mm": box_lower(measured, rows),
                    }
                )
            base = trials[k, h, "mechanics_joint"]
            initial = np.array([float(base[col]) for col in METRICS])
            later = score.losses(model, x, f)
            actions = np.vstack((initial, later))
            for j, row in enumerate(later):
                subsets.append(
                    {
                        "case": k,
                        "side": h,
                        "mask": j + 1,
                        **dict(zip(METRICS, row.tolist(), strict=True)),
                    }
                )
            for r, counts in weights(gap, other).items():
                scores = counts @ actions / len(NOISE)
                results.append(
                    {
                        "case": k,
                        "side": h,
                        "rule": r,
                        **{f"count{i}": int(m) for i, m in enumerate(counts)},
                        **dict(zip(METRICS, scores.tolist(), strict=True)),
                    }
                )
        print("Reconstructed and compared", k, flush=True)
    write(
        dest,
        {
            "ambiguity.csv": lower,
            "checks.csv": signals,
            "shifts.csv": new_gaps,
            "subsets.csv": subsets,
            "updates.csv": results,
            "quality.csv": stats,
            "receipt.json": {
                "scope": "post hoc simulated stress",
                "source": digest(origin / "receipt.json"),
                "method": digest(Path(__file__)),
                "new_models": digest(Path(extra.__file__)),
                "proposals": [
                    digest(source / str(v) / "complete.json") for v in extra.SHIFTS
                ],
                "cost": rig.cost(start),
            },
        },
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", type=Path, default=extra.ROOT)
    cli.add_argument("--source", type=Path, default=extra.DEST)
    cli.add_argument("--out", type=Path, default=DEFAULT / "support-audit")
    a = cli.parse_args()
    if a.out.exists() or not a.out.resolve().is_relative_to(DEFAULT.resolve()):
        cli.error("Use a new folder in work/")
    conduct(a.study, a.source, a.out)


if __name__ == "__main__":
    main()
