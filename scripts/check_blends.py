"""Recompute hindsight bounds and optional per-point supporting projections."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from benchmarks.io import digest, read
from experiments.expansion import lab, method, run
from experiments.offset import method as archive
from forge import hull
from forge.sources import ROOT
from scripts import trace_bounds
from scripts.check_board import indexed, match, require, table

BASE = ROOT / "results/exploratory/blends"
PRIMARY = ROOT / "results/expansion"
SIDES = ("minus", "plus", "absent", "ball")
LIB = {
    "material": [0, 1, 2, 3, 4, 5],
    "original": [0, 1, 2, 3, 4, 5, 9, 10, 11],
    "expanded": list(range(12)),
}
MOVES = ("veer", "reverse", "sink", "carry", "cross", "return")
KEYS = [f"{j:03d}" for j in range(24)]


def vector(r, key, n):
    a = np.asarray([float(r[key + str(i)]) for i in range(n)])
    require(
        np.isfinite(a).all() and all(not r[key + str(i)] for i in range(n, 12)),
        "Incomplete weights",
    )
    if key != "projection":
        require(np.min(a) >= 0 and abs(a.sum() - 1) <= 1.0e-10, "Not a convex mixture")
    return a


def validate(path, primary):
    proof = read(path / "receipt.json")
    require(
        proof["study"] == digest(primary / "receipt.json")
        and proof["program"] == digest(Path(trace_bounds.__file__))
        and proof["method"] == digest(Path(hull.__file__))
        and proof["bounds"] == digest(path / "bounds.csv"),
        "Study or method changed",
    )
    require(
        all(
            np.isfinite(proof["cost"][k]) and proof["cost"][k] >= 0
            for k in ["cpu_s", "child_s", "wall_s"]
        ),
        "Bad cost",
    )
    records = indexed(table(path / "bounds.csv"), "case", "side", "library", "move")
    require(
        set(records) == set(product(KEYS, SIDES, LIB, (*MOVES, "joint"))),
        "Incomplete mixtures",
    )
    for (_, _, name, _), r in records.items():
        n = len(LIB[name])
        weights = vector(r, "weight", n)
        vector(r, "witness", n)
        projection = vector(r, "projection", n)
        lo, hi = float(r["lower"]), float(r["upper"])
        match(lo, max(0.0, float(projection.min())))
        require(
            0 <= lo < np.inf
            and 0 <= hi < np.inf
            and lo - 1e-8 <= weights @ projection <= hi + 1e-8,
            "Invalid supporting direction",
        )
    return records


def compare(records, primary):
    values = indexed(table(primary / "motion.csv"), "case", "side", "rule")
    oracle = indexed(table(primary / "checks.csv"), "case", "side")
    samples = np.random.default_rng(229401).multinomial(24, [1 / 24] * 24, 20000) / 24
    summary = {}

    def score(case, h, name, mode, field):
        moves = ("joint",) if mode == "joint" else MOVES
        return np.mean([float(records[case, h, name, m][field]) for m in moves])

    for k, h in product(KEYS, SIDES):
        for name in LIB:
            q = (k, h, name)
            if name != "expanded":
                field = "material_lower" if name == "material" else "all_lower"
                require(
                    float(oracle[k, h][field]) <= score(*q, "one", "upper") + 1e-8,
                    "Pointwise bound exceeds feasible policy",
                )
            require(
                score(*q, "one", "lower") <= score(*q, "joint", "upper") + 1e-8,
                "Hindsight freedom reversed",
            )
        for mode in ["joint", "one"]:
            for left, right in [("material", "original"), ("original", "expanded")]:
                require(
                    score(k, h, left, mode, "upper") + 1e-8
                    >= score(k, h, right, mode, "lower"),
                    "Nested sets reversed",
                )
        for r in (
            "original",
            "updated",
            "interpolate",
            "empirical",
            "revised",
            "sphere_mean",
        ):
            family = (
                "expanded"
                if r in ("revised", "sphere_mean")
                else "original"
                if r == "empirical"
                else "material"
            )
            require(
                score(k, h, family, "joint", "lower")
                <= float(values[k, h, r]["mm"]) + 1e-8,
                "Issued policy below oracle",
            )
    for label, group in [
        ("sphere", ("ball",)),
        ("familiar", SIDES[:3]),
        ("all", SIDES),
    ]:
        own = np.array(
            [
                np.mean([float(values[k, h, "revised"]["mm"]) for h in group])
                for k in KEYS
            ]
        )
        for name, mode in product(LIB, ("joint", "one")):

            def series(field, targets=group, library=name, kind=mode):
                return np.array(
                    [
                        np.mean([score(k, h, library, kind, field) for h in targets])
                        for k in KEYS
                    ]
                )

            lower, upper = series("lower"), series("upper")
            gain = lower - own
            summary[label, name, mode] = {
                "lower": float(lower.mean()),
                "upper": float(upper.mean()),
                "issued": float(own.mean()),
                "gain": float(gain.mean()),
                "wins": int((gain > 1e-8).sum()),
                "losses": int((upper - own < -1.0e-8).sum()),
                "interval": np.percentile(samples @ gain, [2.5, 97.5]).tolist(),
            }
    return summary


def replay(records, root, primary):
    """Recalculate every projection directly from the archived trajectories."""
    require(
        digest(root / "results/receipt.json") == digest(primary / "receipt.json"),
        "Not the corresponding numerical run",
    )
    doc = read(primary / "receipt.json")
    for k, file in [
        ("nominal", "templates/complete.json"),
        ("reference", "outcomes/complete.json"),
        ("issued", "committed.json"),
    ]:
        require(doc[k] == digest(root / file), "Changed inputs")
    run.simulations(root, False, True)
    earlier = archive.train()
    for s in lab.old.scene.sim.specimens(*run.TEST):
        key = f"{s.idx:03d}"
        bank = method.forecast(root, key, run.trial(root, key), earlier)
        require(
            bank.stamp() == read(root / "issued" / (key + ".json"))["commitment"],
            "Changed predictions",
        )
        obs, _ = lab.load(root, s, lab.TRUTH)
        for side, truth in zip(SIDES, obs, strict=True):
            for name, ids in LIB.items():
                all_err = bank.y[ids] - 1000 * truth[None, 3:, 2:, 2:12]
                for j, m in enumerate([*MOVES, "joint"]):
                    r = records[key, side, name, m]
                    e = all_err if m == "joint" else all_err[:, j]
                    e = e.reshape(len(ids), -1, 3)
                    w = vector(r, "weight", len(ids))
                    z = vector(r, "witness", len(ids))
                    direction = np.average(e, axis=0, weights=z)
                    direction /= np.maximum(
                        1.0e-7, np.linalg.norm(direction, axis=1, keepdims=True)
                    )
                    direction *= 1 - 1.0e-12
                    require(
                        np.all(np.linalg.norm(direction, axis=1) <= 1.0),
                        "Bad direction",
                    )
                    checks = [np.sum(ei * direction) / len(direction) for ei in e]
                    np.testing.assert_allclose(
                        checks, vector(r, "projection", len(ids)), rtol=0, atol=1.0e-8
                    )
                    mixed = np.average(e, axis=0, weights=w)
                    match(r["upper"], float(np.linalg.norm(mixed, axis=1).mean()))
        print("Checked projections", key, flush=True)


def check_frames(path, primary, records, details):
    from scripts import frame_bounds as frames

    receipt = read(path / "frame-receipt.json")
    for name, file in [
        ("native", frames.CODE),
        ("program", Path(frames.__file__)),
        ("source", path / "frames.csv"),
        ("checker", Path(hull.__file__)),
        ("study", primary / "receipt.json"),
    ]:
        require(receipt[name] == digest(file), "Changed frame method or source")
    costs = receipt["cost"]
    require(
        all(0 <= float(costs[k]) < np.inf for k in ("cpu_s", "wall_s", "child_s")),
        "Invalid duration",
    )
    rows = indexed(table(path / "frames.csv"), "case", "side", "move")
    require(set(rows) == set(product(KEYS, SIDES, MOVES)), "Missing per-pose scores")
    official = indexed(table(primary / "motion.csv"), "case", "side", "rule")
    oracle = indexed(table(primary / "checks.csv"), "case", "side")
    for (k, h, move), row in rows.items():
        lo, hi, peak = [float(row[z]) for z in ["lower", "upper", "peak_gap"]]
        count = int(row["wider_than_point01"])
        require(
            0 <= count <= 159
            and 0 <= lo <= hi + 1e-8
            and hi - lo <= peak + 1e-8
            and peak < np.inf,
            "Impossible per-frame error range",
        )
        require(
            count * 0.01 - 1e-7
            <= 159 * (hi - lo)
            <= count * peak + (159 - count) * 0.01 + 1e-7,
            "Impossible gap count",
        )
        require(
            lo <= float(records[k, h, "original", move]["upper"]) + 1e-8,
            "Frame freedom reversed",
        )
    results = {}
    for label, group in [
        ("sphere", ("ball",)),
        ("familiar", SIDES[:3]),
        ("all", SIDES),
    ]:
        values = []
        for case in KEYS:
            entries = []
            for side in group:
                scores = [rows[case, side, m] for m in MOVES]
                lower, upper = [
                    np.mean([float(q[key]) for q in scores])
                    for key in ("lower", "upper")
                ]
                require(
                    upper + 1e-8 >= float(oracle[case, side]["all_lower"]),
                    "Pointwise bound exceeded",
                )
                entries.append(
                    (lower, upper, float(official[case, side, "revised"]["mm"]))
                )
            values.append(np.mean(entries, axis=0))
        low, high, issued = np.stack(values).T
        diff = low - issued
        sample = (
            np.random.default_rng(229401).multinomial(24, [1 / 24] * 24, 20000) / 24
        )
        results[label] = dict(
            zip(
                ["lower", "upper", "issued"],
                np.mean(values, axis=0).tolist(),
                strict=True,
            )
        )
        results[label].update(
            gain=float(diff.mean()),
            wins=int((diff > 1e-8).sum()),
            losses=int((high - issued < -1e-8).sum()),
            interval=np.percentile(sample @ diff, [2.5, 97.5]).tolist(),
        )
        if details:
            print(label, "per frame", results[label])
    print(
        "Pose mixtures",
        len(rows) * 159,
        "brackets over 0.01 mm",
        sum(int(r["wider_than_point01"]) for r in rows.values()),
    )
    return results


def check(path=BASE, primary=PRIMARY, *, raw=None, details=False):
    records = validate(path, primary)
    result = compare(records, primary)
    check_frames(path, primary, records, details)
    if raw is not None:
        replay(records, raw, primary)
    if details:
        for key, r in result.items():
            print(*key, r)
    gap = max(float(r["upper"]) - float(r["lower"]) for r in records.values())
    print("Hindsight audit", len(records), "mixtures, largest numerical gap (mm)", gap)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", type=Path, default=PRIMARY)
    cli.add_argument("--report", type=Path, default=BASE)
    cli.add_argument("--raw", type=Path)
    cli.add_argument("--details", action="store_true")
    args = cli.parse_args()
    check(args.report, args.study, raw=args.raw, details=args.details)
