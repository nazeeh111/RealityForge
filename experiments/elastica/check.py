"""Known-answer tests. No acquisitions, training data or fitted material values."""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import time
from pathlib import Path

import numpy as np

from benchmarks.io import digest, dump, read
from forge import buckle
from forge.planar import Law, Trial, solve
from forge.sources import DEFAULT, ROOT

FOLDER = ROOT / "experiments/elastica"
PROOF = FOLDER / "lock.json"
SIZES = (0.24, 0.60, 1.15)
ANGLES = (0.0, 0.61, 1.571, 2.7)
REDUCTIONS = (0.02, 0.12, 0.24, 0.40, 0.55)
COUNTS = (15, 31, 39)


def fingerprint():
    files = [
        *FOLDER.glob("*.py"),
        ROOT / "docs/elastica.md",
        ROOT / "forge/buckle.py",
        ROOT / "forge/planar.py",
        ROOT / "native/planar.cpp",
        ROOT / "native/buckle.cpp",
        ROOT / "native/buckle.mk",
    ]
    return {str(k.relative_to(ROOT)): digest(k) for k in sorted(files)}


def block(size, angle, end, segments, steps=20):
    """Guard the starts against rounding drift under rigid transformations."""
    unit = np.array([np.cos(angle), np.sin(angle)])
    basis = np.stack((unit, [-unit[1], unit[0]]))
    origin = np.array([0.10, 0.47])

    def place(x):
        return origin + (x @ basis) * size

    phase = np.linspace(0.0, 1.0, steps + 1)
    ratios = 1.0 - end * phase**2 * (3.0 - 2.0 * phase)
    chord = origin + size * unit * ratios[:, None]
    endpoints = np.stack((np.broadcast_to(origin, chord.shape), chord), axis=1)
    start = np.linspace(origin, chord[0], segments + 1)
    trial = Trial(
        np.broadcast_to(start, (2, 1, len(start), 2)).copy(),
        np.concatenate((endpoints[:1], endpoints))[:, None],
        np.zeros((steps + 2, 1, 2)),
    )
    return trial, ratios[1:], place


def forecast(trial, sides):
    # Fixed dimensionless stretch parameter. No damping or
    # initial angle constraints in the frictionless, freely pinned limit.
    law = Law(
        stretch=500.0,
        hub=0.0,
        plug=0.0,
        drag=0.0,
        memory=1.0,
        law="viscous",
        iterations=40,
    )
    unmod = solve(trial, law)[0][:, 0]
    a, sa, n = buckle.rollout(trial, law, [sides])
    b, sb, _ = buckle.rollout(trial, law, [-sides])
    audit, _, _ = buckle.rollout(trial, law)
    np.testing.assert_array_equal(audit[:, 0], unmod)
    result = {"ordinary": unmod[2:], "left": a[2:, 0], "right": b[2:, 0]}
    summary = {
        "negative": int((n["curvature"] < 0).sum()),
        "two": int((n["status"] == 3).sum()),
        "by_query": int((n["status"][2 : 2 + (len(unmod) - 2) // 2] == 3).any()),
        "gain": float(np.max(n["base"] - n["positive"])),
        "top_strain": float(max(sa[:, :, 4].max(), sb[:, :, 4].max())),
    }
    return result, summary


def rms(x, y):
    return float(
        np.sqrt(np.mean(np.sum((x[:, 1:-1] - y[:, 1:-1]) ** 2, axis=-1))) * 1000.0
    )


def diagnostic(size, angle, end, segments, steps=20):
    t, r, place = block(size, angle, end, segments, steps)
    outcomes, info = forecast(t, 1)
    from .curve import cosine, half_wave

    mode = place(cosine(r, segments))
    reference = half_wave(r, np.linspace(0.0, 1.0, segments + 1))
    plus = place(reference)
    minus = place(reference * [1.0, -1.0])
    # Distinguish set accuracy from a single issued forecast.
    left = rms(outcomes["left"], plus)
    right = rms(outcomes["right"], minus)
    correct = (left + right) / 2.0
    miss = (rms(outcomes["right"], plus) + rms(outcomes["left"], minus)) / 2.0
    ordinary = (
        rms(outcomes["ordinary"], plus) + rms(outcomes["ordinary"], minus)
    ) / 2.0
    control = rms(mode, plus)
    # Independent of the query, score a common target set. Observe only
    # at half the prescribed loading sequence. Infer the side by a single
    # noisy sign with known scale, with no changes to earlier estimates.
    a = outcomes["left"]
    b = outcomes["right"]
    when = steps // 2 - 1
    d = np.linalg.norm(a[when] - b[when], axis=-1)
    query = int(np.argmax(d[1:-1])) + 1
    i = np.arange(1, segments)
    i = i[(i != 1) & (i != query) & (i != segments // 2)]
    before = {
        k: x[when + 1 :, i] for k, x in {"a": a, "b": b, "p": plus, "q": minus}.items()
    }

    def mean_gap(u, v):
        return float(np.linalg.norm(before[u] - before[v], axis=-1).mean() * 1000)

    good = (mean_gap("a", "p") + mean_gap("b", "q")) * 0.5
    wrong = (mean_gap("b", "p") + mean_gap("a", "q")) * 0.5
    bound = mean_gap("p", "q") * 0.5
    expected = {}
    for sigma in (2.0, 10.0, 30.0):
        for name, k in (("selected", query), ("central", segments // 2), ("near", 1)):
            transverse = 1000.0 * size * reference[when, k, 1]
            p = 0.5 * math.erfc(transverse / (math.sqrt(2.0) * sigma))
            expected[f"{name}_{int(sigma)}mm"] = float(good + p * (wrong - good))
    return {
        "length_m": size,
        "rotation_rad": angle,
        "shortening": end,
        "segments": segments,
        "wrong_side_rms_mm": miss,
        "branch_rms_mm": correct,
        "ordinary_rms_mm": ordinary,
        "cosine_rms_mm": control,
        "left_rms_mm": left,
        "right_rms_mm": right,
        "branch_fraction": max(left, right) / (1000 * size),
        "min_separation_after_mm": float(
            (np.linalg.norm(a[when:] - b[when:], axis=-1).max(axis=1) * 1000).min()
        ),
        "query": query,
        "scored_nodes": len(i),
        "no_read_lower_bound_mm": bound,
        "oracle_side_mm": good,
        **expected,
        **info,
    }


def gates(rows):
    full = [x for x in rows if x["segments"] == 15]
    fine = [x for x in rows if x["segments"] == 39]

    def mean(key):
        return float(np.mean([x[key] for x in full]))

    checks = {
        "two_descents": all(x["by_query"] == 1 for x in full),
        "worst_below_half_percent": max(x["branch_fraction"] for x in full) <= 0.005,
        "better_than_cosine": mean("branch_rms_mm") <= 0.9 * mean("cosine_rms_mm"),
        "resolution": all(
            b["branch_fraction"] < a["branch_fraction"]
            for a, b in zip(full, fine, strict=True)
        ),
        "single_observation": mean("selected_10mm")
        <= 0.5 * mean("no_read_lower_bound_mm"),
        "better_than_center": mean("selected_10mm") <= 0.9 * mean("central_10mm"),
    }
    return {
        "inputs": len(full),
        "checks": checks,
        "averages": {k: mean(k) for k in full[0] if k.endswith(("_mm", "10mm"))},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "pilot", "check"))
    p.add_argument("--out", type=Path, default=DEFAULT / "elastica")
    a = p.parse_args()
    if a.stage == "pilot":
        for q in (0.08, 0.32):
            print(diagnostic(0.44, 0.3, q, 15, 16))
    elif a.stage == "freeze":
        if PROOF.exists():
            if read(PROOF) != fingerprint():
                raise ValueError("Analytical check changed")
        else:
            dump(PROOF, fingerprint())
    else:
        if read(PROOF) != fingerprint():
            raise ValueError("Analytical check changed")
        if a.out.exists():
            raise FileExistsError("Use a fresh output directory")
        start = time.perf_counter(), time.process_time()
        values = []
        for setting in itertools.product(SIZES, ANGLES, REDUCTIONS, COUNTS):
            values.append(diagnostic(*setting))
        a.out.mkdir(parents=True)
        with (a.out / "cases.csv").open("x", newline="") as f:
            w = csv.DictWriter(f, list(values[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(values)
        result = gates(values)
        dump(a.out / "checks.json", result)
        dump(
            a.out / "cost.json",
            {
                "wall_s": time.perf_counter() - start[0],
                "cpu_s": time.process_time() - start[1],
                "reference_included": True,
                "cases": len(values),
            },
        )
        print(result)


if __name__ == "__main__":
    main()
