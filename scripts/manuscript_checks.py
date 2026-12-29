"""Secondary checks requested during independent manuscript review.

These calculations test the interpretation of the original outcomes.
They never alter the locked tests or any predictor.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from benchmarks.io import dump, read
from benchmarks.predict import PRIMARY, RIVALS
from forge.sources import ROOT, TEST
from scripts.replication import PREDICTOR


def table(name):
    with (ROOT / "results" / name).open(newline="") as f:
        return list(csv.DictReader(f))


def exact():
    rows = table("recorded/objects.csv")
    d = {(r["object"], r["method"], r["grip"]): float(r["mm"]) for r in rows}
    v = np.array(
        [[d[obj, m, "ends"] - d[obj, PRIMARY, "ends"] for obj in TEST] for m in RIVALS]
    )
    n = len(TEST)
    # All n**n ordered resamples split into equal sized batches.
    frequencies = Counter()
    for i in range(n):
        ix = np.indices((n,) * (n - 1)).reshape(n - 1, -1)
        samples = np.vstack((np.full(ix.shape[1], i), ix))
        total = np.zeros((len(v), len(samples.T)))
        for row in samples:
            total += v[:, row]
        values = total.min(axis=0) / n
        frequencies.update(float(x) for x in np.round(values, 9))
    z = np.repeat(list(frequencies.keys()), list(frequencies.values()))
    if len(z) != n**n:
        raise ValueError("Incomplete resampling")
    return {
        "n": len(z),
        "interval_mm": np.quantile(z, [0.025, 0.975]).tolist(),
        "paired_by_layout": {
            o: [d[o, PRIMARY, k] for k in ("ends", "middle")]
            for o in ("BDLO1", "BDLO3")
        },
    }


def paired():
    rows = table("fixture/decisions.csv")
    out = {}
    for group in ("known", "none", "plane", "ball", "rail"):
        diffs = []
        for spec in sorted({int(r["specimen"]) for r in rows}):
            vals = [
                float(r["guarded"]) - float(r["none"])
                for r in rows
                if int(r["specimen"]) == spec
                and (
                    r["surface"] == group
                    or (group == "known" and r["surface"] != "rail")
                )
            ]
            if len(vals) != (54 if group == "known" else 18):
                raise ValueError("No corresponding comparison")
            diffs.append(float(np.mean(vals)))
        out[group] = {
            "guard_minus_keep_mm": diffs,
            "mean_mm": float(np.mean(diffs)),
            "range_mm": [min(diffs), max(diffs)],
            "worse": sum(q > 1.0e-7 for q in diffs),
        }
    return {
        "by_surface": out,
        "plane_fraction": out["plane"]["mean_mm"] / 3 / out["known"]["mean_mm"],
    }


def wire():
    rows = table("markerless/objects.csv")
    scores = {r["method"]: float(r["mm"]) for r in rows if r["object"] == "wire"}
    if len(scores) != 82:
        raise ValueError("Incomplete roster")
    methods = sorted(scores, key=scores.get)
    gap = scores["cross_memory_clamp_gated"] - scores[PREDICTOR]
    return {
        "best": methods[0],
        "rank": methods.index(PREDICTOR) + 1,
        "vs_fixed_tangent_gain_mm": gap,
    }


def sweep_exact():
    """Evaluate paired eleven-specimen resampling without Monte Carlo error."""
    rows = table("sweep/objects.csv")
    names = sorted({r["object"] for r in rows})
    n = len(names)
    if n != 11:
        raise ValueError("Wrong number of specimens")
    entries = {(r["object"], r["method"]): float(r["mm"]) for r in rows}
    bars = np.fromiter(
        combinations(range(1, 2 * n), n - 1), dtype=np.dtype((np.int16, n - 1))
    )
    counts = (
        np.diff(np.pad(bars, ((0, 0), (1, 1)), constant_values=(0, 2 * n)), axis=1) - 1
    )
    factorial = np.array([math.factorial(x) for x in range(n + 1)], dtype=np.int64)
    weights = factorial[n] // factorial[counts].prod(axis=1)
    if not (np.all(counts.sum(1) == n) and weights.sum() == n**n):
        raise ValueError("Incomplete weighted census")

    def quantile(values):
        order = np.argsort(values)
        mass = weights[order].cumsum()
        rank = np.array([0.025, 0.975]) * (n**n - 1)
        frac = rank - np.floor(rank)
        low = values[order[np.searchsorted(mass, np.floor(rank), side="right")]]
        high = values[order[np.searchsorted(mass, np.ceil(rank), side="right")]]
        return (low * (1 - frac) + high * frac).tolist()

    out = {"ordered": n**n, "vectors": len(weights)}
    for label, rivals in {
        "schedule": ["best_static_by_specimen"],
        "hindsight": ["best_static_by_clip"],
        "burst": ["revision_burst"],
        "structure": ["preload_cycle", "delay_cycle", "transport_cycle"],
    }.items():
        d = np.array(
            [
                [entries[g, r] - entries[g, "revision_cycle"] for r in rivals]
                for g in names
            ]
        )
        margin = (counts @ d).min(1) / n
        out[label] = {
            "interval_mm": quantile(margin),
            "mean_mm": float(d.mean(0).min()),
            "wins": int(np.count_nonzero(d[:, d.mean(0).argmin()] > 0)),
        }
    return out


def compute():
    return {
        "post_hoc": True,
        "motion": exact(),
        "cycles": sweep_exact(),
        "guarded": paired(),
        "original_wire": wire(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    opts = parser.parse_args()
    val = compute()
    if opts.out:
        dump(opts.out, val)
    else:
        ref = read(ROOT / "results/exploratory/manuscript-checks.json")

        def check(a, b):
            if isinstance(a, dict):
                return a.keys() == b.keys() and all(check(a[k], b[k]) for k in a)
            if isinstance(a, list):
                return len(a) == len(b) and all(check(i, j) for i, j in zip(a, b))
            if isinstance(a, float):
                return math.isclose(a, b, rel_tol=1.0e-10, abs_tol=1.0e-10)
            return a == b

        if not check(val, ref):
            raise ValueError("Secondary analyses disagree")
    print(val["motion"], val["original_wire"])
    print(val["guarded"]["plane_fraction"], val["guarded"]["by_surface"]["known"])
