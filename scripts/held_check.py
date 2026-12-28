"""Synthetic stress test of force-balance initialization and solver drift."""

from pathlib import Path

import numpy as np

from benchmarks.io import dump
from forge.balance import hold, member, shape
from forge.world import Trial, solve


def resting(n):
    u = np.linspace(0.0, 1.0, n)
    x = np.stack([0.6 * u, 0.012 * np.sin(4 * u), 0.4 - 0.5 * u * (1 - u)], axis=1)
    p = np.repeat(x[None], 150, axis=0)
    return hold(Trial.measured([list(range(n))], [0, n - 1], p, 1.0 / 30))


def run():
    rows = []
    for n in (14, 15):
        t = resting(n)
        g = shape(t)[0]
        for clamp in (False, True):
            for k in (800.0, 14000.0):
                for loading in ("memory", "balance"):
                    for steps, iters in [(4, 12), (4, 48), (8, 24), (8, 48)]:
                        model, q = member(g, t, loading, k, clamp, steps, iters)
                        y = solve(model, q)[0]
                        error = (
                            np.linalg.norm((y[2:] - t.start[1])[:, 1:-1], axis=-1)
                            * 1000
                        )
                        rows.append(
                            {
                                "nodes": n,
                                "clamp": clamp,
                                "bend": k,
                                "law": loading,
                                "substeps": steps,
                                "sweeps": iters,
                                "mean_mm": float(error.mean()),
                                "max_mm": float(error.max()),
                            }
                        )
    return rows


if __name__ == "__main__":
    rows = run()
    for law in ("memory", "balance"):
        for count, sweeps in [(4, 12), (4, 48), (8, 24), (8, 48)]:
            x = [
                r
                for r in rows
                if r["law"] == law and r["substeps"] == count and r["sweeps"] == sweeps
            ]
            print(
                count,
                sweeps,
                law,
                "mean",
                np.mean([r["mean_mm"] for r in x]),
                "peak",
                max(r["max_mm"] for r in x),
            )
    dump(
        Path("results/simulation/held.json"),
        {"description": "Static synthetic cable, not measurements", "rows": rows},
    )
