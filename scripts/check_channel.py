"""Check all 4,410 post hoc noise and alignment scores with public data."""

from __future__ import annotations

import csv

import numpy as np

from benchmarks.io import digest, read
from experiments.sweep.roster import verify
from forge.sources import ROOT

HERE = ROOT / "results/exploratory/channel"


def load(name):
    with (HERE / name).open(newline="") as f:
        return list(csv.DictReader(f))


def check():
    roster = verify()
    info = read(HERE / "analysis.json")
    if not (
        info["post_hoc"]
        and info["disturbances"] == "simulated"
        and info["reference"] == digest(ROOT / "results/sweep/decision.json")
    ):
        raise ValueError("Incorrect evidence label")
    rows = load("sequences.csv")
    fields = list(rows[0])[3:]

    def values(r):
        v = np.array([float(r[k]) for k in fields])
        if not np.isfinite(v).all() or np.min(v) < 0:
            raise ValueError("Invalid score")
        return v

    clips = {(r["object"], r["clip"], r["condition"]): values(r) for r in rows}
    objects = {(r["object"], r["condition"]): values(r) for r in load("objects.csv")}
    pooled = {r["condition"]: values(r) for r in load("means.csv")}
    if (
        len(clips) != 4410
        or len(rows) != 4410
        or len(objects) != 165
        or len(pooled) != 15
    ):
        raise ValueError("Incomplete sensitivity reports")

    def equal(a, b):
        np.testing.assert_allclose(a, b, atol=1e-8, rtol=1e-10)

    for setting, reference in pooled.items():
        for name, group in roster.items():
            measurements = [
                clips[name, f"{j:03d}", setting] for j in range(len(group["targets"]))
            ]
            equal(np.mean(measurements, axis=0), objects[name, setting])
        equal(np.mean([objects[g, setting] for g in roster], axis=0), reference)
    # The main scorer stores float32 estimates. The numerical rerun used
    # float64. Compare the resulting per-motion values within 1 micrometre.
    with (ROOT / "results/sweep/sequences.csv").open(newline="") as f:
        nominal = [r for r in csv.DictReader(f) if r["method"] == "revision_cycle"]
    if len(nominal) != 294:
        raise ValueError("Incorrect registered input count")
    for r in nominal:
        np.testing.assert_allclose(
            values(r), clips[r["object"], r["clip"], "recorded"], atol=1.0e-3, rtol=0.0
        )
    print(
        "Simulated sensor disturbances",
        len(clips),
        "scores,",
        len(nominal),
        "nominal replays",
    )


if __name__ == "__main__":
    check()
