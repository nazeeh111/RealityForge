"""Synthesize eight calibration holds with draws and a ninth unseen drive.

The purpose is to exercise the acquisition contract. All points are generated.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from forge.capture import Capture
from forge.geometry import Law, compile_model, reconstruct
from forge.lab import csv_write
from forge.scan import deploy, forecast, log, paired, signal, write


def take(seed):
    from forge.world import Trial, solve

    n = 12
    frames = 245
    rng = np.random.default_rng(4124 + seed)
    u = np.linspace(-1.0, 1.0, n)
    pose = np.stack(
        [0.31 * u, 0.02 * np.sin(np.pi * u), 0.24 + 0.123 * (u * u - 1)], axis=1
    )
    xyz = np.repeat(pose[None], frames, axis=0)
    a = np.maximum(0.0, np.arange(frames) - 1) / (frames - 2)
    drive = np.sin(np.pi * a) ** 2
    for ids, sgn in [([0, 1], 1), ([n - 2, n - 1], -1)]:
        freq = rng.uniform(0.8, 2.1)
        dx = sgn * drive * (0.015 + 0.05 * np.cos(2 * np.pi * freq * a) ** 2)
        dy = drive * 0.058 * np.sin(2 * np.pi * freq * a + rng.uniform(-1.0, 1.0))
        dz = drive * 0.085 * np.sin(2 * np.pi * freq * a + rng.uniform(1.0, 3.0))
        xyz[:, ids] += np.stack((dx, dy, dz), axis=1)[:, None]
    t = Trial.measured([list(range(n))], [0, 1, n - 2, n - 1], xyz)
    g = reconstruct(t.chains, t.frame, [t.start])
    law = Law(
        geometry="refined",
        material="set",
        memory=0.66,
        bend=6300.0,
        drag=3.1,
        contact="socket",
    )
    y, _ = solve(compile_model(g, law, t, substeps=2, sweeps=15), t)
    return Capture(
        f"Simulated cable {seed + 1}",
        t.chains,
        t.fixed,
        t.dt,
        y,
        {"kind": "simulation", "synthetic": True, "seed": seed},
    )


def make(folder):
    folder.mkdir(parents=True, exist_ok=False)
    clips = [take(j) for j in range(9)]
    for j, c in enumerate(clips):
        write(folder / f"take-{j}.json", c.to_dict())
    trial = clips[-1].trial()
    base = deploy(clips[:-1], trial, with_gaps=True)
    base["source"].update(
        synthetic=True,
        kind="simulation",
        label="Synthetic · sampled XYZ",
        note="Nine simulated grip motions. Eight train this estimator. The ninth supplies the driven path and illustration. Coordinates use a finer solver and one delayed marker per frame. No physical sensor or contact data.",
    )
    base["label"] = "One reading per frame"
    y = clips[-1].xyz
    write(folder / "program.json", base)
    log(base, folder / "schedule.csv")
    log(base, folder / "stream.csv", y)
    doc, mm = paired(base, y)
    print("Simulated off-sensor error", mm, flush=True)
    write(folder / "view.json", doc)
    z = forecast(base, signal(base, folder / "stream.csv"))
    csv_write(folder / "expected.csv", z, trial.dt)
    csv_write(folder / "open.csv", forecast(base), trial.dt)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    make(cli.parse_args().out)
