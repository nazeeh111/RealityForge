"""Build the synthetic double-fork example and check both portable replays."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from forge.capture import Capture
from forge.geometry import Law, compile_model, reconstruct
from forge.observer import (
    Chart,
    advice,
    capture,
    fitted,
    observe_replay,
    pair,
    program,
    reader,
    report,
    write,
)
from forge.world import Trial, solve


def take(j):
    n = 25
    t = np.arange(96) / 30
    # A deliberately asymmetric, forked centerline with two drooping tails.
    chains = [list(range(13)), [4, *range(13, 19)], [8, *range(19, 25)]]
    home = np.zeros((n, 3))
    a = np.linspace(-1.0, 1.0, 13)
    home[:13] = np.stack([0.32 * a, 0.047 * np.sin(a * 2.1), 0.33 + 0.18 * a * a], 1)
    b = np.linspace(0.0, 1.0, 6, endpoint=False) + 1 / 6
    for k, arm in enumerate(chains[1:]):
        sign = 1 - 2 * k
        home[arm[1:]] = home[arm[0]] + np.stack(
            [-0.092 * sign * b, 0.146 * sign * b**1.4, -0.23 * b], axis=1
        )
    phase = 0.15 + 0.75 * j
    u = np.minimum(1.0, np.maximum(0.0, t - 0.05) / 2.85)
    v = np.pi * u
    envelope = np.sin(v) ** 2
    mod = 2.5 + 0.6 * (j % 4)
    xyz = np.repeat(home[None], len(t), axis=0)
    xyz[:, 0] += envelope[:, None] * np.stack(
        [
            0.072 + 0.041 * np.sin(mod * v + phase),
            0.11 * np.sin(v * 2.7 + phase),
            0.074 * np.cos(v * 1.3 + phase),
        ],
        1,
    )
    xyz[:, 12] += envelope[:, None] * np.stack(
        [
            -0.052 + 0.023 * np.cos(v * 0.55 + phase),
            -0.068 * np.cos(2.3 * v + phase),
            0.085 * np.sin(1.1 * v + phase),
        ],
        1,
    )
    tr = Trial.measured(chains, [0, 12], xyz, 1.0 / 30.0)
    geo = reconstruct(chains, tr.material_frame, [tr.start])
    law = Law(
        bend=3100.0,
        drag=2.8,
        stretch=2.8e6,
        material="set",
        memory=0.73,
        geometry="refined",
        branch=0.45,
        junction=22500.0,
    )
    model = compile_model(geo, law, tr, substeps=8, sweeps=22)
    y = solve(model, tr)[0]
    rng = np.random.default_rng(2813 + j)
    y[:, tr.free] += rng.normal(0, 0.0006, size=y[:, tr.free].shape)
    # Small repeatable changes of the reset jig avoid identical starting clips.
    y[:, :, 0] += 0.001 * j
    return Capture(
        "Two forks · trial " + str(j + 1),
        chains,
        [0, 12],
        tr.dt,
        y,
        {
            "kind": "simulation",
            "label": "Synthetic · 30 Hz",
            "note": "Generated movement with 0.6 mm independent noise on free points.",
        },
    )


def build(folder):
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(9):
        p = folder / f"{i}.json"
        if not p.exists():
            write(p, take(i).to_dict())
        if capture(p).to_dict() != take(i).to_dict():
            raise ValueError("Unexpected earlier synthetic capture")
        paths.append(p)
    cached = folder / "fit.json"
    if not cached.exists():
        write(cached, fitted(paths[:8]))
    advisor, _ = reader(cached)
    cap = capture(paths[-1])
    t = cap.trial()
    c = Chart.build(t)
    info = advice(c, advisor)
    trace = cap.xyz[:-1, info["point"]]
    curves = pair(c, advisor, trace)
    for i, s in enumerate([None, trace]):
        _, p = observe_replay(program(t, info["fit"]), s)
        np.testing.assert_allclose(curves[i], p, rtol=0, atol=1.0e-11)
    doc = report(t, cap.xyz, curves, "Instrumented double fork", cap.source)
    doc["source"]["note"] += " " + cap.source["note"]
    print(
        "Suggested point",
        info["point"],
        "open and assisted (mm)",
        curves[2]["open_mm"],
        curves[2]["assisted_mm"],
    )
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    d = build(args.work)
    write(args.out, d)
