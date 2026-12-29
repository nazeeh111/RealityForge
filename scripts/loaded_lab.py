"""Build a private changed-grip replay or a wholly simulated teaching example."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from benchmarks.io import read
from benchmarks.split import calibration, load
from experiments.regrasp.roster import NAMES, split, verify
from forge import loaded
from forge.capture import Capture
from forge.equilibrium import Settings, solve
from forge.lab import csv_write
from forge.partial import Paired
from forge.sources import DEFAULT, ROOT, acquire
from forge.world import Trial

from .bundle import bundle


def harness(phase=0.0, count=241):
    """A fresh synthetic tree. Curvature, spacing and drivers are analytic."""
    paths = [list(range(12)), [4, 12, 13, 14], [8, 15, 16, 17, 18]]
    ids = [2, 10, 11]
    p = np.zeros((19, 3))
    u = np.linspace(0.0, 1.0, 12)
    p[:12] = np.column_stack(
        [
            0.84 * (u - 0.5),
            0.063 * np.cos(2 * np.pi * u + phase),
            0.42 - 0.19 * np.sin(np.pi * u) + 0.016 * np.sin(4 * np.pi * u + phase),
        ]
    )
    for i, *arm in paths[1:]:
        for j, k in enumerate(arm, 1):
            p[k] = p[i] + [
                0.01 * j + (0.009 if i == 4 else -0.006) * j * j,
                (1 if i == 4 else -1) * j * 0.055,
                -j * j * 0.006,
            ]
    y = np.broadcast_to(p, (count, 19, 3)).copy()
    v = np.maximum(np.arange(count) - 1, 0) / (count - 2)
    a = 0.5 - 0.5 * np.cos(2 * np.pi * v)
    b = np.sin(2 * np.pi * v) * a
    y[:, 2] += np.column_stack(
        [0.058 * a + 0.024 * b, 0.125 * a - 0.091 * b, 0.13 * a + 0.050 * b]
    )
    y[:, 10:12] += np.column_stack([-0.02 * a, 0.011 * b, -0.027 * a])[:, None, :]
    t = Trial.measured(paths, ids, y)
    ref = solve(
        t,
        Settings(
            stretch=68.0, socket=2.5, roll_left=-0.125, roll_right=0.20, iterations=20
        ),
    )[0]
    # A varying roll violates the constant roll assumed by the planner.
    # Taper the angle in the first two frames by using the observed poses
    # from the kernel, and mix two shape assumptions for illustration.
    alt = solve(
        t,
        Settings(
            stretch=38.0, socket=4.0, roll_left=0.14, roll_right=-0.19, iterations=20
        ),
    )[0]
    alpha = (0.5 + 0.45 * np.cos(2 * np.pi * v))[:, None, None]
    return Capture(
        "The missing marker",
        paths,
        ids,
        0.01,
        ref * alpha + alt * (1.0 - alpha),
        {
            "kind": "simulation",
            "label": "Two simulated responses blended in time",
            "synthetic": True,
        },
    )


def example():
    caps = [harness(phase, 91) for phase in np.arange(8) * 0.32 - 0.95]
    cap = harness(0.39)
    prior = Paired.fit([c.trial() for c in caps], [c.xyz for c in caps])
    inferred = loaded.complete(loaded.redact(cap, 6), prior)
    inferred["source"] = {**cap.source, "calibration_count": 8}
    return loaded.session(inferred, cap)


def recorded(name, index, out):
    if not out.resolve().is_relative_to(DEFAULT.resolve()):
        raise ValueError("Store private replays under work/")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Select a fresh output directory")
    registry = verify()
    acquire(DEFAULT, ("DEFT",))
    _, _, cases = split(name)
    source = cases[int(index)]
    if registry[name]["targets"][int(index)] != source.label:
        raise ValueError("Unexpected source")
    ts, ys = calibration(name)
    t, y = load(source)
    capture = Capture(
        name + " · middle grip " + index,
        t.chains,
        t.fixed,
        t.dt,
        y,
        {"kind": "recorded", "label": "DEFT · " + source.label},
    )
    kit = loaded.make(t, capture.label, source=capture.source)
    blind = loaded.redact(capture, 6)
    filled = loaded.complete(blind, Paired.fit(ts, ys))
    filled["source"] = {**capture.source, "calibration_count": len(ts)}
    filled["label"] = name + " · estimate P6"
    loaded.write(out / "visible.json", blind)
    report = ROOT / "results/regrasp"

    def scores(table):
        with (report / table).open() as f:
            return {
                r["method"]: r
                for r in csv.DictReader(f)
                if r["object"] == name and r["clip"] == index
            }

    # All predictions and camera choices are saved before computing errors.
    for label, d in [("loaded", kit), ("paired", filled)]:
        path = out / (label + ".json")
        loaded.write(path, d)
        _, x, _ = loaded.replay(read(path))
        csv_write(out / (label + ".csv"), x, t.dt)
    plan = loaded.camera(read(out / "loaded.json"))
    loaded.write(out / "camera.json", plan)
    records = scores("scores.csv")
    summary = {}
    for method, data in [("loaded", kit), ("paired", filled)]:
        values = loaded.compare(data, capture)
        reference = records[method]
        for actual, key in [
            ("mm", "mm"),
            ("downstream_mm", "down_mm"),
            ("trigger_mm", "trigger_mm"),
            ("response_mm", "response_mm"),
        ]:
            np.testing.assert_allclose(
                values[actual], float(reference[key]), rtol=0, atol=0.0001
            )
        if method == "paired":
            np.testing.assert_allclose(
                values["generated_start_mm"],
                float(reference["imputation_mm"]),
                atol=0.0001,
                rtol=0,
            )
        summary[method] = values
        q = out / (method + ".session.json")
        loaded.write(q, loaded.session(data, capture))
        with (out / ("RealityForge-" + method.title() + ".html")).open("x") as f:
            f.write(bundle(q))
    policy = plan["policy"]
    query = policy["query"]
    i = policy["vertex"]
    offset = 1000 * float(
        (y[query["frame"], i] - np.array(query["origin"])) @ np.array(query["axis"])
    )
    results = scores("camera.csv")
    for mode in ("nominal", "guard", "sign", "optimized"):
        info = policy[mode]
        bit = (
            bool(offset > info["threshold_mm"])
            if info and "threshold_mm" in info
            else None
        )
        frame = loaded.select(policy, mode, bit)
        miss = 1000 * np.linalg.norm(y[:, i] - policy["goal"], axis=1)
        actual = float(miss[frame] - miss[policy["start"] :].min())
        assert frame == int(results[mode]["frame"])
        np.testing.assert_allclose(
            actual, float(results[mode]["mm"]), atol=0.0001, rtol=0
        )
        summary[mode] = {"frame": frame, "excess_mm": actual}
    loaded.write(out / "reference.capture.json", capture.to_dict())
    loaded.write(out / "verified.json", summary)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--object", choices=NAMES, default="BDLO1")
    p.add_argument("--clip", type=int, default=0)
    p.add_argument("--out", type=Path, default=DEFAULT / "loaded-lab")
    p.add_argument("--demo", action="store_true")
    args = p.parse_args()
    if args.demo:
        d = example()
        assert d["source"]["synthetic"] and d["source"]["kind"] == "simulation"
        print(d["completion"]["axis"], loaded.camera(d)["policy"]["optimized"])
        (ROOT / "web/beam.json").write_text(
            json.dumps(d, allow_nan=False, separators=(",", ":")) + "\n"
        )
    else:
        recorded(args.object, f"{args.clip:03d}", args.out)
