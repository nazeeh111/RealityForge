"""Local sessions, reconstruction and numerically portable simulator exports."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from benchmarks.io import digest, read
from benchmarks.metrics import score
from benchmarks.transfer import prior

from .capture import Capture
from .engine import calibrate
from .geometry import Law, compile_model, reconstruct
from .identify import Calibration
from .learn import Ridge
from .projection import project
from .world import Model, Trial, solve


def replay(doc):
    """Run an exported numeric world. No measurements after initialization."""
    if (
        doc.get("format") != "realityforge.world/1"
        or doc.get("units") != "m"
        or doc.get("up") != "z"
    ):
        raise ValueError("Expected realityforge.world/1 in metres, z up")
    t = Trial.parse(doc["trial"])
    w = doc["world"]
    models = [Model.parse(q["model"]) for q in w["members"]]
    if not 1 <= len(models) <= 12:
        raise ValueError("Invalid world count")
    from .endpoint_lab import boundary, correct

    if w.get("drift") and w.get("correction"):
        raise ValueError("Choose a single correction method")
    forecasts = np.stack(
        [solve(m, boundary(t, row))[0] for m, row in zip(models, w["members"])]
    )
    weights = np.asarray(w["weights"], dtype=float)
    if (
        weights.shape != (len(models),)
        or not np.all(weights >= 0)
        or not np.isclose(weights.sum(), 1.0, atol=1e-9)
    ):
        raise ValueError("Invalid mixture weights")
    y = np.einsum("b,btij->tij", weights, forecasts)
    if w.get("drift"):
        y = correct(t, forecasts, models, w, weights)
    if w.get("correction"):
        r = w["correction"]
        learner = Ridge(
            tuple(r["controls"]),
            r["kind"],
            r["yaw"],
            r["ridge"],
            np.array(r["center"]),
            np.array(r["scale"]),
            np.array(r["coef"]),
            np.array(r["offset"]),
            True,
        )
        y = project(learner.predict(t, (y, forecasts)), t, np.array(w["rest"]))
    if not np.isfinite(y).all():
        raise ValueError("Non-finite replay")
    return t, y


def csv_write(path, y, dt):
    with Path(path).open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["time_s"] + [f"{i}.{k}" for i in range(y.shape[1]) for k in "xyz"]
        )
        writer.writerows([i * dt, *row.ravel()] for i, row in enumerate(y))


def single(label, t, models, source, y=None, weights=None):
    if weights is None:
        weights = [1.0 / len(models)] * len(models)
    pack = {
        "family": "mechanics",
        "members": [{"law": law.to_dict(), "model": m.to_dict()} for law, m in models],
        "weights": weights,
    }
    return {
        "format": "realityforge.world/1",
        "units": "m",
        "up": "z",
        "trial": t.to_dict(),
        "world": pack,
        "label": label,
        "source": source,
        "observation": None if y is None else y.tolist(),
    }


def example():
    """Entirely generated. Recording analog uses a different discretization."""
    from benchmarks.probes import ACTIONS, experiment

    t = experiment(ACTIONS[0])
    d = t.driver.copy()
    s = np.linspace(0.0, 1.0, 321)
    curve = np.maximum(0, s - 0.005)
    rise = 0.5 - 0.5 * np.cos(np.pi * np.minimum(curve * 2.25, 1.0))
    wave = np.sin(2 * np.pi * curve) ** 2
    d = np.repeat(d[:1], len(s), 0)
    d[:, [0, 1], 1:] += np.stack([0.045 * rise, 0.114 * wave, 0.105 * rise], 1)[:, None]
    d[:, [9, 10], 1:] += np.stack([-0.026 * rise, -0.045 * rise, -0.065 * wave], 1)[
        :, None
    ]
    t = Trial(
        t.chains,
        0.01,
        t.start,
        d,
        t.frame,
        np.zeros((2, len(t.start[0])), dtype=bool) | d[:2, :, 0].astype(bool),
    )
    g = reconstruct(t.chains, t.material_frame, [t.start])
    laws = [
        Law(
            bend=1950.0,
            drag=2.0,
            material="set",
            memory=0.55,
            joint="lock",
            contact="socket",
        ),
        Law(bend=14500.0, branch=2.1, drag=3.2, contact="elastic", geometry="refined"),
        Law(bend=470.0, drag=1.6, contact="pivot", joint="hinge", material="cord"),
        Law(bend=5100.0, drag=2.0, material="set", memory=0.8, joint="fan", branch=2.0),
    ]
    models = [(p, compile_model(g, p, t)) for p in laws]
    truth = compile_model(
        g,
        Law(
            bend=8800.0,
            drag=2.3,
            branch=1.8,
            material="set",
            memory=0.22,
            contact="socket",
            geometry="refined",
        ),
        t,
        substeps=2,
        sweeps=15,
    )
    reference, _ = solve(truth, t)
    return single(
        "Branching harness",
        t,
        models,
        {
            "kind": "simulation",
            "label": "Synthetic · 100 Hz",
            "note": "Simulated reference with a finer mesh and different bending, damping and grip settings. No physical observation.",
        },
        reference,
        [0.42, 0.28, 0.12, 0.18],
    )


def reconstruct_capture(capture, calibration):
    trial = capture.trial()
    if calibration:
        if any(
            c.chains != trial.chains or abs(c.dt - trial.dt) > 1e-7 for c in calibration
        ):
            raise ValueError(
                "Match the landmark tree and sampling period across trials"
            )
        if (
            len({c.xyz.tobytes() for c in [capture, *calibration]})
            != len(calibration) + 1
        ):
            raise ValueError("Use disjoint experiments for calibration and playback")
        ts = [c.trial() for c in calibration]
        cal = Calibration.prepare(ts, [c.xyz for c in calibration])
        world, _ = calibrate(cal, transfer=prior())
        w = world.portable(trial)
        doc = {
            "format": "realityforge.world/1",
            "units": "m",
            "up": "z",
            "trial": trial.to_dict(),
            "world": w,
            "label": capture.label,
            "source": dict(capture.source, calibration_count=len(calibration)),
        }
        doc["hybrid"] = replay(doc)[1].tolist()
        doc["observation"] = capture.xyz.tolist()
        return doc
    g = reconstruct(trial.chains, trial.material_frame, [trial.start])
    laws = [
        Law(bend=2000.0),
        Law(bend=15000.0, geometry="refined", material="set", memory=0.5),
        Law(bend=480.0, material="cord", contact="pivot", joint="hinge"),
    ]
    return single(
        capture.label,
        trial,
        [(q, compile_model(g, q, trial)) for q in laws],
        dict(capture.source, calibration_count=0),
        capture.xyz,
    )


def study(run, name="DLO2", key="000"):
    """Open an already scored recording. Verify pairing and numeric replay."""
    if name not in (
        "DLO1",
        "DLO2",
        "DLO3",
        "DLO4",
        "DLO5",
        *[f"BDLO{i}" for i in range(1, 7)],
    ):
        raise ValueError("Invalid specimen")
    if not (len(key) == 3 and key.isdigit()):
        raise ValueError("A clip ID has three digits")
    folder = run / "quick" / name
    if not (folder / "score.json").is_file():
        folder = run / "predictions" / name
        if not (run / "scores/sequences.csv").is_file():
            raise ValueError("Score the recorded interaction before opening an overlay")
    truth = run / "outcome" / name
    src = read(truth / "sources.json")["targets"][int(key)]
    case = read(folder / (key + ".world.json"))
    t, sim = replay(case)
    meta = read(folder / "predictions.json")
    if (
        meta["inputs"] != digest(run / "input" / name / "index.json")
        or meta["files"][key] != digest(folder / (key + ".npz"))
        or src["response"] != digest(truth / (key + ".npz"))
    ):
        raise ValueError("Study digest changed")
    with np.load(folder / (key + ".npz"), allow_pickle=False) as arr:
        np.testing.assert_allclose(sim, arr["revision_hybrid"], atol=1e-9, rtol=0.0)
    with np.load(truth / (key + ".npz"), allow_pickle=False) as arr:
        y = arr["y"]
    np.testing.assert_array_equal(t.start, y[:2])
    np.testing.assert_array_equal(t.driver[:, t.fixed, 1:], y[:, t.fixed])
    title = "DEFT" if name.startswith("B") else "DEFORM"
    case.update(
        overlay="reference",
        label=f"{name} · Trial {int(key) + 1:02d}",
        source={
            "kind": "recorded",
            "label": title + " · 100 Hz",
            "note": src["source"],
            "calibration_count": 8,
            "sha256": src["sha256"],
        },
        hybrid=sim.tolist(),
        observation=y.tolist(),
        metrics=score(t, sim, y),
    )
    return case


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("example")
    build = sub.add_parser("reconstruct")
    build.add_argument("capture", type=Path)
    build.add_argument("--calibrate", type=Path, nargs="+", default=[])
    open_run = sub.add_parser("study")
    open_run.add_argument("run", type=Path)
    open_run.add_argument("--object", default="DLO2")
    open_run.add_argument("--clip", default="000")
    sim = sub.add_parser("replay")
    sim.add_argument("world", type=Path)
    for cmd in [generate, build, open_run, sim]:
        cmd.add_argument("--out", type=Path, required=True)
    opt = p.parse_args()
    if opt.command == "example":
        doc = example()
    elif opt.command == "study":
        doc = study(opt.run, opt.object, opt.clip)
    elif opt.command == "reconstruct":
        doc = reconstruct_capture(
            Capture.parse(read(opt.capture)),
            [Capture.parse(read(f)) for f in opt.calibrate],
        )
    else:
        trial, y = replay(read(opt.world))
        csv_write(opt.out, y, trial.dt)
        return
    with opt.out.open("x") as f:
        json.dump(doc, f, separators=(",", ":"), allow_nan=False)
    print(opt.out)


if __name__ == "__main__":
    main()
