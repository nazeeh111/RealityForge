"""One optional measured landmark on a double fork.

Use 'fit' on eight separate calibration captures. 'advise' takes a world
with two poses and two anchor trajectories, before the next observation.
'pair' makes a local viewing session and adds estimates with and without
the selected delayed signal. 'study' opens only a fully sealed test pair.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.io import digest, read
from experiments.branches.data import ROSTER, fingerprints, manifest, masked, read_np
from experiments.branches.fit import PRIMARY, Linear, combine
from experiments.branches.models import Features
from experiments.branches.run import head, seal, verify_fit, verify_lock
from experiments.branches.sensor import Advisor, compensate, fit_advisor, restore
from experiments.branches.topology import Chart

from .capture import Capture
from .geometry import Law, compile_model, reconstruct
from .lab import csv_write, single
from .world import Trial


def write(path, doc):
    payload = json.dumps(doc, allow_nan=False, separators=(",", ":"))
    with path.open("x") as f:
        f.write(payload)


def capture(path):
    c = Capture.parse(read(path))
    if not 16 <= len(c.xyz) <= 600:
        raise ValueError("Use 16 to 600 complete samples at 30 Hz")
    Chart.build(c.trial())
    return c


def fitted(paths):
    if len(paths) != 8:
        raise ValueError("Supply eight calibration takes in a fixed order")
    clips = [capture(p) for p in paths]
    seen = set()
    for c in clips:
        h = fingerprints(c.xyz)
        if h & seen:
            raise ValueError(
                "Shared calibration samples detected. Use disjoint captures."
            )
        seen.update(h)
    fs = [Features.build(c.trial()) for c in clips]
    a = fit_advisor(fs, [c.xyz for c in clips])
    return {
        "format": "realityforge.observer/1",
        "units": "m",
        "up": "z",
        "advisor": a.write(),
        "calibration_windows": sorted(s.hex() for s in seen),
    }


def reader(path):
    if path.stat().st_size > 32 * 1024**2:
        raise ValueError("Use a local numeric observer fit under 32 MiB")
    d = read(path)
    if (d["format"], d["units"], d["up"]) != ("realityforge.observer/1", "m", "z"):
        raise ValueError("Use a metric observer fit")
    return Advisor.read(d["advisor"]), set(d["calibration_windows"])


def compressed(a):
    """Deployment-only matrices. Exclude training trajectories and controls."""
    slot = a.stats["slot"]
    return {
        "slot": slot,
        "weights": a.model.weights["revision"]["coupled"].tolist(),
        "gain": a.gains[PRIMARY][slot].tolist(),
        "head": {k: v.tolist() for k, v in vars(a.model.readout[PRIMARY]).items()},
    }


def program(t, fit):
    return {
        "format": "realityforge.observer-replay/1",
        "units": "m",
        "up": "z",
        "trial": t.to_dict(),
        "fit": fit,
    }


def observe_replay(doc, trace=None):
    if (doc["format"], doc["units"], doc["up"]) != (
        "realityforge.observer-replay/1",
        "m",
        "z",
    ):
        raise ValueError("Use a metric observer replay")
    t = Trial.parse(doc["trial"])
    if not 16 <= len(t.driver) <= 600:
        raise ValueError("Use a 30 Hz take between 16 and 600 samples")
    f = Features.build(t)
    z = doc["fit"]
    slot = z["slot"]
    n = f.base.shape[1]
    k = f.history.shape[1] + 3 * n
    if type(slot) is not int or not 0 <= slot < len(f.chart.sites):
        raise ValueError("Invalid sensor location")

    def value(x, shape):
        y = np.asarray(x, dtype=float)
        if y.shape != shape or not np.isfinite(y).all():
            raise ValueError("Incompatible observer weights")
        return y

    lin = z["head"]
    h = Linear(
        value(lin["mu"], (k,)),
        value(lin["std"], (k,)),
        value(lin["coef"], (k, 3 * n)),
        value(lin["offset"], (3 * n,)),
    )
    if np.min(h.std) <= 0:
        raise ValueError("Nonpositive feature scale")
    x = combine(f.bank["revision"], value(z["weights"], (n, 12)))
    u = h.apply(f, x)
    u[:2] = 0.0
    u[:, f.chart.mesh.fixed] = 0.0
    gain = value(z["gain"], (9, 3 * n))
    if trace is not None:
        u = compensate(f, u, gain, slot, trace)
    response = restore(f, u)
    if not np.isfinite(response).all():
        raise ValueError("Invalid estimate")
    return t, response


def load_trace(path, t):
    if path is None:
        return None
    with path.open() as stream:
        if stream.readline().strip() != "time_s,x_m,y_m,z_m":
            raise ValueError("Use header time_s,x_m,y_m,z_m")
        data = np.loadtxt(stream, delimiter=",")
    if data.shape != (len(t.driver) - 1, 4) or not np.allclose(
        data[:, 0], t.dt * np.arange(len(data)), rtol=0, atol=1.0e-6
    ):
        raise ValueError("Use a clock from zero through the penultimate sample")
    return data[:, 1:]


def advice(c, a):
    if a.model.grid != c.mesh.chains:
        raise ValueError("Use the same double-fork layout as calibration")
    slot = a.stats["slot"]
    return {
        "fit": compressed(a),
        "point": c.observed_sites[slot],
        "slot": slot,
        "delay_frames": 1,
        "score_ids": c.scored,
        "locations": [
            {
                "point": i,
                "kind": "junction" if j < 2 else "tip",
                "validation_mm": float(m),
            }
            for j, (i, m) in enumerate(
                zip(c.observed_sites, a.stats["mean_mm"], strict=True)
            )
        ],
    }


def pair(c, a, history=None):
    x = Features.build(c.raw)
    details = advice(c, a)
    raw, forecasts = a.open_loop(x)
    if history is None:
        return forecasts[PRIMARY], None, details
    sensed = a.observe(x, raw, details["slot"], history, False)[PRIMARY]
    return forecasts[PRIMARY], sensed, details


def report(t, y, curves, label, source):
    x, z, info = curves
    if x.shape != z.shape or x.shape != y.shape or not np.isfinite([x, z, y]).all():
        raise ValueError("Incompatible observation and predictions")
    for name, p in [("open", x), ("assisted", z)]:
        np.testing.assert_allclose(p[:2], t.start, atol=1.0e-9, rtol=0)
        np.testing.assert_allclose(p[:, t.fixed], y[:, t.fixed], atol=1.0e-9, rtol=0)
        info[name + "_mm"] = float(
            1000.0 * np.linalg.norm((p - y)[2:, info["score_ids"]], axis=2).mean()
        )
    # Independent, editable, pose-derived models run in the browser. Archived
    # numerical estimators are intentionally kept out of simulator exports.
    g = reconstruct(t.chains, t.material_frame, [t.start])
    choices = [
        Law(bend=650.0, material="cord", joint="hinge"),
        Law(geometry="pose", bend=4200.0, material="set", memory=0.7, drag=2.4),
        Law(bend=22000.0, material="set", joint="lock", memory=1.0, drag=5.8),
    ]
    doc = single(
        label,
        t,
        [(m, compile_model(g, m, t, substeps=4, sweeps=12)) for m in choices],
        dict(
            source,
            calibration_count=0,
            note="Two stored estimates use eight full calibration motions. The three editable models use only the initial poses. No independent contact labels.",
        ),
        y,
    )
    doc["monitor"] = {**info, "open": x.tolist(), "assisted": z.tolist()}
    return doc


def study(run, key):
    verify_lock(run)
    for mode in ("open", "sensor"):
        seal(run, mode)
    if key not in {r["key"] for r in read(ROSTER) if r["role"] == "test"}:
        raise ValueError("Unknown held-out action")
    row = next(r for r in manifest(run)["targets"] if r["key"] == key)
    if row.get("failure"):
        raise ValueError(row["failure"])
    group = row["group"]
    t = masked(run, row)
    c = Chart.build(t)
    a = head(run, group, verify_fit(run)[group]["file"])
    info = advice(c, a)
    ref = next(r for r in read(run / "outcome/index.json") if r["key"] == key)
    y = read_np(run / "outcome" / (key + ".npz"), ref["y"], "y")
    out = []
    for mode in ("open", "sensor"):
        with np.load(run / mode / (key + ".npz"), allow_pickle=False) as z:
            out.append(z[PRIMARY])
    return report(
        t,
        y,
        (*out, info),
        key,
        {
            "kind": "markerless",
            "label": "TrackDeform3D · two anchor proxies",
            "sha256": ref["y"],
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options = p.add_subparsers(dest="cmd", required=True)
    for cmd in ("fit", "advise", "predict", "pair", "study", "replay"):
        q = options.add_parser(cmd)
        if cmd != "advise":
            q.add_argument("--out", type=Path, required=True)
        if cmd == "replay":
            q.add_argument("program", type=Path)
            q.add_argument("--sensor", type=Path)
        elif cmd == "fit":
            q.add_argument("--calibrate", nargs=8, type=Path, required=True)
        elif cmd == "study":
            q.add_argument("--run", type=Path, required=True)
            q.add_argument("--key", required=True)
        else:
            q.add_argument("--fit", type=Path, required=True)
            if cmd == "pair":
                q.add_argument("--capture", type=Path, required=True)
            else:
                q.add_argument("--world", type=Path, required=True)
            if cmd == "predict":
                q.add_argument(
                    "--sensor",
                    type=Path,
                    help="Optional time_s,x_m,y_m,z_m through the penultimate sample",
                )
    opts = p.parse_args()
    if opts.cmd == "replay":
        if opts.program.stat().st_size > 32 * 1024**2:
            p.error("Select a local simulator under 32 MiB")
        d = read(opts.program)
        t = Trial.parse(d["trial"])
        _, prediction = observe_replay(d, load_trace(opts.sensor, t))
        csv_write(opts.out, prediction, t.dt)
        return
    if opts.cmd == "fit":
        doc = fitted(opts.calibrate)
        print("Selected slot", doc["advisor"]["stats"]["slot"])
    elif opts.cmd == "study":
        doc = study(opts.run, opts.key)
    else:
        a, known = reader(opts.fit)
        if opts.cmd in ("advise", "predict"):
            d = read(opts.world)
            if (d.get("format"), d.get("units"), d.get("up")) != (
                "realityforge.world/1",
                "m",
                "z",
            ):
                p.error("Expected a world with a metric trial")
            t = Trial.parse(d["trial"])
            if not 16 <= len(t.driver) <= 600:
                p.error("Use 16 to 600 frames")
            c = Chart.build(t)
            print(
                json.dumps(
                    {k: v for k, v in advice(c, a).items() if k != "fit"}, indent=2
                )
            )
            if opts.cmd == "predict":
                trace = load_trace(opts.sensor, t)
                x, z, _ = pair(c, a, trace)
                csv_write(opts.out, x if z is None else z, t.dt)
            return
        clip = capture(opts.capture)
        if known.intersection(h.hex() for h in fingerprints(clip.xyz)):
            p.error("The requested comparison overlaps calibration")
        c = Chart.build(clip.trial())
        info = advice(c, a)
        curves = pair(c, a, clip.xyz[:-1, info["point"]])
        doc = report(
            c.raw,
            clip.xyz,
            curves,
            clip.label,
            {**clip.source, "sha256": digest(opts.capture)},
        )
    if "monitor" in doc:
        print(
            {
                k: v
                for k, v in doc["monitor"].items()
                if k not in ("open", "assisted", "fit")
            }
        )
    write(opts.out, doc)


if __name__ == "__main__":
    main()
