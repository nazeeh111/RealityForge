"""Portable endpoint-only experiments for the camera transfer test.

Build the mechanical model found in the first markerless study from just
two poses. Always score synthetic tangent points as unobserved responses.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks.io import digest, read
from benchmarks.metrics import score

from .balance import hold, member, prescribed, shape
from .capture import Capture
from .endpoint import MENUS, feature_history
from .projection import project
from .world import solve

RULE = "cross_memory_both_gated"


def boundary(t, model):
    if not model.get("tangent", False):
        return t
    path = t.chains[0]
    if len(t.chains) != 1 or len(path) < 5 or path != list(range(len(path))):
        raise ValueError("The endpoint tangent assumes an ordered chain")
    u = t.driver.copy()
    for i, j in ((0, 1), (-1, -2)):
        active = (u[:, i, 0] > 0) & (u[:, j, 0] == 0)
        u[active, j, 0] = 1
        u[active, j, 1:] = u[active, i, 1:] + (t.start[1, j] - t.start[1, i])
        for f in (0, 1):
            if active[f]:
                u[f, j, 1:] = t.start[f, j]
    return replace(t, driver=u)


def correct(t, forecasts, models, manifest, weights):
    if manifest["drift"] != RULE:
        raise ValueError("Unknown stationary correction")
    fields = shape(t)
    _geometry, lengths, _, _, _, yaw, _ = fields
    if len(forecasts) != len(models) or not len(models):
        raise ValueError("Missing corrected member")
    # Recreate the stationary counterfactual. No predicted free sequence is
    # stored in the simulator package.
    _, gate = feature_history(t, fields)
    offsets = []
    for m, doc in zip(models, manifest["members"]):
        frozen = hold(boundary(t, doc))
        y = solve(m, frozen)[0]
        offsets.append((t.start[1] - y) @ yaw)
    combined = np.einsum(
        "m,mfnc->fnc", weights, forecasts + gate[None] * np.stack(offsets)
    )
    return project(prescribed(t, combined), t, lengths)


def build(t):
    g = shape(t)[0]
    models = []
    # Four distinct cases. Collapsing equal copies preserves their total mass.
    for material, rate, tangent in dict.fromkeys(MENUS[RULE.removesuffix("_gated")]):
        m, _ = member(g, t, material, rate, tangent)
        models.append(
            {
                "tangent": tangent,
                "law": {
                    "bend": rate,
                    "drag": 2.4,
                    "geometry": "pose",
                    "material": "set",
                    "contact": "translated tangent" if tangent else "point",
                },
                "model": m.to_dict(),
            }
        )
    return {
        "format": "realityforge.world/1",
        "units": "m",
        "up": "z",
        "trial": t.to_dict(),
        "label": "Endpoint experiment",
        "world": {
            "family": "endpoints",
            "drift": RULE,
            "members": models,
            "weights": [1.0 / len(models)] * len(models),
        },
        "source": {
            "kind": "forecast",
            "calibration_count": 0,
            "note": "Two endpoint paths. Inside neighbors in a fixed-tangent member are generated from the starting offsets and still count in the error. The correction assumes diminished drift for faster starts and larger motions.",
        },
    }


def overlay(t, y, name, source):
    from .lab import replay

    doc = build(t)
    _, x = replay(doc)
    doc.update(
        label=name, hybrid=x.tolist(), observation=y.tolist(), metrics=score(t, x, y)
    )
    note = doc["source"]["note"]
    doc["source"].update(source)
    doc["source"]["note"] = str(source.get("note", "")) + " " + note
    return doc


def camera(run, key):
    from scripts.markerless import LOCK, committed, stream

    seal = read(run / "sealed.json")
    if (
        seal["lock"] != digest(LOCK)
        or seal["index"] != digest(run / "masked/index.json")
        or seal["training"] != digest(run / "heads.json")
    ):
        raise ValueError("Changed experiment")
    if key not in seal["receipts"] or "/" in key or ".." in key:
        raise ValueError("Unknown trial key")
    item = next(i for i in read(run / "masked/index.json")["clips"] if i["key"] == key)
    if digest(run / "forecast" / (key + ".json")) != seal["receipts"][key]:
        raise ValueError("Different receipt")
    committed(run, item, seal["training"])
    t = stream(run / "masked" / (key + ".npz"), item["input"])
    ref = next(i for i in read(run / "observed/index.json")["items"] if i["key"] == key)
    path = run / "observed" / (key + ".npz")
    if digest(path) != ref["result"]:
        raise ValueError("Different observed sequence")
    with np.load(path, allow_pickle=False) as a:
        y = a["y"]
    np.testing.assert_array_equal(t.start, y[:2])
    np.testing.assert_array_equal(t.driver[:, t.fixed, 1:], y[:, t.fixed])
    doc = overlay(
        t,
        y,
        key,
        {
            "kind": "markerless",
            "label": "TrackDeform3D · 30 Hz",
            "note": "Agreement with raw tracked positions. Sensor errors and tracking constraints can affect these observations.",
        },
    )
    with np.load(run / "forecast" / (key + ".npz"), allow_pickle=False) as arr:
        np.testing.assert_allclose(doc["hybrid"], arr[RULE], atol=1.0e-9, rtol=0)
    return doc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--capture", type=Path)
    g.add_argument("--run", type=Path)
    p.add_argument("--key", default="rope-000-000")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.capture:
        c = Capture.parse(read(args.capture))
        if len(c.xyz) < 7 or abs(c.dt - 1 / 30) > 1.0e-6:
            p.error(
                "Use a uniformly sampled 30 Hz metric trajectory of at least seven frames"
            )
        doc = overlay(c.trial(), c.xyz, c.label, c.source)
    else:
        doc = camera(args.run, args.key)
    with args.out.open("x") as f:
        json.dump(doc, f, allow_nan=False, separators=(",", ":"))
    print(args.out, doc["metrics"]["mm"], "mm against the observed free points")


if __name__ == "__main__":
    main()
