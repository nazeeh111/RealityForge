"""Forecast from one input directory. The evaluator lives in a separate module."""

from __future__ import annotations
import numpy as np

from forge.identify import Calibration
from forge.engine import (
    Timer,
    stationary,
    transport,
    calibrate,
    matched_raw,
    prior_stress,
)
from forge.learn import train, ShapePrior
from forge.projection import project
from forge.sources import DEV
from .transfer import prior
from .io import inputs, dump, save, digest

MAIN = ("fixed", "preload", "revision")
ABLATIONS = ("no_geometry", "no_contact", "no_material", "no_inverse", "no_transfer")
PRIMARY = "revision_hybrid"
RIVALS = tuple(
    [
        p + "_" + m
        for p in ("fixed", "preload")
        for m in ("best", "mean", "linear", "hybrid", "raw")
    ]
    + ["delay", "delay_projected", "tcn"]
)
BASE = ("stationary", "rigid", "delay", "delay_projected")
DEFAULT_METHODS = (
    BASE
    + tuple(
        p + "_" + m for p in MAIN for m in ("best", "mean", "linear", "hybrid", "raw")
    )
    + ABLATIONS
    + ("chord", "prior")
)


def predict(input_dir, destination, name, quick=False, portable=False):
    timer = Timer()
    timer.start()
    trials, ys, probes = inputs(input_dir)
    timer.stop("read_inputs")
    timer.start()
    cal = Calibration.prepare(trials, ys)
    shape_prior = ShapePrior.fit(trials, ys)
    bank = prior(name if name in DEV else None)
    timer.stop("reconstruction")
    rows = {i["id"]: {} for i, t in probes}
    details, failures = {}, {}
    if not quick:
        for layout in sorted({tuple(t.fixed) for i, t in probes}):
            timer.start()
            learner, params = train(cal, controls=list(layout))
            timer.stop("delay/training")
            details["delay" + str(len(layout))] = params[0]
            for i, t in probes:
                if tuple(t.fixed) != layout:
                    continue
                timer.start()
                y = learner.predict(t)
                rows[i["id"]].update(
                    stationary=stationary(t),
                    rigid=transport(t),
                    delay=y,
                    delay_projected=project(y, t, cal.geometry.rest),
                )
                timer.stop("delay/baselines")
    for p in ("revision",) if quick else MAIN + ABLATIONS:
        try:
            world, states = calibrate(
                cal, p, () if p == "no_transfer" else bank, timer=timer
            )
            details[p] = world.diagnostics
            if p in MAIN and not quick:
                raw, params = matched_raw(cal, world, states, timer)
                details[p]["raw"] = params
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            failures[p] = str(exc)
            continue
        for i, t in probes:
            key = i["id"]
            if quick and key != "000":
                continue
            output = rows[key]
            try:
                predictions, state = world.forecast(t, timer)
                if p in MAIN:
                    for kind, y in predictions.items():
                        output[p + "_" + kind] = y
                    if not quick:
                        timer.start()
                        output[p + "_raw"] = project(
                            raw.predict(t, state), t, cal.geometry.rest
                        )
                        timer.stop(p + "/raw")
                else:
                    output[p] = predictions["hybrid"]
                if p == "revision":
                    if not quick:
                        timer.start()
                        j, stress = prior_stress(t, shape_prior, world)
                        output.update(stress)
                        timer.stop("completion")
                    if portable or quick:
                        dump(
                            destination / (key + ".world.json"),
                            {
                                "format": "realityforge.world/1",
                                "trial": t.to_dict(),
                                "world": world.portable(t),
                                "units": "m",
                                "up": "z",
                            },
                        )
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                failures[p + "/" + key] = str(exc)
        print(name, p, "complete", flush=True)
    index = {}
    for key, arrays in rows.items():
        if quick and key != "000":
            continue
        path = destination / (key + ".npz")
        save(path, **arrays)
        index[key] = digest(path)
    dump(
        destination / "predictions.json",
        dict(
            object=name,
            inputs=digest(input_dir / "index.json"),
            files=index,
            fit=details,
            costs=timer.costs,
            failures=failures,
            quick=quick,
        ),
    )
