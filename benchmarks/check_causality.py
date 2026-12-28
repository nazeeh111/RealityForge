"""Poison a real development capture without changing any source file."""

from dataclasses import replace
from pathlib import Path
import sys
import numpy as np
from forge.sources import DEFAULT
from forge.world import Trial
from forge.engine import (
    Timer,
    calibrate,
    transport,
    prior_stress,
    matched_raw,
)
from forge.learn import train, ShapePrior
from forge.identify import Calibration
from .io import inputs
from .predict import MAIN, ABLATIONS
from .split import partition, load
from .transfer import prior


def run(folder, root):
    experiments, targets, tests = inputs(folder)
    cal = Calibration.prepare(experiments, targets)
    t = tests[0][1]
    pure, _ = train(cal)
    priorfit = ShapePrior.fit(experiments, targets)
    z = load(partition("BDLO2", root)[1][0])[1]
    z[2:, t.free] = np.nan
    masked = Trial.measured(t.chains, t.fixed, z)
    if t.to_dict() != masked.to_dict():
        raise AssertionError("A future response changed predictor inputs")
    for family in MAIN + ABLATIONS:
        world, states = calibrate(
            cal, family, prior("BDLO2") if family != "no_transfer" else (), budget=12
        )
        raw, _ = matched_raw(cal, world, states, Timer())

        def forecast(trial):
            output, state = world.forecast(trial)
            output.update(
                pure=pure.predict(trial),
                raw=raw.predict(trial, state),
                rigid=transport(trial),
            )
            output.update(prior_stress(trial, priorfit, world)[1])
            return output

        base = forecast(t)
        for k in (2, 70, 333):
            d = t.driver.copy()
            d[k + 1 :, t.fixed, 1] += 0.021
            later = forecast(replace(t, driver=d))
            error = max(
                np.abs(later[m][: k + 1] - x[: k + 1]).max() for m, x in base.items()
            )
            if error > 1e-10:
                raise AssertionError((family, k, error))
        print(family, len(base), "prefix checks passed", flush=True)


if __name__ == "__main__":
    run(
        Path(sys.argv[1]) / "input" / "BDLO2",
        Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT,
    )
