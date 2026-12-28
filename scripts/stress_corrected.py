"""Exploratory correction to the frozen simulation-only stress runner.

The archived runner confused the normalized settings tuple with a scene
including dt. That changed radius. Only friction should change. This file
retains the same draws in the same order. No recorded-data methods change.
"""

from dataclasses import replace

import numpy as np

from benchmarks.io import dump
from benchmarks.probes import ACTIONS, experiment, study, suite, worlds
from forge.world import solve


def run():
    rng = np.random.default_rng(21457)
    baseline, _ = suite(False)
    sets = []
    for j in range(24):
        truth = []
        for model in worlds(experiment(ACTIONS[0]), bool(j % 2)):
            settings = list(model.settings)
            settings[:2] = [2, 16]
            settings[2] *= rng.uniform(0.55, 1.45)
            settings[5] = rng.uniform(0.08, 0.8)
            if settings[6] != 0.004:
                raise ValueError("Marker radius must remain 4 mm")
            if settings[4] > -999:
                settings[4] += rng.uniform(-0.012, 0.012)
            if settings[7] > 0:
                settings[7] *= rng.uniform(0.85, 1.15)
                settings[8:11] = np.array(settings[8:11]) + rng.uniform(
                    -0.014, 0.014, 3
                )
            links = model.links.copy()
            bends = model.bends.copy()
            bends[:, 4] *= rng.uniform(0.55, 1.65)
            links[:, 2] *= rng.uniform(0.992, 1.008)
            truth.append(
                replace(model, settings=tuple(settings), links=links, bends=bends)
            )
        y = (
            np.array([[solve(m, experiment(a))[0] for m in truth] for a in ACTIONS])
            * 1000.0
        )
        sets.append(study(baseline, y)["mean"])
        print(j, sets[-1], flush=True)
    return {
        "seed": 21457,
        "sets": sets,
        "simulation_only": True,
        "corrected_friction": True,
    }


if __name__ == "__main__":
    import sys

    dump(sys.argv[1], run())
