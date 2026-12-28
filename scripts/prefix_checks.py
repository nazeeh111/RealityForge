"""Availability checks for the optional causal TCN and DEFT references."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks.deft import predict, setup
from benchmarks.io import inputs
from forge.sources import DEFAULT


def changed(t, k):
    driver = t.driver.copy()
    driver[k + 1 :, t.fixed, 1] += 0.02
    return replace(t, driver=driver)


def run(method, root, deft):
    import torch

    torch.set_num_threads(1)
    ts, y, tests = inputs(root / "input/BDLO2")
    t = tests[0][1]
    if method == "tcn":
        from benchmarks.neural import fit

        rec, _ = fit(ts, y, t.fixed)
        baseline = rec(t)
        for k in (20, 70, 220):
            altered = rec(changed(t, k))
            np.testing.assert_allclose(
                baseline[: k + 1], altered[: k + 1], rtol=0, atol=1.0e-10
            )
            if np.max(np.abs(baseline[k + 1 :] - altered[k + 1 :])) < 0.01:
                raise ValueError("Disturbed drive had no effect on the forecast")
            print("TCN identical prefix", k)
    else:
        t, u = [
            replace(trial, driver=trial.driver[:10].copy()) for _, trial in tests[:2]
        ]
        engine = setup(deft, "BDLO2", False, 2, True)
        base = predict(engine, [t, u])
        for k in (2, 4, 7):
            perturbed = predict(engine, [changed(t, k), u])
            np.testing.assert_allclose(
                perturbed[:, : k + 1], base[:, : k + 1], rtol=0, atol=1.0e-10
            )
            print(
                "DEFT identical prefix",
                k,
                "companion displacement mm",
                1000 * np.abs(perturbed[1] - base[1]).max(),
            )
        other = predict(engine, [t, t])
        print(
            "Companion change, maximum component mm",
            1000 * np.max(np.abs(base[0] - other[0])),
        )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("method", choices=("deft", "tcn"))
    p.add_argument("--run", type=Path, default=DEFAULT / "dev")
    p.add_argument("--deft", type=Path, default=DEFAULT / "DEFT")
    cfg = p.parse_args()
    run(cfg.method, cfg.run, cfg.deft)
