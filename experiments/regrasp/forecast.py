"""Seal separate visibility budgets before scoring any motion.

A prediction function receives only a Trial, calibration-only state and,
for one extra measurement, a single separately addressed scalar.
"""

from __future__ import annotations

import sys
from dataclasses import replace

import numpy as np

from benchmarks.io import digest, dump, read
from forge.engine import Timer

from . import camera, data, models
from .roster import LOCK, NAMES, verify


def phases():
    other = {*models.MASKED, *models.SCALAR, "tcn", "tcn_aligned"}
    return {
        "visible": list(models.MASKED),
        **{k: [k] for k in models.SCALAR},
        "full": [k for k in models.methods() if k not in other],
        "neural": ["tcn", "tcn_aligned"],
    }


def validate(t, results, expected):
    if set(results) != set(expected):
        raise ValueError("Unexpected method list")
    failed = {}
    for k, x in list(results.items()):
        if x.shape != (*t.driver.shape[:2], 3):
            raise ValueError("Wrong number of predictions")
        if not np.isfinite(x).all() or np.max(np.abs(x)) > 10:
            failed[k] = "unstable"
            del results[k]
        elif not np.allclose(
            x[:2][t.observed], t.start[t.observed], atol=1e-10, rtol=0
        ) or not np.allclose(
            x[:, t.fixed], t.driver[:, t.fixed, 1:], atol=1e-10, rtol=0
        ):
            raise ValueError("Changed a measured start or imposed position in " + k)
    return failed


def prefix(t, predict, output, neural=False):
    peaks = {}
    for size in (3, 47, 211):
        q = replace(t, driver=t.driver[:size].copy())
        short = predict(q)[0]
        for k, x in output.items():
            if short[k].shape != x[:size].shape:
                raise ValueError("Wrong prefix shape")
            gap = float(np.abs(short[k] - x[:size]).max())
            if not np.isfinite(gap) or gap > (1e-4 if neural else 1e-9):
                raise AssertionError(
                    f"Unavailable future altered {k} at {size} by {gap} m"
                )
            peaks[k] = max(peaks.get(k, 0.0), gap)
    return peaks


def reader(priors, phase, value=None):
    if phase == "visible":

        def fn(t):
            out, p = models.complete(priors, t)
            axis, gain = p.proposal()
            return out, {
                "mean": p.mean,
                "covariance": p.cov,
                "axis": axis,
                "reduction": gain,
                "distance": p.fit_distance,
            }
    else:
        if phase not in models.SCALAR or value is None:
            raise ValueError("Expected one registered scalar")

        def fn(t):
            p = priors[0].condition(t)
            axis = (
                p.proposal()[0]
                if phase == "axis_selected"
                else np.eye(3)[models.SCALAR.index(phase)]
            )
            return {phase: models.scalar(t, p, axis, value)}, {}

    return fn


def previous(phase):
    names = list(phases())
    i = names.index(phase)
    return names[i - 1] if i else None


def predecessor(folder, phase):
    p = previous(phase)
    return digest(folder / "predictions" / p / "seal.json") if p else None


def header(folder, phase, manifest):
    return {
        "lock": digest(LOCK),
        "prepared": manifest,
        "previous": predecessor(folder, phase),
        "phase": phase,
        "methods": phases()[phase],
    }


def verify_phase(folder, phase, manifest, entry):
    base = folder / "predictions" / phase
    result = read(base / "seal.json")
    if result["header"] != header(folder, phase, manifest):
        raise ValueError("Forecast has wrong source, order or methods")
    clips = [r["key"] for r in entry["clips"] if "failure" not in r]
    if sorted(result["files"]) != sorted(clips):
        raise ValueError("Missing prediction")
    failed = result["failed"]
    if not set(failed) <= set(clips) or any(
        not set(group) <= set(phases()[phase]) or set(group.values()) - {"unstable"}
        for group in failed.values()
    ):
        raise ValueError("Unknown failure")
    for key, ref in result["files"].items():
        if digest(base / (key + ".npz")) != ref:
            raise ValueError("Modified prediction")
    expected = set(phases()[phase]) - set(failed.get(clips[0], {})) if clips else set()
    if set(result["prefix_max_m"]) != expected or any(
        not 0.0 <= gap <= (1e-4 if phase == "neural" else 1e-9)
        for gap in result["prefix_max_m"].values()
    ):
        raise ValueError("Missing prefix evidence")
    return result


def forecast_object(folder, meta, entry, manifest, neural=False):
    begin = data.clock()
    ts, ys = data.fit_set(folder, meta, entry)
    if neural:
        import torch

        from .network import fit

        torch.set_num_threads(1)
        verify_phase(folder, "full", manifest, entry)
    schedules = ["neural"] if neural else [k for k in phases() if k != "neural"]
    priors = None
    for phase in schedules:
        stage = data.clock()
        dest = folder / "predictions" / phase
        if (dest / "seal.json").is_file():
            verify_phase(folder, phase, manifest, entry)
            continue
        timer = Timer()
        details = {}
        if phase == "full":
            system = models.fit(ts, ys, meta["grips"], timer)
            details = {k: w.diagnostics for k, w in system.worlds.items()}

            def predict(t, timer=None, system=system):
                out, trace = models.full(system, t, timer)
                return out, {"trace": trace}
        elif phase == "neural":
            timer.start()
            net, details = fit(ts, ys, meta["grips"])
            details["torch"] = str(torch.__version__)
            timer.stop("training")

            def predict(t, net=net):
                return net(t), {}
        elif priors is None:
            timer.start()
            priors = models.completion_prior(ts, ys)
            timer.stop("completion_fit")
        failures, files, gaps = {}, {}, {}
        expected = phases()[phase]
        for row in entry["clips"]:
            if "failure" in row:
                continue
            key = row["key"]
            mode = "full" if phase in ("full", "neural") else "visible"
            t = data.inputs(folder, meta, row, mode)
            if mode == "visible":
                value = (
                    None if phase == "visible" else data.observation(folder, row, phase)
                )
                predict = reader(priors, phase, value)
            if phase == "full":
                out, extra = predict(t, timer)
            else:
                timer.start()
                out, extra = predict(t)
                timer.stop("rollout")
            failed = validate(t, out, expected)
            if failed:
                failures[key] = failed
            if not files:
                gaps = prefix(t, predict, out, neural)
            if phase == "full":
                timer.start()
                extra["camera"] = camera.commit(t, out.get(models.PRIMARY))
                timer.stop("camera")
            files[key] = data.deposit(dest / (key + ".npz"), **out, **extra)
        dump(
            dest / "seal.json",
            {
                "header": header(folder, phase, manifest),
                "files": files,
                "failed": failures,
                "prefix_max_m": gaps,
                "details": details,
                "times": timer.costs,
                "cost": data.cost(stage),
            },
        )
        verify_phase(folder, phase, manifest, entry)
        print(folder.name, phase, len(files), "committed", flush=True)
    print(folder.name, "elapsed", round(data.cost(begin)["wall_s"], 2), flush=True)


def predict(run=data.RUN, neural=False):
    roster = verify()
    entries = data.manifest(run)
    manifest = digest(run / "prepared.json")
    begin = data.clock()
    receipt = run / ("neural.json" if neural else "nonneural.json")
    if neural:
        verify_pass(run, False)
    if receipt.exists():
        verify_pass(run, neural)
        print("Existing pass verified.")
        return
    for name in NAMES:
        forecast_object(run / name, roster[name], entries[name], manifest, neural)
    last = "neural" if neural else "full"
    dump(
        receipt,
        {
            "manifests": {
                n: digest(run / n / "predictions" / last / "seal.json") for n in NAMES
            },
            "prepared": manifest,
            "cost": data.cost(begin),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
        },
    )
    verify_pass(run, neural)


def verify_pass(run, neural):
    entries = data.manifest(run)
    result = read(run / ("neural.json" if neural else "nonneural.json"))
    manifest = digest(run / "prepared.json")
    last = "neural" if neural else "full"
    if result["prepared"] != manifest or result["manifests"] != {
        n: digest(run / n / "predictions" / last / "seal.json") for n in NAMES
    }:
        raise ValueError("Changed pass commitment")
    return {
        name: {
            phase: verify_phase(run / name, phase, manifest, entries[name])
            for phase in phases()
            if (phase == "neural") == neural
        }
        for name in NAMES
    }
