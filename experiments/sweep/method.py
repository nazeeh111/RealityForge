"""Calibrate four base predictors, then fit separate observation schedules.

Each mechanical family uses the same bank size, rank rule, calibration
motions and number of deployed solves. Measurements do not enter fitting
at prediction time. Each readout receives only its own one-channel stream.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from benchmarks.transfer import prior
from forge.engine import Timer, calibrate, transport
from forge.identify import Calibration
from forge.learn import train
from forge.projection import project

from .packet import Filter, Plan, residual, scored, sites

BASES = ("transport", "delay", "preload", "revision")
PRIMARY = "revision_cycle"


def channels(t):
    """Every distinct sensor stream, shared only between identical budgets."""
    ids = sites(t)
    plans = {
        "cycle": Plan(ids),
        "burst": Plan(ids, "burst"),
        "slow": Plan(ids, delay=10),
    }
    plans.update({f"point{v}": Plan((v,), "static") for v in ids})
    return plans


def specs(t):
    ids = sites(t)
    modes = {
        "cycle": ("cycle", Plan(ids), "learn"),
        "tied": ("cycle", Plan(ids), "tied"),
        "burst": ("burst", Plan(ids, "burst"), "learn"),
        "slow": ("slow", Plan(ids, delay=10), "learn"),
        "hold": ("cycle", Plan(ids), "harmonic"),
        "linear": ("cycle", Plan(ids), "linear"),
        "instant": ("cycle", Plan(ids), "instant"),
        "zero_prior": ("cycle", Plan(ids), "blind"),
    }
    for v in ids:
        modes[f"short{v}"] = (f"point{v}", Plan((v,), "static"), "learn")
        modes[f"wide{v}"] = (f"point{v}", Plan((v,) * len(ids), "static"), "learn")
    return modes


def methods(t):
    labels = [*specs(t), "open", "selected", "unprojected"]
    return [f"{b}_{m}" for b in BASES for m in labels] + [
        "preload_physics",
        "revision_physics",
    ]


@dataclass
class System:
    rest: np.ndarray
    models: dict
    heads: dict
    selected: dict
    details: dict

    def prior(self, t, clock=None):
        """See the two grip pairs and starting pose only."""
        timer = clock or Timer()
        timer.start()
        out = {
            "transport": transport(t),
            "delay": project(self.models["delay"].predict(t), t, self.rest),
        }
        timer.stop("baseline")
        for name in ("preload", "revision"):
            z, _ = self.models[name].forecast(t, timer)
            out[name] = z["hybrid"]
            out[name + "_physics"] = z["mean"]
        return out

    def observe(self, t, base, which, packets, clock=None):
        """One budget at a time. Estimates are stateless between calls."""
        timer = clock or Timer()
        result = {}
        for name in BASES:
            for mode, (source, gain) in self.heads[name].items():
                if source != which:
                    continue
                timer.start()
                p = gain.apply(t, base[name], packets, False)
                value = project(p, t, self.rest)
                timer.stop(name + "/" + mode.rstrip("0123456789"))
                result[name + "_" + mode] = value
                if mode == "cycle":
                    result[name + "_unprojected"] = p
                if mode == self.selected[name]:
                    result[name + "_selected"] = value
        return result


def prepare(ts, ys, name, clock=None):
    """Use only the same eight complete calibration clips per specimen."""
    if len(ts) != 8 or len(ys) != 8:
        raise ValueError("Eight calibration motions needed")
    timer = clock or Timer()
    timer.start()
    cal = Calibration.prepare(ts, ys)
    rest = cal.geometry.rest
    bank = prior(name)
    timer.stop("geometry")
    timer.start()
    delay, _ = train(cal)
    bases = {
        "transport": [transport(t) for t in ts],
        "delay": [project(delay.predict(t), t, rest) for t in ts],
    }
    timer.stop("delay")
    models = {"delay": delay}
    details = {}
    for key in ("preload", "revision"):
        model, states = calibrate(cal, key, bank, timer=timer)
        models[key] = model
        timer.start()
        bases[key] = [
            project(model.learner.predict(t, s), t, rest)
            for t, s in zip(ts, states, strict=True)
        ]
        timer.stop(key + "/calibration_forecasts")
        details[key] = {
            "structures": model.diagnostics["structures"],
            "rollouts": model.diagnostics["attempted_physical_rollouts"],
            "learner": [
                model.learner.kind,
                bool(model.learner.yaw),
                float(model.learner.ridge),
            ],
        }
    heads = {}
    selected = {}
    details["fixed_in_sample_mm"] = {}
    for key in BASES:
        timer.start()
        errs = [residual(t, p, y) for t, p, y in zip(ts, bases[key], ys, strict=True)]
        heads[key] = {}
        scores = {}
        for mode, (source, plan, variant) in specs(ts[0]).items():
            gain = Filter.fit(ts[0], errs, plan, rest, variant)
            heads[key][mode] = (source, gain)
            if source.startswith("point"):
                # In-sample site selection only. The scorer also reports
                # stronger and explicitly unattainable hindsight controls.
                vals = []
                for t, p, y in zip(ts, bases[key], ys, strict=True):
                    z = gain.apply(t, p, y[plan.index(t)])
                    vals.append(np.linalg.norm((z - y)[2:, scored(t)], axis=2).mean())
                scores[mode] = float(1000 * np.mean(vals))
        selected[key] = min(scores, key=scores.get)
        details["fixed_in_sample_mm"][key] = scores
        timer.stop(key + "/observation_fit")
    details["fixed_choice"] = selected
    return System(rest, models, heads, selected, details)
