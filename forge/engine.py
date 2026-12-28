"""End-to-end structural selection and forecasts on inputs without ground truth."""

from dataclasses import dataclass
from time import perf_counter, process_time
import numpy as np

from .world import axes, Trial
from .identify import fit, weights, ensemble, cost
from .learn import train
from .projection import project


class Timer:
    def __init__(self):
        self.costs = {}

    def start(self):
        self.before = (perf_counter(), process_time())

    def stop(self, phase):
        wall = perf_counter() - self.before[0]
        cpu = process_time() - self.before[1]
        row = self.costs.setdefault(phase, dict(calls=0, wall_s=0.0, cpu_s=0.0))
        row["calls"] += 1
        row["wall_s"] += wall
        row["cpu_s"] += cpu


def transport(t):
    """Move the initial shape with the center and yaw of the grip chord."""
    u = t.driver[:, :, 1:]
    r = axes(u, t.frame)
    a, b = t.frame
    center = 0.5 * (u[:, a : a + 1] + u[:, b : b + 1])
    x = ((t.start[1] - center[1]) @ r[1]) @ r.transpose(0, 2, 1) + center
    driven = t.driver[:, :, 0].astype(bool)
    x[driven] = u[driven]
    x[:2] = t.start
    return x


def stationary(t):
    y = np.repeat(t.start[1:2], len(t.driver), axis=0)
    grip = t.driver[:, :, 0].astype(bool)
    y[grip] = t.driver[grip, 1:]
    y[:2] = t.start
    return y


def spread(mean, group):
    delta = group - mean
    return np.sqrt(0.005**2 + np.sum(delta * delta, axis=-1).mean(0))


@dataclass
class World:
    family: str
    geometry: object
    members: list
    learner: object
    diagnostics: dict
    factor: float

    def forecast(self, trial, timer=None):
        """Make the same four physical solves for every comparison arm."""
        timer = timer or Timer()
        timer.start()
        state = ensemble(self.geometry, self.members, trial)
        mean, group = state
        timer.stop(self.family + "/physics")
        timer.start()
        corrected = self.learner.predict(trial, state)
        final = project(corrected, trial, self.geometry.rest)
        timer.stop(self.family + "/correction")
        return dict(
            best=group[0],
            mean=mean,
            linear=corrected,
            hybrid=final,
            radius=spread(mean, group) * self.factor,
        ), state

    def portable(self, t, include_regression=True):
        """Portable worlds are numerically self-contained. No held-out labels."""
        result = {
            "family": self.family,
            "members": [
                {**m.to_dict(), "model": m.model(self.geometry, t).to_dict()}
                for m in self.members
            ],
            "weights": weights(self.members).tolist(),
            "rest": self.geometry.rest.tolist(),
            "factor": self.factor,
        }
        if include_regression:
            r = self.learner
            result["correction"] = dict(
                kind=r.kind,
                yaw=r.yaw,
                controls=list(r.controls),
                center=r.center.tolist(),
                scale=r.scale.tolist(),
                coef=r.coef.tolist(),
                offset=r.offset.tolist(),
                ridge=r.ridge,
            )
        return result


def calibrate(cal, family="revision", transfer=(), budget=48, timer=None, raw=False):
    timer = timer or Timer()
    timer.start()
    ranked = fit(cal, family, budget, transfer=transfer)
    if len(ranked) < 4:
        raise ValueError("Fewer than four valid candidates")
    members = ranked[:4]
    timer.stop(family + "/search")
    timer.start()
    states = [ensemble(cal.geometry, members, trial) for trial in cal.trials]
    timer.stop(family + "/response")
    timer.start()
    learner, scores = train(
        cal, states, kinds=("driver", "state", "raw" if raw else "contrast")
    )
    ratios = []
    for t, y, (mu, group) in zip(cal.trials, cal.y, states):
        r = np.linalg.norm(y - mu, axis=-1) / spread(mu, group)
        ratios.extend(r[2:, t.free].ravel())
    q = float(np.quantile(ratios, 0.90))
    timer.stop(family + "/training")
    info = dict(
        fit_mm=[cost(m) for m in members],
        validation=scores[0],
        structures=[m.structure() for m in members],
        members=[m.law.to_dict() for m in members],
        slots=budget,
        retained=len(ranked),
        attempted_physical_rollouts=budget * 2
        + min(budget, 12) * (len(cal.trials) - 2)
        + len(cal.trials) * len(members),
    )
    return World(family, cal.geometry, members, learner, info, q), states


def matched_raw(cal, world, states, timer):
    """Compare raw response coordinates against paired differences."""
    timer.start()
    r, scores = train(cal, states, kinds=("driver", "state", "raw"))
    timer.stop(world.family + "/raw_train")
    return r, scores[0]


def prior_stress(t, prior, world):
    """Hide one free internal point in both initial frames, independently impute.

    The location is fixed by trunk order. No choice depends on its error.
    """
    trunk = t.chains[0]
    j = len(trunk) // 2
    i = trunk[j]
    if i not in t.free:
        raise ValueError("Occlusion test would hide an imposed point")
    hidden = t.start.copy()
    hidden[:, i] = np.nan
    midpoint = hidden.copy()
    midpoint[:, i] = (hidden[:, trunk[j - 1]] + hidden[:, trunk[j + 1]]) / 2
    imputed = np.stack([prior.condition(p, t.frame)[0] for p in hidden])
    result = {}
    for key, start in [("chord", midpoint), ("prior", imputed)]:
        trial = Trial(
            t.chains, t.dt, start, t.driver, t.frame, np.isfinite(hidden).all(-1)
        )
        pred = world.forecast(trial)[0]["hybrid"]
        result[key] = pred
    return i, result
