"""Choose one extra marker by prediction loss, before a new motion starts.

A reading through t-1 may change the estimate at t. The sensor is never
used as an imposed position, and none of the eligible sites is scored.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from forge.projection import project
from forge.world import edges

from .fit import METHODS, PRIMARY, Predictor, equal_weight, magnitude, stack
from .models import FAMILIES
from .topology import LEFT, RIGHT

CHOOSERS = tuple(s + "_coupled_hybrid" for s in FAMILIES)


def stencil(z, frames, lag=1):
    if len(z) != frames - 1 or z.shape[1:] != (3,) or lag < 1:
        raise ValueError("Only lagged three-dimensional observations are allowed")
    t = np.arange(frames)
    q = z[np.maximum(0, t - lag)]
    r = z[np.maximum(0, t - lag - 2)]
    s = z[np.maximum(0, t - lag - 7)]
    return np.hstack((q, q - r, r - s))


def harmonic(chains, site):
    """Harmonic extension of unit-displacement evidence, zero at both anchors."""
    e = edges(chains)
    b = np.eye(len(e) + 1)
    d = b[e[:, 0]] - b[e[:, 1]]
    fixed = [LEFT, RIGHT, site]
    lap = d.T @ d
    lap[fixed] = b[fixed]
    h = np.linalg.solve(lap, b[site])
    return np.kron(h[None, :], np.eye(3))


def fit_gain(chains, site, errors):
    # Symmetric prior for treating the most recent measurement as a
    # displacement, penalizing high-frequency extrapolation more heavily.
    x = stack([stencil(e[:-1, site], len(e)) for e in errors])
    y = stack([e.reshape(len(e), -1) for e in errors])
    w = equal_weight(errors)
    prior = np.zeros((9, y.shape[1]))
    prior[:3] = harmonic(chains, site)
    power = np.diag(np.repeat([0.006**2, 0.012**2, 0.018**2], 3))
    return np.linalg.solve((w * x.T) @ x + power, (w * x.T) @ y + power @ prior)


def compensate(f, position, gain, slot, history, lag=1):
    """Consume a single XYZ history, never the measured response array."""
    chart = f.chart
    site = chart.sites[slot]
    pred = position + f.base
    if history.shape != (len(pred) - 1, 3) or not np.isfinite(history).all():
        raise ValueError("Malformed sensor trace")
    if not np.allclose(history[:2], pred[:2, site], rtol=0, atol=1.0e-10):
        raise ValueError("Reading and starting poses disagree")
    err = history - pred[:-1, site]
    err[:2] = 0.0
    r = chart.rot
    local = np.einsum("ti,tij->tj", err, r[:-1])
    values = stencil(local, len(pred), lag)
    if gain.shape == (3, 3 * len(f.base[0])):
        values = values[:, :3]
    delta = (values @ gain).reshape(pred.shape) @ r.transpose(0, 2, 1)
    return position + magnitude(delta)


def restore(f, response):
    c = f.chart
    return project(c.lift(response + f.base), c.raw, c.span)


def error(f, estimated, actual):
    r = (actual - estimated) @ f.chart.rot
    r[:2] = 0.0
    return r


def training_site_scores(f, response, observation, slot, gain):
    c = f.chart
    trace = observation[:-1, c.observed_sites[slot]]
    y = restore(f, compensate(f, response, gain, slot, trace))
    return float(np.linalg.norm((y - observation)[2:, c.scored], axis=2).mean()) * 1.0e3


def fit_advisor(fs, observations):
    """Nested pair splits. Outer validation clips cannot train the gain.

    Inner fits withhold both the validation pair and the pair generating
    calibration residuals. Models shared across symmetric splits are cached.
    """
    if len(fs) != 8 or len(observations) != 8:
        raise ValueError("Expected eight independent calibration inputs")
    ys = [f.target(y) for f, y in zip(fs, observations)]
    sites = fs[0].chart.sites
    grid = fs[0].chart.mesh.chains
    pairs = [(i, i + 1) for i in range(0, 8, 2)]

    def without(exclude):
        idx = [i for i in range(8) if i not in exclude]
        return Predictor.fit([fs[i] for i in idx], [ys[i] for i in idx])

    oof = {}
    for pair in pairs:
        p = without(pair)
        for i in pair:
            oof[i] = p.predict(fs[i])
    inner = {}
    for a, b in combinations(pairs, 2):
        p = without(a + b)
        for i in a + b:
            pred = p.predict(fs[i])
            inner[b if i in a else a, i] = {
                k: error(fs[i], pred[k], ys[i]) for k in CHOOSERS
            }
    losses = np.zeros((8, len(CHOOSERS), len(sites)))
    spread = np.zeros(len(sites))
    for pair in pairs:
        for j, method in enumerate(CHOOSERS):
            e = [inner[pair, i][method] for i in range(8) if i not in pair]
            for u, site in enumerate(sites):
                gain = fit_gain(grid, site, e)
                for i in pair:
                    losses[i, j, u] = training_site_scores(
                        fs[i], oof[i][method], observations[i], u, gain
                    )
    for f in fs:
        spread += np.mean(
            np.var(f.bank["revision"][2:, sites], axis=-1), axis=(0, 2)
        ) / len(fs)
    scores = losses.mean(axis=(0, 1))
    gains = {}
    for k in METHODS:
        residuals = [error(fs[i], oof[i][k], ys[i]) for i in range(8)]
        gains[k] = [fit_gain(grid, s, residuals) for s in sites]
    stats = {
        "held_out_mm": losses.tolist(),
        "mean_mm": scores.tolist(),
        "spread_m2": spread.tolist(),
        "spread_slot": int(spread.argmax()),
        "slot": int(scores.argmin()),
    }
    # Only the first calibration take, estimated out of its fold. Never
    # serialize this private residual in a public receipt.
    placebo = error(fs[0], oof[0][PRIMARY], ys[0])[:, sites[stats["slot"]]]
    return Advisor(without(()), gains, stats, placebo)


@dataclass
class Advisor:
    model: Predictor
    gains: dict
    stats: dict
    placebo: np.ndarray

    def write(self):
        return {
            "model": self.model.write(),
            "gains": {k: np.array(z).tolist() for k, z in self.gains.items()},
            "stats": self.stats,
            "placebo": self.placebo.tolist(),
        }

    @classmethod
    def read(cls, d):
        return cls(
            Predictor.read(d["model"]),
            {k: np.array(z) for k, z in d["gains"].items()},
            d["stats"],
            np.asarray(d["placebo"]),
        )

    def open_loop(self, f):
        fields = self.model.predict(f)
        return fields, {m: restore(f, x) for m, x in fields.items()}

    def observe(self, f, fields, slot, trace, full=True):
        if not 0 <= slot < len(f.chart.sites):
            raise ValueError("No such observation site")
        names = METHODS if full else (PRIMARY,)
        result = {}
        for name in names:
            y = compensate(f, fields[name], self.gains[name][slot], slot, trace)
            result[name] = restore(f, y)
        if full:
            h = harmonic(self.model.grid, f.chart.sites[slot])
            z = compensate(f, fields[PRIMARY], h, slot, trace)
            result["harmonic"] = restore(f, z)
            slow = compensate(
                f, fields[PRIMARY], self.gains[PRIMARY][slot], slot, trace, lag=4
            )
            result["lag4"] = restore(f, slow)
            if slot != self.stats["slot"]:
                raise ValueError("Only the registered site receives full controls")
            history = self.placebo[
                np.minimum(len(self.placebo) - 1, np.arange(len(f.base) - 1))
            ]
            other = (f.base + fields[PRIMARY])[:-1, f.chart.sites[slot]] + np.einsum(
                "ti,tji->tj", history, f.chart.rot[:-1]
            )
            placebo = compensate(
                f, fields[PRIMARY], self.gains[PRIMARY][slot], slot, other
            )
            result["placebo"] = restore(f, placebo)
        return result
