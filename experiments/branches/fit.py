"""Fit spatially varying responses using only complete calibration motions.

The weights in this regression are signed coefficients. They describe
prediction, not posterior probabilities or constitutive constants.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import FAMILIES, Features
from .topology import LEFT, RIGHT

READOUTS = (
    "best",
    "mean",
    "global",
    "independent",
    "coupled",
    "hybrid",
    "coupled_hybrid",
)
METHODS = ("affine", "delay", *(f"{f}_{m}" for f in FAMILIES for m in READOUTS))
PRIMARY = "revision_coupled_hybrid"
FIXED = tuple(k for k in METHODS if not k.startswith("revision_"))
RIDGE = 0.014**2
SMOOTH = 0.018**2
EDGE = 0.85


def magnitude(x):
    """Clip correction magnitude without altering its direction."""
    return x * np.minimum(
        1.0, 0.18 / np.maximum(1e-9, np.linalg.norm(x, axis=2, keepdims=True))
    )


def stack(xs):
    return np.concatenate([x[2:] for x in xs])


def equal_weight(xs):
    return np.concatenate(
        [np.full(len(x) - 2, 1 / ((len(x) - 2) * len(xs))) for x in xs]
    )


def blocks(p, y, weight, edges):
    """Normal system for coupled point and directed edge residuals.

    p: [samples, nodes, xyz, candidates]. y: displacement from chord transport.
    Each frame's Gram contribution is weighted so each clip counts once.
    """
    n, k = p.shape[1], p.shape[3]
    s = weight[:, None, None, None] ** 0.5
    a = (p * s).transpose(1, 0, 2, 3).reshape(n, -1, k)
    b = (y * s[..., 0]).transpose(1, 0, 2).reshape(n, -1, 1)
    gram = a.transpose(0, 2, 1) @ a
    rhs = (a.transpose(0, 2, 1) @ b)[:, :, 0]
    system = np.zeros((n, k, n, k))
    target = rhs.copy()
    eye = np.eye(k)
    for i in range(n):
        system[i, :, i, :] = gram[i] + RIDGE * eye
    for i, j in edges:
        cross = EDGE * (a[i].T @ a[j]) + SMOOTH * eye
        system[i, :, j, :] -= cross
        system[j, :, i, :] -= cross.T
        for left, right in ((i, j), (j, i)):
            system[left, :, left, :] += EDGE * gram[left] + SMOOTH * eye
            target[left] += EDGE * (rhs[left] - (a[left].T @ b[right]).ravel())
    return gram, rhs, system.reshape(n * k, n * k), target


def local_fit(fs, ys, family):
    x = [f.bank[family] for f in fs]
    p, y = stack(x), stack(ys)
    n, k = p.shape[1], p.shape[3]
    weights = equal_weight(ys)
    # A likelihood-shaped empirical prior around one common response.
    err = np.sum(
        weights[:, None] * np.linalg.norm(p - y[..., None], axis=2).mean(1), axis=0
    )
    prior = np.exp((err.min() - err) / max(0.002, 0.15 * err.min()))
    prior /= prior.sum()
    gram, rhs, system, target = blocks(p, y, weights, fs[0].edges)
    global_w = np.linalg.solve(
        gram.mean(0) + RIDGE * np.eye(k), rhs.mean(0) + RIDGE * prior
    )
    indep = np.linalg.solve(gram + RIDGE * np.eye(k), (rhs + RIDGE * prior)[..., None])[
        ..., 0
    ]
    coupled = np.linalg.solve(system, (target + RIDGE * prior).ravel()).reshape(n, k)
    return {
        "best": np.eye(k)[err.argmin()],
        "mean": prior,
        "global": global_w,
        "independent": indep,
        "coupled": coupled,
    }


def combine(bank, w):
    return (
        magnitude((bank * w[..., None, :]).sum(-1))
        if w.ndim == 2
        else magnitude(bank @ w)
    )


def state(f, h):
    if h is None:
        return f.history
    v = h @ f.chart.rot
    return np.hstack((f.history, v.reshape(len(v), -1)))


@dataclass
class Linear:
    mu: np.ndarray
    std: np.ndarray
    coef: np.ndarray
    offset: np.ndarray

    @classmethod
    def fit(cls, fs, ys, means=None):
        if means is None:
            means = [None] * len(fs)
        x = stack([state(f, h) for f, h in zip(fs, means)])
        y = stack(
            [
                (r if h is None else r - h) @ f.chart.rot
                for r, h, f in zip(ys, means, fs)
            ]
        )
        y = y.reshape(len(y), -1)
        w = equal_weight(ys)[:, None]
        mu = (w * x).sum(0)
        sigma = np.maximum(0.006, np.sqrt((w * (x - mu) ** 2).sum(0)))
        a = np.clip((x - mu) / sigma, -4.0, 4.0)
        y0 = (w * y).sum(0)
        beta = np.linalg.solve(
            (w * a).T @ a + 0.45 * np.eye(a.shape[1]), (w * a).T @ (y - y0)
        )
        return cls(mu, sigma, beta, y0)

    def apply(self, f, h=None):
        x = state(f, h)
        correction = (
            np.clip((x - self.mu) / self.std, -4.0, 4.0) @ self.coef + self.offset
        ).reshape(f.base.shape)
        correction = magnitude(correction @ f.chart.rot.transpose(0, 2, 1))
        ramp = 1 - np.exp(-np.maximum(0, np.arange(len(x)) - 1) / 3.0)
        delta = correction * ramp[:, None, None]
        return delta if h is None else h + delta


@dataclass
class Predictor:
    weights: dict
    readout: dict
    grid: list

    @classmethod
    def fit(cls, features, ys):
        if len(features) != len(ys) or not len(ys):
            raise ValueError("One feature history per training trajectory")
        grid = features[0].chart.mesh.chains
        if not all(f.chart.mesh.chains == grid for f in features):
            raise ValueError("Incompatible tree charts")
        result = {}
        heads = {"delay": Linear.fit(features, ys)}
        for family in FAMILIES:
            block = local_fit(features, ys, family)
            result[family] = block
            for method, name in [("mean", "hybrid"), ("coupled", "coupled_hybrid")]:
                means = [combine(f.bank[family], block[method]) for f in features]
                heads[family + "_" + name] = Linear.fit(features, ys, means)
        return cls(result, heads, grid)

    def predict(self, f: Features):
        if f.chart.mesh.chains != self.grid:
            raise ValueError("Prediction tree does not match the fitted layout")
        estimates = {
            "affine": np.zeros_like(f.base),
            "delay": self.readout["delay"].apply(f),
        }
        for family, models in self.weights.items():
            for name, w in models.items():
                estimates[family + "_" + name] = combine(f.bank[family], w)
            for method, name in [("mean", "hybrid"), ("coupled", "coupled_hybrid")]:
                label = family + "_" + name
                estimates[label] = self.readout[label].apply(
                    f, estimates[family + "_" + method]
                )
        for y in estimates.values():
            y[:2] = 0.0
            y[:, [LEFT, RIGHT]] = 0.0
        if set(estimates) != set(METHODS) or not all(
            np.isfinite(a).all() for a in estimates.values()
        ):
            raise ValueError("Unsupported forecast")
        return estimates

    def write(self):
        return {
            "grid": self.grid,
            "weights": {
                k: {m: z.tolist() for m, z in v.items()}
                for k, v in self.weights.items()
            },
            "readout": {
                k: {m: z.tolist() for m, z in vars(v).items()}
                for k, v in self.readout.items()
            },
        }

    @classmethod
    def read(cls, d):
        return cls(
            {
                k: {m: np.array(z) for m, z in v.items()}
                for k, v in d["weights"].items()
            },
            {
                k: Linear(**{m: np.array(z) for m, z in v.items()})
                for k, v in d["readout"].items()
            },
            d["grid"],
        )
