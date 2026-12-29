"""Paired hypotheses for one hidden landmark in the two starting poses."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .world import axes


def centered(x, ends):
    center = x[..., list(ends), :].mean(-2, keepdims=True)
    rotation = axes(x, ends)
    return (x - center) @ rotation, center[..., 0, :], rotation


def mask(t, point):
    """Replace the concealed coordinates before passing a trial to any fit."""
    if point not in t.free or point in t.material_frame or not t.observed.all():
        raise ValueError("Mask a free interior point of a complete start")
    obs = t.observed.copy()
    obs[:, point] = False
    start = t.start.copy()
    start[:, point] = 0.0
    return replace(t, start=start, observed=obs)


@dataclass
class Distribution:
    mean: np.ndarray  # two XYZ points at 0 and dt, in world metres
    cov: np.ndarray
    index: int
    fit_distance: float

    def proposal(self, sd=0.002):
        """One orthographic coordinate at pose 1, optimizing both positions.

        Maximize the predicted trace reduction in squared Euclidean error.
        The leading generalized eigenvector determines the measurement axis.
        """
        if not np.isfinite(sd) or not 0 < sd <= 0.10:
            raise ValueError("Use a positive measurement SD of at most 0.1 m")
        a = self.cov[:, 3:]
        b = self.cov[3:, 3:] + sd**2 * np.eye(3)
        l = np.linalg.cholesky(b)
        whiten = np.linalg.solve(l, a.T)
        values, vectors = np.linalg.eigh(whiten @ whiten.T)
        q = np.linalg.solve(l.T, vectors[:, -1])
        q = q / np.linalg.norm(q)
        if q[np.argmax(np.abs(q))] < 0:
            q = -q
        return q, float(values[-1])

    def update(self, axis, value, sd=0.002):
        v = np.asarray(axis, float)
        if (
            v.shape != (3,)
            or not np.isclose(np.linalg.norm(v), 1.0, rtol=1e-9, atol=1e-10)
            or not 0 < sd <= 0.10
            or not np.isfinite(value)
            or abs(value) > 100
        ):
            raise ValueError("Expected a unit direction, metre reading and positive SD")
        field = self.cov[:, 3:] @ v
        den = v @ field[3:] + sd**2
        gap = float(value - self.mean[1] @ v)
        return replace(
            self,
            mean=self.mean + (field * gap / den).reshape(2, 3),
            cov=self.cov - np.outer(field, field) / den,
        ), gap / np.sqrt(den)

    def points(self):
        """Twelve paired starts with the fitted first and second moments."""
        w, v = np.linalg.eigh(self.cov)
        if w[0] < -1e-12:
            raise ValueError("Invalid conditional covariance")
        offsets = np.sqrt(np.maximum(w, 0) * 6)[:, None] * v.T
        return self.mean + np.vstack((offsets, -offsets)).reshape(12, 2, 3)

    def trial(self, t, value=None):
        start = t.start.copy()
        if len(np.argwhere(~t.observed)) != 2 or t.observed[:, self.index].any():
            raise ValueError("Visibility mask changed")
        start[:, self.index] = self.mean if value is None else value
        return replace(t, start=start)


@dataclass
class Paired:
    mu: np.ndarray
    cov: np.ndarray
    chains: list
    dt: float

    @classmethod
    def fit(cls, ts, ys):
        if not ts or len(ts) != len(ys):
            raise ValueError("Provide corresponding calibration observations")
        stack = []
        for t, y in zip(ts, ys, strict=True):
            if (
                t.chains != ts[0].chains
                or t.dt != ts[0].dt
                or y.shape != (*t.driver.shape[:2], 3)
                or len(y) < 10
                or not np.isfinite(y).all()
            ):
                raise ValueError("Need complete matched calibration tracks")
            x = centered(y, t.material_frame)[0]
            j = np.arange(0, len(y) - 1, 5)
            stack.append(np.stack([x[j], x[j + 1]], axis=1).reshape(len(j), -1))
        z = np.vstack(stack)
        # A single shutter pair carries very little information about
        # direction of time. Explicit reversal symmetry removes spurious
        # mean velocities from a changing distribution of positions.
        z = np.vstack((z, np.roll(z, z.shape[1] // 2, axis=1)))
        return cls(
            z.mean(0), np.cov(z.T) + np.eye(z.shape[1]) * 1e-6, ts[0].chains, ts[0].dt
        )

    def condition(self, t, sd=0.002):
        if self.chains != t.chains or self.dt != t.dt or not 0 < sd <= 0.1:
            raise ValueError("Calibration geometry, clock or noise mismatch")
        i = np.where(~t.observed[0])[0]
        if (
            len(i) != 1
            or not np.array_equal(t.observed[0], t.observed[1])
            or i[0] in t.material_frame
            or i[0] not in t.free
        ):
            raise ValueError(
                "Hide exactly one free point in both frames, retaining both trunk ends"
            )
        x, center, basis = centered(t.start, t.material_frame)
        v = np.repeat(t.observed.ravel(), 3)
        c = self.cov[~v][:, v]
        gram = self.cov[v][:, v] + np.eye(v.sum()) * sd**2
        diff = x.ravel()[v] - self.mu[v]
        solved = np.linalg.solve(gram, np.column_stack((diff, c.T)))
        mu = self.mu[~v] + c @ solved[:, 0]
        cov = self.cov[~v][:, ~v] - c @ solved[:, 1:]
        rot = np.zeros((6, 6))
        rot[:3, :3] = basis[0]
        rot[3:, 3:] = basis[1]
        w = rot @ cov @ rot.T
        level = np.sqrt(max(0.0, diff @ solved[:, 0]) / len(diff))
        return Distribution(
            (rot @ mu).reshape(2, 3) + center, (w + w.T) * 0.5, int(i[0]), float(level)
        )
