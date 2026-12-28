"""Phase-indexed linear estimation using one XYZ sample per camera tick.

Schedules are fixed before capture. All sensor packets are addressed by
the schedule. The estimator can never silently read other points.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from forge.projection import project
from forge.world import axes, edges


def sites(t):
    """Three trunk addresses plus one nontip per arm. Uses only topology."""
    trunk, *arms = t.chains
    if len(trunk) < 10 or any(len(p) < 3 for p in arms):
        raise ValueError("Require at least ten trunk and two side arm markers")
    ids = tuple(
        [trunk[len(trunk) * k // 4] for k in (1, 2, 3)] + [p[len(p) // 2] for p in arms]
    )
    if not set(ids).issubset(t.free) or len(set(ids)) != len(ids):
        raise ValueError("Invalid sites")
    return ids


def scored(t):
    return np.array(sorted(set(t.free) - set(sites(t))))


@dataclass(frozen=True)
class Plan:
    order: tuple
    kind: str = "cycle"
    delay: int = 1

    @property
    def k(self):
        return len(self.order)

    def check(self, t):
        if (
            self.kind not in ("cycle", "burst", "static")
            or not 1 <= self.k <= len(sites(t))
            or any(type(j) is not int or j not in sites(t) for j in self.order)
            or len(set(self.order)) != (1 if self.kind == "static" else self.k)
            or type(self.delay) is not int
            or not 1 <= self.delay <= 30
        ):
            raise ValueError("Invalid acquisition schedule")

    def index(self, t):
        """Expected rows ordered by acquisition time then slot.

        Tick 2 is the first possible measurement. A burst spends the K
        packet budget at the end of each full K-tick block.
        """
        self.check(t)
        count = max(0, len(t.driver) - 2 - self.delay)
        if self.kind == "burst":
            count -= count % self.k
        j = np.arange(count)
        frame = j if self.kind != "burst" else j - j % self.k + self.k - 1
        return frame + 2, np.asarray(self.order)[j % self.k]

    def phase(self, j):
        """For frame j, return latest packet ages and their site indices."""
        a = np.arange(self.k)
        if self.kind == "burst":
            lag = self.delay + (j - self.delay - 2 - (self.k - 1)) % self.k
            return np.full(self.k, lag), np.array(self.order)
        ages = self.delay + a
        return ages, np.array(self.order)[(j - ages - 2) % self.k]

    def design(self, t, forecast, packets):
        ticks, ids = self.index(t)
        if packets.shape != (len(ids), 3) or not np.isfinite(packets).all():
            raise ValueError("Expected exactly the scheduled XYZ observations")
        r = axes(t.driver[:, :, 1:], t.frame)
        innov = packets - forecast[ticks, ids]
        z = np.einsum("ti,tij->tj", innov, r[ticks])
        x = np.zeros((len(forecast), 12 * self.k))
        for j in range(self.k):
            age, _ = self.phase(j)
            frame = np.arange(j, len(x), self.k)[:, None] - age
            idx = frame - 2
            if self.kind == "burst":
                idx = idx + np.arange(self.k) - (self.k - 1)
            x[j :: self.k] = stencil(z, idx, self.k)
        return x, r


def stencil(rows, index, k):
    """Index -1 and earlier has no observation. Encode as zero innovation."""
    padded = np.concatenate([np.zeros((1, 3)), rows], axis=0)

    def latest(offset):
        i = index - offset * k
        return padded[np.maximum(0, i + 1)].reshape(len(index), 3 * k)

    a, b, c, d = map(latest, (0, 1, 3, 8))
    return np.hstack((a, a - b, b - c, c - d))


def harmonic(t, ids, rest):
    """Dirichlet extension of each measured displacement with zero grips."""
    e = edges(t.chains)
    eye = np.eye(len(e) + 1)
    d = eye[e[:, 0]] - eye[e[:, 1]]
    graph = (d.T / rest) @ d
    unique = np.unique(ids)
    lock = t.fixed + list(unique)
    graph[lock] = eye[lock]
    b = np.linalg.solve(graph, eye[ids].T).T
    if len(unique) == 1:
        b[1:] = 0.0  # for repeated sensing, center the prior on freshest only
    return np.kron(b, np.eye(3))


def prior(t, age, ids, rest):
    k = len(ids)
    u = harmonic(t, ids, rest)
    v = u * np.repeat(age / k, 3)[:, None]
    return np.vstack((u, 0.75 * v, np.zeros_like(u), np.zeros_like(u)))


def training(residuals, age, ids):
    """Simulate the indicated sampling phase at every calibration time.

    Residuals are time-major in a yaw frame. No history passes from one
    clip to another. Initial poses have exactly zero residual.
    """
    k = len(ids)
    xx, yy = [], []
    for e in residuals:
        frames = np.arange(2, len(e))[:, None] - age

        def hist(delta, errors=e, index=frames):
            return errors[np.maximum(index - k * delta, 0), ids].reshape(
                len(index), 3 * k
            )

        a, b, c, d = map(hist, (0, 1, 3, 8))
        xx.append(np.hstack((a, a - b, b - c, c - d)))
        yy.append(e[2:].reshape(len(a), -1))
    return np.vstack(xx), np.vstack(yy)


def residual(t, pred, y):
    z = (y - pred) @ axes(t.driver[:, :, 1:], t.frame)
    if not np.allclose(z[:2], 0, atol=1e-9, rtol=0):
        raise ValueError("Calibration prefixes disagree")
    z[:2] = 0.0
    return z


@dataclass
class Filter:
    plan: Plan
    coef: np.ndarray
    rest: np.ndarray

    def apply(self, t, forecast, packets, projected=True):
        f, r = self.plan.design(t, forecast, packets)
        k = self.plan.k
        if (
            self.coef.shape != (k, k * 12, 3 * len(t.start[1]))
            or not np.isfinite(self.coef).all()
        ):
            raise ValueError("Invalid readout dimensions or coefficients")
        out = np.zeros_like(forecast)
        for j in range(k):
            out[j::k] = (f[j::k] @ self.coef[j]).reshape(-1, out.shape[1], 3)
        cap = np.maximum(1.0, np.linalg.norm(out, axis=2, keepdims=True) / 0.20)
        estimate = forecast + (out / cap) @ r.transpose(0, 2, 1)
        estimate[:2] = t.start
        estimate[:, t.fixed] = forecast[:, t.fixed]
        return project(estimate, t, self.rest) if projected else estimate

    @classmethod
    def tied(cls, t, residuals, plan, rest, scale):
        """One matrix in canonical site order. Only the actual sampling
        phase at each calibration instant contributes a training row.
        """
        k = plan.k
        if plan.kind != "cycle":
            raise ValueError("Tied readout expects a cycle")
        actual = np.concatenate([np.arange(2, len(e)) % k for e in residuals])
        sufficient = []
        orders = []
        for j in range(k):
            age, ids = plan.phase(j)
            sort = [plan.order.index(x) for x in ids]
            col = np.arange(12 * k).reshape(4, k, 3)[:, sort, :].ravel()
            orders.append(col)
            a = prior(t, age, ids, rest)
            x, y = training(residuals, age, ids)
            rows = actual == j
            inverse = np.argsort(col)
            sufficient.append((x[rows][:, inverse], y[rows], a[inverse]))
        design, target, center = zip(*sufficient, strict=True)
        x, y = np.vstack(design), np.vstack(target)
        penalty = np.repeat([0.002, 0.003, 0.005, 0.007], k * 3) * scale
        reg = penalty**2 * len(x)
        coef = np.linalg.solve(
            x.T @ x + np.diag(reg), x.T @ y + reg[:, None] * np.mean(center, axis=0)
        )
        return cls(plan, np.asarray([coef[order] for order in orders]), rest)

    @classmethod
    def fit(cls, t, residuals, plan, rest, mode="learn", scale=0.5):
        plan.check(t)
        if mode == "tied":
            return cls.tied(t, residuals, plan, rest, scale)
        if mode not in ("learn", "harmonic", "linear", "instant", "blind"):
            raise ValueError("Unknown filter mode")
        k = plan.k
        gains = []
        for j in range(k):
            age, ids = plan.phase(j)
            a = prior(t, age, ids, rest)
            if mode in ("harmonic", "instant"):
                a[3 * k :] = 0.0
            if mode in ("harmonic", "linear"):
                gains.append(a)
                continue
            x, y = training(residuals, age, ids)
            if mode == "instant":
                x[:, 3 * k :] = 0.0
            if mode == "blind":
                a[:] = 0.0
            penalty = np.repeat([0.002, 0.003, 0.005, 0.007], k * 3) * scale
            reg = penalty**2 * len(x)
            coef = np.linalg.solve(x.T @ x + np.diag(reg), x.T @ y + reg[:, None] * a)
            gains.append(coef)
            if plan.kind == "static":
                # The best estimate for a repeated address is phase-invariant.
                return cls(plan, np.repeat(np.array(gains), k, axis=0), rest)
        return cls(plan, np.array(gains), rest)
