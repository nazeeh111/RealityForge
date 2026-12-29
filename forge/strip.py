"""Choose a narrow optical measurement to correct an in-plane forecast.

Private images only reach the owner of the detector. Each policy has an
independent state. At a tick the policy chooses a location and receives a
single lateral offset in millimetres, or a missing value. A reading from
the current tick can affect only subsequent predictions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import lead
from .optical import design

SITES = (4, 8, 11)
TARGETS = tuple(j for j in range(2, 14) if j not in SITES)
ADDRESSES = tuple((c, j) for c in range(4) for j in SITES)
OFFSETS = np.arange(-48.0, 49.0)
COLUMNS = np.array([2 * (j - 1) for _, j in ADDRESSES])
UNREAD = np.array([2 * (j - 1) + k for j in TARGETS for k in range(2)])
FIXED = tuple("site_" + str(i) for i in range(len(ADDRESSES)))
SCHEMES = (
    "active",
    "balanced",
    "cycle",
    "block",
    "batch",
    "local",
    "variance",
    "isotropic",
    "short",
    "broad",
    *FIXED,
)
RHO = 0.94
SD = 4.0


def calibration(records):
    """Per-lead second moment of leave-one-recording-out errors, mm²."""
    if len(records) < 2:
        raise ValueError("Need prior motions")
    mats = []
    for i, r in enumerate(records):
        estimate = lead.predict(r.trial, records[:i] + records[i + 1 :])
        diff = (r.y - estimate)[2:, :, 1:-1].reshape(len(r.y) - 2, 4, 28) * 1000.0
        # A grossly misrouted wire in one take must not overwhelm the rest.
        z = diff * np.minimum(
            1.0, 22.0 / np.maximum(0.001, np.sqrt((diff * diff).mean(2, keepdims=True)))
        )
        mats.append(np.einsum("tij,tik->ijk", z, z) / len(z))
    return 0.85 * np.mean(mats, axis=0) + 0.15 * isotropic() + np.eye(28)


def isotropic():
    z = np.arange(1, 15)
    window = np.sin(np.pi * z / 15.0)
    kernel = (
        64.0 * np.outer(window, window) * np.exp(-0.5 * ((z[:, None] - z) / 4.0) ** 2)
    )
    return np.broadcast_to(np.kron(kernel, np.eye(2)), (4, 28, 28)).copy()


def aim(x):
    """Twelve prospective image rays centered on the prior, regardless of policy."""
    if x.shape != (4, 16, 2) or not np.isfinite(x).all():
        raise ValueError("Expected four finite poses")
    c, j = np.asarray(ADDRESSES).T
    direction = x[c, j + 1] - x[c, j - 1]
    n = np.column_stack([-direction[:, 1], direction[:, 0]])
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    return x[c, j], np.where(norm > 1.0e-8, n / np.maximum(1.0e-8, norm), [0.0, 1.0])


def pixels(frame, plane, points, normals):
    if frame.ndim != 2 or frame.dtype != np.uint8 or plane.shape != (6, 2):
        raise ValueError("Need a monochrome image and calibrated map")
    pos = points[:, None] + 0.001 * OFFSETS[:, None] * normals[:, None]
    uv = np.rint(design(pos) @ plane).astype(int)
    x, y = uv[..., 0], uv[..., 1]
    valid = (x >= 0) & (y >= 0) & (x < frame.shape[1]) & (y < frame.shape[0])
    # Any clipping invalidates the entire ray. A constant placeholder
    # has zero contrast and cannot turn a padded edge into a detection.
    v = frame[y.clip(0, frame.shape[0] - 1), x.clip(0, frame.shape[1] - 1)].copy()
    v[~valid.all(1)] = 0
    return v


def detect(values):
    """One 97-sample intensity vector per request. No surrounding image."""
    if values.shape[-1] != len(OFFSETS) or not np.isfinite(values).all():
        raise ValueError("Wrong strip width")
    # A small dark valley against bright background. Limit leverage of
    # faraway wires without assuming the prior is already centered.
    raw = values.astype(float)
    top = np.quantile(raw, 0.80, axis=-1, keepdims=True)
    dark = np.maximum(0.0, np.minimum(128.0, top - raw) - 14.0)
    pad = np.pad(dark, [(0, 0)] * (values.ndim - 1) + [(1, 1)], mode="edge")
    support = 0.5 * dark + 0.25 * (pad[..., :-2] + pad[..., 2:])
    score = support - 10.0 * (OFFSETS / 32.0) ** 2
    center = OFFSETS[score.argmax(-1)]
    width = np.abs(OFFSETS - center[..., None])
    weight = dark * (width < 7.0)
    z = (weight * OFFSETS).sum(-1) / np.maximum(weight.sum(-1), 0.001)
    rival = np.where(width >= 13.0, score, 0.0).max(-1)
    best = score.max(-1)
    # Require bright background on BOTH sides of a narrow dark valley.
    # A one-sided step at the edge of the strip is not a wire observation.
    base = raw >= np.maximum(100.0, top - 24.0)
    left = ((OFFSETS < z[..., None] - 2.0) & base).sum(-1) >= 2
    right = ((OFFSETS > z[..., None] + 2.0) & base).sum(-1) >= 2
    ok = (
        left
        & right
        & (best > 24.0)
        & (rival < 0.75 * best)
        & (top[..., 0] > 114.0)
        & (np.abs(z) < 46.0)
        & ((dark > 36.0).sum(-1) < 31)
    )
    return np.where(ok, z, np.nan)


def axial(prior, predicted, weight=4.0):
    """Penalize first-order changes in the length of each forecast edge.

    Only the displayed correction is projected. The covariance recursion is
    unchanged. This preserves exact grip positions and prefix causality.
    """
    if (
        prior.shape != predicted.shape
        or prior.shape[1:] != (4, 16, 2)
        or not 0 <= weight <= 100
    ):
        raise ValueError("Bad projection")
    d = np.diff(prior, axis=2)
    unit = d / np.maximum(0.00001, np.linalg.norm(d, axis=-1, keepdims=True))
    incident = np.diff(np.eye(16)[:, 1:-1], axis=0)
    a = (incident[None, None, :, :, None] * unit[:, :, :, None, :]).reshape(
        len(d), 4, 15, 28
    )
    change = (predicted - prior)[:, :, 1:-1].reshape(len(d), 4, 28, 1)
    z = np.linalg.solve(np.eye(28) + weight * (a.swapaxes(-1, -2) @ a), change)
    out = prior.copy()
    out[:, :, 1:-1] += z.reshape(len(d), 4, 14, 2)
    return out


def smooth(prior, estimate, rate=0.125):
    """Filter only the previously issued increments. Never filter commands."""
    if prior.shape != estimate.shape or not 0.0 < rate <= 1.0:
        raise ValueError("Bad correction history")
    offset = estimate - prior
    result = prior.copy()
    state = np.zeros_like(prior[0])
    for t in range(2, len(prior)):
        state += rate * (offset[t] - state)
        result[t] += state
    return result


@dataclass
class RayFilter:
    name: str
    base: np.ndarray
    covariance: np.ndarray
    state: np.ndarray
    rho: float
    sd: float
    tick: int
    used: np.ndarray

    @classmethod
    def new(cls, name, scatter):
        if name not in SCHEMES:
            raise ValueError("Unknown schedule")
        init = isotropic() + np.eye(28) if name == "isotropic" else scatter.copy()
        if init.shape != (4, 28, 28) or not np.isfinite(init).all():
            raise ValueError("Need four cable covariance matrices")
        return cls(
            name,
            init,
            init.copy(),
            np.zeros((4, 28)),
            0.75 if name == "short" else RHO,
            8.0 if name == "broad" else SD,
            2,
            np.full(12, -12, dtype=int),
        )

    def select(self, n):
        index = self.tick - 2
        if self.name in FIXED:
            return (FIXED.index(self.name),)
        if self.name == "batch":
            return tuple(range(12)) if index % 12 == 11 else ()
        if self.name == "block":
            return (index % 12,)
        if self.name in ("cycle", "local"):
            return (5 * index % 12,)
        c = np.arange(12) // 3
        v = (
            self.covariance[c, COLUMNS] * n[:, :1]
            + self.covariance[c, COLUMNS + 1] * n[:, 1:]
        )
        var = np.sum(
            np.stack([v[np.arange(12), COLUMNS], v[np.arange(12), COLUMNS + 1]], axis=1)
            * n,
            1,
        )
        gain = (v[:, UNREAD] ** 2).sum(1) / np.maximum(0.01, var + self.sd**2)
        if self.name == "balanced":
            # Reserve every fourth attempt for a given cable. Penalize a
            # repeated query, including an unsuccessful one, for 12 ticks.
            age = np.minimum(1.0, (self.tick - self.used) / 12.0)
            allowed = c == index % 4
            return (int(np.argmax(np.where(allowed, gain * age**3, -1.0))),)
        return (int(np.argmax(var if self.name == "variance" else gain)),)

    def receive(self, n, sites, readings):
        """Update once, then propagate to the NEXT prior sample."""
        if (
            n.shape != (12, 2)
            or tuple(sites) != self.select(n)
            or len(readings) != len(sites)
        ):
            raise ValueError("Mismatched strip delivery")
        for addr, z in zip(sites, readings, strict=True):
            self.used[addr] = self.tick
            if np.isnan(z):
                continue
            if not np.isfinite(z) or abs(z) > 50.0:
                raise ValueError("Out-of-range reading")
            c, j = ADDRESSES[addr]
            k = COLUMNS[addr]
            h = n[addr]
            p = self.covariance[c]
            a = self.state[c]
            residual = np.clip(z - h @ a[k : k + 2], -26.0, 26.0)
            if self.name == "local":
                radius = np.exp(-0.5 * ((np.arange(1, 15) - j) / 3.0) ** 2)
                a += 0.8 * residual * np.outer(radius, h).ravel()
            else:
                cross = p[:, k : k + 2] @ h
                gain = cross / (self.sd**2 + h @ cross[k : k + 2])
                a += gain * residual
                p -= np.outer(gain, cross)
        self.state *= self.rho
        self.covariance = self.base + self.rho**2 * (self.covariance - self.base)
        self.tick += 1
        return self.state.reshape(4, 14, 2) * 0.001


def stream(prior, scatter, read, schemes=SCHEMES):
    """Owner side. The 12 fixed controls cover all addresses. Grant each
    receiver only its chosen scalar and retain positions for later audit.
    """
    out = {k: prior.copy() for k in schemes}
    filters = {k: RayFilter.new(k, scatter) for k in schemes}
    receipts = {k: np.zeros((len(prior), 12), bool) for k in schemes}
    for t in range(2, len(prior) - 1):
        p, n = aim(prior[t])
        plan = {k: f.select(n) for k, f in filters.items()}
        # Compute the union once, after all choices, with no cross-policy
        # interaction. One attempt is consumed even if the detector misses.
        query = sorted({a for v in plan.values() for a in v})
        values = read(t, p, n, query)
        offsets = dict(zip(query, values, strict=True))
        for k, filter_ in filters.items():
            ids = plan[k]
            receipts[k][t, list(ids)] = True
            d = filter_.receive(n, ids, [offsets[i] for i in ids])
            out[k][t + 1, :, 1:-1] += d
    return out, receipts
