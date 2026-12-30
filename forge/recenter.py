"""One scalar observation per frame, using the changing pose as a basis.

All dynamical states and ray readings use millimetres. The interface to
the motion predictor and projection map uses metres. No image is available
to the policy. A measurement at time t is applied at t+1 or later.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import strip

CYCLE = "cycle"
STATIC = "fixed_frame"
UNCONSTRAINED = "free"
OPEN = "open"
POLICIES = (
    CYCLE,
    OPEN,
    STATIC,
    UNCONSTRAINED,
    "normal",
    "active",
    "batch",
    *strip.FIXED,
)
POINTS = np.array(strip.SITES)
UNREAD = np.array(strip.UNREAD)
CHANNELS = np.arange(3)
NODES = np.arange(1, 15)
PERSISTENCE = 0.992
CAP = 72.0
NOISE = 4.0


@dataclass(frozen=True)
class Modes:
    normal: np.ndarray
    lift: np.ndarray
    scatter: np.ndarray
    risk: np.ndarray


def construct(pose, stretch=True):
    """Map three transverse amplitudes per lead to displacements of 14 nodes.

    The finite Gaussian prior approximates an anchored bending field.
    Condition it on soft zero axial change. Its conditional mean given the
    three normal displacements is a lifting operator, not a force law.
    """
    _, normal = strip.aim(pose)
    normal = normal.reshape(4, 3, 2)
    modes = np.arange(1, 8)
    waves = np.sin(np.pi * NODES[:, None] * modes / 15) / modes**2
    kernel = 32.0**2 * np.kron(waves @ waves.T, np.eye(2)) + np.eye(28)
    C = np.broadcast_to(kernel, (4, 28, 28))
    if stretch:
        segments = np.diff(pose, axis=1)
        tangent = segments / np.maximum(
            1e-8, np.linalg.norm(segments, axis=-1, keepdims=True)
        )
        incident = np.diff(np.eye(16)[:, 1:15], axis=0)
        a = (incident[None, :, :, None] * tangent[:, :, None, :]).reshape(4, 15, 28)
        ac = a @ C
        C = C - ac.swapaxes(1, 2) @ np.linalg.solve(
            ac @ a.swapaxes(1, 2) + 2.5**2 * np.eye(15), ac
        )
    H = np.zeros((4, 3, 14, 2))
    H[:, CHANNELS, POINTS - 1, :] = normal
    measured = H.reshape(4, 3, 28) @ C
    S = measured @ H.reshape(4, 3, 28).swapaxes(1, 2)
    B = np.linalg.solve(S, measured).swapaxes(1, 2)
    risk = B[:, UNREAD].swapaxes(1, 2) @ B[:, UNREAD]
    return Modes(normal, B, S, risk)


def choose(name, i, P, risk):
    """Addresses are fixed material points, indexed by 3 * lead + site."""
    if name in strip.FIXED:
        return [strip.FIXED.index(name)]
    if name == "batch":
        return list(range(12)) if i % 12 == 11 else []
    if name == "active":
        gain = ((risk @ P) * P).sum(axis=1) / (P.diagonal(axis1=1, axis2=2) + NOISE**2)
        return [int(gain.argmax())]
    return [(5 * i) % 12]


class Filter:
    def __init__(self, name):
        if name not in POLICIES:
            raise ValueError("Unknown sensor schedule")
        self.name = name
        self.mean = np.zeros((4, 3))
        self.cov = None

    def predict(self, prior, basis):
        if self.cov is None:
            self.cov = basis.scatter.copy()
        else:
            self.mean *= PERSISTENCE
            a = PERSISTENCE**2
            self.cov = a * self.cov + (1 - a) * basis.scatter + np.eye(3)
        x = prior.copy()
        x[:, 1:-1] += 0.001 * (basis.lift @ self.mean[:, :, None]).reshape(4, 14, 2)
        return x

    def update(self, ids, zero, values):
        # All simultaneous measurements have the same pre-update origin.
        for j, anchor, z in zip(ids, zero, values, strict=True):
            if np.isnan(z):
                continue
            if not np.isfinite(z) or abs(z) > 48:
                raise ValueError("Invalid strip reading")
            a, b = divmod(j, 3)
            error = z + anchor - self.mean[a, b]
            C = self.cov[a]
            gain = C[:, b] / (C[b, b] + NOISE**2)
            self.mean[a] += gain * error
            C -= np.outer(gain, C[b])
        np.clip(self.mean, -CAP, CAP, out=self.mean)


def follow(prior, read, policies=POLICIES):
    """Issue predictions, choose lines, then receive only the requested offsets.

    read(t, points, normals) returns one offset in mm or NaN for each request.
    The union saves decoding. A policy never sees other policies' readings.
    """
    if (
        prior.ndim != 4
        or len(prior) < 4
        or prior.shape[1:] != (4, 16, 2)
        or not np.isfinite(prior).all()
        or not policies
        or len(set(policies)) != len(policies)
    ):
        raise ValueError("Need a finite four-lead forecast and distinct policies")
    filters = {k: Filter(k) for k in policies}
    fixed = construct(prior[1]) if STATIC in filters else None
    output = {k: prior.copy() for k in policies}
    # [attempt, x, y, nx, ny, reading]. Never fill in unmeasured addresses.
    logs = {k: np.zeros((len(prior), 12, 6)) for k in policies}
    for t in range(2, len(prior)):
        basis = construct(prior[t])
        free = construct(prior[t], False) if UNCONSTRAINED in filters else None
        requests = []
        for name, f in filters.items():
            modes = (
                fixed if name == STATIC else free if name == UNCONSTRAINED else basis
            )
            output[name][t] = f.predict(prior[t], modes)
            if t == len(prior) - 1:
                continue
            ids = choose(name, t - 2, f.cov, modes.risk)
            for j in ids:
                c, s = divmod(j, 3)
                normal = modes.normal[c, s]
                zero = 0.0 if name == OPEN else f.mean[c, s]
                # Pass through the predicted point even when lifting also
                # produced a tangential displacement. OPEN has zero origin.
                loc = output[name][t, c, POINTS[s]]
                if name in (OPEN, "normal"):
                    loc = prior[t, c, POINTS[s]] + 0.001 * zero * normal
                requests.append((name, j, zero, loc, normal))
        if not requests:
            continue
        x = np.stack([r[3] for r in requests])
        n = np.stack([r[4] for r in requests])
        z = np.asarray(read(t, x, n), float)
        if z.shape != (len(requests),):
            raise ValueError("Missing or extra detector result")
        answers = {k: [] for k in policies}
        for (name, j, zero, loc, normal), v in zip(requests, z, strict=True):
            logs[name][t, j] = (1, *loc, *normal, v)
            answers[name].append((j, zero, v))
        for name, items in answers.items():
            if items:
                ids, offsets, values = zip(*items, strict=True)
                filters[name].update(ids, offsets, values)
    return output, logs


def replay(prior, name, tape):
    """Check each requested point, direction and offset in isolation."""
    if tape.shape != (len(prior), 12, 6):
        raise ValueError("Wrong tape length")

    def read(t, x, n):
        row = tape[t]
        addresses = row[row[:, 0] == 1]
        np.testing.assert_allclose(x, addresses[:, 1:3], atol=1e-11, rtol=0)
        np.testing.assert_allclose(n, addresses[:, 3:5], atol=1e-11, rtol=0)
        return addresses[:, 5]

    out, records = follow(prior, read, (name,))
    np.testing.assert_allclose(records[name], tape, atol=1e-11, rtol=0)
    return out[name]


def conditional(prior, archive, tape):
    """Same unshifted cycling rays, older filter and temporal smoothing."""
    if tape.shape != (len(prior), 12, 6):
        raise ValueError("Wrong tape dimensions")

    def read(t, x, n, query):
        item = tape[t, query]
        if not (item[:, 0] == 1).all():
            raise ValueError("Reading outside the shared cycle")
        np.testing.assert_allclose(item[:, 1:3], x[query], atol=1e-11, rtol=0)
        np.testing.assert_allclose(item[:, 3:5], n[query], atol=1e-11, rtol=0)
        return item[:, 5]

    paths, _ = strip.stream(prior, archive, read, (CYCLE,))
    return strip.smooth(prior, strip.axial(prior, paths[CYCLE]))
