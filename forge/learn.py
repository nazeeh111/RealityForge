"""Causal delay models, physical response contrasts, and a completion prior.

All learned arrays use only calibration recordings. Feature extraction can
operate on a prefix with no changes to past outputs. The residual does not
feed the next simulator step.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .world import axes, edges
from .identify import error_mm


def lag(x, count):
    return x[np.maximum(0, np.arange(len(x)) - count)]


def local(trial, use_yaw):
    d = trial.driver[:, :, 1:]
    a, b = trial.frame
    center = 0.5 * (d[:, a : a + 1] + d[:, b : b + 1])
    basis = (
        axes(d, trial.frame) if use_yaw else np.broadcast_to(np.eye(3), (len(d), 3, 3))
    )
    return center, basis


def displacement(x, r, delay):
    return (x - lag(x, delay)) @ r


def flatten(tensor):
    return tensor.reshape(len(tensor), -1)


def design(t, state, use_yaw, kind, controls):
    """Boundary-only regression uses measured, imposed positions.

    A changed clamp layout uses a response simulated for formerly driven
    points in hybrid features. Never look up the measured free position.
    """
    root, r = local(t, use_yaw)
    free_base = np.broadcast_to(root, (len(root), len(t.start[0]), 3))
    if state is None:
        x = t.driver[:, :, 1:]
        base = free_base
    else:
        x = state[0]
        base = x
    # Midpoint, relative separation, left and right grip tangents.
    h = x[:, controls]
    if len(controls) == 4:
        q = np.stack([h[:, -2] - h[:, 1], h[:, 1] - h[:, 0], h[:, -1] - h[:, -2]], 1)
        u = h[:, [1, -2]]
    else:
        q = h[:, 1:] - h[:, :-1]
        u = h
    stat = q @ r
    parts = [flatten(stat)]
    for delay in (2, 5, 10, 16, 24, 33, 45, 58, 75, 95, 120):
        parts.append(flatten(displacement(u, r, delay)))
    for delay in (10, 28, 60):
        parts.append(flatten(displacement(q, r, delay)))
    if not use_yaw:
        parts.append(flatten(root))
    if kind == "initial":
        # Two measured configurations and an initial velocity with distinct
        # decay times. Anchors stay fixed in the world representation.
        pose = (t.start[1] - root[1]) @ r[1]
        v = ((t.start[1] - t.start[0]) / t.dt) @ r[1]
        dt = np.maximum(0, np.arange(len(x)) - 1)[:, None] * t.dt
        parts.extend(
            [pose.ravel() * np.exp(-dt / 0.3), v.ravel() * dt * np.exp(-dt / 0.12)]
        )
    if state is not None and kind != "driver":
        y = (base - root) @ r
        parts.extend([flatten(y), flatten(displacement(base, r, 6))])
        if kind in ("contrast", "raw"):
            # Different response operators see the identical action. The
            # columns are paired interventions on the model specification.
            for counter in state[1]:
                parts.append(
                    flatten((counter - (base if kind == "contrast" else root)) @ r)
                )
    return np.hstack(parts), base, r


def train_rows(ts, ys, states, controls, yaw, kind):
    a, b = [], []
    for t, y, state in zip(ts, ys, states):
        f, x, r = design(t, state, yaw, kind, controls)
        a.append(f[2::2])
        b.append(flatten((y - x) @ r)[2::2])
    return np.vstack(a), np.vstack(b)


@dataclass
class Ridge:
    controls: tuple
    kind: str
    yaw: bool
    ridge: float
    center: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    offset: np.ndarray
    hybrid: bool

    def predict(self, t, state=None):
        if self.hybrid != (state is not None):
            raise ValueError("Wrong physics inputs")
        if state is None and tuple(t.fixed) != self.controls:
            raise ValueError("Unknown grip layout for the boundary-only model")
        f, x, r = design(t, state, self.yaw, self.kind, self.controls)
        corr = (
            np.clip((f - self.center) / self.scale, -5.0, 5.0) @ self.coef + self.offset
        )
        corr = corr.reshape(x.shape) @ r.transpose(0, 2, 1)
        if self.hybrid:
            # Do not hallucinate a control correction for a new constraint.
            # Beneath a new grip, taper the residual by graph distance.
            new = set(t.fixed) - set(self.controls)
            if new:
                dist = np.full(x.shape[1], np.inf)
                dist[list(new)] = 0
                for _ in range(3):
                    for i, j in edges(t.chains):
                        dist[i] = min(dist[i], dist[j] + 1)
                        dist[j] = min(dist[j], dist[i] + 1)
                corr *= np.minimum(1.0, dist / 3.0)[None, :, None]
            corr *= np.minimum(
                1.0,
                0.14 / np.maximum(1e-9, np.linalg.norm(corr, axis=2, keepdims=True)),
            )
            result = (
                x
                + corr
                * (1 - np.exp(-np.maximum(np.arange(len(f)) - 1, 0) / 9))[:, None, None]
            )
        else:
            result = x + corr
            offset = t.start[1] - result[1]
            result += (
                offset
                * np.exp(-np.maximum(np.arange(len(f)) - 1, 0) / 13)[:, None, None]
            )
        mask = t.driver[:, :, 0].astype(bool)
        result[mask] = t.driver[mask, 1:]
        result[:2] = t.start
        return result


def ridge_path(ts, ys, states, controls, yaw, kind, penalties):
    x, y = train_rows(ts, ys, states, controls, yaw, kind)
    center, scale, offset = x.mean(0), np.maximum(x.std(0), 0.003), y.mean(0)
    x = np.clip((x - center) / scale, -5.0, 5.0)
    gram = x.T @ x / len(x)
    cross = x.T @ (y - offset) / len(x)
    for penalty in penalties:
        a = gram.copy()
        a.flat[:: len(gram) + 1] += penalty
        coef = np.linalg.solve(a, cross)
        yield Ridge(
            tuple(controls),
            kind,
            yaw,
            penalty,
            center,
            scale,
            coef,
            offset,
            states[0] is not None,
        )


def train(cal, states=None, controls=None, kinds=None):
    """Select feature family, frame and ridge strength on whole clips."""
    if controls is None:
        controls = cal.trials[0].fixed
    if states is None:
        # Alternate grip IDs are allowed only on previously recorded
        # calibration shapes. These are associations, not extra interventions.
        from .world import Trial

        ts = [
            Trial.measured(t.chains, controls, y, t.dt)
            for t, y in zip(cal.trials, cal.y)
        ]
        states = [None] * len(ts)
        kinds = kinds or ("driver", "initial")
    else:
        ts = cal.trials
        kinds = kinds or ("driver", "state", "contrast")
    n = cal.fit_count
    scores = []
    for kind in kinds:
        for yaw in (False, True):
            for learner in ridge_path(
                ts[:n],
                cal.y[:n],
                states[:n],
                controls,
                yaw,
                kind,
                (0.01, 0.1, 1.0, 10.0, 100.0),
            ):
                loss = np.mean(
                    [
                        error_mm(learner.predict(t, s), y, t.free)
                        for t, y, s in zip(ts[n:], cal.y[n:], states[n:])
                    ]
                )
                scores.append((float(loss), kind, yaw, learner.ridge))
    _, kind, yaw, penalty = min(scores)
    return next(ridge_path(ts, cal.y, states, controls, yaw, kind, [penalty])), sorted(
        scores
    )


@dataclass
class ShapePrior:
    """Gravity-aligned Gaussian conditioned on visible landmarks."""

    mean: np.ndarray
    covariance: np.ndarray

    @classmethod
    def fit(cls, trials, ys):
        rows = []
        for t, y in zip(trials, ys):
            center, basis = local(t, True)
            rows.append(flatten((y - center) @ basis)[::5])
        x = np.concatenate(rows)
        return cls(x.mean(0), np.cov(x.T) + np.eye(x.shape[1]) * 1e-6)

    def condition(self, pose, frame, noise=0.002):
        visible = np.isfinite(pose).all(axis=1)
        if not visible[list(frame)].all():
            raise ValueError("The frame anchors must be visible")
        base = pose[list(frame)].mean(0)
        basis = axes(pose, frame)
        v = np.repeat(visible, 3)
        cross = self.covariance[:, v]
        gram = cross[v] + noise**2 * np.eye(v.sum())
        gain = np.linalg.solve(gram, cross.T).T
        innovation = ((pose - base) @ basis).ravel()[v] - self.mean[v]
        mean = self.mean + gain @ innovation
        cov = self.covariance - gain @ cross.T
        out = mean.reshape(-1, 3) @ basis.T + base
        out[visible] = pose[visible]
        # Visibility is a hard constraint at export. These are conditional
        # hypothesis spreads, not calibrated sensor confidence intervals.
        cov[v, :] = cov[:, v] = 0.0
        return out, (cov + cov.T) * 0.5, basis

    def sample(self, pose, frame, count=4, seed=7):
        mean, cov, basis = self.condition(pose, frame)
        eig, u = np.linalg.eigh(cov)
        dz = np.random.default_rng(seed).standard_normal((count, len(eig)))
        offsets = (dz * np.sqrt(np.maximum(0.0, eig))) @ u.T
        out = mean + offsets.reshape(count, -1, 3) @ basis.T
        seen = np.isfinite(pose).all(1)
        out[:, seen] = pose[seen]
        return out
