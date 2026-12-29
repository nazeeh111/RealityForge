"""Response to a nominal bend on a repeatedly driven bench joint.

The six predictions are sensor readings. Offsets, gain and loading direction
can all be confounded. Nothing here infers a tip wrench or an actual pose.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Reference scales in N then N m. Chosen on the four development runs.
NOISE = np.array([0.012, 0.012, 0.017, 0.00045, 0.00050, 0.00022])
RIDGE = (1.0e-6, 1.0e-4, 1.0e-2, 0.1)
RADII = (0.02, 0.07, 0.2, 0.45, 0.85)
TUNED = tuple(f"fixed{i}" for i in range(len(RADII)))
LAWS = ("static", "fixed", "slip", "slack")
OTHERS = ("bank", "delay", "nonlinear")
PROFILES = (*LAWS, "choose", *OTHERS, "phase")
ADAPT = (
    "joint",
    "shared",
    "separate",
    "pooled",
    "unloaded",
    "loaded",
    "linear",
    "nearest",
)


def phase(source, prefix):
    """Match the two initial command samples against a previous full run."""
    if len(prefix) != 2:
        raise ValueError("Only the first two command angles identify phase")
    return int(
        np.argmin((source - prefix[0]) ** 2 + (np.roll(source, -1) - prefix[1]) ** 2)
    )


def align(source, readings, pair, n):
    start = phase(source, pair)
    return readings[(start + np.arange(n)) % len(source)]


def smooth(a, sd=3):
    """Circular Gaussian smoothing for a *completed training period* only."""
    j = np.arange(-4 * sd, 4 * sd + 1)
    w = np.exp(-0.5 * (j / sd) ** 2)
    return sum(
        weight * np.roll(a, offset, axis=0) for offset, weight in zip(j, w, strict=True)
    ) / sum(w)


def strain(u, radius):
    """One displacement-controlled elastic slider with a symmetric limit."""
    if radius <= 0:
        raise ValueError("Positive slip radius required")
    out = np.zeros(len(u))
    for i in range(1, len(u)):
        out[i] = max(-radius, min(radius, out[i - 1] + (u[i] - u[i - 1])))
    return out / radius


def features(angle):
    """Causal columns for flexible regression, in dimensionless units."""
    if (
        angle.ndim != 1
        or len(angle) < 2
        or not np.isfinite(angle).all()
        or np.max(abs(angle)) > 180
    ):
        raise ValueError("Expected finite nominal angles in degrees")
    s = angle / 45

    def lag(k):
        return s[np.maximum(np.arange(len(s)) - k, 0)]

    v = (s - lag(1)) * 100
    static = np.column_stack(
        [
            s,
            abs(s),
            s**2,
            s * abs(s),
            np.sin(np.deg2rad(angle)),
            1 - np.cos(np.deg2rad(angle)),
        ]
    )
    friction = np.column_stack([v, abs(v), np.tanh(v / 0.1), s * v])
    stops = np.column_stack([strain(s, h) for h in RADII])
    slip = np.column_stack([static, friction, stops, s[:, None] * stops])
    tension = np.column_stack(
        [
            np.maximum(sign * s - h, 0)
            for sign in (-1, 1)
            for h in (0.15, 0.35, 0.55, 0.75, 0.9)
        ]
    )
    slack = np.column_stack(
        [static, friction, tension, stops[:, 2], s * stops[:, 2], abs(stops[:, 2])]
    )
    bank = np.column_stack([slip, tension, abs(stops)])
    lags = np.column_stack([s, v, *[lag(k) for k in (4, 12, 25, 50, 100, 200, 400)]])
    a, b = np.triu_indices(lags.shape[1])
    delay = np.column_stack([lags, lags[:, a] * lags[:, b], lags**3, abs(lags)])
    rng = np.random.default_rng(12678)
    random = np.tanh(
        lags @ rng.normal(size=(lags.shape[1], 128)) + rng.normal(size=128)
    )
    return {
        "static": static,
        **{
            key: np.column_stack([static, friction, stops[:, j]])
            for j, key in enumerate(TUNED)
        },
        "slip": slip,
        "slack": slack,
        "bank": bank,
        "delay": delay,
        "nonlinear": np.column_stack([lags, random]),
    }


def solve(x, y):
    """Ridge fits including an unpenalized intercept, in original units."""
    mx = x.mean(0)
    sx = np.maximum(x.std(0), 1e-6)
    my = y.mean(0)
    a = (x - mx) / sx
    gram = a.T @ a / len(a)
    rhs = a.T @ (y - my) / len(a)
    models = []
    for penalty in RIDGE:
        weight = np.linalg.solve(gram + np.eye(len(sx)) * penalty, rhs) / sx[:, None]
        models.append(np.vstack((weight, my - mx @ weight)))
    return np.stack(models)


def fit(x, y):
    stop = int(0.7 * len(x))
    models = solve(x[:stop], y[:stop])
    pred = x[stop:] @ models[:, :-1] + models[:, None, -1, :]
    err = abs(pred - y[stop:]).mean(1)
    ix = err.argmin(0)
    fitted = solve(x, y)
    return np.column_stack([fitted[i, :, j] for j, i in enumerate(ix)]), err.min(0), ix


@dataclass
class Library:
    """Four complete trials, two at no added load, two at the reference load."""

    angle: np.ndarray
    traces: np.ndarray
    matrices: dict
    choice: np.ndarray
    settings: dict

    @classmethod
    def learn(cls, data):
        if (
            data.ndim != 3
            or data.shape[0] != 4
            or data.shape[2] != 7
            or len(data[0]) < 200
            or not np.isfinite(data).all()
        ):
            raise ValueError("Four full seven-channel training periods required")
        mats = {m: [] for m in ("static", *TUNED, "slip", "slack", *OTHERS)}
        indices = {m: [] for m in mats}
        indices["radius"] = []
        choice = []
        traces = []
        for a in data:
            y, u = a[:, :6], a[:, 6]
            traces.append(smooth(y))
            errors = {}
            for name, x in features(u).items():
                matrix, loss, ix = fit(x, y)
                mats[name].append(matrix)
                indices[name].append(ix.tolist())
                errors[name] = loss
            curves = np.stack([errors[k] for k in TUNED])
            indices["radius"].append(curves.argmin(0).tolist())
            errors["fixed"] = curves.min(0)
            choice.append(np.argmin([errors[k] for k in LAWS], axis=0))
        return cls(
            data[:, :, 6].copy(),
            np.array(traces),
            {m: np.stack(v) for m, v in mats.items()},
            np.array(choice),
            indices,
        )

    def phase_profiles(self, pair, n):
        return np.stack(
            [align(u, y, pair, n) for u, y in zip(self.angle, self.traces, strict=True)]
        )

    def profiles(self, angle):
        out = {}
        for name, x in features(angle).items():
            group = self.matrices[name]
            out[name] = x @ group[:, :-1] + group[:, None, -1, :]
        out["fixed"] = np.choose(
            np.asarray(self.settings["radius"])[:, None, :], [out.pop(k) for k in TUNED]
        )
        out["choose"] = np.choose(self.choice[:, None, :], [out[m] for m in LAWS])
        out["phase"] = self.phase_profiles(angle[:2], len(angle))
        return out


def system(group, grams, kind):
    """Map parameters to readings in the training frame.

    Two empirical columns encode the mean load change and the difference
    between the two loaded histories. Partial pooling also allows a smaller
    copy of each effect to act on each transducer separately.
    """
    if kind not in ("joint", "shared", "separate") or not 0 <= grams <= 100:
        raise ValueError("Unknown load model")
    bare = 0.5 * (group[0] + group[1])
    mean = 0.5 * (group[2] + group[3])
    diff = 0.5 * (group[2] - group[3])
    gain = max(1.0, grams / 5.0)
    cols = np.stack([0.5 * (mean - bare), diff], axis=-1) * gain / NOISE[None, :, None]
    blocks = []
    if kind in ("joint", "shared"):
        blocks.append(cols)
    if kind in ("joint", "separate"):
        scale = 0.22 if kind == "joint" else 1.0
        local = cols[:, :, None, :] * np.eye(6)[None, :, :, None]
        blocks.append(scale * local.reshape(len(mean), 6, -1))
    blocks.append(np.broadcast_to(np.eye(6), (len(mean), 6, 6)))
    design = np.concatenate(blocks, axis=-1)
    reg = np.eye(design.shape[2])
    reg[-6:, -6:] = 0.0
    return mean, design, reg


def posterior(m, g, reg, ix, y):
    x = g[ix].reshape(-1, g.shape[-1])
    d = ((y - m[ix]) / NOISE).ravel()
    return np.linalg.solve(x.T @ x + reg, x.T @ d)


def baseline(group, grams, idx, y, kind):
    """Condition an operator on past readings only, then freeze for rollout."""
    if (
        len(idx) != len(y)
        or y.shape != (len(idx), 6)
        or not np.isfinite(y).all()
        or len(idx) < 2
        or min(idx) < 0
        or max(idx) >= group.shape[1]
        or np.any(np.diff(idx) <= 0)
    ):
        raise ValueError("Invalid adaptation readings")
    if kind in ("joint", "shared", "separate"):
        m, g, reg = system(group, grams, kind)
        return m + (g @ posterior(m, g, reg, idx, y)) * NOISE
    if kind not in ADAPT:
        raise ValueError("Unknown response model")
    zero = group[:2].mean(0)
    loaded = group[2:].mean(0)
    if kind == "nearest":
        offsets = (y - group[:, idx]).mean(1)
        mismatch = ((y - group[:, idx] - offsets[:, None, :]) / NOISE) ** 2
        chosen = int(np.argmin(mismatch.mean((1, 2))))
        return group[chosen] + offsets[chosen]
    pred = {
        "unloaded": zero,
        "loaded": loaded,
        "linear": zero + (loaded - zero) * grams / 5,
        "pooled": group.mean(0),
    }[kind]
    return pred + (y - pred[idx]).mean(0)


def active(group, grams, cutoff=1000, limit=5000):
    """Choose 14 extra readings by reducing integrated force variance.

    'group' must be computed from stored training histories and the first
    two angles alone. This call cannot inspect the new readings or commands.
    """
    if group.shape != (4, limit, 6) or not 299 <= cutoff < limit:
        raise ValueError("Check the adaptation and prediction windows")
    _, g, reg = system(group, grams, "joint")
    targets = (g[cutoff:, :3] * NOISE[:3, None]).reshape(-1, g.shape[-1])
    goal = targets.T @ targets
    choices = [0, 1]
    pool = np.arange(19, cutoff, 20)
    for _ in range(14):
        x = g[choices].reshape(-1, g.shape[-1])
        c = np.linalg.inv(reg + x.T @ x)
        u = g[pool]
        r = u @ c
        benefit = np.trace(
            np.linalg.solve(
                np.eye(6) + r @ u.transpose(0, 2, 1), (r @ goal) @ r.transpose(0, 2, 1)
            ),
            axis1=1,
            axis2=2,
        )
        top = int(np.argmax(benefit))
        choices.append(int(pool[top]))
        pool = np.delete(pool, top)
    return np.sort(choices)


def schedule(pair, library, grams, *, cutoff=1000, limit=5000):
    """Plans decided from two commands and the training library alone."""
    early = np.arange(2)
    uniform = np.rint(np.linspace(1, cutoff - 1, 15)).astype(int)
    rng = np.random.default_rng(98621)
    return {
        "start": early,
        "uniform": np.r_[0, uniform],
        "first": np.arange(16),
        "random": np.r_[
            early, np.sort(rng.choice(np.arange(2, cutoff), 14, replace=False))
        ],
        "grid": np.r_[
            early, np.sort(rng.choice(np.arange(19, cutoff, 20), 14, replace=False))
        ],
        "active": active(library.phase_profiles(pair, limit), grams, cutoff, limit),
        "dense": np.arange(cutoff),
    }


@dataclass
class Adapter:
    """A calibrated readout. Each channel has four weights and one bias."""

    weights: np.ndarray
    offset: np.ndarray

    def predict(self, group):
        return np.einsum("ptc,pc->tc", group, self.weights) + self.offset

    @classmethod
    def learn(cls, samples, grams, y, kind):
        if (
            samples.shape != (4, len(y), 6)
            or y.shape != (len(y), 6)
            or len(y) < 2
            or not np.isfinite(samples).all()
            or not np.isfinite(y).all()
            or kind not in ADAPT
            or not 0 <= grams <= 100
        ):
            raise ValueError(
                "Expected four reference readings for each calibration sample"
            )
        if kind in ("joint", "shared", "separate"):
            m, g, reg = system(samples, grams, kind)
            p = posterior(m, g, reg, np.arange(len(y)), y)
            factors = np.zeros((6, 2))
            if kind != "separate":
                factors += p[:2]
            if kind != "shared":
                factors += p[-18:-6].reshape(6, 2) * (0.22 if kind == "joint" else 1.0)
            u, v = factors.T * max(1.0, grams / 5.0)
            u *= 0.5
            return cls(0.5 * np.stack([-u, -u, 1 + u + v, 1 + u - v]), p[-6:] * NOISE)
        weights = np.zeros((4, 6))
        if kind == "nearest":
            residuals = y - samples
            centered = (residuals - residuals.mean(1, keepdims=True)) / NOISE
            weights[int(np.argmin(np.mean(centered**2, axis=(1, 2))))] = 1.0
        else:
            mass = {
                "loaded": 1.0,
                "unloaded": 0.0,
                "linear": grams / 5.0,
                "pooled": 0.5,
            }[kind]
            weights[:2] = 0.5 * (1.0 - mass)
            weights[2:] = 0.5 * mass
        return cls(weights, (y - np.einsum("ptc,pc->tc", samples, weights)).mean(0))


# Each profile is affine in the same 235 current and historical input features.
# These column indices define a small, inspectable portability format.
def columns(key):
    if key == "static":
        return np.arange(6)
    if key in TUNED:
        return np.r_[0:10, 10 + TUNED.index(key)]
    if key == "slip":
        return np.arange(20)
    if key == "slack":
        return np.r_[0:10, 20:30, 12, 17, 32]
    if key == "bank":
        return np.arange(35)
    if key == "delay":
        return np.arange(35, 107)
    if key == "nonlinear":
        return np.r_[35:44, 107:235]
    raise ValueError("Unknown feature group")


def compile_profiles(lib):
    """Expand learned coefficients once, without looking at any new run."""
    mats = {}
    for name, values in lib.matrices.items():
        a = np.zeros((4, 236, 6))
        a[:, np.r_[columns(name), 235]] = values
        mats[name] = a
    mats["fixed"] = np.choose(
        np.asarray(lib.settings["radius"])[:, None, :], [mats.pop(key) for key in TUNED]
    )
    mats["choose"] = np.choose(lib.choice[:, None, :], [mats[m] for m in LAWS])
    return mats


class Drive:
    """Causal realization of the feature map. The caller sends one angle."""

    def __init__(self):
        self.history = np.zeros(401)
        self.t = 0
        self.stops = [0.0] * 5
        self.left, self.right = np.triu_indices(9)
        rng = np.random.default_rng(12678)
        self.weights = rng.normal(size=(9, 128))
        self.bias = rng.normal(size=128)

    def step(self, angle):
        if not np.isfinite(angle) or abs(angle) > 180:
            raise ValueError("Use finite nominal degrees")
        s = float(angle) / 45.0
        if self.t == 0:
            self.history.fill(s)
        prev = self.history[(self.t - 1) % 401]
        delta = s - prev
        self.history[self.t % 401] = s
        v = delta * 100.0
        z = np.deg2rad(angle)
        x = np.empty(236)
        x[:10] = [
            s,
            abs(s),
            s * s,
            s * abs(s),
            np.sin(z),
            1.0 - np.cos(z),
            v,
            abs(v),
            np.tanh(v / 0.1),
            s * v,
        ]
        for j, radius in enumerate(RADII):
            self.stops[j] = max(-radius, min(radius, self.stops[j] + delta))
            x[10 + j] = self.stops[j] / radius
        x[15:20] = s * x[10:15]
        for k, h in enumerate((0.15, 0.35, 0.55, 0.75, 0.9)):
            x[20 + k] = max(-s - h, 0.0)
            x[25 + k] = max(s - h, 0.0)
        x[30:35] = abs(x[10:15])
        q = x[35:44]
        q[:2] = s, v
        for k, lag in enumerate((4, 12, 25, 50, 100, 200, 400)):
            q[k + 2] = self.history[(self.t - lag) % 401]
        x[44:89] = q[self.left] * q[self.right]
        x[89:98] = q**3
        x[98:107] = abs(q)
        x[107:235] = np.tanh(q @ self.weights + self.bias)
        x[-1] = 1.0
        self.t += 1
        return x


def streaming_features(commands):
    drive = Drive()
    return np.stack([drive.step(x) for x in commands])


def streaming_profiles(library, matrices, commands):
    """A causal filter followed by time-independent matrix multiplication."""
    rows = streaming_features(commands)
    out = {
        k: np.einsum("td,pdc->ptc", rows, a, optimize=True) for k, a in matrices.items()
    }
    out["phase"] = library.phase_profiles(commands[:2], len(commands))
    return out
