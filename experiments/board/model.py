"""Calibrated models and causal controls for the four-lead experiment."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from forge import lead
from forge.optical import chord, rotations
from forge.planar import Trial, solve

from . import data, learned, spring

LAWS = ("viscous", "slide", "slider")
SLOTS = 24
EXTRA = (
    "paired_sharp",
    "paired_weak",
    "paired_instant",
    "paired_uniform",
    "paired_nopose",
    "paired_half",
    "paired_metric",
    "paired_regime",
    "paired_latched",
    "paired_menu",
    *("paired_" + name for name in LAWS),
    "paired_late",
    "paired_fresh",
)
# The controls are submitted whether or not they do well in calibration.
GEOMETRIC = ("still", "affine", "straight", "frame", "hermite", "spring", "direct")
WITHIN = tuple("within_" + law for law in LAWS)
MECHANICAL = (*LAWS, "varied", "switch", "latched", *WITHIN)
LINEAR = tuple(
    m + str(i) for m in ("ridge_", "hybrid_") for i in range(len(learned.RIDGES))
)
TRANSFER = (
    "tcn",
    "library",
    "library_soft",
    "library_pose",
    "library_sharp",
    "library_shift",
    "library_instant",
    "library_half",
    "nearest",
    "no_curve",
    "no_torque",
    "no_drag",
    "reset",
    "base",
    "refined",
    *LINEAR,
    *MECHANICAL,
)
BLIND = (
    *GEOMETRIC,
    *[
        "xy_" + s
        for s in (*TRANSFER, "inferred", "paired", "paired_soft", "paired_sharp")
    ],
)
CAMERA = tuple("cam_" + s for s in TRANSFER)
PRIMARY = "cam_paired"
RIVALS = (*BLIND, *CAMERA)
SPECIAL = (PRIMARY, *["cam_" + s for s in EXTRA])


def grid(law):
    """Eight drag/socket combinations at three stiffness/rest settings."""
    rows = []
    for stretch, memory in ((25.0, 1.0), (200.0, 1.0), (25.0, 0.25)):
        for socket in (0.1, 20.0):
            for level in (0.002, 0.02, 0.2, 1.0):
                rows.append(
                    replace(
                        lead.BASE,
                        stretch=stretch,
                        memory=memory,
                        hub=socket,
                        plug=socket,
                        law=law,
                        drag=level if law == "viscous" else 0.10 * level,
                    )
                )
    return rows


def settings():
    # The varied model receives the first eight rows (same stretch and
    # curvature memory) from each family, for a total of 24 trials.
    return [v for law in LAWS for v in grid(law)]


def off(t):
    return replace(t, angle=np.zeros_like(t.angle))


def rigid(t):
    """Rotate the initial offsets into the current chord frame."""
    d = t.ends[:, :, 1] - t.ends[:, :, 0]
    u = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1.0e-9)
    c = (u * u[1]).sum(-1)
    s = u[1, :, 0] * u[:, :, 1] - u[1, :, 1] * u[:, :, 0]
    a = t.start[1] - chord(t.ends[1])
    b = np.stack((-a[:, :, 1], a[:, :, 0]), axis=-1)
    return lead.restore(
        t, chord(t.ends) + a * c[:, :, None, None] + b * s[:, :, None, None]
    )


def hermite(t):
    """Cubic endpoint patch using both measured initial tangents."""
    dirs = np.diff(t.start[1], axis=1)[:, [0, -1]] * 15.0
    s = np.linspace(0.0, 1.0, 16)[:, None]
    return lead.restore(
        t,
        (1 - 3 * s**2 + 2 * s**3) * t.ends[:, :, :1]
        + (3 * s**2 - 2 * s**3) * t.ends[:, :, 1:]
        + (s - 2 * s**2 + s**3) * dirs[:, :1]
        + (-(s**2) + s**3) * dirs[:, 1:],
    )


def simple(t, mat):
    lin = chord(t.ends)
    return {
        "still": lead.restore(t, np.broadcast_to(t.start[1], lin.shape)),
        "affine": lead.restore(t, lin + t.start[1] - lin[1]),
        "straight": lead.restore(t, lin),
        "frame": rigid(t),
        "hermite": hermite(t),
        "spring": spring.native(t, mat),
    }


@dataclass(frozen=True)
class Contact:
    rows: dict
    lookup: tuple
    moving: tuple

    @classmethod
    def fit(cls, records, cam):
        # Stage A. Each law has 24 trials. Shared cache lets the 24-member
        # varied model use exactly eight from each.
        options = settings()
        pool = tuple(k * SLOTS + i for k in range(3) for i in range(8))
        groups = {
            s: list(range(i * SLOTS, (i + 1) * SLOTS)) for i, s in enumerate(LAWS)
        }
        groups["varied"] = list(pool)
        scores = []
        tapes = []
        for rec in records:
            t = rec.trial if cam else off(rec.trial)
            err = []
            for row in options:
                y = solve(t, row)[0]
                err.append(
                    np.linalg.norm(1000 * (y - rec.y)[:, :, 1:-1], axis=-1).mean(2)
                )
            loss = np.stack(err, axis=2)
            scores.append(loss[2:].mean(0))
            # Causal rectangular history on the COMPLETED prior, no
            # outcomes from the object currently being driven.
            z = loss
            prefix = np.cumsum(z, axis=0)
            p = np.arange(len(z))
            p0 = np.maximum(0, p - 4)
            tapes.append((prefix - prefix[p0] + z[p0]) / ((p - p0 + 1)[:, None, None]))
        scores = np.mean(scores, axis=0)
        rows = {}
        for name, candidates in groups.items():
            idx = np.array(candidates)[scores[:, candidates].argmin(1)]
            rows[name] = idx.tolist()
        return cls(rows, pool, tuple(tapes))

    def emit(self, t, m, w):
        options = settings()
        cache = {}

        def forecast(i):
            if i not in cache:
                cache[i] = solve(t, options[i])[0]
            return cache[i]

        def fixed(ids):
            return np.stack([forecast(j)[:, i] for i, j in enumerate(ids)], axis=1)

        result = {key: fixed(ids) for key, ids in self.rows.items()}
        # Each comparison evolves 24 distinct forecasts. Cache a curve
        # shared by two competitors only once.
        risk = m.field(self.moving, w)
        council = np.stack([forecast(i) for i in range(len(options))])
        choices = {}
        for key in ("varied", *LAWS):
            rows = self.lookup if key == "varied" else family_indices(key)
            chosen = select_expert(risk, rows, self.rows[key])
            label = "switch" if key == "varied" else "within_" + key
            choices[label] = chosen
            result[label] = combine(council, chosen)
        # The initial menu and a latch at the first prediction yield
        # distinct static comparators. All paired corrections are identical
        # for a given configuration and archive lookup.
        choices["latched"] = np.broadcast_to(
            choices["switch"][2], choices["switch"].shape
        )
        result["latched"] = combine(council, choices["latched"])
        choices["varied"] = np.broadcast_to(
            self.rows["varied"], choices["switch"].shape
        )
        return result, choices, council


def family_indices(key):
    start = LAWS.index(key) * SLOTS
    return tuple(range(start, start + SLOTS))


def select_expert(risk, pool, initial):
    # The incumbent has to lose by more than 1.5 mm. Each shadow
    # solver carries its own state, irrespective of selection.
    choice = np.empty(risk.shape[:2], dtype=np.int32)
    choice[0] = initial
    allowed = np.asarray(pool)
    for j in range(1, len(choice)):
        best = allowed[risk[j][:, allowed].argmin(1)]
        old = choice[j - 1]
        use = risk[j, np.arange(4), old] > 1.5 + risk[j, np.arange(4), best]
        choice[j] = np.where(use, best, old)
    return choice


def combine(council, choice):
    a, b = np.indices(choice.shape)
    return council[choice, a, b]


def project_metric(t, candidate):
    """Five Gauss-Newton passes for target rest-edge lengths and exact pins."""
    x = candidate.copy()
    ref = x[2:, :, 1:-1].copy()
    target = np.linalg.norm(np.diff(t.start[1], axis=1), axis=-1)
    d = np.diff(np.eye(16)[:, 1:-1], axis=0)
    for _ in range(5):
        delta = np.diff(x[2:], axis=2)
        r = np.linalg.norm(delta, axis=-1)
        dirs = delta / np.maximum(r[..., None], 1.0e-9)
        j = (dirs[..., None, :] * d[..., None]).reshape(len(r), 4, 15, 28)
        jt = j.swapaxes(-1, -2)
        a = np.eye(28) + 8.0 * jt @ j
        b = (ref - x[2:, :, 1:-1]).reshape(len(r), 4, 28, 1) + 8.0 * jt @ (target - r)[
            ..., None
        ]
        x[2:, :, 1:-1] += np.linalg.solve(a, b).reshape(ref.shape)
    return x


@dataclass
class Model:
    records: list
    cam: bool
    fit: tuple
    physical: Contact
    regret: tuple

    @classmethod
    def calibrate(cls, records, cam):
        start = data.clock()
        fit = learned.fit(records, cam)
        costs = {"linear": data.elapsed(start)}
        start = data.clock()
        contact = Contact.fit(records, cam)
        costs["mechanics"] = data.elapsed(start)
        # Same 24 members as switch. One paired residual per member.
        options = settings()
        start = data.clock()
        regret = []
        if cam:
            for r in records:
                regret.append(
                    np.stack(
                        [
                            r.y - solve(r.trial, options[i])[0]
                            for i in range(len(options))
                        ],
                        axis=2,
                    )
                )
        costs["regime_residuals"] = data.elapsed(start)
        return cls(records, cam, fit, contact, tuple(regret)), costs

    def emit(self, t):
        if not self.cam and np.any(t.angle):
            raise ValueError("Fixture-only model cannot use camera turns")
        x = solve(t, lead.BASE)[0]
        out = {
            "base": x,
            "refined": solve(t, replace(lead.BASE, iterations=24))[0],
            "reset": solve(t, replace(lead.BASE, hold=0.0))[0],
            "no_curve": solve(t, replace(lead.BASE, memory=0.0))[0],
            "no_drag": solve(t, replace(lead.BASE, drag=0.0))[0],
            "no_torque": solve(t, replace(lead.BASE, hub=0.0, plug=0.0))[0],
            **learned.linear(t, self.fit, self.cam, x),
        }
        records = self.records
        m = lead.match(t, records, self.cam)
        w = m.weights()
        matched = m.weights(0.25, 2.0)
        mechanical, choices, _ = self.physical.emit(t, m, w)
        out.update(mechanical)
        y = lead.retrieve(t, records, m, matched)
        out["library"] = y
        out["library_pose"] = lead.retrieve(t, records, m, w)
        out["library_shift"] = lead.restore(
            t,
            y
            + (
                t.start[1]
                - (
                    m.field([p.y - chord(p.trial.ends) for p in records], matched)[1]
                    + chord(t.ends[1])
                )
            ),
        )
        out["library_soft"] = lead.retrieve(t, records, m, m.weights(0.25, 1.0))
        out["library_sharp"] = lead.retrieve(t, records, m, m.weights(0.25, 6.0))
        out["library_instant"] = lead.retrieve(
            t, records, m, m.weights(0.25, 2.0, "instant")
        )
        out["library_half"] = 0.5 * (x + y)
        top = np.arange(len(w))[:, None, None] == w.argmax(0)
        out["nearest"] = lead.retrieve(t, records, m, top)
        if self.cam:
            out["paired"] = lead.offset(t, records, m, w, x)
            out["paired_sharp"] = lead.offset(t, records, m, m.weights(0.25, 6.0), x)
            out["paired_weak"] = lead.offset(t, records, m, matched, x)
            out["paired_nopose"] = lead.offset(t, records, m, m.weights(0.0), x)
            out["paired_instant"] = lead.offset(
                t, records, m, m.weights(scope="instant"), x
            )
            out["paired_uniform"] = lead.offset(
                t, records, m, m.weights(scope="uniform"), x
            )
            out["paired_half"] = 0.5 * (x + out["paired"])
            out["paired_metric"] = project_metric(t, out["paired"])
            correction = m.field(self.regret, w)
            for key, source in (
                ("regime", "switch"),
                ("latched", "latched"),
                ("menu", "varied"),
                *zip(LAWS, WITHIN, strict=True),
            ):
                ids = choices[source]
                a, b = np.indices(ids.shape)
                out["paired_" + key] = lead.restore(
                    t, out[source] + correction[a, b, ids]
                )
        else:
            for name, r in (
                ("paired", matched),
                ("paired_soft", w),
                ("paired_sharp", m.weights(0.25, 6.0)),
            ):
                inferred = lead.infer_rotation(t, records, m, r)
                base = solve(inferred, lead.BASE)[0]
                if name == "paired":
                    out["inferred"] = base
                out[name] = lead.offset(inferred, records, m, r, base)
        prefix = "cam_" if self.cam else "xy_"
        return {prefix + k: v for k, v in out.items()}, {
            "best_path_mm": np.sqrt(m.running.min(0)),
            "closest_mm": np.sqrt(m.nearest.min(0)),
            "effective": 1.0 / (w * w).sum(0),
            "choice": choices["switch"],
            "weight": w,
        }


def camera_trial(start, ends, q, delay=1):
    return Trial(start, ends, rotations(q, delay))


def memories(cal):
    return [
        lead.Memory.fit(Trial.measured(z["y"], rotations(z["turns"], 1)), z["y"])
        for z in cal
    ]
