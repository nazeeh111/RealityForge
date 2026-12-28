"""Infer a set of rest constraints from two poses without using a target motion.

The first loading hypothesis assigns the apparent curvature to the material.
The second assigns just enough additional preload to support gravity at pose 1.
All reactions and the segment immediately inside a grasp are hypotheses.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .engine import stationary, transport
from .geometry import Law, compile_model, reconstruct
from .projection import project
from .world import Model, Trial, axes, solve


def load_map(model: Model, trial: Trial):
    """Columns map positive spring extension times stiffness to nodal force.

    A length connector contributes +n at its first end and -n at its last.
    A vector bend contributes its negative shape gradient, one column per axis.
    The reference direction is frozen at the second starting pose.
    """
    pose = trial.start[1]
    if (
        model.latent is not None
        or len(pose) != len(model.mass)
        or np.any(model.links[:, 4] == 1)
    ):
        raise ValueError("Balance requires visible nodes and bilateral links")
    dim = len(model.links) + 3 * len(model.bends)
    b = np.zeros((len(pose), 3, dim))
    k = np.empty(dim)
    for j, (l, r, _, rate, _) in enumerate(model.links):
        l, r = int(l), int(r)
        d = pose[r] - pose[l]
        if np.linalg.norm(d) < 1e-6:
            raise ValueError("Degenerate link direction")
        b[l, :, j] = d / np.linalg.norm(d)
        b[r, :, j] = -b[l, :, j]
        k[j] = rate
    for j, (l, m, r, u, rate, *_) in enumerate(model.bends):
        v = len(model.links) + 3 * j
        for i, c in zip((int(l), int(m), int(r)), (1.0 - u, -1.0, u)):
            b[i, :, v : v + 3] = c * np.eye(3)
        k[v : v + 3] = rate
    return b[trial.free].reshape(-1, dim), k


def equilibrate(model: Model, trial: Trial):
    """Find the least complementary energy preload that balances node weights.

    The force balance applies to the continuous spring approximation at rest.
    Finite XPBD sweeps, nonzero initial velocity and model error can cause drift.
    """
    b, k = load_map(model, trial)
    pose = trial.start[1]
    g = np.zeros((len(trial.free), 3))
    g[:, 2] = -model.settings[3] * model.mass[trial.free]
    g = g.ravel()
    c = (b * k) @ b.T
    multipliers = np.linalg.solve(c, g)
    # Force = -K B^T multiplier. Rest = observed constraint - force / K.
    offset = b.T @ multipliers
    defect = b @ (k * offset) - g
    if not np.isfinite(offset).all() or np.linalg.norm(defect) > 1.0e-6 * max(
        1.0, np.linalg.norm(g)
    ):
        raise ValueError("Unresolved gravity balance")
    a = model.links.copy()
    for i, (l, r, *_) in enumerate(a):
        a[i, 2] = np.linalg.norm(pose[int(r)] - pose[int(l)]) + offset[i]
    if np.min(a[:, 2]) <= 1.0e-6:
        raise ValueError("Infeasible prestress length")
    bends = model.bends.copy()
    rot = axes(pose, trial.material_frame)
    for j, (l, m, r, u, *_) in enumerate(bends):
        h = len(a) + 3 * j
        p = pose[int(m)] - (1 - u) * pose[int(l)] - u * pose[int(r)]
        bends[j, 5:] = (p + offset[h : h + 3]) @ rot
    return replace(model, links=a, bends=bends)


def hold(t):
    """A counterfactual reset to the second configuration with zero velocity."""
    d = np.repeat(t.driver[1:2], len(t.driver), axis=0)
    return replace(t, driver=d, start=np.repeat(t.start[1:2], 2, axis=0))


def grip_hypothesis(t, clamp):
    """Optional latent tangent, generated from the first measured offset.

    Marker IDs next to an endpoint are *still scored* under the original trial.
    There is never an extra measurement in this hypothesis.
    """
    if not clamp:
        return t
    d = t.driver.copy()
    path = t.chains[0]
    for i, j in [(path[0], path[1]), (path[-1], path[-2])]:
        d[:, j, 0] = 1
        d[:2, j, 1:] = t.start[:, j]
        d[2:, j, 1:] = d[2:, i, 1:] + (t.start[1, j] - t.start[1, i])
    return replace(t, driver=d)


def shape(t, *, mechanics=True):
    if (
        len(t.chains) != 1
        or t.chains[0] != list(range(len(t.start[1])))
        or len(t.start[1]) < 5
    ):
        raise ValueError("Use an ordered unbranched chain of at least five landmarks")
    if t.fixed != [0, len(t.start[1]) - 1] or not np.all(
        t.driver[:, :, 0] == t.driver[0, :, 0]
    ):
        raise ValueError("Expected only two endpoints imposed throughout")
    geometry = reconstruct(t.chains, t.material_frame, [t.start]) if mechanics else None
    p = t.start[1]
    lengths = np.linalg.norm(np.diff(p, axis=0), axis=1)
    if np.min(lengths) < 1.0e-5:
        raise ValueError("Unsupported edge in the second pose")
    s = np.r_[0.0, np.cumsum(lengths)]
    u = s / s[-1]
    grip = t.driver[:, [0, -1], 1:]
    chord = grip[:, 0:1] * (1 - u[None, :, None]) + grip[:, 1:2] * u[None, :, None]
    rotation = axes(grip, (0, 1))
    yaw = rotation[1] @ rotation.transpose(0, 2, 1)
    # Move the measured residual in the yaw frame while exactly fitting the chord.
    affine = chord + (p - chord[1]) @ yaw
    affine[:2] = t.start
    affine[:, [0, -1]] = grip
    return geometry, lengths, u, grip, chord, yaw, affine


def catenary(t, arc, grip, chord):
    """Static inextensible uniform hanging chain, sampled by arc length.

    Taut and over-extended cases use a straight segment. Camera coordinates
    must have been put into the gravity-aligned basis before this call.
    """
    length = arc.sum()
    dist = np.r_[0.0, np.cumsum(arc)]
    delta = grip[:, 1] - grip[:, 0]
    h = np.linalg.norm(delta[:, :2], axis=1)
    v = delta[:, 2]
    valid = (np.linalg.norm(delta, axis=1) < length - 1e-7) & (h > 1.0e-6)
    out = chord.copy()
    z0, z1 = grip[valid, 0], grip[valid, 1]
    h, v = h[valid, None], v[valid, None]
    ratio = np.sqrt(length**2 - v**2) / h
    lo, hi = np.zeros_like(ratio), np.full_like(ratio, 36.0)
    for _ in range(48):
        q = (lo + hi) * 0.5
        small = np.sinh(q) / q < ratio
        lo = np.where(small, q, lo)
        hi = np.where(small, hi, q)
    q = 0.5 * (lo + hi)
    scale = h / (2 * q)
    origin = np.arctanh(v / length) - q
    x = np.arcsinh(dist / scale + np.sinh(origin))
    horizontal = (x - origin) * scale
    out[valid, :, :2] = (
        z0[:, None, :2]
        + horizontal[:, :, None] * ((z1[:, :2] - z0[:, :2]) / h)[:, None]
    )
    out[valid, :, 2] = z0[:, None, 2] + scale * (np.cosh(x) - np.cosh(origin))
    out[:2] = t.start
    out[:, [0, -1]] = grip
    return out


def member(geometry, t, family, bend, clamp=False, substeps=8, sweeps=24):
    """Compile a physical member including any synthetic grip assumptions."""
    if family not in ("straight", "memory", "balance"):
        raise ValueError("Unknown member family")
    q = grip_hypothesis(t, clamp)
    law = Law(
        geometry="pose",
        material="straight" if family == "straight" else "set",
        memory=1.0,
        stretch=3.0e6,
        bend=bend,
        drag=2.4,
    )
    m = compile_model(geometry, law, q, substeps=substeps, sweeps=sweeps)
    if family == "balance":
        m = equilibrate(m, q)
    return m, q


def single(geometry, t, family, bend, clamp=False):
    m, q = member(geometry, t, family, bend, clamp)
    return solve(m, q)[0], solve(m, hold(q))[0]


def prescribed(t, x):
    y = x.copy()
    y[:2] = t.start
    y[:, [0, -1]] = t.driver[:, [0, -1], 1:]
    return y


def simple(t, fields):
    """Independent kinematic predictions, also used in analytic unit tests."""
    _, lengths, _, grip, chord, _, affine = fields
    return {
        "stationary": stationary(t),
        "rigid": transport(t),
        "slide": prescribed(t, chord + (t.start[1] - chord[1])),
        "affine": affine,
        "projected": project(affine, t, lengths),
        "catenary": catenary(t, lengths, grip, chord),
    }
