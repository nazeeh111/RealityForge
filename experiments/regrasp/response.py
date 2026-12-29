"""Controls on the same graph, initialized from the same loaded shape."""

from dataclasses import replace
from itertools import combinations

import numpy as np

from forge.equilibrium import solve
from forge.world import Trial


def local_maps(t, eps=0.0001, solver=solve):
    """Linearize the *whole* loaded map at the initial driver.

    One central finite-difference stencil suffices for a clip. Translation
    cancels analytically. Only relative movements of the end pair enter.
    This control has the same starting geometry and rule for branch rotation.
    """
    a, b, c = t.fixed
    p = t.start[1]
    path = t.driver[:, [a, b, c], 1:] - p[[a, b, c]]
    z = (path[:, 1:] - path[:, :1]).reshape(len(path), 6)
    pairs = list(combinations(range(6), 2))
    h = eps * np.eye(6)
    # Reuse single-axis samples for the diagonal and first derivatives.
    stencil = [*h, *-h]
    for j, k in pairs:
        stencil.extend((h[j] + h[k], h[j] - h[k], -h[j] + h[k], -h[j] - h[k]))
    d = np.repeat(t.driver[1:2], len(stencil) + 2, axis=0)
    d[:2] = t.driver[:2]
    d[2:, [b, c], 1:] += np.array(stencil).reshape(-1, 2, 3)
    x = solver(replace(t, driver=d))[0][2:]
    first = (x[:6] - x[6:12]) / (2 * eps)
    diag = (x[:6] + x[6:12] - 2 * p) / (eps**2)
    mixed = (x[12::4] - x[13::4] - x[14::4] + x[15::4]) / (4 * eps**2)
    linear = p + path[:, :1] + np.einsum("ti,inj->tnj", z, first)
    cross = np.column_stack([z[:, j] * z[:, k] for j, k in pairs])
    quadratic = (
        linear
        + np.einsum("ti,inj->tnj", 0.5 * z**2, diag)
        + np.einsum("ti,inj->tnj", cross, mixed)
    )
    for x in (linear, quadratic):
        x[:2] = t.start
        x[:, t.fixed] = t.driver[:, t.fixed, 1:]
    return {"jacobian": linear, "quadratic": quadratic}


def state(t, x):
    """Features vanish if the object is held motionless after initialization."""
    # Express the deformation history in the laboratory frame. Subtract the
    # translation of the middle pin to avoid penalizing uniform translations
    # in the quasi-static feature. Dynamic terms can involve translation.
    control = t.driver[:, t.fixed, 1:]
    z = x - t.start[1] - (control[:, 0:1] - control[1, 0:1])
    fields = [z]
    for lag in (2, 5, 12, 30, 60):
        fields.append(x - x[np.maximum(0, np.arange(len(x)) - lag)])
    return np.concatenate(fields, axis=1).reshape(len(x), -1)


def residual_fit(ts, ys, grips):
    # Use only end-grasp calibration. The new attachment is a *proxy*
    # observation then. Its actual interaction forces are unknown.
    pairs = []
    for t, y in zip(ts, ys, strict=True):
        u = Trial.measured(t.chains, grips, y, t.dt)
        x = solve(u)[0]
        pairs.append((state(u, x)[2::3], (y - x)[2::3]))
    a, b = (np.vstack(col) for col in zip(*pairs, strict=True))
    scale = np.maximum(0.005, a.std(0))
    a = a / scale
    gram = a.T @ a
    rhs = a.T @ b.reshape(len(b), -1)
    return scale, np.linalg.solve(gram + np.eye(len(gram)) * len(a) * 10.0, rhs)


def corrected(t, x, coefficients):
    scale, w = coefficients
    pred = x + (np.clip(state(t, x) / scale, -5.0, 5.0) @ w).reshape(x.shape)
    pred[:2] = t.start
    pred[:, t.fixed] = t.driver[:, t.fixed, 1:]
    return pred
