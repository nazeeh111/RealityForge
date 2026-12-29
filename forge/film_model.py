"""Fit a small portfolio to a few earlier images and imposed grip paths."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import eye, lead, optical, ribbon, thread
from .planar import Trial, solve

EXPOSURES = (3, 6, 9, 12, 15)
FAMILIES = ("viscous", "slide", "slider")


def menu(family, stretch=25.0):
    if family not in FAMILIES:
        raise ValueError("Unknown dissipation law")
    return [
        replace(
            lead.BASE,
            law=family,
            stretch=stretch,
            hub=k,
            plug=k,
            drag=d if family == "viscous" else d * 0.1,
            memory=m,
            rounding=0.13 if family == "slider" else 0.04,
        )
        for k in (0.2, 20.0)
        for d in (0.02, 0.2)
        for m in (1.0, 0.25)
    ]


def launch(pose, endpoints, turns):
    chord = optical.chord(endpoints[:2])
    initial = pose[None] + (chord - chord[0])
    initial[:, :, [0, -1]] = endpoints[:2]
    return Trial(initial, endpoints, optical.rotations(turns, 1))


def commands(tape, h):
    sockets = eye.unproject(tape["uv"], h)
    return np.stack((np.repeat(sockets[:, :1], 4, axis=1), sockets[:, 1:]), axis=2)


def geodesic(frame, ends, pins, map_xy):
    v = optical.design(optical.center(ends)) @ map_xy
    shapes = []
    for i in range(4):
        path, _ = thread.trace(
            frame,
            v[[0, i + 1]],
            aspect=1.75,
            level=164.0,
            pins=pins,
            cover=84.0,
            bending=0.23,
        )
        shapes.append(eye.unproject(path, map_xy))
    a = np.stack(shapes)
    a[:, [0, -1]] = ends
    return a


def routes(tape, frame, marker, prior, records):
    ends = commands(tape, marker)
    by, notes = ribbon.starts(prior, [p.y for p in records], ends[0], frame)
    try:
        plain = geodesic(frame, ends[0], tape["uv"][0], prior.map)
    except ValueError as error:
        # A path search may fail when the two endpoints occupy one cell.
        if not str(error).endswith("coordinates and camera (5)"):
            raise
        by["geodesic"] = by["guided"] = None
    else:
        by["geodesic"] = plain
        by["guided"] = ribbon.refine(plain, frame, prior)
    return ends, by, notes


def evidence(paths, images, projector, indices=EXPOSURES):
    """Capped distance to a dark, nearby stroke. Never an identity claim."""
    positions = np.linspace(2.25, 12.75, 33)
    keys = positions.astype(int)
    a = (positions - keys)[None, None, :, None]
    rays = np.arange(-28.0, 29.0, 2.0)
    total = np.zeros(paths.shape[:1] + paths.shape[2:3])
    for i in indices:
        p = paths[:, i]
        available = np.isfinite(p).all(axis=(2, 3))
        p = np.where(available[..., None, None], p, 0.0)
        d = p[:, :, keys + 1] - p[:, :, keys]
        mid = p[:, :, keys] + a * d
        n = np.stack([-d[..., 1], d[..., 0]], axis=-1)
        n /= np.maximum(1.0e-9, np.linalg.norm(n, axis=-1, keepdims=True))
        uv = np.rint(
            optical.design(
                mid[:, :, :, None] + n[:, :, :, None] * (rays[:, None] * 0.001)
            )
            @ projector
        ).astype(int)
        u, v = uv[..., 0], uv[..., 1]
        gray = images[i][v.clip(0, 999), u.clip(0, 1329)].astype(float)
        interior = ((u >= 0) & (v >= 0) & (u < 1330) & (v < 1000)).all(-1)
        # Allow faint leads on the illuminated backing. The per-sample
        # penalty is clipped so dark clutter is less attractive.
        contrast = np.maximum(
            0.0, np.minimum(110.0, gray.mean(-1, keepdims=True) - gray)
        )
        cost = np.abs(rays) + np.maximum(0.0, 50.0 - contrast) * 0.27
        total += np.where(
            interior & available[..., None], np.minimum(14.0, cost.min(-1)), 14.0
        ).mean(-1)
    return total / len(indices)


def blend(x, weight):
    return np.einsum("mc,mtcjd->tcjd", weight, x)


def weights(loss, temperature=0.75):
    p = np.exp(-(loss - loss.min(0)) / temperature)
    return p / p.sum(0, keepdims=True)


def guarded(t, predict):
    """Numerical/degenerate model failures count. Broken contracts still stop."""
    try:
        return predict()
    except ValueError as error:
        if str(error) not in {f"Rejected planar problem ({k})" for k in (0, 5, 7)}:
            raise
        # Preserve the proposed pose and fixed drivers for separate diagnostics.
        y = np.full((len(t.ends), 4, 16, 2), np.nan)
        y[:2] = t.start
        y[:, :, [0, -1]] = t.ends
        return y


def portfolio(t):
    # The first 24 are the mixed menu. Each 24-state fixed comparator
    # shares its eight matching candidates, varying stretch at two more levels.
    methods = [
        cfg for k in (25.0, 8.0, 200.0) for law in FAMILIES for cfg in menu(law, k)
    ]
    return np.stack([guarded(t, lambda q=q: solve(t, q)[0]) for q in methods])


def probe(prior, w, tick=16):
    """One additional transverse coordinate. Choose before the response."""
    from .strip import ADDRESSES, aim

    c, j = np.asarray(ADDRESSES).T
    b = blend(prior, w)[tick]
    p, n = aim(b)
    value = ((prior[:, tick, c, j] - p) * n).sum(-1) * 1000.0
    delta = (prior[:, tick, :, 1:-1] - b[:, 1:-1]) * 1000.0
    cross = np.einsum("mi,mi,mijd->ijd", w[:, c], value, delta[:, c])
    den = np.einsum("mi,mi->i", w[:, c], value**2) + 4.0**2
    value_of = (cross * cross).sum((1, 2)) / den
    return int(value_of.argmax()), value, p, n, value_of


def update(w, vals, k, z):
    from .strip import ADDRESSES

    if z is None or not np.isfinite(z):
        return w
    c, _ = ADDRESSES[k]
    q = w.copy()
    log = np.log(np.maximum(1.0e-240, q[:, c])) - 0.5 * ((z - vals[:, k]) / 4.0) ** 2
    gain = np.exp(log - log.max())
    q[:, c] = gain / gain.sum()
    return q


def calibrate(t, projector, exposures, query_image):
    """Fit through 15. Read one scalar at 16. Issue from 17 onward."""
    from .strip import detect, pixels

    if set(exposures) != set(EXPOSURES):
        raise ValueError("Use the five opening images alone")
    bank = portfolio(t)
    # A late numerical failure must never modify an early fit or discard
    # a candidate retrospectively. Score invalid blends as failures.
    loss = evidence(bank, exposures, projector)
    x = bank[:24]
    w = weights(loss[:24])
    prior = x.mean(0)
    out = {"prior": prior, "weighted": blend(x, w)}
    for j, family in enumerate(FAMILIES):
        small = np.arange(8) + 8 * j
        group = np.concatenate([small + 24 * m for m in range(3)])
        for name, ids in ((family, small), ("equal_" + family, group)):
            out[name] = blend(bank[ids], weights(loss[ids]))
    replies = []
    if np.isfinite(x[:, 16]).all():
        active, vals, p, n, gain = probe(x, w)
        for name, k in (("active", active), ("fixed", 4)):
            ray = pixels(query_image, projector, p[[k]], n[[k]])
            value = detect(ray)[0]
            out[name] = blend(x, update(w, vals, k, value))
            replies.append(
                {
                    "site": k,
                    "returned": int(np.isfinite(value)),
                    "expected_mm2": float(gain[k]),
                }
            )
    else:
        for name in ("active", "fixed"):
            out[name] = np.full_like(prior, np.nan)
            replies.append({"site": -1, "returned": 0, "expected_mm2": 0.0})
    # No fitting ever rewrites the opening history. The shared uniform
    # forecast through 16 also defines the edge-length denominator.
    for y in out.values():
        y[:17] = prior[:17]
    return out, {
        "probes": replies,
        "effective": float(np.mean(1.0 / (w * w).sum(0))),
        "primary": np.argmax(w, axis=0).tolist(),
    }
