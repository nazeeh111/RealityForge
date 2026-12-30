"""Additional tabletop reconstructions, separate from both registered tests.

The forecaster takes fixture readings, one opening image and a callback
for angularly narrow intensity samples. No test track enters this module.
"""

from __future__ import annotations

import hashlib

import numpy as np

from . import contrast, lead, movie, optical, recenter, ribbon, strip
from .planar import Trial, solve


def path_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").tobytes()).hexdigest()


def shift_map(coefficients, shift):
    """Project coordinates in a translated frame without moving pixels."""
    u, v = shift
    a, b, c, d, e, f = coefficients
    return np.stack(
        (
            a - b * u - c * v + d * u * v + e * u * u + f * v * v,
            b - d * v - 2 * e * u,
            c - d * u - 2 * f * v,
            d,
            e,
            f,
        )
    )


def start(pose, ends, turns):
    start = pose[None] + (optical.chord(ends[:2]) - optical.chord(ends[0]))
    start[:, :, [0, 15]] = ends[:2]
    return Trial(start, ends, turns)


def translated(paths, hub):
    """Use just one external XY reading to change the output origin."""
    p = np.asarray(hub, float)
    if p.shape != (2,) or not np.isfinite(p).all() or np.abs(p).max() > 10:
        raise ValueError("Measure the start of the hub in metres")
    delta = p - paths["joint"][0, 0, 0]
    return {k: v + delta for k, v in paths.items()}, delta


class Owner:
    def __init__(self, path, plane, ffmpeg):
        self.sequence = movie.frames(path, ffmpeg=ffmpeg)
        self.opening = next(self.sequence)
        self.plane = plane
        self.tick = 0
        self.frame = self.opening

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.sequence.close()

    def read(self, t, positions, normals):
        if t <= self.tick:
            raise ValueError("Repeated or out-of-order request")
        while self.tick < t:
            try:
                self.frame = next(self.sequence)
            except StopIteration as exc:
                raise ValueError("Truncated video") from exc
            self.tick += 1
        rows = strip.pixels(self.frame, self.plane, positions, normals)
        return strip.detect(rows)

    def finish(self, n):
        if self.tick + 1 + sum(1 for _ in self.sequence) != n:
            raise ValueError("Different motion and movie lengths")


def proposals(opening, ends, prior, archive):
    return ribbon.starts(prior, [r.y for r in archive], ends, contrast.ridges(opening))


def motion(shapes, ends, turns, archive):
    """Identical exposure evidence, different sources of response accuracy."""
    t = start(shapes["joint"], ends, turns)
    avg = start(shapes["average"], ends, turns)
    return {
        "joint": lead.predict(t, archive),
        "rod": solve(t, lead.BASE)[0],
        "average": lead.predict(avg, archive),
        "isolated": lead.predict(start(shapes["independent"], ends, turns), archive),
    }


def check_prefix(paths, ends, turns, shapes, archive):
    cut = min(34, len(ends) - 1)
    other = motion(shapes, ends[:cut], turns[:cut], archive)
    for name, x in other.items():
        np.testing.assert_allclose(x, paths[name][:cut], rtol=0, atol=1e-10)


def check_tapes(x, output, tapes):
    for key, tape in tapes.items():
        attempts = tape[:, :, 0].sum(1)
        expected = np.arange(len(x) - 3)
        count = 12 * (expected % 12 == 11) if key == "batch" else np.ones_like(expected)
        np.testing.assert_array_equal(attempts[2:-1], count)
        if attempts[-1] or attempts[:2].sum():
            raise ValueError("Reading outside causal interval")
        single = recenter.replay(x, key, tape)
        np.testing.assert_array_equal(output[key], single)
        cut = min(34, len(x) - 1)
        short = tape[:cut].copy()
        short[-1] = 0
        np.testing.assert_array_equal(
            output[key][:cut], recenter.replay(x[:cut], key, short)
        )
