"""Geometric alternatives for a partially occluded table-top wiring harness."""

from __future__ import annotations

import ctypes
from dataclasses import replace
from functools import lru_cache

import numpy as np

from .optical import center, chord, lines
from .sources import ROOT
from .world import checked


@lru_cache(maxsize=1)
def native():
    f = ctypes.CDLL(str(ROOT / "build/ribbon.so")).rf_ribbon
    vec = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    f.argtypes = (
        [ctypes.c_int] * 4
        + [
            vec,
            np.ctypeslib.ndpointer(np.float32, flags=("C_CONTIGUOUS", "ALIGNED")),
            vec,
            vec,
        ]
        + [ctypes.c_double] * 3
        + [vec, vec]
    )
    f.restype = ctypes.c_int
    return f


def evidence(image):
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("Expected a single monochrome frame")
    f = image.astype(np.float32)
    shade = np.clip((166.0 - f) / 120.0, 0.0, 1.0)
    result = shade.copy()
    for a in (0, 1):
        for j in (-1, 1):
            np.maximum(result, np.roll(shade, j, axis=a) - 0.10, out=result)
    return np.ascontiguousarray(result, dtype=np.float32)


def find(h, signal, positions, seeds, metres, k, beam=320, bend=0.40, trust=0.03):
    points = checked(positions, (4, 2, 2), "ends")
    pins = checked(center(points), (5, 2), "assembly and plugs")
    pins[0] = points[k, 0]
    candidate = checked(seeds[k], (16, 2), "prior")
    dest = np.empty((4, 16, 2))
    scores = np.empty(4)
    found = native()(
        signal.shape[1],
        signal.shape[0],
        k,
        beam,
        checked(h, (6, 2), "optical map"),
        signal,
        pins,
        candidate,
        float(metres[k]),
        bend,
        trust,
        dest,
        scores,
    )
    if found < 0:
        raise ValueError("Invalid search")
    return dest[:found], scores[:found]


def support(x, frame, projector):
    raw, d, _, _, _, _ = lines(frame, x, projector)
    c = np.clip((159 - raw) / 110.0, 0.0, 1.0)
    bright = raw[::8].mean(0)
    score = (c - 0.75 * (d[:, None, None] / 8.0) ** 2).max(0)
    return (score * np.clip((bright - 90) / 40, 0, 1)).mean(1)


def refine(initial, frame, prior):
    ends = initial[:, [0, -1]]
    return replace(prior, offset=initial - chord(ends)).predict(ends, frame, 0.3)


def reflect(offset, ends):
    v = ends[:, 1] - ends[:, 0]
    v = v / np.maximum(1e-9, np.linalg.norm(v, axis=1, keepdims=True))
    return 2 * v[:, None] * (offset * v[:, None]).sum(2, keepdims=True) - offset


def resample(p):
    a = np.linspace(2.1, 12.9, 48)
    k = a.astype(int)
    return p[..., k, :] * (1.0 - (a - k)[:, None]) + p[..., k + 1, :] * (a - k)[:, None]


def overlapping(a, b):
    # Soft cost when two proposals explain the same long run of pixels.
    # A crossing in a projection does not establish a contact in 3D.
    p, q = resample(a), resample(b)
    d2 = ((p[:, None, :, None] - q[None, :, None]) ** 2).sum(-1)
    return 0.5 * (
        np.exp(-d2.min(-1) / 0.000072).mean(-1)
        + np.exp(-d2.min(-2) / 0.000072).mean(-1)
    )


def configurations(ideas, scores, limit=6, penalty=0.36):
    # Keep a bounded list of genuinely different geometric explanations.
    groups = []
    for i in range(4):
        keep = []
        for j in np.argsort(-scores[:, i], kind="stable"):
            if (
                keep
                and (
                    np.linalg.norm(ideas[j, i] - ideas[keep, i], axis=-1).mean(1)
                    < 0.003
                ).any()
            ):
                continue
            keep.append(int(j))
            if len(keep) == limit:
                break
        groups.append(keep)
    matrix = np.array(np.meshgrid(*groups, indexing="ij")).reshape(4, -1).T
    seq = (
        np.array(np.meshgrid(*(np.arange(len(q)) for q in groups), indexing="ij"))
        .reshape(4, -1)
        .T
    )
    reward = scores[matrix, np.arange(4)].sum(1)
    for i in range(4):
        for j in range(i):
            conflict = overlapping(ideas[groups[i], i], ideas[groups[j], j])
            reward -= penalty * conflict[seq[:, i], seq[:, j]]
    rank = np.argsort(-reward, kind="stable")
    # Reuse the top distinct proposals for a decision about a single
    # extra XY position. No direct model of probability of occupancy.
    return matrix[rank], reward[rank]


def inspect_pose(bank, weight, x, sd=0.005):
    """Conditional mean after one measurement at one address."""
    i, j, value = x
    if i not in range(4) or j not in range(1, 15) or not 0 < sd < 0.25:
        raise ValueError("Measure one interior landmark in metres")
    v = checked(value, (2,), "one in-plane point")
    observation = bank[:, i, j]
    logw = (
        np.log(np.maximum(weight, 1.0e-250))
        - 0.5 * ((observation - v) ** 2).sum(1) / sd**2
    )
    ratio = np.exp(logw - logw.max())
    return np.einsum("s,scjd->cjd", ratio / ratio.sum(), bank)


def suggestion(bank, weight, sd=0.005):
    """Rank possible measurements by trace reduction for a Gaussian fit.

    Score the whole starting pose; every possible measured site remains
    in the risk. This is a working model, without calibration guarantees.
    """
    x = bank[:, :, 1:-1].reshape(len(bank), -1)
    center = x - weight @ x
    cov = (center.T * weight) @ center
    n = len(cov)
    cross = cov.reshape(n, -1, 2).transpose(1, 0, 2)
    var = np.stack([cov[j : j + 2, j : j + 2] for j in range(0, n, 2)])
    gain = np.trace(
        np.linalg.solve(var + np.eye(2) * sd**2, cross.transpose(0, 2, 1) @ cross),
        axis1=1,
        axis2=2,
    )
    i, j = divmod(int(np.argmax(gain)), 14)
    return i, j + 1, gain.reshape(4, 14)


def starts(prior, calibration, ends, frame, *, beam=160, penalty=0.36):
    """Reconstruct from a first image and the projected fixture positions.

    Issued hypotheses are geometric alternatives. No later image, free
    reference position or new action enters this routine.
    """
    ends = checked(ends, (4, 2, 2), "connector positions")
    mean = prior.predict(ends)
    offsets = np.stack([y[1] - chord(y[1][:, [0, -1]]) for y in calibration])
    median = chord(ends) + np.median(offsets, axis=0)
    library = [
        mean,
        median,
        *[chord(ends) + v for v in offsets],
        *[chord(ends) + reflect(v, ends) for v in offsets],
    ]
    signal = evidence(frame)
    paths = []
    sizes = []
    for i in range(4):
        x, _ = find(prior.map, signal, ends, median, prior.lengths.sum(1), i, beam=beam)
        sizes.append(len(x))
        paths.append(x)
    fallback = [not n for n in sizes]
    # Repeated entries are discarded before weighting.
    searched = np.stack(
        [
            np.stack(
                [
                    p[min(k, len(p) - 1)] if len(p) else median[i]
                    for i, p in enumerate(paths)
                ]
            )
            for k in range(4)
        ]
    )
    original = np.stack([*library, *searched])
    raw = np.stack([support(x, frame, prior.map) for x in original])
    adjusted = np.stack([refine(x, frame, prior) for x in original])
    after = np.stack([support(x, frame, prior.map) for x in adjusted])
    merit = after + 0.15 * raw
    top, values = configurations(adjusted, merit, penalty=penalty)
    keys = top[:64]
    shapes = adjusted[keys, np.arange(4)]
    weights = np.exp(35.0 * (values[: len(keys)] - values[0]))
    weights /= weights.sum()
    i, j, risk = suggestion(shapes, weights)
    lookup = np.arange(4)
    by = {
        "mean": mean,
        "median": median,
        "mean_fit": adjusted[0],
        "median_fit": adjusted[1],
        "bank": adjusted[merit[: len(library)].argmax(0), lookup],
        "pixels": searched[0],
        "pixels_fit": adjusted[len(library)],
        "independent": adjusted[merit.argmax(0), lookup],
        "joint": shapes[0],
        "average": np.einsum("s,scjd->cjd", weights, shapes),
    }
    for x in by.values():
        x[:, [0, -1]] = ends
    return by, {
        "count": sizes,
        "fallback": fallback,
        "bank": shapes,
        "weights": weights,
        "scores": values[: len(keys)],
        "choice": keys[0],
        "support": after[keys[0], lookup],
        "query": (i, j),
        "gain": risk,
    }
