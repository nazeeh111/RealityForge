"""Local image measurements of a four-lead planar harness.

The socket readout sees only known endpoint positions and small instrument
patches. Reconstruction uses only the first image, first-pose
endpoint tracks and a fitted calibration set. Units are metres and radians.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# A starting estimate of the bench projection. Refine only on calibration.
SEED = np.array(
    [[10.0, 1030.0], [1060.0, 2.0], [11.0, -596.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
)
SCALE = np.array([1.056, -0.6])
REGION = np.array([105, 58])


def center(ends):
    """Use the first cable's common socket and the four individual plugs."""
    return np.concatenate((ends[..., :1, 0, :], ends[..., :, 1, :]), axis=-2)


def design(v):
    x, y = np.moveaxis(v, -1, 0)
    return np.stack((np.ones_like(x), x, y, x * y, x * x, y * y), axis=-1)


def patch(image, positions):
    """Retain a bounded area about each of the five known fixtures."""
    origin = np.rint(positions * [1010.0, -570.0] + [45.0, 994.0]).astype(int)
    a, b = REGION
    dx = np.arange(-a, a + 1)[None, :]
    dy = np.arange(-b, b + 1)[:, None]
    return np.stack(
        [
            image[
                (j + dy).clip(0, image.shape[0] - 1),
                (i + dx).clip(0, image.shape[1] - 1),
            ]
            for i, j in origin
        ]
    ), origin


def sample(images, coords):
    x = np.rint(coords[..., 0]).astype(int).clip(0, images.shape[2] - 1)
    y = np.rint(coords[..., 1]).astype(int).clip(0, images.shape[1] - 1)
    ix = np.arange(len(images)).reshape((len(images),) + (1,) * (x.ndim - 1))
    return images[ix, y, x].astype(np.float32)


def locate(images, start, radius):
    """Translation search for a small dark center inside a bright annulus."""
    phi = np.arange(12) * np.pi / 6
    ring = (np.stack([np.cos(phi), np.sin(phi)], axis=-1) * SCALE)[None, None]

    def choose(candidate):
        points = candidate[:, :, None]
        score = sample(images, points + ring * 9.0).mean(2) - sample(
            images, points + ring * 3.8
        ).mean(2)
        score -= 0.8 * np.linalg.norm(
            (candidate - start[:, None]) * [1.0, 1.65], axis=-1
        )
        return candidate[np.arange(len(start)), score.argmax(1)], score.max(1)

    coarse = np.stack(
        np.meshgrid(
            np.arange(-radius, radius + 1, 2),
            np.arange(-radius * 0.6, radius * 0.6 + 1, 1.5),
        ),
        axis=-1,
    )
    found, _ = choose(start[:, None] + coarse.reshape(1, -1, 2))
    fine = np.stack(np.meshgrid(np.arange(-2, 3), np.arange(-2, 3) * 0.75), axis=-1)
    return choose(found[:, None] + fine.reshape(1, -1, 2))


def calibrate_marker(windows):
    """Quadratic board-to-pixel map from calibration fixture centers only."""
    x, z, origin = (np.vstack(col) for col in zip(*windows, strict=True))
    f = design(x.reshape(-1, 2))
    origin = origin.reshape(-1, 2)
    z = z.reshape(-1, *z.shape[-2:])
    h = SEED.copy()
    for radius in (14, 6, 6, 6):
        loc, quality = locate(z, f @ h - origin + REGION, radius)
        good = quality > 62.0
        if good.sum() < 10 or np.linalg.matrix_rank(f[good]) != 6:
            raise ValueError("Insufficient independent optical calibration points")
        h = np.linalg.lstsq(f[good], (loc + origin - REGION)[good], rcond=None)[0]
    return h


def polar(images, xy, samples=128):
    v = np.arange(samples) * 2 * np.pi / samples
    rays = np.stack([np.cos(v), np.sin(v)], axis=-1) * SCALE
    radii = np.arange(8.0, 27.0, 2.0)
    sig = sample(images, xy[:, None, None, :] + radii[None, :, None, None] * rays)
    # Use double precision for the parabolic peak fit near zero.
    sig = sig.astype(np.float64)
    return np.fft.rfft(sig - sig.mean(axis=-1, keepdims=True), axis=-1)


def angles(x, images, origin, h, *, diagnostics=False):
    """Correlate each fixture texture with its own sample-1 texture.

    The translation estimator uses the known endpoint at that tick.
    Only the local spectrum, previous turn, and reference are retained.
    """
    frames = len(x)
    if (
        images.shape[:2] != (frames, 5)
        or x.shape != (frames, 5, 2)
        or origin.shape != x.shape
        or frames < 2
    ):
        raise ValueError("Expected five fixture patches per step")
    approx = design(x.reshape(-1, 2)) @ h - origin.reshape(-1, 2) + REGION
    crops = images.reshape(-1, *images.shape[-2:])
    centers, contrast = locate(crops, approx, 5)
    z = polar(crops, centers).reshape(frames, 5, -1, 65)
    auto = np.fft.irfft((z * z.conj()).sum(2), axis=-1)[:, :, 0]
    mag = np.sqrt(np.maximum(auto, 1.0e-12))
    corr = (
        np.fft.irfft((z * z[1:2].conj()).sum(2), axis=-1) / (mag * mag[1])[:, :, None]
    )
    angle_grid = np.arange(128) * np.pi / 64
    turns = np.zeros((frames, 5))
    quality = contrast.reshape(frames, 5)
    rejects = np.zeros((frames, 5), bool)
    low = np.zeros_like(rejects)
    clips = np.zeros_like(rejects)
    for j in range(2, frames):
        diff = (angle_grid - turns[j - 1, :, None] + np.pi) % (2 * np.pi) - np.pi
        # Penalize implausible changes in a single 250 ms interval.
        weight = corr[j] - 0.08 * np.minimum(diff * diff / 0.25, 5.0)
        coord = weight.argmax(1)
        mid = weight[np.arange(5), coord]
        left = weight[np.arange(5), (coord - 1) % 128]
        right = weight[np.arange(5), (coord + 1) % 128]
        delta = np.clip(
            0.5 * (right - left) / np.maximum(1.0e-8, 2 * mid - left - right), -0.5, 0.5
        )
        move = diff[np.arange(5), coord] + delta * np.pi / 64
        low[j] = mid <= 0.3
        rejects[j] = (quality[j] < 40) | (quality[1] < 40) | low[j]
        clips[j] = ~rejects[j] & (np.abs(move) > 0.32)
        turns[j] = turns[j - 1] + np.where(
            ~rejects[j],
            np.clip(move, -0.32, 0.32),
            0.0,
        )
    if diagnostics:
        summary = []
        for f in range(5):
            updates = np.flatnonzero(~rejects[:, f])
            longest = int(np.diff(np.r_[updates, frames]).max() - 1)
            summary.append(
                {
                    "fixture": f,
                    "reference_bad": int(quality[1, f] < 40.0),
                    "low_contrast": int((quality[2:, f] < 40.0).sum()),
                    "low_correlation": int(low[:, f].sum()),
                    "rejected": int(rejects[:, f].sum()),
                    "max_hold": longest,
                    "clipped": int(clips[:, f].sum()),
                }
            )
        return turns, quality, summary
    return turns, quality


def rotations(q, delay=0):
    if delay < 0 or int(delay) != delay or q.shape != (len(q), 5):
        raise ValueError("Expected five synchronized turns")
    a = q[np.maximum(0, np.arange(len(q)) - delay)]
    return np.stack([np.repeat(a[:, :1], 4, axis=1), a[:, 1:]], axis=-1)


def samples(x):
    # Interpolate inside segments, away from the silhouettes of the movers.
    i = np.arange(22, 129) * 0.1
    k = np.floor(i).astype(int)
    w = (i - k)[None, :, None]
    p = (1 - w) * x[:, k] + w * x[:, k + 1]
    d = x[:, k + 1] - x[:, k]
    normals = np.stack([-d[:, :, 1], d[:, :, 0]], axis=-1) / np.maximum(
        1.0e-8, np.linalg.norm(d, axis=2, keepdims=True)
    )
    return p, normals, k, w


def lines(image, x, h):
    p, t, k, w = samples(x)
    offsets = np.arange(-32.0, 33.0)
    uv = design(p) @ h
    coords = uv[None] + t[None] * offsets[:, None, None, None] * SCALE
    i, j = np.moveaxis(np.rint(coords).astype(int), -1, 0)
    intensity = image[j.clip(0, image.shape[0] - 1), i.clip(0, image.shape[1] - 1)]
    return intensity.astype(float), offsets, p, t, k, w


def calibrate_curve(h, pairs):
    """Fit a separate image map because the cable lies below the tags."""
    m = h.copy()
    for width in (19.0, 17.0, 15.0, 13.0, 11.0, 9.0):
        rows, targets = [], []
        for x, image in pairs:
            gray, offset, p, t, _, _ = lines(image, x, m)
            raw = (
                np.clip(158.0 - gray, 0, 120)
                - 80 * (offset[:, None, None] / width) ** 2
            )
            use = (raw.max(0) > 45) & (gray[::8].mean(0) > 100)
            a = design(p)[..., None] * (t / SCALE)[..., None, :]
            rows.append(a[use].reshape(-1, 12))
            targets.append(offset[raw.argmax(0)][use])
        z = np.vstack(rows)
        if len(z) < 100 or np.linalg.matrix_rank(z) < 12:
            raise ValueError("Insufficient visible cable calibration")
        m += np.linalg.lstsq(z, np.hstack(targets), rcond=None)[0].reshape(6, 2)
    return m


def basis(y):
    d = np.diff(y, axis=-2)
    return np.stack([d[..., 0], d[..., 1]], axis=-1) / np.maximum(
        1e-9, np.linalg.norm(d, axis=-1, keepdims=True)
    )


def chord(ends):
    f = np.linspace(0.0, 1.0, 16)[:, None]
    return (1 - f) * ends[..., :1, :] + f * ends[..., 1:, :]


@dataclass
class Starts:
    offset: np.ndarray
    lengths: np.ndarray
    map: np.ndarray

    @classmethod
    def fit(cls, starts, map_xy):
        x = np.vstack(starts)
        gaps = x - chord(x[:, :, [0, -1]])
        return cls(
            np.mean(gaps, axis=0),
            np.mean(np.linalg.norm(np.diff(x, axis=2), axis=3), axis=0),
            map_xy,
        )

    def predict(self, ends, image=None, regularization=1.0):
        x = chord(ends) + self.offset
        x[:, [0, -1]] = ends
        if image is None:
            return x
        eye = np.eye(16)[:, 1:15]
        d = np.diff(eye, axis=0)
        b = np.kron(np.diff(d, axis=0), np.eye(2))
        start = x.copy()
        for width in (24.0, 16.0, 10.0, 6.0):
            gray, offset, _, t, k, w = lines(image, x, self.map)
            # Independent dark-ray proposals. Penalize a jump to a nearby
            # wire. Regions uniformly dark under a mover carry little weight.
            response = (
                np.clip(158.0 - gray, 0.0, 120.0)
                - 65 * (offset[:, None, None] / width) ** 2
            )
            shift = offset[response.argmax(0)]
            weight = np.clip((response.max(0) - 20) / 90.0, 0.0, 1.0) * (
                gray[::8].mean(0) > 100.0
            )
            jac = ((1 - w) * eye[k] + w * eye[k + 1])[0]
            h = (jac[None, :, :, None] * t[:, :, None, :]).reshape(4, len(k), 28)
            rows = (d[None, :, :, None] * basis(x)[:, :, None, :]).reshape(4, 15, 28)
            dl = 1000 * (self.lengths - np.linalg.norm(np.diff(x, axis=1), axis=-1))
            reg = regularization * (0.08 * np.eye(28) + 1.2 * b.T @ b)
            off = 1000 * (start - x)[:, 1:-1].reshape(4, 28, 1)
            ht = h.transpose(0, 2, 1) * weight[:, None, :]
            rt = rows.transpose(0, 2, 1)
            mat = reg + ht @ h + 24 * rt @ rows
            rhs = reg @ off + ht @ shift[:, :, None] + 24 * rt @ dl[:, :, None]
            x[:, 1:-1] += 0.001 * np.linalg.solve(mat, rhs).reshape(4, 14, 2)
        return x
