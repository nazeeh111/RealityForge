"""Video-only position readout for a fixture with a circular contrasting dot."""

from __future__ import annotations

import ctypes
from functools import lru_cache

import numpy as np

from . import optical
from .sources import ROOT


@lru_cache(maxsize=1)
def native():
    f = ctypes.CDLL(str(ROOT / "build/eye.so")).rf_eye
    img = np.ctypeslib.ndpointer(np.uint8, flags=("C_CONTIGUOUS", "ALIGNED"))
    vector = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    f.argtypes = [ctypes.c_int, ctypes.c_int, img, ctypes.c_int, vector, vector]
    f.restype = ctypes.c_int
    return f


def scan(frame, prior=None):
    if frame.ndim != 2 or frame.dtype != np.uint8:
        raise ValueError("Supply a luminance image")
    clue = (
        np.ascontiguousarray(prior, dtype=float)
        if prior is not None
        else np.empty((0, 3))
    )
    if clue.ndim != 2 or clue.shape[1] != 3:
        raise ValueError("Expected XY coordinates and search radius")
    marks = np.empty((5, 4))
    n = native()(
        frame.shape[1],
        frame.shape[0],
        np.ascontiguousarray(frame),
        len(clue),
        clue,
        marks,
    )
    if n < 0:
        raise ValueError("Invalid search window")
    return marks[:n]


def ordered(marks):
    if len(marks) != 5:
        raise ValueError("Could not find five fixtures")
    # Physical setup convention at the start. Hub at left, two remote
    # plugs in the upper row ordered left to right, then two by image row.
    hub = int(marks[:, 0].argmin())
    plugs = np.delete(marks, hub, axis=0)
    plugs = plugs[plugs[:, 1].argsort(kind="stable")]
    plugs[:2] = plugs[:2][plugs[:2, 0].argsort(kind="stable")]
    return np.vstack((marks[hub], plugs))


def unproject(pixels, m):
    """Invert a nonsingular quadratic board-to-pixel calibration locally."""
    x = (pixels - m[0]) @ np.linalg.inv(m[1:3])
    for _ in range(5):
        err = optical.design(x) @ m - pixels
        a, b = x[..., 0:1], x[..., 1:]
        jac = np.stack(
            (m[1] + b * m[3] + 2 * a * m[4], m[2] + a * m[3] + 2 * b * m[5]), axis=-1
        )
        x -= np.linalg.solve(jac, err[..., None])[..., 0]
    if not np.isfinite(x).all() or np.abs(optical.design(x) @ m - pixels).max() > 0.01:
        raise ValueError("Projection cannot be inverted")
    return x


@lru_cache(maxsize=1)
def rig_native():
    f = ctypes.CDLL(str(ROOT / "build/eye.so")).rf_board_head
    f.argtypes = native().argtypes
    f.restype = ctypes.c_int
    return f


def rig(frame, estimate):
    image = np.ascontiguousarray(frame)
    if image.ndim != 2 or image.dtype != np.uint8 or np.shape(estimate) != (5, 2):
        raise ValueError("Use five centers and a gray image")
    loc = np.ascontiguousarray(estimate, dtype=float)
    out = np.empty((5, 6))
    if rig_native()(image.shape[1], image.shape[0], image, 5, loc, out) != 5:
        raise ValueError("Invalid rig estimate")
    return out


class Tracker:
    """Instrument-only tracking. A first-frame full search and then
    a bounded window per fixture. No replay label is required to reset it.
    """

    def __init__(self, plates=True):
        self.plates = plates
        self.quality = None
        self.last = None
        self.velocity = None
        self.missing = np.zeros(5, dtype=int)

    def feed(self, image):
        if self.last is None:
            marks = ordered(scan(image))
            # The score is local contrast plus 1.25 times mean rim evidence.
            # Five plain dots without support from any plate must not pass.
            rim = (marks[:, 3] - marks[:, 2]) / 1.25
            accepted = (marks[:, 2] >= 42.0) & (rim >= 35.0)
            if not accepted.all():
                raise ValueError("No reliable fixture match in the starting image")
            xy = marks[:, :2].copy()
            self.velocity = np.zeros_like(xy)
        else:
            guess = self.last + 0.74 * self.velocity
            guess[:, 0] = guess[:, 0].clip(0, image.shape[1] - 1)
            guess[:, 1] = guess[:, 1].clip(0, image.shape[0] - 1)
            if self.plates:
                marks = rig(image, guess)
                accepted = marks[:, 5] > 0.0
                xy = marks[:, :2]
                self.quality = marks[:, 2:].copy()
            else:
                radius = np.minimum(42.0, 22.0 + 5.0 * self.missing)
                marks = scan(image, np.column_stack([guess, radius]))
                accepted = (marks[:, 2] > 46.0) & (marks[:, 3] > 30.0)
                xy = np.where(accepted[:, None], marks[:, :2], guess)
            self.velocity = np.where(
                accepted[:, None],
                0.12 * self.velocity + 0.88 * (xy - self.last),
                0.4 * self.velocity,
            )
        self.missing = np.where(accepted, 0, self.missing + 1)
        self.last = xy
        return xy, marks[:, 2], accepted


def turn_tape(regions, origins, pixels):
    # Identity projection in local pixels through an exact optical design.
    coord = np.zeros((6, 2))
    coord[1:3] = np.eye(2)
    return optical.angles(pixels, regions, origins, coord, diagnostics=True)


def tape(movie, plates=True):
    """The raw images are dropped once the turns and positions are obtained."""
    tracker = Tracker(plates)
    windows = []
    origins = []
    xyz = []
    quality = []
    good = []
    first = None
    for i, frame in enumerate(movie):
        if frame.shape != (1000, 1330) or frame.dtype != np.uint8:
            raise ValueError("This rig profile uses 1330 x 1000 luminance")
        if i == 0:
            first = frame.copy()
        pix, confidence, valid = tracker.feed(frame)
        window_center = (pix - [45.0, 994.0]) / [1010.0, -570.0]
        regions, origin = optical.patch(frame, window_center)
        windows.append(regions)
        origins.append(origin)
        xyz.append(pix)
        quality.append(confidence)
        good.append(valid)
    if len(xyz) < 3:
        raise ValueError("Need a video with three or more frames")
    pixels = np.stack(xyz)
    turns, contrast, _ = turn_tape(np.stack(windows), np.stack(origins), pixels)
    return {
        "frame": first,
        "uv": pixels,
        "confidence": np.stack(quality),
        "observed": np.stack(good),
        "turns": turns,
        "contrast": contrast,
    }


@lru_cache(maxsize=1)
def pair_native():
    f = ctypes.CDLL(str(ROOT / "build/eye.so")).rf_pair
    byt = np.ctypeslib.ndpointer(np.uint8, flags=("C_CONTIGUOUS", "ALIGNED"))
    src = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    queue = np.ctypeslib.ndpointer(np.uint32, flags=("C_CONTIGUOUS", "ALIGNED"))
    f.argtypes = [ctypes.c_int, ctypes.c_int, byt, src, ctypes.c_int, src, queue, byt]
    f.restype = ctypes.c_int
    return f


def pair(frame, guess=None):
    """Measure red and blue end tags in a local RGBA capture."""
    if (
        frame.ndim != 3
        or frame.shape[2] != 4
        or frame.dtype != np.uint8
        or max(frame.shape[:2]) > 1920
    ):
        raise ValueError("Expected RGBA pixels up to 1920 per dimension")
    h, w = frame.shape[:2]
    pos = (
        np.zeros((2, 2)) if guess is None else np.ascontiguousarray(guess, dtype=float)
    )
    if pos.shape != (2, 2):
        raise ValueError("Need two tag positions")
    out = np.empty((2, 5))
    code = pair_native()(
        w,
        h,
        np.ascontiguousarray(frame),
        pos,
        int(guess is not None),
        out,
        np.empty(w * h, dtype=np.uint32),
        np.empty(w * h, dtype=np.uint8),
    )
    if code == 1:
        raise ValueError("Invalid camera")
    return out, code
