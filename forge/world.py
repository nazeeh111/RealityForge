"""Observation boundary and portable interface to the C++ simulator."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np


def checked(x, shape, what):
    a = np.ascontiguousarray(x, dtype="<f8")
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Expected finite {what} of shape {shape}, received {a.shape}")
    return a


def check_tree(chains, count):
    if not isinstance(chains, (list, tuple)) or not chains or len(chains[0]) < 3:
        raise ValueError("Supply a trunk of at least three landmarks")
    seen = set()
    for j, branch in enumerate(chains):
        if (
            len(branch) < 2
            or any(type(i) is not int for i in branch)
            or len(set(branch)) != len(branch)
        ):
            raise ValueError("A branch needs distinct integer landmark indices")
        if j and (branch[0] not in seen or seen.intersection(branch[1:])):
            raise ValueError(
                "Start each branch on the existing tree, followed by new points"
            )
        seen.update(branch)
    if seen != set(range(count)) or not 3 <= count <= 96:
        raise ValueError("Cover 3–96 landmarks, numbered consecutively from zero")


def edges(chains):
    return np.asarray(
        [(a, b) for path in chains for a, b in zip(path, path[1:])], dtype=int
    )


@dataclass(frozen=True)
class Trial:
    """A predictor can see two initial frames plus imposed positions only."""

    chains: list
    dt: float
    start: np.ndarray  # (2, N, 3)
    driver: np.ndarray  # (T, N, 4), mask + xyz, zeros when free
    frame: tuple  # pair of driven nodes defining the control frame
    observed: np.ndarray | None = None  # measurement mask for both start frames

    def __post_init__(self):
        if self.driver.ndim != 3:
            raise ValueError("The driver must be a frame/landmark/command tensor")
        t, n, _ = self.driver.shape
        if not 3 <= t <= 20000 or not 0.0001 <= self.dt <= 0.1:
            raise ValueError("Expected 3–20000 frames with uniform steps of 0.1–100 ms")
        check_tree(self.chains, n)
        checked(self.start, (2, n, 3), "initial observations")
        if self.observed is None:
            object.__setattr__(self, "observed", np.ones((2, n), dtype=bool))
        if self.observed.shape != (2, n) or self.observed.dtype != bool:
            raise ValueError("Expected two boolean measurement masks")
        d = checked(self.driver, (t, n, 4), "driver")
        if len(self.frame) != 2 or any(
            type(i) is not int or not 0 <= i < n for i in self.frame
        ):
            raise ValueError("Invalid transport frame")
        if self.frame[0] == self.frame[1]:
            raise ValueError("The transport frame needs two different nodes")
        if not np.all((d[..., 0] == 0) | (d[..., 0] == 1)):
            raise ValueError("Use a binary grip mask")
        if np.any(d[d[..., 0] == 0, 1:]):
            raise ValueError("Free outcomes may not enter driver arrays")
        fixed = d[:2, :, 0].astype(bool)
        if not self.observed[fixed].all():
            raise ValueError("A prescribed grip cannot be an imputed free marker")
        if not np.allclose(d[:2, :, 1:][fixed], self.start[fixed], atol=1e-9, rtol=0):
            raise ValueError("Initial grip paths must agree with the observations")

    @classmethod
    def measured(cls, chains, grips, xyz, dt=0.01):
        xyz = np.asarray(xyz)
        if xyz.ndim != 3 or xyz.shape[-1] != 3:
            raise ValueError("Expected positions of shape [frames, landmarks, 3]")
        t, n, _ = xyz.shape
        if not (
            2 <= len(grips) < n
            and len(set(grips)) == len(grips)
            and all(type(p) is int and 0 <= p < n for p in grips)
        ):
            raise ValueError(
                "Identify at least two distinct driven points and one free point"
            )
        u = np.zeros((t, n, 4))
        u[:, grips, 0] = 1
        u[:, grips, 1:] = xyz[:, grips]
        return cls(
            chains,
            dt,
            np.array(xyz[:2], dtype=float, copy=True),
            u,
            (grips[0], grips[-1]),
        )

    @property
    def material_frame(self):
        # Use the same anatomical cue even when one end is released.
        return self.chains[0][0], self.chains[0][-1]

    @property
    def fixed(self):
        return np.flatnonzero(self.driver[0, :, 0]).tolist()

    @property
    def free(self):
        return np.where(self.driver[0, :, 0] == 0)[0]

    def to_dict(self):
        return dict(
            chains=self.chains,
            dt=self.dt,
            frame=list(self.frame),
            start=self.start.tolist(),
            driver=self.driver.tolist(),
            observed=self.observed.tolist(),
        )

    @classmethod
    def parse(cls, doc):
        return cls(
            doc["chains"],
            float(doc["dt"]),
            np.array(doc["start"], dtype=float),
            np.array(doc["driver"], dtype=float),
            tuple(doc["frame"]),
            np.asarray(doc["observed"]),
        )


@dataclass(frozen=True)
class Model:
    """Compiled normalized-mass constraints. Geometry and rates are editable."""

    mass: np.ndarray
    links: np.ndarray
    bends: np.ndarray
    # substeps, sweeps, inverse damping time, gravity, floor (off=-1000),
    # friction, bead radius, sphere radius + center, bead self-contact
    settings: tuple
    latent: np.ndarray | None = None  # two initial frames, generated midpoints only

    def to_dict(self):
        return dict(
            mass=self.mass.tolist(),
            links=self.links.tolist(),
            bends=self.bends.tolist(),
            settings=list(self.settings),
            latent=None if self.latent is None else self.latent.tolist(),
        )

    @classmethod
    def parse(cls, doc):
        return cls(
            np.array(doc["mass"], dtype=float),
            np.array(doc["links"], dtype=float),
            np.array(doc["bends"], dtype=float).reshape(-1, 8),
            tuple(doc["settings"]),
            None if doc.get("latent") is None else np.array(doc["latent"], dtype=float),
        )


@lru_cache(maxsize=1)
def library():
    path = Path(__file__).resolve().parents[1] / "build/solver.so"
    if not path.is_file():
        raise RuntimeError("Compile the simulator with make first")
    func = ctypes.CDLL(str(path)).rf_solve
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    func.argtypes = [ctypes.c_int] * 4 + [ptr] * 8
    func.restype = ctypes.c_int
    return func


def solve(model, trial, include_generated=False):
    """Never accepts a trajectory of free observations."""
    t, observed, _ = trial.driver.shape
    start, driver = trial.start, trial.driver
    n = len(model.mass)
    if model.latent is not None:
        extra = checked(model.latent, (2, n - observed, 3), "generated points")
        start = np.concatenate([start, extra], axis=1)
        driver = np.pad(driver, ((0, 0), (0, n - observed), (0, 0)))
    ne, nb = len(model.links), len(model.bends)
    cfg = checked([trial.dt, *model.settings, *trial.material_frame], (15,), "scene")
    args = [
        cfg,
        checked(start, (2, n, 3), "start"),
        checked(driver, (t, n, 4), "driver"),
        checked(model.mass, (n,), "mass"),
        checked(model.links, (ne, 5), "links"),
        checked(model.bends, (nb, 8), "bends"),
    ]
    shape, flags = np.empty((t, n, 3)), np.empty((t, n))
    code = library()(n, t, ne, nb, *args, shape, flags)
    if code:
        field = (
            "",
            "dimensions",
            "scene",
            "mass or initial pose",
            "link",
            "bend",
            "driver",
            "diverging trajectory",
        )[code]
        raise ValueError("Solver rejected " + field)
    count = n if include_generated else observed
    return shape[:, :count], flags[:, :count].astype(np.uint8)


def axes(x, frame):
    """Column basis along horizontal grip chord, left normal, gravity-up."""
    d = x[..., frame[1], :2] - x[..., frame[0], :2]
    length = np.linalg.norm(d, axis=-1, keepdims=True)
    d = np.where(length > 1e-10, d / np.maximum(length, 1e-10), [1.0, 0.0])
    b = np.zeros(d.shape[:-1] + (3, 3))
    b[..., 0, 0] = b[..., 1, 1] = d[..., 0]
    b[..., 1, 0] = d[..., 1]
    b[..., 0, 1] = -d[..., 1]
    b[..., 2, 2] = 1
    return b
