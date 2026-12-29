"""Quasi-static increments from an observed, loaded cable configuration.

Only a trunk with one interior pin and a prescribed terminal pair is
supported. The preceding short tail translates with the pin by hypothesis.
Each side chain is transported rigidly after the trunk solve.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .sources import ROOT
from .world import Trial, checked

TURN = ("translate", "local", "left", "distributed", "right")


class NumericalFailure(ValueError):
    """A supported layout was numerically degenerate in a rollout."""


@dataclass(frozen=True)
class Settings:
    stretch: float = 50.0
    socket: float = 5.0
    iterations: int = 12
    transport: str = "distributed"
    roll_left: float = 0.0
    roll_right: float = 0.0

    def values(self):
        if type(self.iterations) is not int or not 0 <= self.iterations <= 120:
            raise ValueError("Expected 0–120 projection steps")
        if self.transport not in TURN:
            raise ValueError("Unknown side-chain rule")
        return checked(
            [self.stretch, self.socket, self.roll_left, self.roll_right],
            (4,),
            "settings",
        )


def layout(t: Trial):
    n = t.start.shape[1]
    trunk, *arms = t.chains
    count = len(trunk)
    if not (
        5 <= count <= 32
        and n <= 64
        and trunk == list(range(count))
        and len(t.fixed) == 3
        and t.fixed[-2:] == [count - 2, count - 1]
        and 0 <= t.fixed[0] <= count - 4
        and np.all(t.driver[:, :, 0] == t.driver[0, :, 0])
    ):
        raise ValueError(
            "Require a contiguous trunk, one constant near pin and the final two pins"
        )
    pin = t.fixed[0]
    roots = np.full(n, -1.0, dtype=np.float64)
    for root, *arm in arms:
        if not pin < root < count - 2:
            raise ValueError("Attach side chains strictly inside the moving span")
        roots[arm] = root
    return pin, roots


def lengths(t):
    return np.linalg.norm(np.diff(t.start[1, : len(t.chains[0])], axis=0), axis=1)


@lru_cache(maxsize=1)
def kernel():
    path = ROOT / "build/beam.so"
    if not path.exists():
        raise FileNotFoundError(
            "Build the equilibrium solver with make -f native/beam.mk"
        )
    f = ctypes.CDLL(str(path)).rf_beam
    array = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    dest = np.ctypeslib.ndpointer(
        np.float64, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE")
    )
    f.argtypes = [ctypes.c_int] * 6 + [array] * 6 + [dest, dest]
    f.restype = ctypes.c_int
    return f


DEFAULT = Settings()


def solve(t: Trial, settings=DEFAULT, *, metric=None, reference=None):
    """The method is memoryless after the two poses. SI units throughout.

    metric specifies preferred segment lengths. reference sets preferred
    differences of slopes. Both default to the second measured pose.
    """
    pin, roots = layout(t)
    n = t.start.shape[1]
    steps = len(t.driver)
    trunk = len(t.chains[0])
    command = checked(
        t.driver[:, t.fixed, 1:], (steps, 3, 3), "three control positions"
    )
    p = checked(t.start, (2, n, 3), "starting positions")
    ell = checked(
        lengths(t) if metric is None else metric, (trunk - 1,), "preferred lengths"
    )
    q = checked(
        t.start[1, :trunk] if reference is None else reference,
        (trunk, 3),
        "reference shape",
    )
    options = settings.values()
    output = np.empty((steps, n, 3))
    trace = np.empty((steps, 6))
    rc = kernel()(
        steps,
        n,
        trunk,
        pin,
        settings.iterations,
        TURN.index(settings.transport),
        options,
        p,
        command,
        roots,
        ell,
        q,
        output,
        trace,
    )
    if rc in (-4, -7, -8, -9) or (
        rc == 0 and (not np.isfinite(output).all() or not np.isfinite(trace).all())
    ):
        raise NumericalFailure(f"Degenerate geometry or numerical instability ({rc})")
    if rc:
        raise ValueError(f"Unsupported equilibrium input ({rc})")
    if trace[:, 5].max() > 1.0e-10 * (1.0 + trace[:, 0].max()):
        raise ArithmeticError("Objective increased in local-global solve")
    return output, trace


def uncertainty(t, positions, half_angle):
    """Exact pointwise radius for an unknown bounded twist at both ends.

    Applies on a fixed winding branch with no back reaction on the trunk.
    It cannot cover error in the trunk itself or in the response model.
    """
    _, roots = layout(t)
    if not 0 <= half_angle <= np.pi or positions.shape != (*t.driver.shape[:2], 3):
        raise ValueError("Expected a full forecast and twist bound in [0, pi]")
    radius = np.zeros(positions.shape[:2])
    for j in np.flatnonzero(roots >= 0):
        i = int(roots[j])
        tangent = positions[:, i + 1] - positions[:, i - 1]
        norm = np.linalg.norm(tangent, axis=1, keepdims=True)
        if np.any(norm < 1.0e-9):
            raise ValueError("No tangent at the branch")
        r = np.cross(tangent / norm, positions[:, j] - positions[:, i])
        radius[2:, j] = 2 * np.sin(half_angle / 2) * np.linalg.norm(r[2:], axis=1)
    return radius
