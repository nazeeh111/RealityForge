"""Calibrate an analytic spring control and replay the upstream CPU port."""

from __future__ import annotations

import ctypes
from functools import lru_cache
from types import ModuleType

import numpy as np

from forge.sources import ROOT
from forge.world import checked

from . import source


def grid():
    rows = []
    for r, k, g in [
        (1.0, 140.0, 0.14),
        (1.5, 400.0, 0.12),
        (2.0, 200.0, 0.30),
        (2.5, 300.0, 0.12),
        (3.0, 180.0, 0.06),
        (4.0, 60.0, 0.1),
    ]:
        for drag, mu in [(0.05, 0.30), (0.004, 0.01), (0.03, 0.05), (0.3, 0.6)]:
            rows.append([k, g, drag, mu, r])
    return np.array(rows)


@lru_cache(maxsize=1)
def runner():
    f = ctypes.CDLL(str(ROOT / "build/spring.so")).rf_spring
    data = np.ctypeslib.ndpointer(np.float64, flags=("ALIGNED", "C_CONTIGUOUS"))
    f.argtypes = [ctypes.c_int] + [data] * 4
    f.restype = ctypes.c_int
    return f


def validate(t, setting):
    if t.dt != 0.25 or t.start.shape != (2, 4, 16, 2):
        raise ValueError("Use four 16-point cables at 4 Hz")
    return checked(setting, (4, 5), "physical parameters")


def native(t, setting):
    setting = validate(t, setting)
    x = np.empty((len(t.ends), 4, 16, 2))
    status = runner()(len(x), t.start, t.ends, setting, x)
    if status == 3:
        x.fill(np.nan)
        x[:2] = t.start
        x[:, :, [0, -1]] = t.ends
        return x
    if status:
        raise ValueError("Unsupported spring control")
    return x


def fit(trials, tracks):
    """The same 24 slots per lead with no test frames or predictions."""
    tests = grid()
    costs = []
    for row in tests:
        current = []
        for t, y in zip(trials, tracks, strict=True):
            x = native(t, np.tile(row, (4, 1)))
            error = np.linalg.norm(1000 * (x[2:, :, 1:-1] - y[2:, :, 1:-1]), axis=-1)
            current.append(np.nan_to_num(error.mean((0, 2)), nan=1000.0, posinf=1000.0))
        costs.append(np.mean(current, axis=0))
    scores = np.array(costs)
    index = np.argmin(scores, axis=0)
    return tests[index], index.tolist(), scores.min(0).tolist()


def upstream(folder=source.ROOT):
    # Only the verified simulator source is loaded. No author fit, result
    # file, serialized checkpoint or path with a mutable branch is used.
    path = "phystwin/simulate.py"
    data = source.fetch(folder, path, source.metadata()["source"][path])
    mod = ModuleType("four_cable_reference")
    exec(compile(data, path, "exec"), mod.__dict__)  # noqa: S102  pinned, inspected source only
    return mod


def direct(t, setting, module):
    """Execute the reference dynamics with matched two-pose initialization."""
    import torch

    p = validate(t, setting)

    def tensor(x):
        return torch.tensor(x, dtype=torch.float32, device="cpu")

    pos = tensor(t.start.transpose(1, 0, 2, 3))
    u = tensor(t.ends.transpose(1, 0, 2, 3))
    with torch.no_grad():
        adj = torch.cat(
            [
                module.build_topology(pos[i : i + 1, 0], float(p[i, 4]), 6)
                for i in range(4)
            ]
        )
        sim = module.SpringMassTwin(pos[:, 0], adj, dt=0.001, frame_s=0.25)
        v = module.velocity0(pos, 0.25)
        out = sim.rollout(
            pos[:, 0],
            v,
            u,
            tensor(p[:, 0]).reshape(4, 1, 1),
            tensor(p[:, 1]),
            tensor(p[:, 2]),
            tensor(p[:, 3]),
        )
    x = out.numpy().transpose(1, 0, 2, 3).astype(float)
    x[:2] = t.start
    x[:, :, [0, -1]] = t.ends
    return x
