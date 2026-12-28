"""Fixed-count mechanical response banks and causal history features."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from forge.balance import grip_hypothesis, hold
from forge.geometry import Law, compile_model, reconstruct
from forge.world import edges, solve

from .topology import LEFT, RIGHT, Chart

FAMILIES = ("point", "tangent", "mixed", "revision")


def menu(family):
    """Three fixed-law controls and a revisable twelve-slot menu."""
    if family not in FAMILIES:
        raise ValueError("Unknown family")
    for j, k in enumerate((650.0, 4200.0, 22000.0)):
        for a in range(4):
            # Fixed families differ only at their grasp. Parameters can
            # vary with the slot, including reference loading.
            law = Law(
                geometry="pose",
                material="set",
                memory=(0.25 if a in (0, 2) else 1.0),
                stretch=3.0e6,
                bend=k,
                drag=(2.4, 2.4, 5.8, 5.8)[a],
                junction=900.0 if a < 2 else 2.6e4,
                branch=(0.5, 1.0, 1.0, 2.0)[a],
            )
            tangent = family == "tangent" or (family == "mixed" and a in (1, 3))
            touch = False
            if family == "revision":
                tangent = a in (1, 3)
                if a == 0:
                    law = replace(law, material="cord", joint="hinge")
                elif a == 1:
                    law = replace(
                        law, geometry="refined", joint="lock", contact="socket"
                    )
                elif a == 2:
                    law = replace(law, geometry="arc", memory=1.0, joint="lock")
                    touch = j == 1
                else:
                    law = replace(law, material="set", contact="socket")
            yield law, tangent, touch


def displacement(x, k):
    return x - x[np.maximum(1, np.arange(len(x)) - k)]


def fields(t, rot):
    left, right = t.driver[:, [LEFT, RIGHT], 1:].transpose(1, 0, 2)
    chord = right - left
    center = (right + left) * 0.5

    def rotate(x):
        return np.einsum("ti,tij->tj", x, rot)

    span = rotate(chord)
    u = [span, span - span[1], rotate(chord - chord[1]), rotate(center - center[1])]
    for lag in (1, 3, 6, 10, 18, 30, 45, 75):
        u.extend([rotate(displacement(center, lag)), rotate(displacement(chord, lag))])
    time = np.maximum(0.0, np.arange(len(chord)) - 1) * t.dt
    for speed, initial in [
        (0.25, t.start[1] - t.start[0]),
        (1.8, t.start[1] - center[1]),
    ]:
        u.append(np.exp(-time[:, None] / speed) * (initial @ rot[1]).reshape(1, -1))
    return np.column_stack(u)


def simulate(chart):
    t = chart.mesh
    g = reconstruct(t.chains, t.material_frame, [t.start])
    grip = t.driver[:, [LEFT, RIGHT], 1:]
    travel = np.linalg.norm(grip - grip[1], axis=-1).mean(1)
    speed = np.median(np.linalg.norm((t.start[1] - t.start[0]) / t.dt, axis=-1))
    span = np.linalg.norm(np.diff(t.start[1, :13], axis=0), axis=-1).sum()
    gate = np.exp(-((speed / 0.18) ** 2) - (travel / (0.38 * span)) ** 2)
    yaw = chart.rot[1] @ chart.rot.transpose(0, 2, 1)
    cases = {}
    for family in FAMILIES:
        if family == "mixed":
            # These are the identical parameter slots with the revision
            # boundary assignments. Reuse the two homogeneous banks.
            cases[family] = np.stack(
                [
                    cases["tangent" if tangent else "point"][..., i]
                    for i, (_, tangent, _) in enumerate(menu("mixed"))
                ],
                axis=-1,
            )
            continue
        out = []
        for law, tangent, touch in menu(family):
            q = grip_hypothesis(t, tangent)
            m = compile_model(g, law, q, substeps=6, sweeps=16)
            if touch:
                m = replace(m, settings=(*m.settings[:-1], 1))
            y = solve(m, q)[0]
            z = solve(m, hold(q))[0]
            y += gate[:, None, None] * ((t.start[1] - z) @ yaw)
            y[:2] = t.start
            y[:, t.fixed] = t.driver[:, t.fixed, 1:]
            out.append(y)
        cases[family] = np.stack(out, -1)
    return cases


@dataclass
class Features:
    chart: Chart
    history: np.ndarray
    base: np.ndarray
    bank: dict

    @classmethod
    def build(cls, t):
        c = Chart.build(t)
        h = fields(c.mesh, c.rot)
        base = c.encode @ c.affine
        return cls(c, h, base, {k: x - base[..., None] for k, x in simulate(c).items()})

    @property
    def edges(self):
        return edges(self.chart.mesh.chains)

    def target(self, y):
        if not np.array_equal(y[:2], self.chart.raw.start):
            raise ValueError("Calibration pose mismatch")
        return self.chart.encode @ y - self.base
