"""Fit possible static supports from separate calibration actions.

The lab user supplies a surveyed plane and ball as hypotheses. The fit
identifies the useful boundary response within this menu. Observations
alone need not distinguish an unused obstacle from empty space.
"""

from __future__ import annotations

import json
from argparse import ArgumentParser
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .capture import Capture
from .geometry import Law, compile_model, reconstruct
from .identify import error_mm
from .world import solve


@dataclass(frozen=True)
class Fixture:
    plane_m: float
    center_m: tuple[float, float, float]
    ball_m: float
    radius_m: float = 0.004
    friction: float = 0.4

    def __post_init__(self):
        a = np.asarray(self.center_m, float)
        if (
            a.shape != (3,)
            or not np.isfinite(a).all()
            or np.max(np.abs(a)) > 50
            or not -50 <= self.plane_m <= 50
            or not 0 < self.ball_m <= 10
            or not 0.0001 <= self.radius_m <= 0.2
            or not 0 <= self.friction <= 5
        ):
            raise ValueError("Check surveyed coordinates, friction and radii")
        object.__setattr__(self, "center_m", tuple(float(x) for x in a))


@dataclass(frozen=True)
class Hypothesis:
    surface: str
    rate: float
    drag: float
    parked: bool = False

    def compile(self, trial, scene, geom):
        if self.surface not in ("none", "plane", "ball", "both"):
            raise ValueError("Unknown surface hypothesis")
        law = Law(
            bend=self.rate, drag=self.drag, material="set", memory=1.0, geometry="pose"
        )
        model = compile_model(geom, law, trial, substeps=2, sweeps=12)
        cfg = list(model.settings)
        cfg[5:7] = [scene.friction, scene.radius_m]
        if self.surface in ("plane", "both"):
            cfg[4] = scene.plane_m
        elif self.parked:
            cfg[4] = -2.0
        if self.surface in ("ball", "both"):
            cfg[7:11] = [scene.ball_m, *scene.center_m]
        elif self.parked:
            cfg[7:11] = [scene.ball_m, 0.0, 0.0, -2.0]
        return law, replace(model, settings=tuple(cfg))


FAMILIES = ("none", "plane", "ball", "both", "switch", "parked")


def candidates(family):
    """18 slots. Fixed models spend their extra slots on drag search."""
    if family not in FAMILIES:
        raise ValueError("Unknown fixture family")
    if family in ("switch", "parked"):
        opts = [(s, 2.4) for s in ("none", "plane", "ball")]
    else:
        opts = [(family, d) for d in (1.0, 2.4, 5.0)]
    return [
        Hypothesis(s, float(rate), drag, family == "parked")
        for s, drag in opts
        for rate in np.geomspace(100.0, 32000.0, 6)
    ]


def trajectories(trial, scene, bank, flags=False):
    g = reconstruct(trial.chains, trial.material_frame, [trial.start])
    paths = []
    hits = []
    for cfg in bank:
        _, model = cfg.compile(trial, scene, g)
        y, bits = solve(model, trial)
        paths.append(y)
        if flags:
            hits.append(np.any((bits & 6) != 0, axis=1))
    return np.stack(paths), np.asarray(hits)


def losses(ts, targets, paths):
    if not ts or not len(targets) == len(paths) == len(ts):
        raise ValueError("Supply separate paired calibration takes")
    return np.mean(
        [
            [error_mm(x, y, t.free) for x in group]
            for t, y, group in zip(ts, targets, paths)
        ],
        axis=0,
    )


def retain(cost, bank, count=4, preserve=False):
    order = np.argsort(cost, kind="stable")
    if not np.isfinite(cost).all() or len(cost) != len(bank) or count > len(bank):
        raise ValueError("Invalid model scores")
    chosen = []
    if preserve:
        for i in order:
            if bank[i].surface not in {bank[j].surface for j in chosen}:
                chosen.append(int(i))
        if len(chosen) > count:
            raise ValueError("Need room for each fixture hypothesis")
    chosen += [int(i) for i in order if i not in chosen][: count - len(chosen)]
    selected = np.asarray(sorted(chosen, key=lambda j: (cost[j], j)))
    scale = max(1.0, 0.1 * cost[selected[0]])
    # A one-millimetre indifference band resists ordering near ties.
    p = np.exp(
        -np.minimum(
            40.0, np.maximum(0.0, cost[selected] - cost[selected[0]] - 1.0) / scale
        )
    )
    return selected, p / p.sum()


def reconstruct_support(test, calibration, scene):
    if not calibration:
        raise ValueError("Supply separate calibration observations")
    trial = test.trial()
    if len({c.xyz.tobytes() for c in [test, *calibration]}) != len(calibration) + 1:
        raise ValueError("Use disjoint experiments")
    ts = [c.trial() for c in calibration]
    if any(t.chains != trial.chains or abs(t.dt - trial.dt) > 1.0e-8 for t in ts):
        raise ValueError("Preserve the sampling rate and landmark tree")
    bank = candidates("switch")
    paths = [trajectories(t, scene, bank)[0] for t in ts]
    loss = losses(ts, [c.xyz for c in calibration], paths)
    keep, w = retain(loss, bank, 6, True)
    g = reconstruct(trial.chains, trial.material_frame, [trial.start])
    members = []
    for i in keep:
        law, m = bank[i].compile(trial, scene, g)
        members.append(
            {
                "surface": bank[i].surface,
                "law": law.to_dict(),
                "model": m.to_dict(),
                "support_fit_mm": float(loss[i]),
            }
        )
    defect = float(np.min(loss))
    conditional = (
        "All support candidates exceed 15 mm mean fitting error. Check for slip, an unknown fixture, missing mass or capture error."
        if defect > 15
        else "Several explanations may fit. Contact events are predictions."
    )
    source = {
        **test.source,
        "calibration_count": len(calibration),
        "support_uncertain": True,
        "note": (
            "Static support search. Plane and sphere are surveyed assumptions. "
            f"Best calibration fit {defect:.2f} mm. " + conditional
        ),
    }
    return {
        "format": "realityforge.world/1",
        "units": "m",
        "up": "z",
        "label": test.label,
        "trial": trial.to_dict(),
        "world": {"family": "support", "members": members, "weights": w.tolist()},
        "source": source,
        "observation": test.xyz.tolist(),
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--calibrate", type=Path, nargs="+", required=True)
    parser.add_argument("--survey", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    def take(p):
        return Capture.parse(json.loads(p.read_text()))

    export = reconstruct_support(
        take(args.capture),
        [take(p) for p in args.calibrate],
        Fixture(**json.loads(args.survey.read_text())),
    )
    print(export["source"]["note"])
    for w, m in zip(export["world"]["weights"], export["world"]["members"]):
        print(m["surface"], f"{m['support_fit_mm']:.2f} mm, weight {w:.3f}")
    with args.out.open("x") as f:
        json.dump(export, f, allow_nan=False, separators=(",", ":"))
