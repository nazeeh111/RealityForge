"""Synthetic instruments and drives for an independent MuJoCo validation.

A chain of rigid capsules with local ball-joint springs and a distal pin
has a different state, loss and contact implementation from the predictive
surrogate. It is a model of an experiment. No camera or human was involved.
"""

from __future__ import annotations

import io
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from forge.world import Trial

GRIPS = (0, 1, 12)
N = 13
STEPS = 161
DT = 0.01
# Changes at left and right grips (mm). Samples 0,1 stay fixed.
PROGRAMS = (
    ("hold", 0, 0, 0, 0, 0, 0),
    ("press", 15, 0, -107, -15, 0, -107),
    ("left", 14, 78, -68, -14, 78, -68),
    ("lift", 2, 0, 54, -2, 0, 54),
    ("sweep", 22, -93, -95, -24, -62, -94),
    ("reach", 20, 70, -117, -15, 37, -53),
    ("shorten", 47, -12, -19, -47, 10, -16),
    ("dip", 38, 50, -122, -6, -23, -40),
    ("pass", 29, -43, -65, -7, -15, -79),
)
SUPPORTS = ("none", "plane", "ball", "rail")


def numbers(a):
    return " ".join(f"{x:.16g}" for x in np.asarray(a).ravel())


@dataclass
class Specimen:
    idx: int
    half: float
    rise: float
    sag: float
    twist: float
    density: float
    stiffness: float
    drag: float
    gradient: float
    friction: float
    radius: float
    height: float
    center: list
    ball: float

    def pose(self):
        u = np.linspace(0.0, 1.0, N)
        return np.stack(
            [
                (2 * u - 1) * self.half,
                self.twist * np.sin(2 * np.pi * u),
                self.rise - self.sag * np.sin(np.pi * u),
            ],
            axis=1,
        )

    def design(self):
        return asdict(self)


def specimens(seed, count):
    rng = np.random.default_rng(seed)
    for i in range(count):
        yield Specimen(
            i,
            float(rng.uniform(0.275, 0.31)),
            float(rng.uniform(0.311, 0.333)),
            float(rng.uniform(0.085, 0.103)),
            float(rng.uniform(-0.016, 0.016)),
            float(rng.uniform(0.07, 0.135)),
            float(10 ** rng.uniform(-2.95, -1.5)),
            float(rng.uniform(0.00004, 0.00023)),
            float(rng.uniform(-0.56, 0.56)),
            float(rng.uniform(0.12, 0.75)),
            float(rng.uniform(0.003, 0.006)),
            float(rng.uniform(0.144, 0.162)),
            (np.array([0.0, 0.0, 0.116]) + rng.uniform(-0.009, 0.009, 3)).tolist(),
            float(rng.uniform(0.044, 0.055)),
        )


def action(spec, command):
    p = spec.pose()
    _, *delta = command
    s = np.clip((np.arange(STEPS) * DT - 0.15) / 0.9, 0.0, 1.0)
    q = 0.5 * (1 - np.cos(np.pi * s))
    y = np.repeat(p[None], len(q), axis=0)
    y[:, :2] += q[:, None, None] * np.array(delta[:3]) / 1000
    y[:, -1] += q[:, None] * np.array(delta[3:]) / 1000
    if (
        np.max(np.linalg.norm(y[:, 1] - y[:, -1], axis=1))
        >= np.linalg.norm(np.diff(p[1:], axis=0), axis=1).sum()
    ):
        raise ValueError("Taut drive outside the articulated workspace")
    return Trial.measured([list(range(N))], list(GRIPS), y)


def xml(spec, support, substeps):
    if support not in SUPPORTS:
        raise ValueError("Unknown reference support")
    x = spec.pose()
    doc = ET.Element("mujoco", model="articulated cord")
    ET.SubElement(doc, "compiler", angle="radian")
    ET.SubElement(
        doc,
        "option",
        integrator="implicitfast",
        timestep=numbers([DT / substeps]),
        gravity="0 0 -9.81",
        iterations="40",
        tolerance="1e-9",
        cone="elliptic",
    )
    world = ET.SubElement(doc, "worldbody")
    friction = numbers([spec.friction, 0.0002, 0.0001])
    contact = {
        "contype": "2",
        "conaffinity": "1",
        "name": "support",
        "solref": ".004 1",
        "friction": friction,
    }
    if support == "plane":
        ET.SubElement(
            world,
            "geom",
            type="plane",
            size="0 0 .01",
            pos=numbers([0, 0, spec.height]),
            **contact,
        )
    elif support == "ball":
        ET.SubElement(
            world,
            "geom",
            type="sphere",
            size=numbers([spec.ball]),
            pos=numbers(spec.center),
            **contact,
        )
    elif support == "rail":
        ET.SubElement(
            world,
            "geom",
            type="capsule",
            size=".037",
            fromto=numbers(
                [-0.12, -0.044, spec.height - 0.024, 0.12, -0.044, spec.height - 0.024]
            ),
            **contact,
        )
    parent = world
    for i, delta in enumerate(np.diff(x, axis=0)):
        pos = x[0] if i == 0 else x[i] - x[i - 1]
        parent = ET.SubElement(parent, "body", name=f"span{i}", pos=numbers(pos))
        if i == 0:
            for axis in np.eye(3):
                ET.SubElement(parent, "joint", type="slide", axis=numbers(axis))
        else:
            rate = spec.stiffness * (1.0 + spec.gradient * (2.0 * i / (N - 1) - 1.0))
            ET.SubElement(
                parent,
                "joint",
                type="ball",
                stiffness=str(rate),
                damping=str(spec.drag),
            )
        ET.SubElement(
            parent,
            "geom",
            type="capsule",
            fromto=numbers([0.0, 0.0, 0.0, *delta]),
            size=str(spec.radius),
            mass=str(spec.density * np.linalg.norm(delta) if i else 0.1),
            solref=".004 1",
            contype="1",
            conaffinity="2",
            friction=friction,
        )
    ET.SubElement(parent, "site", name="end", pos=numbers(x[-1] - x[-2]), size=".001")
    ET.SubElement(world, "body", name="target", pos=numbers(x[-1]), mocap="true")
    eq = ET.SubElement(doc, "equality")
    ET.SubElement(
        eq,
        "connect",
        body1=f"span{N - 2}",
        body2="target",
        anchor=numbers(x[-1] - x[-2]),
        solref=".002 1",
        solimp=".995 .999 .001",
    )
    ET.indent(doc)
    return ET.tostring(doc, encoding="unicode")


def generate(
    spec,
    support,
    folder,
    programs=PROGRAMS,
    substeps=20,
    executable=Path("build/fixture"),
):
    folder.mkdir(parents=True, exist_ok=True)
    document = xml(spec, support, substeps)
    path = folder / f"{spec.idx:03d}-{support}-{substeps}.xml"
    if path.exists() and path.read_text() != document:
        raise ValueError("The reference model has changed. Choose a new folder.")
    if not path.exists():
        path.write_text(document)
    ts = [action(spec, a) for a in programs]
    ctrl = np.stack([t.driver[:, [0, -1], 1:] for t in ts])
    request = f"{len(ts)} {STEPS} {N} {substeps}\n" + numbers(ctrl) + "\n"
    a = subprocess.run(
        [str(executable.resolve()), str(path)],
        input=request,
        text=True,
        capture_output=True,
        check=False,
    )
    if a.returncode != 0:
        raise ValueError(a.stderr[:390])
    vals = np.loadtxt(io.StringIO(a.stdout)).reshape(len(ts), STEPS, 3 * N + 2)
    if not np.isfinite(vals).all():
        raise ValueError("Non-finite simulation")
    x = vals[:, :, :-2].reshape(len(ts), STEPS, N, 3)
    np.testing.assert_allclose(x[:, :2], np.stack([t.start for t in ts]), atol=1.0e-10)
    np.testing.assert_allclose(
        x[:, :, :2], np.stack([t.driver[:, :2, 1:] for t in ts]), atol=1.0e-9
    )
    return x, vals[:, :, -1], vals[:, :, -2], a.stderr.strip()


if __name__ == "__main__":
    for spec in specimens(371, 1):
        for support in SUPPORTS:
            x, f, e, version = generate(spec, support, Path("work/fiction/dev"))
            print(
                support,
                version,
                "max tip displacement",
                e.max() * 1.0e3,
                "mm",
                "contacts",
                np.sum(f > 0.005, axis=1),
                "lowest",
                np.round(x[:, :, :, 2].min(axis=(1, 2)), 3),
                "peak",
                f.max(),
                flush=True,
            )
