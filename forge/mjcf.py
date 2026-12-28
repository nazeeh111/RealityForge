"""Export a mechanical member to a self-contained MuJoCo model and keyframes.

This is an independent, approximate spring discretization. No renderer,
trained regression coefficients or free future points enter the XML.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from .world import Model, Trial, axes, solve


def numbers(values):
    return " ".join(format(float(x), ".16g") for x in np.asarray(values).ravel())


def export(doc, index=0, mass_kg=0.01):
    if (doc.get("format"), doc.get("units"), doc.get("up")) != (
        "realityforge.world/1",
        "m",
        "z",
    ):
        raise ValueError("Expected a z-up metric world")
    if not 0 < mass_kg < 10:
        raise ValueError("Choose a positive mass scale in kg")
    from .endpoint_lab import boundary

    t = boundary(Trial.parse(doc["trial"]), doc["world"]["members"][index])
    if not np.all(t.driver[:, :, 0] == t.driver[0, :, 0]):
        raise ValueError(
            "Changing grip sets require the native replay. MJCF supports fixed sets."
        )
    if not t.fixed:
        raise ValueError("The MJCF player expects at least one imposed position")
    m = Model.parse(doc["world"]["members"][index]["model"])
    solve(m, t)  # triggers the same C++ model validation as native replay
    start = t.start if m.latent is None else np.concatenate([t.start, m.latent], axis=1)
    _, n, _ = start.shape
    _, _, drag, gravity, floor, mu, rad, sr, sx, sy, sz, self_touch = m.settings
    if self_touch:
        raise ValueError("Segment self-contact is available in native replay only")
    # Gershgorin-style conservative step bound for explicit spring forces.
    omega2 = np.zeros(n)
    for a, b, _, k, _ in m.links:
        omega2[[int(a), int(b)]] += 2 * k
    for a, b, c, u, k, *_ in m.bends:
        omega2[[int(a), int(b), int(c)]] += k * 2 * np.array([1 - u, 1, u])
    substeps = max(4, int(np.ceil(t.dt * np.sqrt(np.max(omega2 / m.mass)) / 0.72)))
    if substeps > 1500:
        raise ValueError("Springs far too stiff for this MJCF approximation")
    h = t.dt / substeps
    if h < 1.0e-6:
        raise ValueError("Unreasonably small MJCF integration step")
    root = ET.Element("mujoco", model="cable")
    root.append(
        ET.Comment(
            " Approximate mass-spring member. Timestep and initial state are in SI. "
        )
    )
    ET.SubElement(root, "compiler", angle="radian")
    ET.SubElement(
        root,
        "option",
        timestep=numbers(h),
        gravity=numbers([0, 0, -gravity]),
        integrator="implicitfast",
        iterations="30",
    )
    custom = ET.SubElement(root, "custom")
    layout = [
        1,
        n,
        t.start.shape[1],
        substeps,
        t.dt,
        len(m.links),
        *t.material_frame,
        *t.fixed,
    ]
    ET.SubElement(custom, "numeric", name="rf_layout", data=numbers(layout))
    body = ET.SubElement(root, "worldbody")
    if floor > -999:
        ET.SubElement(
            body,
            "geom",
            type="plane",
            pos=numbers([0, 0, floor]),
            size="0 0 .01",
            contype="2",
            conaffinity="1",
            friction=numbers([mu, 0.001, 0.0001]),
        )
    if sr > 0:
        ET.SubElement(
            body,
            "geom",
            type="sphere",
            pos=numbers([sx, sy, sz]),
            size=numbers(sr),
            contype="2",
            conaffinity="1",
            friction=numbers([mu, 0.001, 0.0001]),
        )
    for i, pt in enumerate(start[1]):
        node = ET.SubElement(body, "body", name=f"node{i}", pos=numbers(pt))
        for j, axis in enumerate(np.eye(3)):
            # With ref=body.pos the three qpos entries are world coordinates.
            ET.SubElement(
                node,
                "joint",
                name=f"q{i}_{j}",
                type="slide",
                axis=numbers(axis),
                ref=numbers(pt[j]),
                damping=numbers(m.mass[i] * drag * mass_kg),
            )
        ET.SubElement(
            node,
            "inertial",
            pos="0 0 0",
            mass=numbers(m.mass[i] * mass_kg),
            diaginertia=numbers([1.0e-5] * 3),
        )
        ET.SubElement(
            node,
            "geom",
            type="sphere",
            size=numbers(max(0.0005, rad)),
            rgba=".08 .46 .51 1",
            contype="1",
            conaffinity="2",
            friction=numbers([mu, 0.001, 0.0001]),
        )
        ET.SubElement(node, "site", name=f"s{i}", size="0.001")
    equality = ET.SubElement(root, "equality")
    for i in t.fixed:
        pin = ET.SubElement(
            body, "body", mocap="true", name=f"pin{i}", pos=numbers(start[1, i])
        )
        ET.SubElement(
            pin,
            "geom",
            type="box",
            size=".008 .008 .008",
            contype="0",
            conaffinity="0",
            rgba=".3 .36 .38 1",
        )
        ET.SubElement(
            equality,
            "connect",
            body1=f"node{i}",
            body2=f"pin{i}",
            anchor="0 0 0",
            solref=numbers([3 * h, 1]),
        )
    tendon = ET.SubElement(root, "tendon")
    for i, (a, b, length, k, mode) in enumerate(m.links):
        cable = ET.SubElement(
            tendon,
            "spatial",
            name=f"link{i}",
            width=numbers(max(rad * 0.7, 0.0003)),
            springlength=numbers([0, length] if mode == 1 else length),
            stiffness=numbers(mass_kg * k),
            rgba=".4 .5 .5 .25" if mode == 2 else ".08 .45 .5 1",
        )
        for node in [int(a), int(b)]:
            ET.SubElement(cable, "site", site=f"s{node}")
    # MuJoCo's fixed tendon is a scalar linear combination of joint coordinates.
    # Three such tendons encode each vector bend. Their rest vectors are
    # rotated by the C++ example player on every substep.
    basis = axes(start[1], t.material_frame)
    for j, (a, b, c, u, k, *rest) in enumerate(m.bends):
        ET.SubElement(custom, "numeric", name=f"rf_rest{j}", data=numbers(rest))
        for dim, r in enumerate(basis @ np.asarray(rest)):
            node = ET.SubElement(
                tendon,
                "fixed",
                name=f"bend{j}_{dim}",
                stiffness=numbers(mass_kg * k),
                springlength=numbers(r),
            )
            for key, w in [(a, u - 1), (b, 1), (c, -u)]:
                ET.SubElement(
                    node, "joint", joint=f"q{int(key)}_{dim}", coef=numbers(w)
                )
    keys = ET.SubElement(root, "keyframe")
    for f, row in enumerate(t.driver):
        key = ET.SubElement(
            keys,
            "key",
            name=f"f{f}",
            time=numbers(f * t.dt),
            mpos=numbers(row[t.fixed, 1:]),
        )
        if f < 2:
            key.set("qpos", numbers(start[f]))
            key.set("qvel", numbers((start[1] - start[0]) / t.dt))
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("world", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--member", type=int, default=0)
    parser.add_argument("--mass-kg", type=float, default=0.01)
    args = parser.parse_args()
    result = export(json.loads(args.world.read_text()), args.member, args.mass_kg)
    with args.out.open("x") as stream:
        stream.write(result + "\n")
    print(
        "MJCF uses normalized spring rates, approximate point contacts and no learned residual."
    )
