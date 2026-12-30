"""Cross-check the reflection of one development cable by physically moving the rail in XML."""

from __future__ import annotations

import csv
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np

from benchmarks.io import digest, read
from experiments.sides import rig


def moved(spec, support, substeps):
    if support != "rail":
        raise ValueError("Only the development rail")
    tree = ET.fromstring(original(spec, support, substeps))
    rail = tree.find("worldbody/geom[@name='support']")
    row = np.fromstring(rail.attrib["fromto"], sep=" ")
    if row.shape != (6,) or np.any(row[[1, 4]] != -0.044):
        raise ValueError("Unexpected rail geometry")
    row[[1, 4]] = 0.044
    rail.set("fromto", rig.sim.numbers(row))
    return ET.tostring(tree, encoding="unicode")


original = rig.sim.xml


def crosscheck():
    s = next(rig.sim.specimens(*rig.EXAMPLE))
    source = rig.HOME / "practice"
    r = rig.completed(source / "000/plus", read(source / "complete.json")["000/plus"])
    if r["identity"]["owner"] != rig.config():
        raise ValueError("Use the same development build")
    with np.load(source / "000/plus/motion.npz", allow_pickle=False) as f:
        xyz, events = f["xyz"], f["force"]
    with patch.object(rig.sim, "xml", moved):
        y, hit, _, _ = rig.sim.generate(
            s, "rail", rig.HOME / "direct", rig.NEW, rig.earlier.HOLD, rig.paired.DRIVEN
        )
    gap = np.linalg.norm(y[:, 2:, 2:12] - xyz[:, 2:, 2:12], axis=-1) * 1000
    contacts = (events[:, 2:] > 0.005) != (hit[:, 2:] > 0.005)
    return [
        {
            "program": name[0],
            "mean_mm": float(gap[i].mean()),
            "peak_mm": float(gap[i].max()),
            "changed_intervals": int(contacts[i].sum()),
            "peak_difference_N": float(abs(hit[i] - events[i]).max()),
        }
        for i, name in enumerate(rig.NEW)
    ]


if __name__ == "__main__":
    results = crosscheck()
    out = rig.HOME / "direct" / "crosscheck.csv"
    with out.open("x", newline="") as f:
        writer = csv.DictWriter(f, list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print("Direct rail cross-check", digest(out))
    print(
        "Largest distance (mm)",
        max(q["peak_mm"] for q in results),
        "changed contact intervals",
        sum(q["changed_intervals"] for q in results),
    )
