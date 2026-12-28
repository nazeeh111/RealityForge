"""Register motion identifiers by metadata, before preparing any measurements."""

from __future__ import annotations

from pathlib import Path

from benchmarks.io import digest, dump, freeze_files, read
from benchmarks.split import partition, separated
from forge.sources import DEFAULT, DEV, REVS, ROOT, TEST, clips, layout

HERE = Path(__file__).resolve().parent
LOCK = HERE / "lock.json"
ROSTER = HERE / "roster.json"
NAMES = TEST + DEV


def split(name, root=DEFAULT):
    train, prior = partition(name, root)
    # Development included assorted early training clips. Embargo the
    # entire first twenty file names, even if used only for diagnostics.
    used = {x.label: x for x in train + prior}
    if name in DEV:
        used.update({x.label: x for x in clips(name, root=root)[:20]})
    pool = clips(name, "eval" if name in DEV else "train", root=root)
    tests = [s for s in pool if all(separated(s, z) for z in used.values())]
    return train, list(used.values()), tests


def inventory(root=DEFAULT):
    out = {}
    for name in NAMES:
        a, b, c = split(name, root)
        paths, grips, n = layout(name)
        out[name] = {
            "pool": "eval" if name in DEV else "train",
            "points": n,
            "chains": paths,
            "grips": grips,
            "calibration": [s.label for s in a],
            "embargo": [s.label for s in b],
            "targets": [s.label for s in c],
        }
    return {"objects": out, "sources": REVS}


def frozen():
    paths = [
        ROOT / "benchmarks/lock.json",
        ROOT / "docs/sweep.md",
        ROSTER,
        *sorted(HERE.glob("*.py")),
    ]
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def verify():
    if freeze_files() != read(ROOT / "benchmarks/lock.json") or frozen() != read(LOCK):
        raise ValueError("Changed registered files")
    d = read(ROSTER)
    if set(d["objects"]) != set(NAMES) or d["sources"] != REVS:
        raise ValueError("Unknown corpus")
    return d["objects"]


if __name__ == "__main__":
    if ROSTER.exists():
        raise FileExistsError("The submitted roster must be preserved")
    a = inventory()
    print({k: len(v["targets"]) for k, v in a["objects"].items()})
    dump(ROSTER, a)
