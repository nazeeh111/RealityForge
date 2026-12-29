"""Names and provenance only. Do not read target trajectories here."""

from pathlib import Path

from benchmarks.io import digest, dump, freeze_files, read
from benchmarks.split import interval, partition, separated
from forge.sources import DEFAULT, REVS, ROOT, clips, layout

HERE = Path(__file__).resolve().parent
ROSTER = HERE / "roster.json"
LOCK = HERE / "lock.json"
NAMES = ("BDLO1", "BDLO3")


def split(name, root=DEFAULT):
    if name not in NAMES:
        raise ValueError("Two changed-grasp layouts are available")
    train, seen = partition(name, root)
    embargo = [q for q in seen if q.middle]
    eligible = [
        x
        for x in clips(name, "train", middle=True, root=root)
        if all(separated(x, b) for b in embargo)
    ]
    return train, embargo, eligible


def inventory(root=DEFAULT):
    result = {}
    for name in NAMES:
        train, seen, cases = split(name, root)
        chains, old, n = layout(name)
        _, new, _ = layout(name, True)
        result[name] = {
            "chains": chains,
            "points": n,
            "end": old,
            "grips": new,
            "fit": [x.label for x in train],
            "embargo": [x.label for x in seen],
            "targets": [x.label for x in cases],
            "groups": [interval(x)[0] for x in cases],
        }
    return {"objects": result, "revision": REVS["DEFT"]}


def frozen():
    paths = [
        *HERE.glob("*.py"),
        ROSTER,
        ROOT / "benchmarks/lock.json",
        ROOT / "experiments/sweep/roster.json",
        ROOT / "docs/regrasp-split.md",
        ROOT / "docs/regrasp.md",
        ROOT / "native/beam.cpp",
        ROOT / "native/beam.mk",
        ROOT / "forge/equilibrium.py",
        ROOT / "forge/partial.py",
        ROOT / "forge/roll.py",
        ROOT / "docs/roll.md",
    ]
    return {str(q.relative_to(ROOT)): digest(q) for q in sorted(paths)}


def verify():
    if frozen() != read(LOCK) or freeze_files() != read(ROOT / "benchmarks/lock.json"):
        raise ValueError("Changed precommitment")
    return read(ROSTER)["objects"]


if __name__ == "__main__":
    if ROSTER.exists():
        if read(ROSTER) != inventory():
            raise ValueError("Changed roster")
        print("Verified names")
    else:
        dump(ROSTER, inventory())
