"""Record identities only. Never open a track or video here."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "ludwigstr/World-Models-for-DLO"
SHA = "b9456f87c7f29a2e04f50f1a5e57fcd3bbaaee37"
REGISTRY = HERE / "inventory.json"
ROLES = ("calibration", "development", "same_day", "later")
SOURCES = (
    "README.md",
    "phystwin/fit.py",
    "phystwin/simulate.py",
    "phystwin/requirements.txt",
    "mujoco/fit.py",
    "mujoco/simulate.py",
    "mujoco/requirements.txt",
)


def register(root):
    if root.get("sha") != SHA or root.get("truncated", True):
        raise ValueError("Use the complete pinned upstream tree")
    records = {}
    code = {}
    for f in root["tree"]:
        if f["type"] != "blob":
            continue
        path = f["path"]
        match = re.fullmatch(r"data/(tracks|videos)/(\d{8}_\d{6})\.(npz|mp4)", path)
        entry = {"sha": f["sha"], "bytes": f["size"]}
        if path in SOURCES:
            code[path] = entry
        if match:
            kind, key, ext = match.groups()
            if ext != {"tracks": "npz", "videos": "mp4"}[kind]:
                raise ValueError("Wrong type")
            records.setdefault(key, {})[kind] = {"file": path, **entry}
    keys = sorted(records)
    if len(keys) != 36 or [
        sum(k.startswith(s) for k in keys) for s in ("20261021", "20261026", "20261028")
    ] != [27, 3, 6]:
        raise ValueError("Unexpected recording IDs")
    if set(code) != set(SOURCES):
        raise ValueError(set(SOURCES) - set(code))
    for i, key in enumerate(keys):
        record = records[key]
        if set(record) != {"tracks", "videos"}:
            raise ValueError("Unpaired recording")
        record["role"] = ROLES[0 if i < 8 else 1 if i < 11 else 2 if i < 27 else 3]
    return {"repository": REPO, "revision": SHA, "records": records, "source": code}


def read():
    return json.loads(REGISTRY.read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tree", type=Path)
    data = register(json.loads(p.parse_args().tree.read_text()))
    if REGISTRY.exists():
        if data != read():
            raise ValueError("Registration mismatch")
    else:
        REGISTRY.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
    print("Verified identities", len(data["records"]))
