"""Prepare optional CPU reference dependencies under an ignored work folder.

Only fetch explicitly requested upstream projects. No installation, hooks
or training are needed here. Run the reference adapters separately in an
isolated Python environment that has the dependencies in docs/reproduce.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

from forge.sources import DEFAULT

THESEUS = "c8583de41824613fb135ee9bad0e930ded6be404"
PYG = "f97f3e1aa31fc6ed18ad7cdf7c137856b097e61c"
P3D = "89653419d0973396f3eff1a381ba09a07fffc2ed"
FILES = {
    "common/datatypes.py": "1e1f48bea108b715b4dfcbc0b79c915bd3e78fbe4768645c52cc2fb3919aeb6e",
    "transforms/rotation_conversions.py": "a40594ac49e0f2e95b0e9d39003e169a68a8e3f04f53d4fe17c4e51c97144509",
}


def repository(target, owner, rev, check=False, sparse=()):
    def call(*args):
        return subprocess.check_output(
            ["git", "-C", str(target), *args], text=True
        ).strip()

    if not target.exists() and not check:
        target.mkdir(parents=True)
        call("init", "-q")
        call("remote", "add", "origin", f"https://github.com/{owner}.git")
        if sparse:
            call("sparse-checkout", "set", "--cone", *sparse)
        call(
            "fetch",
            "--depth=1",
            *(["--filter=blob:none"] if sparse else []),
            "origin",
            rev,
        )
        call("checkout", "-q", "--detach", rev)
    if (
        not target.is_dir()
        or target.is_symlink()
        or call("rev-parse", "HEAD") != rev
        or call("status", "--porcelain")
    ):
        raise ValueError(
            f"Missing or changed reference source {owner}. Use a fresh destination."
        )
    return target


def source_paths(root, extensions, check=False):
    paths = []
    theseus = repository(root / "theseus", "facebookresearch/theseus", THESEUS, check)
    paths.extend((theseus, theseus / "torchlie"))
    if "deft" in extensions:
        # The exercised part of PyTorch3D is pure Python. Preserve exact
        # official source bytes without registering unused native modules.
        generated = {"transforms/__init__.py": b"from .rotation_conversions import *\n"}
        here = root / "pytorch3d"
        for name, expected in FILES.items():
            dest = here / name
            if not dest.is_file() and not check:
                full = repository(
                    root / "geometry-source",
                    "facebookresearch/pytorch3d",
                    P3D,
                    sparse=("pytorch3d/common", "pytorch3d/transforms"),
                )
                data = (full / "pytorch3d" / name).read_bytes()
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError("Transform digest changed")
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("xb") as f:
                    f.write(data)
            if (
                dest.is_symlink()
                or hashlib.sha256(dest.read_bytes()).hexdigest() != expected
            ):
                raise ValueError("Unexpected transform module")
        for name, data in generated.items():
            dest = here / name
            if not dest.exists() and not check:
                with dest.open("xb") as f:
                    f.write(data)
            if dest.is_symlink() or dest.read_bytes() != data:
                raise ValueError("Unexpected transform namespace")
        paths.insert(0, root)
    if "deform" in extensions:
        paths.append(repository(root / "pyg", "pyg-team/pytorch_geometric", PYG, check))
    return paths


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("extensions", choices=("deft", "deform"), nargs="+")
    p.add_argument("--root", type=Path, default=DEFAULT / "external")
    p.add_argument("--check", action="store_true")
    p.add_argument("--paths", action="store_true")
    args = p.parse_args()
    base = args.root.resolve()
    if not base.is_relative_to(DEFAULT.resolve()):
        p.error("Keep upstream source in work/")
    paths = source_paths(base, args.extensions, args.check)
    if args.paths:
        print(os.pathsep.join(str(q) for q in paths))
    else:
        print(json.dumps({"directories": [str(q) for q in paths]}, indent=2))
