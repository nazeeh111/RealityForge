"""Fetch pinned blobs by ID. No videos, original tracks or upstream code in Git."""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from forge.sources import DEFAULT

from .register import REPO, SHA, read

ROOT = DEFAULT / "board-source"
TRAIN = ("calibration", "development")


def check(raw, spec):
    if (
        len(raw) != spec["bytes"]
        or hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        != spec["sha"]
    ):
        raise ValueError("Unexpected upstream bytes")


def cached(path, spec):
    if path.is_symlink() or path.stat().st_size != spec["bytes"]:
        raise ValueError("Unexpected cache entry")
    data = path.read_bytes()
    check(data, spec)
    return data


def fetch(folder, relative, spec):
    if (
        not re.fullmatch(r"[a-zA-Z0-9_./-]+", relative)
        or ".." in relative
        or relative.startswith("/")
    ):
        raise ValueError("Bad source path")
    path = folder / relative
    if path.exists():
        return cached(path, spec)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = None
    if shutil.which("gh"):
        proc = subprocess.run(
            [
                "gh",
                "api",
                "-H",
                "Accept: application/vnd.github.raw+json",
                f"repos/{REPO}/git/blobs/{spec['sha']}",
            ],
            stdout=subprocess.PIPE,
            check=False,
        )
        if proc.returncode == 0:
            raw = proc.stdout
    if raw is None:
        request = Request(
            f"https://raw.githubusercontent.com/{REPO}/{SHA}/{relative}",
            headers={"User-Agent": "recording-replication"},
        )
        with urlopen(request, timeout=90) as f:
            raw = f.read(spec["bytes"] + 1)
    check(raw, spec)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as f:
        f.write(raw)
    Path(f.name).replace(path)
    return raw


def metadata():
    doc = read()
    if doc["repository"] != REPO or doc["revision"] != SHA:
        raise ValueError("Changed source")
    return doc


def calibration(folder=ROOT, video=False):
    records = metadata()["records"]
    for i, (key, ref) in enumerate(records.items()):
        if i >= 11:
            break
        if ref["role"] not in TRAIN or key >= "20261021_170550":
            raise ValueError("Unexpected held-out item in development set")
        for field in ["tracks", "videos"] if video else ["tracks"]:
            spec = ref[field]
            fetch(folder, spec["file"], spec)
            print(key, ref["role"], field, flush=True)


def read_track(key, folder=ROOT):
    spec = metadata()["records"][key]["tracks"]
    raw = cached(folder / spec["file"], spec)
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        x = np.stack([data[f"c{i}"] for i in range(4)], axis=1)
        fps = float(np.ravel(data["fps"])[0])
    if (
        x.ndim != 4
        or x.shape[1:] != (4, 16, 2)
        or not 3 <= len(x) <= 2000
        or not np.isfinite(x).all()
        or not 1 <= fps <= 240
    ):
        raise ValueError("Unexpected tracks")
    return x.astype(float), fps


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", action="store_true")
    p.add_argument("--folder", type=Path, default=ROOT)
    a = p.parse_args()
    calibration(a.folder, a.video)
