"""Fetch only pinned public numerical blocks. Never execute upstream code."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import struct
import subprocess
import urllib.request
from pathlib import Path

import numpy as np

from forge.sources import DEFAULT

REV = "716bffceb7f72e6443b9b495a46845885bea9c7b"
REPO = "Li71226006/CD-CJME"
BLOBS = {
    "train": ("trainData.mat", 1120208, "afea8b084c09f34cc94a2ac9ed173a67dd98679f"),
    "10": ("validationData.mat", 1120208, "780ecacfe008bc6fa6c444848cd3c45814358cd8"),
    "15": ("testData.mat", 1120208, "6dedfc7628bfd67d81be1d04e80bf546f6d39eaf"),
    "inventory": ("data0-15.mat", 3360992, "e9bffd9688fb0737a48c34a231b28f0e46787b7b"),
}
RAW = DEFAULT / "joint-source"


def validate(tag, b):
    name, size, sha = BLOBS[tag]
    actual = hashlib.sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest()
    if len(b) != size or actual != sha:
        raise ValueError(f"Changed upstream file {name}")
    return b


def fetch(tag, root=RAW):
    name, _, sha = BLOBS[tag]
    path = root / name
    if path.exists():
        return validate(tag, path.read_bytes())
    endpoint = f"repos/{REPO}/git/blobs/{sha}"
    request = urllib.request.Request(
        "https://api.github.com/" + endpoint,
        headers={"Accept": "application/vnd.github+json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as data:
            payload = json.loads(data.read(6000000))
    except (OSError, ValueError):
        # GitHub CLI can use an existing login for API rate limits.
        payload = json.loads(
            subprocess.check_output(["gh", "api", endpoint], timeout=120)
        )
    if payload.get("encoding") != "base64" or payload.get("sha") != sha:
        raise ValueError("Expected a GitHub blob")
    b = validate(tag, base64.b64decode(payload["content"]))
    root.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as f:
        f.write(b)
    return b


def numeric(b):
    """Small MAT v5 reader for the four known uncompressed float64 files."""

    def take(data, offset, expected):
        if offset + 8 > len(data):
            raise ValueError("Truncated matrix tag")
        ident, len_bytes = struct.unpack_from("<II", data, offset)
        end = offset + 8 + len_bytes
        stop = (end + 7) & ~7
        if ident != expected or stop > len(data):
            raise ValueError("Wrong or truncated MAT element")
        return data[offset + 8 : end], stop

    if b[124:128] != b"\x00\x01IM" or not b.startswith(b"MATLAB 5.0 MAT-file"):
        raise ValueError("Expected little-endian MAT v5")
    out = {}
    index = 128
    while index < len(b):
        body, index = take(b, index, 14)
        flags, j = take(body, 0, 6)
        dims, j = take(body, j, 5)
        name, j = take(body, j, 1)
        values, j = take(body, j, 9)
        key = name.decode("ascii").strip(" ")
        if len(dims) not in (8, 12):
            raise ValueError("Unknown array rank")
        shape = tuple(int(x) for x in np.frombuffer(dims, dtype="<i4"))
        if (
            shape not in ((5000, 7), (4, 5000, 7))
            or flags != struct.pack("<II", 6, 0)
            or j != len(body)
            or not key.isidentifier()
            or key in out
            or len(values) != np.prod(shape) * 8
        ):
            raise ValueError("Unexpected matrix metadata")
        a = np.frombuffer(values, dtype="<f8").reshape(shape, order="F")
        if not np.isfinite(a).all():
            raise ValueError("Invalid measurement")
        out[key] = a
    if not out:
        raise ValueError("No matrices")
    return out


def split(tag, root=RAW):
    a = numeric(fetch(tag, root))
    if len(a) != 1:
        raise ValueError("One named matrix required per split")
    v = next(iter(a.values()))
    if v.shape != (4, 5000, 7):
        raise ValueError("Wrong number of runs or channels")
    return np.ascontiguousarray(v)


def audit(root=RAW):
    """Only at scoring. Independently confirm every assigned trial and load."""
    named = numeric(fetch("inventory", root))
    seen = set()
    labels = {}
    for part, loads in (("train", [0, 0, 5, 5]), ("10", [10] * 4), ("15", [15] * 4)):
        labels[part] = []
        for take, mass in zip(split(part, root), loads, strict=True):
            matches = [k for k, v in named.items() if np.array_equal(v, take)]
            if (
                len(matches) != 1
                or matches[0] in seen
                or not matches[0].startswith(f"gujiqian{mass}_")
            ):
                raise ValueError("Load, split or trial identity mismatch")
            seen.add(matches[0])
            labels[part].append(matches[0])
    if seen != set(named) or len(seen) != 12:
        raise ValueError("Incomplete or duplicated trials")
    return labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RAW)
    opt = parser.parse_args()
    train = split("train", opt.source)
    print("Four training trials only", train.shape)
