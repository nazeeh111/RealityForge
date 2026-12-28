"""Read ONLY the two specified public studies. Nothing executes the downloaded code."""

from __future__ import annotations
from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
import os
import pickle
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "work"
REVS = {
    "DEFORM": "b73b8b8ecc033caefa693fab7898741d4e6dbeff",
    "DEFT": "fe66a24058fc3e7ae8bf7a95a89a547775bea620",
}
DEV = ("DLO1", "DLO4", "BDLO2", "BDLO4")
TEST = ("DLO2", "DLO3", "DLO5", "BDLO1", "BDLO3", "BDLO5", "BDLO6")
# (attachment index in the unpadded array, number of new landmarks)
BRANCHES = {
    "BDLO1": [(4, 4), (8, 3)],
    "BDLO2": [(4, 4), (7, 4)],
    "BDLO3": [(4, 2), (7, 3)],
    "BDLO4": [(4, 2), (8, 2)],
    "BDLO5": [(5, 3), (12, 3)],
    "BDLO6": [(2, 4), (7, 2), (7, 3)],
}
MID = {"BDLO1": 2, "BDLO3": 3}


def layout(name, middle=False):
    if name not in DEV + TEST:
        raise ValueError("Unknown specimen")
    p = 13 if name.endswith("LO1") else 12
    chains = [list(range(p))]
    n = p
    for root, count in BRANCHES.get(name, []):
        chains.append([root, *range(n, n + count)])
        n += count
    grips = ([MID[name]] if middle else [0, 1]) + [p - 2, p - 1]
    return chains, grips, n


def acquire(root=DEFAULT, repos=tuple(REVS)):
    """Clone into new paths only. Verify the revision again on reuse."""
    for name in repos:
        sha = REVS[name]
        target = Path(root) / name
        if not target.exists():
            target.mkdir(parents=True)

            def git(*args):
                subprocess.run(["git", "-C", str(target), *args], check=True)

            git("init", "-q")
            git(
                "fetch",
                "--depth=1",
                "https://github.com/roahmlab/" + name + ".git",
                sha,
            )
            git("checkout", "-q", "--detach", sha)
        verify(target, name)


def verify(target, name):
    def query(*args):
        return subprocess.check_output(
            ["git", "-C", str(target), *args], text=True
        ).strip()

    if query("rev-parse", "HEAD") != REVS[name]:
        raise ValueError(
            f"Expected {name} revision {REVS[name]} in {target}. Use a fresh data directory."
        )
    tracked = (
        ["dataset", "save_model", "deft", "scripts"] if name == "DEFT" else ["data_set"]
    )
    if query("status", "--porcelain", "--untracked-files=all", "--", *tracked):
        raise ValueError(
            "The recorded inputs or reference code changed. Use a fresh data directory."
        )
    # Check actual bytes independently of index flags and timestamps. Ignored
    # files cannot silently supply an extra input or shadow a Python module.
    expected = {}
    for line in query("ls-tree", "-r", REVS[name], "--", *tracked).splitlines():
        info, relative = line.split("\t", 1)
        mode, kind, oid = info.split()
        if kind != "blob" or mode not in ("100644", "100755"):
            raise ValueError("Unsupported upstream tree entry")
        expected[relative] = oid
    for folder in tracked:
        for parent, subdirs, files in os.walk(target / folder):
            for d in subdirs:
                if (Path(parent) / d).is_symlink():
                    raise ValueError("Upstream directory symlink")
            for file in files:
                path = Path(parent) / file
                relative = path.relative_to(target).as_posix()
                if path.is_symlink() or not path.is_file():
                    raise ValueError("Unsupported upstream input")
                blob = path.read_bytes()
                git_id = hashlib.sha1(
                    b"blob " + str(len(blob)).encode() + b"\0" + blob
                ).hexdigest()
                if expected.pop(relative, None) != git_id:
                    raise ValueError("Unverified file " + relative)
    if expected:
        raise ValueError("Incomplete study checkout")


# The source files are nested lists of floats or little-endian NumPy float64
# scalars. Never resolve globals from the input, including NumPy callables.
class _F64:
    def __init__(self, field, align=False, copy=True):
        if field != "f8":
            raise ValueError("Only float64 metadata are accepted")

    def __setstate__(self, fields):
        if fields != (3, "<", None, None, None, -1, -1, 0):
            raise ValueError("Unexpected scalar format")


def _scalar(dtype, data):
    if type(dtype) is not _F64 or type(data) is not bytes or len(data) != 8:
        raise ValueError("Unexpected scalar")
    import struct

    return struct.unpack("<d", data)[0]


class _Numeric(pickle.Unpickler):
    def find_class(self, module, name):
        if (
            module in ("numpy.core.multiarray", "numpy._core.multiarray")
            and name == "scalar"
        ):
            return _scalar
        if (module, name) == ("numpy", "dtype"):
            return _F64
        raise ValueError("Only numeric study files are supported")


def decode(blob, specimen):
    """Restricted to pinned upstream inputs. User imports use JSON or CSV."""
    if len(blob) > 1_000_000:
        raise ValueError("Study file exceeds the expected size")
    raw = _Numeric(io.BytesIO(blob)).load()
    n = layout(specimen)[-1]
    a = np.asarray(raw, dtype=np.float64)
    if specimen.startswith("B"):
        a = a.reshape(3, 500, n).transpose(1, 2, 0)
        a = a[..., [2, 0, 1]] * ([1, -1, 1] if specimen == "BDLO6" else [-1, -1, 1])
    else:
        a = a.transpose(0, 2, 1)
    if a.shape != (500, n, 3) or not np.isfinite(a).all() or np.max(np.abs(a)) > 10:
        raise ValueError(f"Invalid 100 Hz capture, dimensions {a.shape}")
    return np.ascontiguousarray(a)


@dataclass(frozen=True)
class Source:
    specimen: str
    path: Path
    middle: bool = False

    @property
    def label(self):
        return "/".join(self.path.parts[-3:])

    def read(self):
        return decode(self.path.read_bytes(), self.specimen)

    def digest(self):
        return hashlib.sha256(self.path.read_bytes()).hexdigest()


def clips(specimen, split="train", middle=False, root=DEFAULT):
    layout(specimen, middle)
    if split not in ("train", "eval"):
        raise ValueError("Unknown partition")
    base = "DEFT/dataset" if specimen.startswith("B") else "DEFORM/data_set"
    directory = (
        Path(root) / base / (specimen + ("_mid_clamp" if middle else "")) / split
    )
    files = [Source(specimen, p, middle) for p in sorted(directory.glob("*.pkl"))]
    if not files:
        raise FileNotFoundError(
            f"No recordings at {directory}. See the data download instructions."
        )
    return files
