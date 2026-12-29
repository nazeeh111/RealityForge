"""A separate high-cost replay in MuJoCo 3.1.6 with delayed fixture angles.

Use the registered third-party scene generator and a locally built native
driver. No fitter or per-frame tangent from the upstream replay is run.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from types import ModuleType

import numpy as np

from benchmarks.io import digest, dump, read
from forge.optical import center
from forge.sources import ROOT

from . import data, evaluate, metrics, source

LIBRARY = "google-deepmind/mujoco"
PLUGIN = {
    "cable.cc": "d974643929f0035ede0ab0e012d54d652bd3b403",
    "cable.h": "bf2bf75d7751e377f4ebc389ab0622011ea7f173",
    "elasticity.cc": "da95793e6938ceed93c4faaee6797cfb8f31d387",
    "elasticity.h": "fa70e3569e986e63fd8c7984351c152cb5cf73de",
}
NATIVE = ROOT / "build/table"


def plugin(base, download=False):
    import hashlib

    for name, sha in PLUGIN.items():
        path = base / "plugin" / "elasticity" / name
        if path.exists():
            z = path.read_bytes()
        elif download:
            z = subprocess.check_output(
                [
                    "gh",
                    "api",
                    "-H",
                    "Accept: application/vnd.github.raw+json",
                    f"repos/{LIBRARY}/git/blobs/{sha}",
                ]
            )
        else:
            raise FileNotFoundError("Missing native cable plugin. See docs/board.md.")
        if hashlib.sha1(b"blob " + str(len(z)).encode() + b"\0" + z).hexdigest() != sha:
            raise ValueError("Wrong plugin revision")
        if not path.exists():
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("xb") as f:
                f.write(z)


def upstream(folder):
    path = "mujoco/simulate.py"
    src = source.fetch(folder, path, source.metadata()["source"][path])
    m = ModuleType("fixture_source")
    exec(compile(src, path, "exec"), m.__dict__)  # noqa: S102  inspected, verified generator
    return m


def controls(pose, ends, q, generator):
    # Orient the module once from the second initial shape. Supply ONLY
    # the delayed change thereafter. Use the mean socket offset at the hub.
    tangents = np.diff(pose, axis=1)
    v = np.vstack((tangents[:, 0].mean(0), tangents[:, -1]))
    initial = np.arctan2(v[:, 1], v[:, 0]) + np.pi / 2.0
    sockets = np.vstack(
        (np.mean(generator.HUB_CAVS, axis=0), np.tile(generator.PLUG_CAV, (4, 1)))
    )
    if len(q) < 2 or np.any(q[:2] != 0.0):
        raise ValueError("Initial turns must be zero")
    theta = q[np.maximum(0, np.arange(len(ends)) - 1)]
    x = theta + initial
    offsets = np.stack(
        [
            np.cos(x) * sockets[:, 0] - np.sin(x) * sockets[:, 1],
            np.sin(x) * sockets[:, 0] + np.cos(x) * sockets[:, 1],
        ],
        axis=-1,
    )
    return np.concatenate((center(ends) - offsets, theta[:, :, None]), axis=2)


def simulate(pose, ends, q, generator, work):
    if (
        pose.shape != (4, 16, 2)
        or ends.shape != (len(q), 4, 2, 2)
        or q.shape != (len(q), 5)
    ):
        raise ValueError("Expected the second pose and 5 fixtures")
    xml = generator.build_xml(pose[:, None])
    u = controls(pose, ends, q, generator)[1:]
    # The state at t=1 settles for 300 steps. Then 500 steps per tick.
    model = xml.encode("utf-8")
    p = subprocess.run(
        [str(NATIVE)],
        input=len(model).to_bytes(4, "little") + model + u.astype("<f8").tobytes(),
        capture_output=True,
        cwd=work,
        check=False,
    )
    if p.returncode:
        if p.returncode in (6, 8) or 32 <= p.returncode < 64:
            return None, p.returncode
        raise RuntimeError(
            f"MuJoCo driver error {p.returncode} {p.stderr.decode()[:180]}"
        )
    x = np.frombuffer(p.stdout, "<f8").reshape(len(u), 4, 16, 3)
    return x, 0


def order(dev):
    keys = data.names(dev)[1]
    first = {}
    for name in keys:
        first.setdefault(name[:8], name)
    return list(first.values()) + [k for k in keys if k not in first.values()]


def replay(run, dev, folder, base, mode, part=0, parts=1):
    if not 0 <= part < parts <= 25:
        raise ValueError("Use zero-based nonoverlapping part indices")
    obs = data.following(run, "observations", dev)
    plugin(base)
    gen = upstream(folder)
    root = run / "table"
    root.mkdir(exist_ok=True)
    for j, key in enumerate(order(dev)):
        if mode == "sample" and j >= (1 if dev else 3):
            break
        if j % parts != part:
            continue
        payload = root / (key + ".npz")
        stamp = root / (key + ".json")
        context = {
            "observations": digest(run / "observations.json"),
            "binary": digest(NATIVE),
        }
        if stamp.exists():
            proof = read(stamp)
            if proof["context"] != context:
                raise ValueError("Incompatible replay")
            data.retrieve(payload, proof["digest"], ("xyz",))
            print("verified replay", key, flush=True)
            continue
        t = data.field(obs, run, key, "start")["start"][1]
        ends = data.field(obs, run, key, "driver")["ends"]
        q = data.field(obs, run, key, "turns")["turns"]
        a = data.clock()
        xyz, code = simulate(t, ends, q, gen, root)
        cost = data.elapsed(a)
        z = data.deposit(payload, xyz=xyz if not code else np.empty(0))
        dump(stamp, {"context": context, "cost": cost, "digest": z, "code": code})
        print("table", key, code, cost, flush=True)


def compare(run, dev, folder, report):
    data.following(run, "references", dev)
    keys = order(dev)
    n = 1 if dev else 3
    root = run / "table"
    if not (report / "receipt.json").exists():
        raise ValueError("Score the other methods first")
    receipt = read(report / "receipt.json")
    if receipt["dev"] != dev or receipt["seals"]["references"] != digest(
        run / "references.json"
    ):
        raise ValueError("Mismatched report")
    if not all((root / (k + ".json")).exists() for k in keys):
        keys = keys[:n]
    checked = {}
    for k in keys:
        proof = read(root / (k + ".json"))
        if proof["context"] != {
            "observations": digest(run / "observations.json"),
            "binary": digest(NATIVE),
        }:
            raise ValueError("Wrong source")
        z = data.retrieve(root / (k + ".npz"), proof["digest"], ("xyz",))["xyz"]
        checked[k] = (proof, z)
    rows = []
    for j, (k, (proof, x)) in enumerate(checked.items()):
        y = data.checked_track(k, folder)
        pred = y[:2].copy()
        a = b = c = ""
        if proof["code"]:
            pred = np.full_like(y, np.nan)
        else:
            pred = np.concatenate((pred, x[1:, :, :, :2]))
            gap = metrics.length(1000.0 * (pred[2:, :, [0, -1]] - y[2:, :, [0, -1]]))
            a, b = float(gap.mean()), float(gap.max())
            c = float(np.max(x[1:, :, :, 2]) - np.min(x[1:, :, :, 2]))
        r = metrics.evaluate(pred, y, metrics.before(y))
        rows.append(
            {
                "record": k,
                "sentinel": int(j < n),
                "status": proof["code"],
                **proof["cost"],
                "endpoint_mm": a,
                "peak_endpoint_mm": b,
                "simulated_z_range_m": c,
                **r,
            }
        )
    evaluate.write(report / ("table.csv" if len(keys) > n else "sample.csv"), rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["plugin", "sample", "all", "score"])
    p.add_argument("--base", type=Path, default=ROOT / "work/mujoco")
    p.add_argument("--folder", type=Path, default=source.ROOT)
    p.add_argument("--run", type=Path, default=data.RUN)
    p.add_argument("--report", type=Path)
    p.add_argument("--development", action="store_true")
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    a = p.parse_args()
    if a.mode == "plugin":
        plugin(a.base, True)
    elif a.mode == "score":
        if not a.report:
            p.error("Supply --report")
        compare(a.run, a.development, a.folder, a.report)
    else:
        replay(a.run, a.development, a.folder, a.base, a.mode, a.part, a.parts)


if __name__ == "__main__":
    main()
