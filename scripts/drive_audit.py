"""Post-score sensitivity of simulated plane contact to the prescribed grip.

The registered reference stays fixed. Test all programs on both failures,
the largest distal error and the first specimen. No new physical data.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks.io import digest, dump, read
from experiments import fixture_data as sim
from experiments.touch import run
from forge.sources import DEFAULT, ROOT

CASES = ("000", "009", "012", "021")
SETTINGS = (
    (20, 4, 1.0),
    (40, 4, 1.0),
    (80, 4, 1.0),
    (160, 4, 1.0),
    (20, 3, 1.0),
    (20, 5, 1.0),
    (80, 5, 1.0),
    (20, 4, 0.5),
    (80, 4, 0.5),
)


def variant(folder, base, power):
    if power == 4:
        return run.DRIVEN
    code = (ROOT / "examples/mujoco/driven.cpp").read_text()
    if code.count("inertia = 1e4,") != 1:
        raise ValueError("Unexpected integration code")
    src = folder / f"base-{power}.cpp"
    exe = folder / f"base-{power}"
    text = code.replace("inertia = 1e4,", f"inertia = 1e{power},")
    if src.exists() and src.read_text() != text:
        raise ValueError("The instrument source changed")
    if not src.exists():
        src.write_text(text)
    if exe.exists():
        return exe
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-O3",
            "-ffp-contract=off",
            "-std=c++17",
            "-I",
            str(base / "include"),
            "-L",
            str(base / "lib"),
            "-Wl,-rpath," + str((base / "lib").resolve()),
            str(src),
            "-lmujoco",
            "-o",
            str(exe),
        ],
        check=True,
    )
    return exe


def inspect(case, root, folder, engines):
    spec = list(sim.specimens(*run.TEST))[int(case)]
    home = root / "reference" / case / "plane"
    record = read(home / "receipt.json")
    if (
        record["motion"] != digest(home / "motion.npz")
        or digest(home / "receipt.json")
        != read(root / "complete.json")["responses"][case + "/plane"]
    ):
        raise ValueError("Different reference")
    with np.load(home / "motion.npz", allow_pickle=False) as stored:
        y, events, grip = stored["xyz"], stored["force"], stored["tracking"]
    for substeps, power, scale in SETTINGS:
        checkpoint = folder / f"{case}-{power}-{substeps}-{scale}.json"
        source = {
            "method": digest(Path(__file__)),
            "original": record["motion"],
            "driver": digest(engines[power]),
            "case": case,
            "scale": scale,
            "steps": substeps,
        }
        if checkpoint.exists():
            stored = read(checkpoint)
            if stored["source"] != source:
                raise ValueError("Different completed sensitivity run")
            yield stored["row"]
            continue
        start = run.clock()
        obj = replace(spec, friction=spec.friction * scale)
        x, f, e, version = sim.generate(
            obj, "plane", folder / str(scale), run.NEW, substeps, engines[power]
        )
        cost = run.cost(start)
        if version.split()[:3] != ["MuJoCo", "3.1.6", "driven"]:
            raise ValueError("Wrong engine")
        if (substeps, power, scale) == (20, 4, 1.0):
            for actual, expected in [(x, y), (f, events), (e, grip)]:
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1.0e-9)
        row, frame = np.unravel_index(f.argmax(), f.shape)
        distances = 1000 * np.linalg.norm(x[:, 2:, 2:12] - y[:, 2:, 2:12], axis=-1)
        row_data = {
            "case": case,
            "substeps": substeps,
            "inertia_kg": 10**power,
            "friction_scale": scale,
            "peak_program": run.NEW[row][0],
            "peak_tick": int(frame),
            "peak_N": float(f.max()),
            "penetration_mm": float(
                1000 * max(0, spec.height + spec.radius - x[..., 2].min())
            ),
            "grip_mm": float(e.max() * 1000),
            "accel_m_s2": max(abs(float(v)) for v in version.split()[-2:]),
            "press_mm": float(distances[1].mean()),
            "six_mm": float(distances[3:].mean()),
            "peak_mm": float(distances.max()),
            "flip": float(np.mean((events[3:, 2:] > 0.005) != (f[3:, 2:] > 0.005))),
            **cost,
        }

        dump(checkpoint, {"source": source, "row": row_data})
        yield row_data


def worker(args):
    k, root, folder, engines = args
    current = []
    folder.mkdir(exist_ok=True)
    for r in inspect(k, root, folder, engines):
        print(
            k,
            r["substeps"],
            r["inertia_kg"],
            r["friction_scale"],
            r["peak_N"],
            flush=True,
        )
        current.append(r)
    return current


def check(rows):
    if len(rows) != len(CASES) * len(SETTINGS) or {
        (
            r["case"],
            int(r["substeps"]),
            int(r["inertia_kg"]),
            float(r["friction_scale"]),
        )
        for r in rows
    } != {(k, j, 10**p, s) for k in CASES for j, p, s in SETTINGS}:
        raise ValueError("Missing grip sensitivity checks")
    for r in rows:
        if not all(
            np.isfinite(float(v)) and float(v) >= 0
            for k, v in r.items()
            if k not in ("case", "peak_program")
        ):
            raise ValueError("Invalid sensitivity cell")
        if (
            r["peak_program"] not in [s[0] for s in run.NEW]
            or not 2 <= int(r["peak_tick"]) <= 160
            or not 0 <= float(r["flip"]) <= 1
            or max(float(r[n]) for n in ("six_mm", "press_mm"))
            > float(r["peak_mm"]) + 1.0e-9
        ):
            raise ValueError("Bad motion bounds")
        if (
            int(r["substeps"]) == 20
            and int(r["inertia_kg"]) == 10000
            and float(r["friction_scale"]) == 1.0
        ) and (
            max(float(r[v]) for v in ("press_mm", "six_mm", "peak_mm", "flip")) > 1.0e-6
        ):
            raise ValueError("Mismatched original replay")
    print("Grip sensitivity", len(rows), "configurations")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=DEFAULT / "mujoco")
    p.add_argument("--root", type=Path, default=DEFAULT / "touch")
    p.add_argument("--out", type=Path, default=DEFAULT / "press-audit")
    p.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=1)
    p.add_argument(
        "--resume",
        action="store_true",
        help="Check and reuse complete sensitivity receipts",
    )
    args = p.parse_args()
    if (
        not args.out.resolve().is_relative_to(DEFAULT.resolve())
        or args.out.exists() != args.resume
    ):
        p.error("Choose a new folder under work/")
    if (
        run.fingerprints() != read(run.LOCK)
        or digest(run.DRIVEN) != read(args.root / "inputs.json")["study"]["driven"]
    ):
        raise ValueError("Rerun the paired study with the current build")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=args.resume)
    folder = args.out / "instruments"
    marker = args.out / "identity.json"
    identity = {
        "method": digest(Path(__file__)),
        "source": digest(args.root / "complete.json"),
        "driver": digest(run.DRIVEN),
    }
    if args.resume:
        if read(marker) != identity:
            raise ValueError("Different reference, method or source")
    else:
        dump(marker, identity)
    if (args.out / "sensitivity.csv").exists():
        raise FileExistsError("Retain the completed table")
    folder.mkdir(exist_ok=True)
    engines = {
        power: variant(folder, args.base, power)
        for power in sorted({v for _, v, _ in SETTINGS})
    }
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        submitted = [(k, args.root, args.out / k, engines) for k in CASES]
        rows = [r for block in pool.map(worker, submitted) for r in block]
    check(rows)
    with (args.out / "sensitivity.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
