"""Matched post hoc noise comparison on the already scored motion inventory.

This is a replay of all schedules at common site-by-time disturbances.
The predictor receives each stream separately and is never fitted to it.
"""

from __future__ import annotations

import argparse
import ctypes
import gzip
import io
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from benchmarks.io import digest, dump, read
from experiments.sweep.data import files, fit_set, get_trial, manifest, packet
from experiments.sweep.forecast import seal
from experiments.sweep.method import BASES, prepare, specs
from experiments.sweep.packet import residual, scored
from experiments.sweep.roster import NAMES, verify
from forge.projection import project
from forge.readout import fit_family, stationary_sd
from forge.sources import DEFAULT, ROOT
from forge.world import edges

SEED = 431298
REPEATS = 8
LEVELS = (1, 3, 10)  # mm per axis
REFERENCES = (
    "native/batch.cpp",
    "native/batch.mk",
    "forge/readout.py",
    "scripts/matched.py",
    "results/sweep/decision.json",
)
COLUMNS = "object,clip,draw,sd_mm,method,mm,response_mm\n"


def fingerprint():
    return {f: digest(ROOT / f) for f in REFERENCES}


def estimate(name, repeat):
    """A single independent 100-XYZ stationary sample per replicate/rig.

    The same underlying standard normal variates are rescaled across levels.
    A separate seed domain keeps the targets out of the estimated SD.
    """
    rng = np.random.default_rng([SEED, 0, NAMES.index(name), repeat])
    hold = rng.normal(size=(100, 3))
    return stationary_sd(hold)


def noise(name, key, repeat, shape):
    rng = np.random.default_rng([SEED, 1, NAMES.index(name), int(key), repeat])
    return rng.normal(size=shape)


@lru_cache(maxsize=1)
def kernel():
    lib = ctypes.CDLL(str(ROOT / "build/batch.so"))
    func = lib.rf_project_batch
    ptr = np.ctypeslib.ndpointer
    func.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ptr(np.int32, flags="C_CONTIGUOUS"),
        ptr(np.float64, flags="C_CONTIGUOUS"),
        ptr(np.float64, flags="C_CONTIGUOUS"),
        ptr(np.float64, flags=("C_CONTIGUOUS", "WRITEABLE")),
    ]
    func.restype = ctypes.c_int
    return func


class Projector:
    def __init__(self, t, rest):
        self.frames, self.n = t.driver.shape[:2]
        self.spans = np.require(edges(t.chains), np.int32, ["C", "A"])
        self.fixed = np.require(t.driver[0, :, 0], np.float64, ["C", "A"])
        self.rest = np.require(rest, np.float64, ["C", "A"])
        if (
            self.spans.shape != (self.n - 1, 2)
            or self.fixed.shape != (self.n,)
            or self.rest.shape != (self.n - 1,)
            or not np.all(t.driver[:, :, 0] == self.fixed)
        ):
            raise ValueError("Use a fixed grip mask and one rest length per edge")
        self.func = kernel()

    def apply(self, raw):
        out = np.require(raw, np.float64, ["C", "W", "A"])
        if out.shape != (self.frames, self.n, 3):
            raise ValueError("Unexpected prediction shape")
        if self.func(self.frames, self.n, self.spans, self.rest, self.fixed, out):
            raise ValueError("Rejected projection dimensions or settings")
        return out


def evaluate(q, target):
    e = 1000 * (q[2:] - target[2:])
    mm = np.sqrt(np.einsum("ijk,ijk->ij", e, e)).mean()
    d = e[10:] - e[:-10]
    motion = np.sqrt(np.einsum("ijk,ijk->ij", d, d)).mean()
    if not np.isfinite(mm + motion) or np.max(np.abs(q)) > 10:
        raise ValueError("Non-finite or unstable result")
    return mm, motion


def calibrate(name, ts, ys, levels):
    system = prepare(ts, ys, name)
    first = ts[0]
    bases = [system.prior(t) for t in ts]
    filters = {}
    for base in BASES:
        errors = [
            residual(t, b[base], y) for t, b, y in zip(ts, bases, ys, strict=True)
        ]
        for mode, (source, plan, variant) in specs(first).items():
            if variant != "learn" or mode == "slow":
                continue
            group = fit_family(ts, errors, system.rest, levels, plan=plan)
            old = system.heads[base][mode][1]
            np.testing.assert_allclose(
                group[0.0].coef, old.coef, atol=1.0e-12, rtol=1.0e-11
            )
            filters[base + "_" + mode] = (base, source, group)
    return system, filters


def row_stream(folder, name, t, row):
    """Load each approved input from its own file, keeping matched noise."""
    plans = {
        source: plan
        for mode, (source, plan, v) in specs(t).items()
        if v == "learn" and mode != "slow"
    }
    clean = {key: packet(folder, row, key) for key in plans}
    indices = {key: p.index(t) for key, p in plans.items()}
    yield -1, 0, clean
    for r in range(REPEATS):
        draw = noise(name, row["key"], r, (len(t.driver), len(t.start[0]), 3))
        site_noise = {key: draw[index] for key, index in indices.items()}
        for sd in LEVELS:
            yield (
                r,
                sd,
                {key: v + site_noise[key] * (sd / 1000.0) for key, v in clean.items()},
            )


def run_object(root, output, name, meta, data, limit=None):
    start = process_time()
    coeffs = [estimate(name, i) for i in range(REPEATS)]
    levels = [0.0] + [sd * v / 1000.0 for sd in LEVELS for v in coeffs]
    folder = root / name
    ts, ys = fit_set(folder, meta, data)
    system, filters = calibrate(name, ts, ys, levels)
    calibration = process_time() - start
    print(name, "calibrated", round(calibration, 2), "CPU seconds", flush=True)
    replay = 0.0
    receipts = read(folder / "commitment.json")["commits"]
    dest = io.StringIO()
    count = 0
    maximum = 0.0
    for row in data["clips"][:limit]:
        key = row["key"]
        part = output / "checkpoints" / name / (key + ".json")
        if part.exists():
            prior = read(part)
            if (
                prior["input"] != row["input"]
                or prior["seal"] != receipts[key]["sensor"]
                or prior["saved"] != digest(part.with_suffix(".gz"))
            ):
                raise ValueError("Changed motion while resuming")
            dest.write(gzip.decompress(part.with_suffix(".gz").read_bytes()).decode())
            count += prior["count"]
            maximum = max(maximum, prior["maximum"])
            replay += prior["cpu_s"]
            continue
        ready = process_time()
        before = dest.tell()
        old = count
        t = get_trial(folder, meta, row)
        priors = system.prior(t)
        projection = Projector(t, system.rest)
        mask = scored(t)
        path = folder / "predicted" / (key + ".npz")
        if digest(path) != receipts[key]["sensor"]:
            raise ValueError("Original prediction changed")
        truth = files(folder / "outcomes" / (key + ".npz"), row["truth"], ["y"])["y"][
            :, mask
        ]
        with np.load(path, allow_pickle=False) as check:
            for rep, sd, streams in row_stream(folder, name, t, row):
                level = sd * coeffs[rep] / 1000.0 if sd else 0.0
                for method, (base, source, group) in filters.items():
                    raw = group[level].apply(t, priors[base], streams[source], False)
                    if key == "000" and rep in (-1, 0):
                        ref = project(raw, t, system.rest)
                    result = projection.apply(raw)
                    if key == "000" and rep in (-1, 0):
                        np.testing.assert_allclose(result, ref, atol=1e-11, rtol=0.0)
                    z = result[:, mask]
                    if not sd:
                        diff = float(abs(z - check[method]).max())
                        if not np.isfinite(diff) or diff > 1e-6:
                            raise ValueError(
                                "Nominal replay deviates from sealed result"
                            )
                        maximum = max(maximum, diff)
                    position, motion = evaluate(z, truth)
                    dest.write(
                        f"{name},{key},{rep},{sd},{method},{position:.9f},{motion:.9f}\n"
                    )
                    count += 1
        elapsed = process_time() - ready
        replay += elapsed
        part.parent.mkdir(exist_ok=True, parents=True)
        chunk = part.with_suffix(".gz")
        chunk.write_bytes(gzip.compress(dest.getvalue()[before:].encode(), mtime=0))
        dump(
            part,
            {
                "input": row["input"],
                "seal": receipts[key]["sensor"],
                "saved": digest(chunk),
                "maximum": maximum,
                "count": count - old,
                "cpu_s": elapsed,
            },
        )
        if (int(key) + 1) % 5 == 0:
            print(
                name,
                key,
                count,
                "scores",
                round(process_time() - start, 2),
                "CPU seconds",
                flush=True,
            )
    out = output / (name + ".csv.gz")
    tmp = out.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(dest.getvalue().encode(), mtime=0))
    os.replace(tmp, out)
    item = {
        "name": name,
        "calibration_cpu_s": calibration,
        "replay_cpu_s": replay,
        "rows": count,
        "repeats": REPEATS,
        "calibration_sd_ratio": coeffs,
        "maximum_nominal_gap_m": maximum,
        "digest": digest(out),
        "chosen_in_original_calibration": system.selected,
        "code": fingerprint(),
    }
    dump(output / (name + ".json"), item)
    print(name, count, "complete", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=DEFAULT / "sweep")
    p.add_argument("--out", type=Path, default=DEFAULT / "matched")
    p.add_argument("--jobs", type=int, choices=range(1, 9), default=1)
    p.add_argument(
        "--smoke", action="store_true", help="Only two clips for engineering checks"
    )
    o = p.parse_args()
    mark = perf_counter()
    roster = verify()
    rows = manifest(o.run)
    o.out.mkdir(exist_ok=True, parents=True)
    if read(o.run / "sealed.json") != seal(o.run):
        raise ValueError("Expected original sealed predictions")
    header = {
        "code": fingerprint(),
        "smoke": o.smoke,
        "seed": SEED,
        "repeats": REPEATS,
        "levels_mm": list(LEVELS),
        "post_hoc": True,
    }
    marker = o.out / "run.json"
    if marker.exists():
        if read(marker) != header:
            raise ValueError("Use a new output location after changes")
    elif any(o.out.iterdir()):
        raise ValueError("Expected an empty folder")
    else:
        dump(marker, header)
    names = ("DLO2", "BDLO1") if o.smoke else NAMES
    with ProcessPoolExecutor(max_workers=o.jobs) as pool:
        queue = []
        for name in sorted(
            names, key=lambda nm: -len(rows[nm]["clips"]) * roster[nm]["points"]
        ):
            receipt = o.out / (name + ".json")
            if receipt.exists():
                data = read(receipt)
                if data["code"] != header["code"] or data["digest"] != digest(
                    o.out / (name + ".csv.gz")
                ):
                    raise ValueError("Resume mismatch")
                print("Verified", name, flush=True)
            else:
                queue.append(
                    pool.submit(
                        run_object,
                        o.run,
                        o.out,
                        name,
                        roster[name],
                        rows[name],
                        1 if o.smoke else None,
                    )
                )
        for job in queue:
            job.result()
    print("Complete, invocation wall seconds", perf_counter() - mark)


if __name__ == "__main__":
    main()
