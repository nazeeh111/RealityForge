"""Retrospective limit when a different convex mixture is allowed at every tick."""

from __future__ import annotations

import argparse
import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np

from benchmarks.io import digest, dump, read
from experiments.clearance.score import write
from experiments.expansion import lab, method, run
from experiments.offset import method as archive
from forge.sources import DEFAULT, ROOT
from scripts import check_blends as earlier
from scripts.check_board import require

CODE = ROOT / "native/instant.cpp"
HOME = ROOT / "results/exploratory/blends"
IDS = earlier.LIB["original"]


@lru_cache(maxsize=1)
def optimizer():
    lib = ctypes.CDLL(str(ROOT / "build/instant.so")).rf_instant
    lib.argtypes = [ctypes.c_int] * 3 + [
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    ] * 2
    lib.restype = ctypes.c_int
    return lib


def solve(err):
    e = np.ascontiguousarray(err, np.float64)
    require(e.ndim == 4 and e.shape[2] == 3, "Use frame, point, coordinate, model")
    f, p, _, k = e.shape
    require(1 <= f <= 3000 and 1 <= p <= 96 and 1 <= k <= 13, "Bad input dimensions")
    w = np.zeros((f, 2, k))
    require(optimizer()(f, p, k, e, w) == 0, "Unusable positions")
    require(
        np.all(w >= 0.0) and np.allclose(w.sum(2), 1.0, rtol=0, atol=1e-10),
        "Not simplex coefficients",
    )
    return w


def evaluate(err, weights):
    """Direct supporting projections at each tick, in mm."""
    y = np.einsum("tpdk,tsk->tspd", err, weights)
    dirs = y[:, 1] / np.maximum(1e-7, np.linalg.norm(y[:, 1], axis=-1, keepdims=True))
    dirs *= 1.0 - 1e-12
    require(np.max(np.linalg.norm(dirs, axis=2)) <= 1.0, "Bad dual direction")
    lower = np.einsum("tpdk,tpd->tk", err, dirs).min(1) / err.shape[1]
    lower = np.maximum(0, lower)
    upper = np.linalg.norm(y[:, 0], axis=-1).mean(1)
    require(np.all(lower <= upper + 1e-8), "Invalid interval")
    return lower, upper


def run_case(k, bank, obs):
    for h, truth in zip(earlier.SIDES, obs, strict=True):
        x = 1000 * truth[3:, 2:, 2:12]
        for j, move in enumerate(earlier.MOVES):
            e = (bank.y[IDS, j] - x[j]).transpose(1, 2, 3, 0)
            w = solve(e)
            a, b = evaluate(e, w)
            # Independently check every tick using the single-pose verifier.
            for pos, wi, l, u in zip(e, w, a, b, strict=True):
                lo, hi, _ = earlier.hull.certify(pos.transpose(2, 0, 1), wi[0], wi[1])
                if abs(lo - l) > 1e-7 or abs(hi - u) > 1e-7:
                    raise ValueError("Inconsistent projections")
            yield {
                "case": k,
                "side": h,
                "move": move,
                "lower": float(a.mean()),
                "upper": float(b.mean()),
                "peak_gap": float((b - a).max()),
                "wider_than_point01": int((b - a > 0.01).sum()),
            }


def generate(root, dest):
    require(
        not dest.exists() and dest.resolve().is_relative_to(DEFAULT.resolve()),
        "Use a new folder in work/",
    )
    base = root / "results/receipt.json"
    doc = read(base)
    require(
        doc["method"] == read(run.LOCK) == run.freeze() and not doc["dev"],
        "Use complete study",
    )
    for k, file in [
        ("nominal", "templates/complete.json"),
        ("reference", "outcomes/complete.json"),
        ("issued", "committed.json"),
    ]:
        require(doc[k] == digest(root / file), "Changed inputs")
    run.simulations(root, False, True)
    library = archive.train()
    begin = lab.old.clock()
    results = []
    for s in lab.old.scene.sim.specimens(*run.TEST):
        k = f"{s.idx:03d}"
        b = method.forecast(root, k, run.trial(root, k), library)
        require(
            b.stamp() == read(root / "issued" / (k + ".json"))["commitment"],
            "Changed forecasts",
        )
        obs, _ = lab.load(root, s, lab.TRUTH)
        results.extend(run_case(k, b, obs))
        print("Checked every frame", k, lab.old.cost(begin), flush=True)
    write(dest, {"frames.csv": results})
    dump(
        dest / "frame-receipt.json",
        {
            "study": digest(base),
            "program": digest(Path(__file__)),
            "native": digest(CODE),
            "checker": digest(Path(earlier.hull.__file__)),
            "source": digest(dest / "frames.csv"),
            "cost": lab.old.cost(begin),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=lab.HOME / "test")
    parser.add_argument("--out", type=Path, default=DEFAULT / "frame-audit")
    args = parser.parse_args()
    generate(args.study, args.out)
