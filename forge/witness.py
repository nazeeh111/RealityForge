"""Locate unavoidable residuals on a completed motion, allowing a shared zero.

An audit is retrospective. Nothing in this module supplies a forecaster with
future observations. The optimizer proposes rational weights and contrasts.
Checking them needs the mechanics solver but does not call the optimizer.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .endpoint_lab import boundary
from .instrument import require
from .lab import replay
from .world import Model, Trial, solve

D = 1_000_000
LIMIT = 100_000_000
FORMAT = "realityforge.witness/1"


@dataclass
class Residuals:
    tick: np.ndarray
    mark: np.ndarray
    um: np.ndarray

    def __post_init__(self):
        n = len(self.mark)
        require(
            self.tick.shape == self.mark.shape == (n,)
            and self.um.ndim == 3
            and self.um.shape[:2] == (n, 3)
            and 1 <= self.k <= 13
            and 1 <= n <= 150000
            and self.um.dtype == np.int32
            and self.tick[0] >= 2
            and self.tick[-1] < 3000
            and np.all(self.tick[1:] >= self.tick[:-1])
            and np.all((self.mark >= 0) & (self.mark < 96))
            and self.um.min() >= -LIMIT
            and self.um.max() <= LIMIT,
            "Invalid residual table",
        )

    @property
    def k(self):
        return self.um.shape[2]

    @classmethod
    def from_paths(cls, truth, paths, driver):
        x = np.asarray(truth, dtype=float)
        require(
            x.ndim == 3 and x.shape[-1] == 3 and np.isfinite(x).all(),
            "Incomplete reference",
        )
        n, p, _ = x.shape
        require(
            3 <= n <= 3000
            and 1 <= p <= 96
            and n * p <= 150000
            and 1 <= len(paths) <= 13,
            "Invalid study size",
        )
        require(driver.shape == (n, p, 4), "Drive mismatch")
        f, i = np.nonzero(driver[2:, :, 0] == 0)
        require(len(f) > 0, "No free positions")
        f += 2
        rows = np.empty((len(f), 3, len(paths)), dtype=np.int32)
        for j, path in enumerate(paths):
            require(path.shape == x.shape, "Response size mismatch")
            r = np.floor((path[f, i] - x[f, i]) * D + 0.5)
            require(np.max(np.abs(r)) <= LIMIT, "Check coordinates and scale")
            rows[:, :, j] = r
        return cls(f, i, rows)

    @classmethod
    def session(cls, session):
        require(
            session.get("format") == "realityforge.world/1"
            and session.get("units") == "m"
            and session.get("up") == "z",
            "Use an exported 3D world",
        )
        w = session["world"]
        t = Trial.parse(session["trial"])
        require(
            1 <= len(w["members"]) <= 12
            and np.prod(t.driver.shape[:2]) <= 150000
            and len(t.driver) <= 3000,
            "Use a lab-sized world",
        )
        x = np.asarray(session.get("observation"), dtype=float)
        require(
            x.shape == t.driver.shape[:2] + (3,) and np.isfinite(x).all(),
            "Incomplete reference",
        )
        imposed = t.driver[:, :, 0] > 0
        require(
            np.all(np.linalg.norm((x - t.driver[:, :, 1:])[imposed], axis=1) < 1e-7),
            "Reference and prescribed grip motion disagree",
        )
        require(
            np.all(np.linalg.norm((x[:2] - t.start)[t.observed], axis=1) < 1e-7),
            "Reference and measured starting poses disagree",
        )
        paths = [
            solve(Model.parse(m["model"]), boundary(t, m))[0] for m in w["members"]
        ]
        if w.get("correction") or w.get("drift"):
            paths.append(replay(session)[1])
        return cls.from_paths(session.get("observation"), paths, t.driver)


@lru_cache(maxsize=1)
def search():
    path = Path(__file__).resolve().parents[1] / "build/witness.so"
    if not path.exists():
        raise FileNotFoundError("Run make -f native/witness.mk")
    fn = ctypes.CDLL(str(path)).rf_witness
    fn.argtypes = [ctypes.c_int] * 3 + [
        np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    ] * 2
    fn.restype = ctypes.c_int
    return fn


def integer(x, lo, hi):
    return type(x) is int and lo <= x <= hi


def contrast_bound(data, terms, drop=-1):
    """Check a lower bound without fitting the model weights."""
    use = data.mark != drop
    require(type(terms) is list and len(terms) <= data.k, "Too many contrasts")
    dual = np.zeros(data.k, dtype=np.int64)
    total = 0
    for q in terms:
        require(type(q) is list and len(q) == 4, "Bad contrast")
        a, b, axis, share = q
        require(
            all(integer(i, 0, len(use) - 1) and use[i] for i in (a, b))
            and integer(axis, 0, 2)
            and integer(share, 1, D),
            "Bad sample, coordinate or mass",
        )
        total += share
        dual += share * (data.um[a, axis].astype(np.int64) - data.um[b, axis])
    require(total == (D if terms else 0), "Invalid contrast distribution")
    lower = max(0, int(dual.min()) // (2 * D) - 1)
    return lower


def check_solution(data, rec):
    """Evaluate a weak-duality certificate with integer arithmetic only."""
    drop = rec["drop"]
    use = data.mark != drop
    require(
        integer(drop, -1, 95) and use.any() and (drop == -1 or not use.all()),
        "Invalid exclusion",
    )
    weights = rec["weights"]
    require(
        type(weights) is list
        and len(weights) == data.k
        and all(integer(x, 0, D) for x in weights)
        and sum(weights) == D,
        "Infeasible mixture",
    )
    # Each sum is at most 10^14. The total mass is exactly D.
    fitted = data.um[use].astype(np.int64) @ np.array(weights, dtype=np.int64)
    diameter = int(np.ptp(fitted, axis=0).max())
    upper = (diameter + 2 * D - 1) // (2 * D) + 1
    lower = contrast_bound(data, rec["terms"], drop)
    require(lower <= upper, "Crossed bounds")
    return lower, upper


def registration(data, rec):
    """For this blend, shift the forecast to the midpoint of the residual range."""
    x = data.um.astype(np.int64) @ np.asarray(rec["weights"], dtype=np.int64)
    lo, hi = x.min(0), x.max(0)
    # Signed displacement added to each forecast, divided by 2D to obtain µm.
    return {
        "shift_numerator": (-hi - lo).tolist(),
        "raw_numerator": int(np.abs(x).max()),
    }


def optimize(data, drop=-1, left=0, right=None):
    buf = np.column_stack(
        (data.mark.astype(np.int32), data.um.reshape(len(data.mark), -1))
    )
    buf = buf[left:right]
    out = np.zeros(1 + 5 * data.k, dtype=np.int32)
    n = search()(len(buf), data.k, drop, buf, out)
    require(
        n == int(out[0]) and 0 <= n <= data.k, "Check residual ranges and sample mask"
    )
    doc = {
        "drop": int(drop),
        "weights": out[1 : 1 + data.k].tolist(),
        "terms": out[1 + data.k : 1 + data.k + 4 * n].reshape(n, 4).tolist(),
    }
    for term in doc["terms"]:
        term[0] += left
        term[1] += left
    if left or right is not None:
        return doc["terms"]
    doc["lower_um"], doc["upper_um"] = check_solution(data, doc)
    return doc


def suspects(data, first, limit):
    """Other single-marker deletions leave the entire lower proof intact."""
    if first["lower_um"] <= limit or np.unique(data.mark).size < 2:
        return []
    return sorted({int(data.mark[i]) for term in first["terms"] for i in term[:2]})


def windows(data, first, limit):
    """Look for early and late contradictions. Only certified cuts are used."""
    if first["lower_um"] <= limit:
        return []
    a, b = int(data.tick[0]), int(data.tick[-1])
    proofs = []
    for early in (True, False):
        low, high = 0, b - a
        kept = first["terms"]
        while low < high:
            half = (low + high) // 2
            if early:
                terms = optimize(
                    data, right=int(np.searchsorted(data.tick, a + half, side="right"))
                )
            else:
                terms = optimize(data, left=int(np.searchsorted(data.tick, b - half)))
            if contrast_bound(data, terms) > limit:
                high, kept = half, terms
            else:
                low = half + 1
        proofs.append(kept)
    return proofs


def duration(data, pairs, excluded, limit):
    require(
        type(pairs) is list and len(pairs) == (2 if excluded else 0),
        "Missing time witnesses",
    )
    if not pairs:
        return 0
    for proof in pairs:
        require(contrast_bound(data, proof) > limit, "Unverified time claim")
    early, late = [[int(data.tick[i]) for q in group for i in q[:2]] for group in pairs]
    return max(1, min(late) - max(early) + 1)


def diagnose(data, limit):
    require(integer(limit, 0, LIMIT), "Expected a nonnegative micrometre limit")
    first = optimize(data)
    pairs = windows(data, first, limit)
    return {
        "registration": registration(data, first),
        "time_proofs": pairs,
        "burst_frames": duration(data, pairs, first["lower_um"] > limit, limit),
        "samples": len(data.tick),
        "models": data.k,
        "limit_um": limit,
        "full": first,
        "without": [optimize(data, j) for j in suspects(data, first, limit)],
    }


def verify(file):
    require(file["format"] == FORMAT, "Expected a witness file")
    data = Residuals.session(file["session"])
    report = file["report"]
    limit = report["limit_um"]
    require(
        integer(limit, 0, LIMIT)
        and report["samples"] == len(data.mark)
        and report["models"] == data.k,
        "Changed problem size",
    )
    first = report["full"]
    require(first["drop"] == -1, "Cannot omit a measurement in the whole-clip test")
    for rec in [first, *report["without"]]:
        lo, hi = check_solution(data, rec)
        require(
            integer(rec["lower_um"], 0, LIMIT + 1)
            and integer(rec["upper_um"], 0, LIMIT + 1)
            and (lo, hi) == (rec["lower_um"], rec["upper_um"]),
            "Residual bounds disagree",
        )
    require(
        [r["drop"] for r in report["without"]] == suspects(data, first, limit),
        "Incomplete sensitivity analysis",
    )
    require(
        report["registration"] == registration(data, first),
        "Different offset or unshifted error",
    )
    span = duration(data, report["time_proofs"], first["lower_um"] > limit, limit)
    require(
        integer(report["burst_frames"], 0, 3000) and report["burst_frames"] == span,
        "Bad minimum burst length",
    )
    return data


def describe(data, report):
    def spot(i):
        return f"frame {data.tick[i]} P{data.mark[i]}"

    print(
        f"{len(data.tick)} free positions, {data.k} fixed forecasts. Retrospective, allowing one 3D translation."
    )
    print(
        "Maximum per-axis error over free reference positions only. Starting poses, prescribed motion, clocks and forecasts stay fixed."
    )
    stats = report["registration"]
    print(
        "Unrestricted XYZ comparison shift in mm:",
        *[round(x / (2 * D * 1000), 6) for x in stats["shift_numerator"]],
    )
    print(
        "Unshifted peak for that blend (mm):",
        round(stats["raw_numerator"] / (D * 1000), 6),
    )
    for rec in [report["full"], *report["without"]]:
        lo, hi = rec["lower_um"], rec["upper_um"]
        name = "All" if rec["drop"] == -1 else f"Without P{rec['drop']}"
        state = (
            "excluded"
            if lo > report["limit_um"]
            else "compatible"
            if hi <= report["limit_um"]
            else "unresolved"
        )
        print(f"{name} · {lo / 1000:.3f} to {hi / 1000:.3f} mm per axis · {state}")
    if report["burst_frames"]:
        print(
            "Any single block of corrupted free reference samples would have to span at least",
            report["burst_frames"],
            "frames.",
        )
    for a, b, axis, share in report["full"]["terms"]:
        print(f"  {'XYZ'[axis]} · {spot(a)} minus {spot(b)} · {share}/{D}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("file", type=Path)
    cli.add_argument(
        "--verify", action="store_true", help="Check a saved case without the optimizer"
    )
    cli.add_argument(
        "--mm", type=float, help="Assumed component error tolerance, default 5 mm"
    )
    cli.add_argument(
        "--out", type=Path, help="New private file including the reference and models"
    )
    a = cli.parse_args()
    source = json.loads(a.file.read_text())
    if a.verify:
        if a.mm is not None or a.out:
            cli.error("The saved file specifies its tolerance")
        data = verify(source)
        report = source["report"]
    else:
        value = a.mm if a.mm is not None else 5.0
        if not 0 <= value <= 100000 or abs(value * 1000 - round(value * 1000)) > 1.0e-7:
            cli.error("Use 0 to 100000 mm at micrometre precision")
        data = Residuals.session(source)
        report = diagnose(data, math.floor(value * 1000 + 0.5))
        if a.out:
            doc = {"format": FORMAT, "session": source, "report": report}
            with a.out.open("x") as f:
                json.dump(doc, f, allow_nan=False, separators=(",", ":"))
    describe(data, report)


if __name__ == "__main__":
    main()
