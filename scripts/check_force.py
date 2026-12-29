"""Independently recompute the eight-trial bench comparisons from public numbers."""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "experiments/tendon"
RESULT = ROOT / "results/tendon"
SITES = ("start", "uniform", "first", "random", "grid", "active", "dense")
VIEWS = (*SITES, "start_tail")
NAMES = [f"{m}g_{j}" for m in (10, 15) for j in range(4)]
LAW = ("static", "fixed", "slip", "slack", "bank", "delay", "nonlinear")
PROFILES = (*LAW, "choose", "phase")
ARMS = sorted(
    [f"{b}_{q}" for b in PROFILES for q in ("joint", "pooled")]
    + [
        "hold",
        *[
            f"phase_{q}"
            for q in (
                "shared",
                "blind",
                "nearest",
                "loaded",
                "unloaded",
                "linear",
                "separate",
            )
        ],
    ]
)
FIELDS = ["force_mN", "moment_mNm", "change_mN", "change_mNm", "last_mN", "p95_mN", "peak_mN", "peak_regret_mN"]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def load(path):
    return json.loads(path.read_text())


def require(condition, label):
    if not condition:
        raise ValueError(label)


def close(x, y):
    if isinstance(x, dict):
        require(x.keys() == y.keys(), "Incomplete fields")
        for k, v in x.items():
            close(v, y[k])
    elif isinstance(x, list):
        for i, j in zip(x, y, strict=True):
            close(i, j)
    elif isinstance(x, float):
        require(
            math.isclose(x, y, abs_tol=1e-8, rel_tol=1.0e-10), f"Difference {x} vs {y}"
        )
    else:
        require(x == y, "Changed result")


def records(folder):
    lock = load(SRC / "lock.json")
    for f, s in lock.items():
        require(sha((ROOT / f).read_bytes()) == s, "Method changed")
    old = load(SRC / "lock-initial.json")
    source = "experiments/tendon/source.py"
    require(
        old.keys() == lock.keys() and [k for k in old if old[k] != lock[k]] == [source],
        "Unexpected change after original lock",
    )
    require(
        sha((ROOT / source).read_bytes().replace(b'.strip(" ")', b"")) == old[source],
        "Undocumented parser change",
    )
    audit = load(folder / "receipts.json")

    def code(z):
        return sha(
            (json.dumps(z, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        )

    prediction = audit["prediction"]
    inputs = audit["preparation"]
    require(
        inputs["lock"] == code(lock)
        and prediction["inputs"] == code(inputs)
        and code(prediction) == audit["prediction_digest"],
        "Seal mismatch",
    )
    interrupted = load(SRC / "preparation-interruption.json")
    require(
        interrupted["original_lock"] == code(old)
        and interrupted["replacement_lock"] == code(lock),
        "Lock history mismatch",
    )
    expected = {"fit.npz": inputs["fit"]}
    for k in NAMES[:4]:
        row = inputs["clips"][k]
        expected[f"commands/{k}.npz"] = row["command"]
        for s in SITES:
            expected[f"observations/{s}/{k}.npz"] = row["packets"][s]
    require(
        expected == interrupted["directory_records_before_stop"],
        "Earlier inputs differ",
    )
    require(
        set(inputs["clips"]) == set(prediction["clips"]) == set(NAMES),
        "Incomplete roster",
    )
    for t in NAMES:
        r = prediction["clips"][t]["methods"]
        require(
            set(r) == set(inputs["clips"][t]["packets"]) == set(SITES),
            "Missing measurement arm",
        )
        for k in SITES:
            require(
                r[k]["readings"] == {"start": 2, "dense": 1000}.get(k, 16)
                and r[k]["start"] == (2 if k == "start" else 1000),
                "Different observation budget",
            )
    names = [n for v in audit["labels"].values() for n in v]
    require(len(names) == len(set(names)) == 12, "Repeated record")
    for group, loads in (("train", [0, 0, 5, 5]), ("10", [10] * 4), ("15", [15] * 4)):
        for k, m in zip(audit["labels"][group], loads, strict=True):
            require(k.startswith(f"gujiqian{m}_"), "Wrong load")
    repeats = audit["repeats"]
    all_names = {*NAMES, *[f"train{i}" for i in range(4)]}
    require(set(repeats["trials"]) == all_names, "Incomplete command audit")
    pairs = {frozenset(p.split("/")) for p in repeats["pairs"]}
    require(
        pairs == {frozenset(p) for p in itertools.combinations(all_names, 2)}
        and len(repeats["pairs"]) == 66,
        "Missing pair",
    )
    for data in repeats["trials"].values():
        require(
            0 <= data["minimum_deg"] <= data["operational_deg"] + 1.0e-10
            and data["same_program"] == (data["minimum_deg"] < 0.00001),
            "Command shift mismatch",
        )
    flags = 0
    for data in repeats["pairs"].values():
        corr = data["difference_correlation"]
        flag = (
            data["centered_force_mN"] < 1
            or data["centered_moment_mNm"] < 0.02
            or min(corr[:3]) > 0.995
            or min(corr[3:]) > 0.995
        )
        require(data["flag"] == flag, "Changed overlap check")
        flags += flag
    shared = sum(x["shared_one_second_blocks"] for x in repeats["trials"].values())
    require(
        flags == repeats["flag_count"] and shared == repeats["shared_windows"],
        "Copy count",
    )
    return flags == shared == 0


def check(folder=RESULT):
    sound = records(folder)

    def rows(name):
        with (folder / (name + ".csv")).open(newline="") as f:
            return list(csv.DictReader(f))

    table = rows("trials")
    by = {(x["trial"], x["schedule"], x["method"]): x for x in table}
    require(
        len(table) == len(by) == 1664
        and set(by) == set(itertools.product(NAMES, VIEWS, ARMS)),
        "Trial table",
    )
    for x in table:
        require(
            all(0 <= float(x[k]) < math.inf for k in FIELDS)
            and x["failed"] in ("0", "1"),
            "Invalid loss",
        )
        if x["failed"] == "1":
            require(all(float(x[k]) == 100000 for k in FIELDS), "Failure penalty")
    failures = sum(int(x["failed"]) for x in table if x["schedule"] != "start_tail")

    def mean(arm, metric="force_mN", ids=NAMES):
        return math.fsum(float(by[k, arm[0], arm[1]][metric]) for k in ids) / len(ids)

    stats = rows("means")
    labels = {(r["group"], r["schedule"], r["method"]) for r in stats}
    require(
        len(stats) == len(labels) == 624
        and labels == set(itertools.product(["10g", "15g", "all"], VIEWS, ARMS)),
        "Means table",
    )
    for r in stats:
        for metric in FIELDS:
            chosen = {"10g": NAMES[:4], "15g": NAMES[4:], "all": NAMES}[r["group"]]
            close(mean((r["schedule"], r["method"]), metric, chosen), float(r[metric]))

    def contrast(w, rivals):
        def best(ids):
            return min(rivals, key=lambda a: (mean(a, ids=ids), a))

        ref = best(NAMES)
        diff = {k: mean(ref, ids=[k]) - mean(w, ids=[k]) for k in NAMES}
        counts = sum(d > 0 for d in diff.values())
        wins = {k: mean(ref, k) - mean(w, k) for k in FIELDS}
        load = {
            level: mean(ref, ids=group) - mean(w, ids=group)
            for level, group in (("10", NAMES[:4]), ("15", NAMES[4:]))
        }
        loo = []
        for t in NAMES:
            ids = [k for k in NAMES if k != t]
            loo.append(mean(best(ids), ids=ids) - mean(w, ids=ids))
        tests = {
            "gain": wins["force_mN"] >= 5,
            "fraction": wins["force_mN"] >= 0.1 * mean(ref),
            "wins": counts >= 6,
            "both_loads": min(load.values()) > 0,
            "moment": wins["moment_mNm"] >= -0.1,
            "transients": wins["change_mN"] >= -2.0,
            "complete": failures == 0,
            "copies": sound,
        }
        return {
            "candidate": list(w),
            "reference": list(ref),
            "candidate_mN": mean(w),
            "reference_mN": mean(ref),
            "gain": wins,
            "wins": counts,
            "by_load_mN": load,
            "paired_mN": diff,
            "omit_one_trial_mN": loo,
            "criteria": tests,
            "passed": all(tests.values()),
        }

    chosen = "phase_joint"
    decisions = {
        "profile": contrast(
            ("uniform", chosen), [("uniform", m) for m in ARMS if m != chosen]
        ),
        "timing": contrast(
            ("active", chosen),
            [(s, chosen) for s in ("grid", "first", "random", "uniform")],
        ),
        "selection": contrast(
            ("uniform", "choose_joint"), [("uniform", m + "_joint") for m in LAW]
        ),
    }
    close(
        {
            "failed": failures,
            "scores": 1664,
            "predictions": 1456,
            "specimens": 1,
            "trials": 8,
            "decisions": decisions,
        },
        load(folder / "decision.json"),
    )
    print(
        "Bench joint, 8 trials, 1456 predictions, 1664 scores,",
        {k: v["passed"] for k, v in decisions.items()},
    )


if __name__ == "__main__":
    check()
