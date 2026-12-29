"""Separate custody, causal prediction and scoring on the cable bench."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import time
from pathlib import Path

import numpy as np

from benchmarks.io import digest, dump, read, save
from forge.sources import DEFAULT
from forge.wrench import Library, align, compile_profiles, schedule, streaming_profiles

from .protocol import (
    BUDGETS,
    CUTOFF,
    KEYS,
    LENGTH,
    MASSES,
    METHODS,
    blockhash,
    forecast,
    metric,
    summarize,
    verify,
)
from .source import RAW, audit, fetch, split

RUN = DEFAULT / "tendon"


def now():
    return time.perf_counter(), time.process_time()


def elapsed(begin):
    return {
        "cpu_s": time.process_time() - begin[1],
        "wall_s": time.perf_counter() - begin[0],
    }


def load(path, expected, keys):
    if expected != digest(path):
        raise ValueError("Artifact changed")
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != set(keys):
            raise ValueError("Unexpected channels")
        return {k: z[k] for k in keys}


def store(path, **contents):
    save(path, **contents)
    return digest(path)


def write_trial(folder, key, grams, trial, lib):
    """The custodian writes the command and individual prefix packets only."""
    cmd = trial[:, 6].copy()
    plans = schedule(cmd[:2], lib, grams)
    path = key + ".npz"
    receipt = {
        "trial": blockhash(trial),
        "command": store(folder / "commands" / path, angle=cmd),
        "packets": {},
    }
    for which, idx in plans.items():
        receipt["packets"][which] = store(
            folder / "observations" / which / path, ticks=idx, readings=trial[idx, :6]
        )
    return receipt


def prepare(out, root):
    stamp = verify()
    manifest = out / "inputs.json"
    if manifest.is_file():
        prior = read(manifest)
        if prior["lock"] != stamp or set(prior["clips"]) != set(KEYS):
            raise ValueError("Wrong preparation")
        print("Reusing preparation. Each payload must verify at prediction.")
        return
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use a fresh run directory")
    start = now()
    train = split("train", root)
    lib = Library.learn(train)
    fit = store(out / "fit.npz", train=train)
    clips = {}
    for m in MASSES:
        for i, y in enumerate(split(str(m), root)):
            k = f"{m}g_{i}"
            clips[k] = write_trial(out, k, m, y, lib)
    dump(manifest, {"lock": stamp, "fit": fit, "clips": clips, "cost": elapsed(start)})
    print("Prepared", len(clips), "held-out trials")


def inventory(out):
    inputs = read(out / "inputs.json")
    if (
        inputs["lock"] != verify()
        or set(inputs["clips"]) != set(KEYS)
        or any(set(r["packets"]) != set(BUDGETS) for r in inputs["clips"].values())
    ):
        raise ValueError("Unknown test roster")
    return inputs


def reference(out, inputs):
    return load(out / "fit.npz", inputs["fit"], ["train"])["train"]


def packet(out, k, b, ref, plan):
    pkt = load(
        out / "observations" / b / (k + ".npz"),
        ref["packets"][b],
        ["ticks", "readings"],
    )
    if not np.array_equal(pkt["ticks"], plan):
        raise ValueError("Unknown calibration samples")
    return pkt["readings"]


def command(out, k, ref):
    x = load(out / "commands" / (k + ".npz"), ref["command"], ["angle"])["angle"]
    if x.shape != (LENGTH,):
        raise ValueError("Expected complete nominal angle program")
    return x


def check_prefix(lib, theta, grams, profiles, indices, y, result, cut):
    """Compare the causal implementation against a separate shortened replay."""
    smaller = lib.profiles(theta[:cut])
    for name, p in profiles.items():
        np.testing.assert_allclose(p[:, :cut], smaller[name], atol=1.0e-9, rtol=1.0e-11)
    alt = forecast(smaller, grams, indices, y)
    for name, v in result.items():
        np.testing.assert_allclose(v[:cut], alt[name], atol=1.0e-9, rtol=1.0e-11)


def one(out, key, m, lib, mats, ref):
    stamp = now()
    theta = command(out, key, ref)
    profiles = streaming_profiles(lib, mats, theta)
    run = elapsed(stamp)
    start = now()
    programs = schedule(theta[:2], lib, m)
    design = elapsed(start)
    receipts = {}
    for b in BUDGETS:
        # Start is always stored before opening any longer measurement record.
        indices = programs[b]
        y = packet(out, key, b, ref, indices)
        start = now()
        values = forecast(profiles, m, indices, y)
        fold = elapsed(start)
        first = 2 if b == "start" else CUTOFF
        if set(values) != set(METHODS):
            raise ValueError("Missing forecast")
        prefix = now()
        if b == "start" or b == "uniform":
            cut = 71 if b == "start" else 1411
            check_prefix(lib, theta, m, profiles, indices, y, values, cut)
        validation = elapsed(prefix)
        dest = out / "predictions" / b / (key + ".npz")
        code = store(dest, **{name: v[first:] for name, v in values.items()})
        receipts[b] = {
            "digest": code,
            "start": first,
            "readings": len(y),
            "adapt_and_predict": fold,
            "prefix_check": validation,
        }
    return {"methods": receipts, "profiles": run, "schedule": design}


def check_item(out, key, q):
    if set(q["methods"]) != set(BUDGETS):
        raise ValueError("Incomplete forecast")
    for b, z in q["methods"].items():
        if z["start"] != (2 if b == "start" else CUTOFF) or z["digest"] != digest(
            out / "predictions" / b / (key + ".npz")
        ):
            raise ValueError("Forecast changed")


def predict(out):
    inputs = inventory(out)
    stamp = digest(out / "inputs.json")
    start = now()
    lib = Library.learn(reference(out, inputs))
    mats = compile_profiles(lib)
    fit = elapsed(start)
    receipt = out / "predicted.json"
    if receipt.is_file():
        committed(out)
        print("Verified existing forecast")
        return
    clips = {}
    for key, m in KEYS.items():
        checkpoint = out / "commitments" / (key + ".json")
        if not checkpoint.exists():
            dump(
                checkpoint,
                {
                    "inputs": stamp,
                    "trial": one(out, key, m, lib, mats, inputs["clips"][key]),
                },
            )
        item = read(checkpoint)
        if item["inputs"] != stamp:
            raise ValueError("Wrong calibration or drive on resume")
        check_item(out, key, item["trial"])
        clips[key] = item["trial"]
        print("Sealed", key, flush=True)
    dump(
        receipt,
        {
            "inputs": stamp,
            "clips": clips,
            "calibration": fit,
            "choices": lib.choice.tolist(),
            "ridges": lib.settings,
        },
    )
    committed(out)


def committed(out):
    manifest = read(out / "predicted.json")
    if set(manifest["clips"]) != set(KEYS) or manifest["inputs"] != digest(
        out / "inputs.json"
    ):
        raise ValueError("Incomplete seal")
    for key, row in manifest["clips"].items():
        check_item(out, key, row)
    return manifest


def waveform(source, angles):
    """After sealing, minimize worst mismatch over all shifts.

    A two-sample lower bound prunes candidates without changing the answer.
    This audit never controls which profiles are used in the experiment.
    """
    if len(source) != len(angles) or len(source) < 2:
        raise ValueError("Equal complete periods required")
    lower = np.maximum(abs(source - angles[0]), abs(np.roll(source, -1) - angles[1]))
    best = float("inf")
    offset = -1
    for i in np.argsort(lower, kind="stable"):
        if lower[i] >= best:
            break
        gap = float(np.max(abs(angles - np.roll(source, -int(i)))))
        if gap < best:
            best, offset = gap, int(i)
    fitted = align(source, source, angles[:2], len(source))
    return offset, {
        "operational_deg": float(abs(angles - fitted).max()),
        "minimum_deg": best,
        "same_program": bool(best < 1.0e-5),
    }


def copy_check(a, b):
    """Check for nearly identical trajectories even when the tare differs."""
    diff = (a - b) * 1000.0
    rms = np.sqrt(np.mean((diff - diff.mean(0)) ** 2, axis=0))
    p = np.diff(a, axis=0)
    q = np.diff(b, axis=0)
    p -= p.mean(0)
    q -= q.mean(0)
    norm = np.sqrt(np.sum(p * p, 0) * np.sum(q * q, 0))
    corr = (p * q).sum(0) / np.maximum(1.0e-24, norm)
    f, m = map(float, [np.linalg.norm(rms[:3]), np.linalg.norm(rms[3:])])
    return {
        "centered_force_mN": f,
        "centered_moment_mNm": m,
        "difference_correlation": corr.tolist(),
        "flag": bool(
            f < 1 or m < 0.02 or corr[:3].min() > 0.995 or corr[3:].min() > 0.995
        ),
    }


def check_repeats(trials):
    """Audit both command and six-axis response repetitions after sealing."""
    result = {}
    pairs = {}
    wave = trials["train0"][:, 6]
    seen = set()
    aligned = {}
    for key, t in trials.items():
        offset, fit = waveform(wave, t[:, 6])
        signal = t[:, :6]
        aligned[key] = np.roll(signal, offset, axis=0)
        tokens = {blockhash(signal[i : i + 50]) for i in range(len(signal) - 49)}
        shared = len(tokens & seen)
        seen.update(tokens)
        result[key] = {**fit, "shared_one_second_blocks": shared}
    for a, b in itertools.combinations(aligned, 2):
        pairs[a + "/" + b] = copy_check(aligned[a], aligned[b])
    flags = sum(item["flag"] for item in pairs.values())
    shared = sum(item["shared_one_second_blocks"] for item in result.values())
    return {
        "trials": result,
        "pairs": pairs,
        "flag_count": flags,
        "shared_windows": shared,
    }


def table(p, rows):
    with p.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score(out, root, report):
    if report.exists():
        raise ValueError("Use a new output folder")
    start = now()
    prepared = inventory(out)
    predictions = committed(out)
    trials = audit(root)
    train = split("train", root)
    np.testing.assert_array_equal(train, reference(out, prepared))
    lib = Library.learn(train)
    group = {f"train{j}": take for j, take in enumerate(train)}
    held = {
        f"{m}g_{j}": take for m in MASSES for j, take in enumerate(split(str(m), root))
    }
    repeats = check_repeats({**group, **held})
    rows = []
    for key, m in KEYS.items():
        ref = prepared["clips"][key]
        take = held[key]
        if ref["trial"] != blockhash(take):
            raise ValueError("Unexpected test observation")
        np.testing.assert_array_equal(take[:, 6], command(out, key, ref))
        plans = schedule(take[:2, 6], lib, m)
        for b, ix in plans.items():
            np.testing.assert_array_equal(take[ix, :6], packet(out, key, b, ref, ix))
            meta = predictions["clips"][key]["methods"][b]
            if meta["readings"] != len(ix):
                raise ValueError("Wrong reading count")
            pred = load(
                out / "predictions" / b / (key + ".npz"), meta["digest"], METHODS
            )
            for method, values in pred.items():
                for view in (b, "start_tail") if b == "start" else (b,):
                    off = 2 if view == "start" else CUTOFF
                    result = metric(take[off:, :6], values[off - meta["start"] :])
                    rows.append(
                        {"trial": key, "schedule": view, "method": method, **result}
                    )
    decision, summary = summarize(
        rows, no_copy_warning=not (repeats["flag_count"] or repeats["shared_windows"])
    )
    report.mkdir(parents=True)
    table(report / "trials.csv", rows)
    table(report / "means.csv", summary)
    dump(report / "decision.json", decision)
    dump(
        report / "receipts.json",
        {
            "preparation": prepared,
            "prediction": predictions,
            "labels": trials,
            "repeats": repeats,
            "score": elapsed(start),
            "prediction_digest": digest(out / "predicted.json"),
            "raw_sha256": {
                k: hashlib.sha256(fetch(k, root)).hexdigest()
                for k in trials | {"inventory": None}
            },
        },
    )
    print(decision["predictions"], "forecasts,", decision["failed"], "failures")
    for k, d in decision["decisions"].items():
        print(
            k,
            d["candidate"],
            d["candidate_mN"],
            "vs",
            d["reference"],
            d["reference_mN"],
            d["passed"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "predict", "score"))
    p.add_argument("--out", type=Path, default=RUN)
    p.add_argument("--source", type=Path, default=RAW)
    p.add_argument("--report", type=Path, default=DEFAULT / "tendon-report")
    a = p.parse_args()
    if a.stage == "prepare":
        prepare(a.out, a.source)
    elif a.stage == "predict":
        predict(a.out)
    else:
        score(a.out, a.source, a.report)
