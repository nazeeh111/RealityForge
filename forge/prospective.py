"""Independent-lab handoff with separate prediction and scoring directories.

A custodian retains observations, episode names and optional contact labels.
The predictor has no filesystem dependency on that private directory.
Use separate machines and externally timestamp the receipts when blinding
matters. Local hashes detect changes against an independently held digest.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmarks.audit import overlaps
from benchmarks.io import digest, read
from benchmarks.metrics import score
from benchmarks.transfer import prior

from .capture import Capture
from .engine import Timer, calibrate, transport
from .identify import Calibration
from .learn import train
from .projection import project
from .world import Trial

FAMILIES = ("fixed", "preload", "revision")
POLICIES = (
    "rigid",
    "delay",
    *(f + "_" + method for f in FAMILIES for method in ("best", "mean", "hybrid")),
)
FORMAT = "realityforge.prospective/1"


def unique(path, value):
    b = (
        json.dumps(
            value, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode("utf8")
        + b"\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as file:
        file.write(b)
    return hashlib.sha256(b).hexdigest()


def calibrated(items):
    caps = [Capture.parse(x) for x in items]
    if len(caps) != 8:
        raise ValueError(
            "The validation protocol uses exactly eight calibration motions"
        )
    if any(
        (c.dt != caps[0].dt and abs(c.dt - caps[0].dt) > 1.0e-7)
        or c.chains != caps[0].chains
        or c.grips != caps[0].grips
        for c in caps
    ):
        raise ValueError("Calibration layouts, rates and imposed indices must match")
    if min(len(c.xyz) for c in caps) < 30 or any(
        abs(c.dt - 0.01) > 1.0e-7 for c in caps
    ):
        raise ValueError(
            "The validation protocol requires at least 30 samples at 100 Hz"
        )
    packed = [c.xyz.tobytes() for c in caps]
    if len(set(packed)) != len(caps):
        raise ValueError("Repeated calibration experiment")
    return caps


def anonymize(c):
    value = c.to_dict()
    value.update(label="calibration", source={"kind": "calibration"})
    return value


def sealed_input(calibration, capture):
    c = Capture.parse(capture)
    group = calibrated(calibration)
    if c.chains != group[0].chains or abs(c.dt - 0.01) > 1.0e-7 or len(c.xyz) != 500:
        raise ValueError("Expected a matching 500-frame 100 Hz take")
    t = c.trial()
    j = t.chains[-1][-1] if len(t.chains) > 1 else t.chains[0][len(t.chains[0]) // 2]
    if j not in t.free:
        raise ValueError("The protocol requires a free station marker")
    if overlaps([x.xyz for x in group], [c.xyz])[0]["fit"]:
        raise ValueError(
            "A 25-frame window is shared with calibration. Quarantine this take."
        )
    return {
        "format": FORMAT,
        "units": "m",
        "up": "z",
        "condition": "measured grips",
        "calibration": [anonymize(x) for x in group],
        "trial": t.to_dict(),
    }


def open_input(document):
    if (
        set(document) != {"format", "units", "up", "condition", "calibration", "trial"}
        or document["format"] != FORMAT
        or document["units"] != "m"
        or document["up"] != "z"
        or document["condition"] != "measured grips"
    ):
        raise ValueError("Unexpected blind packet")
    caps = calibrated(document["calibration"])
    if any(source != anonymize(c) for source, c in zip(document["calibration"], caps)):
        raise ValueError("Only anonymous calibration captures are accepted")
    t = Trial.parse(document["trial"])
    if (
        t.to_dict() != document["trial"]
        or t.chains != caps[0].chains
        or abs(t.dt - 0.01) > 1.0e-7
        or len(t.driver) != 500
        or not np.all(t.driver[:, :, 0] == t.driver[0, :, 0])
        or not t.observed.all()
        or not 2 <= len(t.fixed) < len(t.start[0])
        or not set(t.frame).issubset(t.fixed)
    ):
        raise ValueError("Wrong track, initial visibility or fixed driver set")
    return t, caps


def pack(opts):
    source = read(opts.test)
    masked = sealed_input([read(p) for p in opts.calibrate], source)
    if opts.private.resolve() == opts.blind.resolve():
        raise ValueError("Keep the private receipt and anonymous input separate")
    testsum = digest(opts.test)
    private = opts.private.resolve()
    blind = opts.blind.resolve()
    if private.exists() or blind.exists():
        raise FileExistsError(
            "Choose new paths for the blind packet and private receipt"
        )
    # Full capture and all other measurements stay with the custodian.
    stamp = unique(blind, masked)
    receipt = unique(
        private,
        {
            "format": FORMAT,
            "input": stamp,
            "target": testsum,
            "calibration_files": [digest(p) for p in opts.calibrate],
            "contact": digest(opts.contact) if opts.contact else None,
        },
    )
    print("Blind SHA-256", stamp)
    print("Private receipt SHA-256", receipt)


def forward(data):
    t, caps = open_input(data)
    timer = Timer()
    timer.start()
    cal = Calibration.prepare([c.trial() for c in caps], [c.xyz for c in caps])
    timer.stop("reconstruct")
    paths = {"rigid": transport(t)}
    timer.start()
    delay, _ = train(cal, controls=t.fixed)
    paths["delay"] = project(delay.predict(t), t, cal.geometry.rest)
    timer.stop("delay")
    fits = {}
    portable = {}
    for name in FAMILIES:
        world, _ = calibrate(cal, name, prior(), timer=timer)
        out, _ = world.forecast(t, timer)
        for method in ("best", "mean", "hybrid"):
            paths[name + "_" + method] = out[method]
        fits[name] = world.diagnostics
        portable[name] = world.portable(t)
    return {
        "format": FORMAT,
        "paths": {k: v.tolist() for k, v in paths.items()},
        "fit": fits,
        "worlds": portable,
        "timing": timer.costs,
    }


def predict(opts):
    if opts.out.exists():
        raise FileExistsError("Use a fresh output file")
    if digest(opts.input) != opts.input_hash:
        raise ValueError("Changed input packet")
    response = forward(read(opts.input))
    response["input"] = opts.input_hash
    response["source"] = code_digest()
    print("Forecast SHA-256", unique(opts.out, response))


def code_digest():
    base = Path(__file__).resolve().parents[1]
    original = read(base / "benchmarks/lock.json")
    original["forge/prospective.py"] = digest(Path(__file__))
    observed = {name: digest(base / name) for name in original}
    if observed != original:
        raise ValueError("The benchmark source changed")
    return hashlib.sha256(json.dumps(observed, sort_keys=True).encode()).hexdigest()


def hit_truth(path):
    with path.open(newline="") as f:
        table = list(csv.reader(f))
    if len(table) != 501 or table[0] != ["frame", "contact"]:
        raise ValueError("Provide one binary contact flag per frame")
    for i, row in enumerate(table[1:]):
        if row not in ([str(i), "0"], [str(i), "1"]):
            raise ValueError("Invalid contact observation. Do not fill missing labels.")
    return np.array([row[1] == "1" for row in table[1:]])


def judge(opts):
    if opts.out.exists() or (opts.overlay and opts.overlay.exists()):
        raise FileExistsError("Preserve the earlier evaluation")
    if (
        digest(opts.private) != opts.private_hash
        or digest(opts.forecast) != opts.forecast_hash
    ):
        raise ValueError("Evidence changed after commitment")
    manifest = read(opts.private)
    if manifest["input"] != digest(opts.input) or manifest["target"] != digest(
        opts.test
    ):
        raise ValueError("Wrong withheld outcome or input")
    if manifest["contact"] != (digest(opts.contact) if opts.contact else None):
        raise ValueError("Contact-label commitment changed")
    t, caps = open_input(read(opts.input))
    result = read(opts.forecast)
    if (
        result["format"] != FORMAT
        or result["input"] != manifest["input"]
        or result["source"] != code_digest()
        or set(result["paths"]) != set(POLICIES)
    ):
        raise ValueError("Wrong prediction source, input or arms")
    actual = Capture.parse(read(opts.test))
    if actual.trial().to_dict() != t.to_dict():
        raise ValueError("Test trial does not match measured start and grips")
    y = actual.xyz
    available = {}
    for key in POLICIES:
        z = np.array(result["paths"][key], dtype=float)
        if z.shape != y.shape:
            raise ValueError("Incomplete trajectory")
        np.testing.assert_allclose(z[:2], t.start, rtol=0, atol=1.0e-9)
        np.testing.assert_allclose(z[:, t.fixed], y[:, t.fixed], rtol=0, atol=1.0e-9)
        available[key] = score(t, z, y)
    report = {
        "format": FORMAT,
        "commitment": opts.forecast_hash,
        "receipt": opts.private_hash,
        "evidence": actual.source.get("kind", "unclassified"),
        "metrics": available,
        "caveat": "Grip-conditioned study. A threshold crossing is geometric. No measured actuation force is inferred.",
    }
    if opts.contact:
        labels = hit_truth(opts.contact)[2:]
        report["contact"] = {
            "frames": len(labels),
            "positive": int(labels.sum()),
            "scope": "Auxiliary obstacle labels. These free-space forecasters have no fixture hypothesis. A model reporting no contact misses each positive.",
        }
    if opts.overlay:
        w = result["worlds"]["revision"]
        doc = {
            "format": "realityforge.world/1",
            "units": "m",
            "up": "z",
            "world": w,
            "trial": t.to_dict(),
            "label": actual.label,
            "source": {**actual.source, "calibration_count": len(caps)},
            "observation": y.tolist(),
            "hybrid": result["paths"]["revision_hybrid"],
            "metrics": available["revision_hybrid"],
        }
        from .lab import replay

        np.testing.assert_allclose(
            replay(doc)[1], np.array(doc["hybrid"]), atol=1.0e-9, rtol=0
        )
        print("Private overlay SHA-256", unique(opts.overlay, doc))
    print("Score SHA-256", unique(opts.out, report))
    print({k: round(v["mm"], 4) for k, v in available.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    stages = p.add_subparsers(dest="stage", required=True)
    prepare = stages.add_parser("pack")
    fit = stages.add_parser("predict")
    score_it = stages.add_parser("judge")
    for cmd in (prepare, score_it):
        cmd.add_argument("--private", type=Path, required=True)
        cmd.add_argument("--test", type=Path, required=True)
        cmd.add_argument("--contact", type=Path)
    prepare.add_argument("--calibrate", nargs=8, type=Path, required=True)
    prepare.add_argument("--blind", type=Path, required=True)
    for cmd in (fit, score_it):
        cmd.add_argument("--input", type=Path, required=True)
        cmd.add_argument("--out", type=Path, required=True)
    fit.add_argument("--input-hash", required=True)
    score_it.add_argument("--private-hash", required=True)
    score_it.add_argument("--forecast", type=Path, required=True)
    score_it.add_argument("--forecast-hash", required=True)
    score_it.add_argument("--overlay", type=Path)
    args = p.parse_args()
    {"pack": pack, "predict": predict, "judge": judge}[args.stage](args)


if __name__ == "__main__":
    main()
