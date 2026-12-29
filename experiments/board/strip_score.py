"""Checks and summaries for the separately budgeted optical interventions."""

from __future__ import annotations

import numpy as np

from benchmarks.io import dump
from forge import strip
from forge.optical import lines

from . import data, decision, metrics, monitor, ray_audit

FIXED = tuple(p + k for p in monitor.PREFIXES for k in strip.FIXED)
PRIMARY = "slow_rod_cycle"
QUESTIONS = {
    "feedback": (PRIMARY, ("prior",), "unread_mm"),
    "fixed": (PRIMARY, FIXED, "unread_mm"),
    "schedule": (PRIMARY, tuple("slow_rod_" + k for k in strip.FIXED), "unread_mm"),
    "batch": (PRIMARY, tuple(p + "batch" for p in monitor.PREFIXES), "unread_mm"),
    "active": (
        "slow_rod_active",
        (PRIMARY, "slow_rod_block", "slow_rod_batch", "slow_rod_balanced", *FIXED),
        "unread_mm",
    ),
    "balanced": (
        "slow_rod_balanced",
        (PRIMARY, "slow_rod_block", "slow_rod_batch", "slow_rod_active", *FIXED),
        "unread_mm",
    ),
    "length": (PRIMARY, ("slow_cycle",), "unread_mm"),
    "smoothing": (PRIMARY, ("rod_cycle",), "unread_mm"),
    "local": (PRIMARY, tuple(p + "local" for p in monitor.PREFIXES), "unread_mm"),
}
RECON = {k: v for k, v in QUESTIONS.items() if k not in ("active", "balanced")}


def detector_truth(x, y):
    truth = np.full((len(x), 12), np.nan)
    c, j = np.asarray(strip.ADDRESSES).T
    for t in range(2, len(x) - 1):
        p, n = strip.aim(x[t])
        truth[t] = ((y[t, c, j] - p) * n).sum(1) * 1000.0
    return truth


def imaging(x, frames, proj):
    # A separate image diagnostic, far from both grippers. It measures
    # darkness at the projected forecast and relative to surrounding pixels.
    contrast = []
    dark = []
    for y, image in zip(x[2::20], frames, strict=True):
        gray, offset, *_ = lines(image, y, proj)
        valley = gray[np.abs(offset) <= 2].min(0)
        sides = gray[np.abs(offset) >= 18].mean(0)
        contrast.append(float((sides - valley).mean()))
        dark.append(float((valley < 115.0).mean()))
    return {"contrast": float(np.mean(contrast)), "dark_fraction": float(np.mean(dark))}


def response(x, y, known):
    r = metrics.evaluate(x, y, known)
    if r["failed"]:
        return {
            **r,
            "unread_mm": 1000.0,
            "unread_change_mm": 1000.0,
            "unread_miss": 1.0,
        }
    residual = (x - y)[2:, :, strip.TARGETS] * 1000.0
    e = metrics.length(residual)
    change = metrics.length(residual[4:] - residual[:-4])
    return {
        **r,
        "unread_mm": float(e.mean()),
        "unread_change_mm": float(change.mean()),
        "unread_miss": float((e > 20.0).mean()),
    }


def quality(mask, seen, truth):
    reported = mask & np.isfinite(seen)
    z = seen[reported] - truth[reported]
    return {
        "attempts": int(mask.sum()),
        "peak_attempts": int(mask.sum(1).max()),
        "returned": int(reported.sum()),
        "gross": int((np.abs(z) > 10.0).sum()),
        "absolute_sum_mm": float(np.abs(z).sum()),
        "squared_sum_mm2": float((z * z).sum()),
        "peak_mm": float(np.abs(z).max()) if z.size else "",
    }


def assess(run, docs, registered, key, y, known, projection, scatter):
    results = {}
    readings = []
    diagnostics = []
    frames = monitor.witness(run, key, registered)
    expected = monitor.bases(run, key, docs[3])
    diagnostics.append(
        {
            "record": key,
            "mode": "tracker",
            "method": "recorded",
            **imaging(y, frames, projection),
        }
    )
    for mode in monitor.SCHEMES:
        paths, sites, received = monitor.products(run, key, registered, mode)
        x = paths["prior"]
        np.testing.assert_array_equal(x, expected[mode])
        monitor.verify(x, scatter, received, paths, sites, tuple(sites))
        # Unlimited accuracy only for in-range readings at the requested
        # site. This is an after-seal tracker diagnostic, never fed to an
        # ordinary or optical prediction.
        truth = detector_truth(x, y)
        exact = np.where(np.abs(truth) <= 46.0, truth, np.nan)
        perfect, _ = monitor.run_filter(x, scatter, exact, monitor.HELD)
        geometry = ray_audit.Visibility.compute(x, y, projection, received)
        for name, mask in sites.items():
            readings.append(
                {
                    "record": key,
                    "mode": mode,
                    "policy": name,
                    **quality(mask, received, truth),
                    **geometry.readings(mask, received),
                }
            )
        outputs = {
            **paths,
            **{"ideal_" + n: perfect["slow_rod_" + n] for n in monitor.HELD},
        }
        results[mode] = {
            k: {**response(v, y, known), **geometry.remote(v, y)}
            for k, v in outputs.items()
        }
        for name in ("prior", "slow_rod_cycle", "slow_rod_active"):
            diagnostics.append(
                {
                    "record": key,
                    "mode": mode,
                    "method": name,
                    **imaging(outputs[name], frames, projection),
                }
            )
    return results, readings, diagnostics


def store(out, rows, readings, diagnostics, dev, write, summary):
    decisions = {}
    for mode in monitor.SCHEMES:
        cases = {k: z[mode] for k, z in rows.items()}
        decisions[mode] = decision.decide(
            cases, dev, QUESTIONS if mode == "camera" else RECON
        )
        write(
            out / ("scan_" + mode + ".csv"),
            [
                {"record": k, "method": n, **v}
                for k, t in cases.items()
                for n, v in sorted(t.items())
            ],
        )
        write(out / ("scan_" + mode + "_means.csv"), summary(cases))
    write(out / "readings.csv", readings)
    write(out / "appearance.csv", diagnostics)
    dump(out / "scan_decision.json", decisions)


def audit(run, registered):
    scatter = data.retrieve(run / "scatter.npz", registered["scatter"], ("scatter",))[
        "scatter"
    ]
    for key in registered["records"]:
        monitor.witness(run, key, registered)
        for mode in monitor.SCHEMES:
            monitor.products(run, key, registered, mode)
    return scatter


def timings(doc):
    rows = [{"phase": "fit_strip", "record": "all", **doc["fit"]}]
    for key, r in doc["records"].items():
        rows.append({"phase": "strip_decode", "record": key, **r["decode"]})
        for n in monitor.SCHEMES:
            rows.append({"phase": "strip_" + n, "record": key, **r[n]["cost"]})
            rows.append({"phase": "verify_" + n, "record": key, **r[n]["verify"]})
    return rows
