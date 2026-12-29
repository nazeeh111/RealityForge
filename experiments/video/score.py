"""Score issued video forecasts and compare sensor and initialization budgets."""

from __future__ import annotations

import numpy as np

from benchmarks.io import digest, dump, read
from experiments.board import (
    data,
    decision,
    evaluate,
    forecast,
    metrics,
    monitor,
    source,
    strip_score,
)
from forge import optical, strip

from . import run as movie

STATIC = tuple("seen_" + s for s in strip.FIXED)
FULL = {
    "history": (
        "joint",
        (
            "rod",
            "reuse",
            "geodesic_paired",
            "bank",
            "guided",
            "median",
            "no_turn",
            "linear",
        ),
        "mm",
    ),
    "registration": ("joint", ("simple",), "mm"),
    "feedback": ("seen_cycle", ("joint",), "unread_mm"),
    "scheduling": ("seen_cycle", STATIC, "unread_mm"),
    "bursts": ("seen_cycle", ("seen_batch",), "unread_mm"),
    "targeting": ("seen_cycle", ("joint", "seen_batch", *STATIC), "miss"),
}
WARM = {
    "identify": ("fit_weighted", ("fit_prior", "rod", "no_turn"), "mm"),
    "small": ("fit_weighted", ("fit_viscous", "fit_slide", "fit_slider"), "mm"),
    "material": (
        "fit_weighted",
        ("fit_equal_viscous", "fit_equal_slide", "fit_equal_slider"),
        "mm",
    ),
    "probe": ("fit_active", ("fit_weighted", "fit_fixed"), "mm"),
    "transfer": ("fit_weighted", ("joint", "bank", "guided", "reuse"), "mm"),
}
EXTRA = ("known_initial", "known_ends", "known_cycle")
LATER = tuple("fit_" + key for key in movie.ADAPT) + (
    "joint",
    "rod",
    "bank",
    "guided",
    "no_turn",
    "reuse",
)


def keep(rows, name, reference, dev, *, masked=False):
    def get(row):
        if not masked:
            return row
        return dict(row, mm=row["unread_mm"], delta_mm=row["unread_change_mm"])

    pairs = {
        k: {"joint": get(u[name]), "cam_paired": get(u[reference])}
        for k, u in rows.items()
    }
    score = decision.initialization(pairs, dev)
    score.update(
        reference=reference, reconstruction=name, metric="unread_mm" if masked else "mm"
    )
    return score


def marks(y, state):
    times = (len(y), 5)
    if not state:
        successful = np.zeros(times, bool)
        warning = np.ones(times, bool)
        gap = simple = np.full(times, 1000.0)
    else:
        successful = state["seen"]
        warning = state["warning"]
        obs = optical.center(y[:, :, [0, -1]])
        gap = 1000.0 * metrics.length(optical.center(state["ends"]) - obs)
        simple = 1000.0 * metrics.length(optical.center(state["local"]) - obs)
    bad = gap > 5.0
    return {
        "frames": len(y),
        "mean_mm": float(gap.mean()),
        "p95_mm": float(np.quantile(gap, 0.95)),
        "peak_mm": float(gap.max()),
        "simple_mm": float(simple.mean()),
        "simple_peak_mm": float(simple.max()),
        "failures": int((~successful).sum()),
        "bad": int(bad.sum()),
        "flagged": int(warning.sum()),
        "flagged_bad": int((warning & bad).sum()),
        "over20": int((gap > 20.0).sum()),
        "simple_over20": int((simple > 20.0).sum()),
    }


def analyze(k, run, base, folder, doc, bench, monitored):
    record = doc["records"][k]
    submitted, state = movie.issued(run, k, record)
    p, r, _, _ = forecast.products(base, k, bench)
    main = monitor.products(base, k, monitored, "reconstruction")[0]
    y = data.checked_track(k, folder)
    n = len(y)
    failed = submitted is None
    if record["frames"] != n:
        raise ValueError("Tracking clock differs from issued film")
    if failed:
        dead = np.full_like(y, np.nan)
        submitted = dict.fromkeys(movie.PATHS, dead)
    submitted["known_initial"] = p["cam_paired"]
    submitted["known_ends"] = r["joint"]
    submitted["known_cycle"] = main["slow_rod_cycle"]
    before = metrics.before(y)
    late = metrics.before(y[15:])
    views = {}
    terminal = {}
    if state is not None:
        budget = int(np.isfinite(submitted["joint"]).all())
        np.testing.assert_array_equal(state["sites"].sum(1)[2:-1], budget)
        if state["sites"][:2].any() or state["sites"][-1].any():
            raise ValueError("Spurious optical exposure")
        np.testing.assert_allclose(
            submitted["joint"][:, :, [0, -1]], state["ends"], rtol=0.0, atol=1.0e-9
        )
    for name, x in submitted.items():
        if name in LATER:
            terminal[name] = strip_score.response(x[15:], y[15:], late)
        if not name.startswith("fit_"):
            views[name] = {
                **strip_score.response(x, y, before),
                **metrics.location(x[0], y[0], ()),
            }
    t = {"record": k, "failed": int(failed), **marks(y, state)}
    if not failed:
        replies = record["notes"]["probes"]
        t.update(
            beam_fallback=record["fallback"],
            query_site=replies[0]["site"],
            active_return=replies[0]["returned"],
            fixed_return=replies[1]["returned"],
            models=record["notes"]["effective"],
            border=record["border"],
            reference_bad=sum(r["reference_bad"] for r in record["angles"]),
            turn_rejections=sum(r["rejected"] for r in record["angles"]),
            turn_clips=sum(r["clipped"] for r in record["angles"]),
            longest_hold=max(r["max_hold"] for r in record["angles"]),
        )
        m = state["sites"]
        t.update(
            attempts=int(m.sum()),
            received=int(np.isfinite(state["responses"][m]).sum()),
        )
    return views, terminal, t


def verify(run, base, folder, dev):
    """Check every submission, without calling the track reader."""
    doc = read(run / "issued.json")
    keys = data.names(dev)[1]
    if doc["input"] != movie.context(dev) or list(doc["records"]) != keys:
        raise ValueError("Different study")
    bench = forecast.manifests(base, dev)
    monitored = monitor.manifest(base, dev)
    if (
        movie.prior(base) != doc["calibration"]
        or movie.calibration(base)[-1] != doc["calibration"]
    ):
        raise ValueError("Changed archive")
    for k in keys:
        spec = source.metadata()["records"][k]["videos"]
        source.cached(folder / spec["file"], spec)
        seal = read(run / k / "seal.json")
        if (
            seal["record"] != doc["records"][k]
            or seal["source"]["file"] != spec["sha"]
            or seal["source"]["input"] != doc["input"]
            or seal["source"]["prior"] != doc["calibration"]
        ):
            raise ValueError("Issued video forecast changed")
        movie.issued(run, k, doc["records"][k])
        forecast.products(base, k, bench)
        for method in monitor.SCHEMES:
            monitor.products(base, k, monitored, method)
    return doc, keys, bench, monitored


def compare(run, base, folder, report, dev):
    if report.exists() and any(report.iterdir()):
        raise FileExistsError("Choose a new destination")
    doc, keys, bench, monitored = verify(run, base, folder, dev)
    rows = {}
    held = {}
    sensor = []
    cost = [{"record": "all", "phase": "archive", **doc["setup"]}]
    for k in keys:
        rows[k], held[k], diag = analyze(k, run, base, folder, doc, bench, monitored)
        sensor.append(diag)
        cost.extend(
            {"record": k, "phase": phase, **values}
            for phase, values in doc["records"][k].get("costs", {}).items()
        )
        print("scored", k, flush=True)
    report.mkdir(parents=True, exist_ok=True)
    for group, results in (("motion", rows), ("adaptation", held)):
        evaluate.write(
            report / (group + ".csv"),
            [
                {"record": k, "method": n, **v}
                for k, h in results.items()
                for n, v in sorted(h.items())
            ],
        )
        evaluate.write(report / (group + "_means.csv"), evaluate.summary(results))
    evaluate.write(report / "instruments.csv", sensor)
    evaluate.write(report / "costs.csv", cost)
    register = {
        "mean": bool(np.mean([z["mean_mm"] for z in sensor]) <= 3.0),
        "p95": bool(np.mean([z["p95_mm"] for z in sensor]) <= 6.0),
        "peak": max(z["peak_mm"] for z in sensor) <= 30.0,
        "full": all(z["failed"] == 0 for z in sensor),
    }
    v = {
        "motion": decision.decide(rows, dev, FULL),
        "adaptation": decision.decide(held, dev, WARM),
        "registration": {
            "checks": register,
            "pass": all(register.values()) if not dev else None,
        },
        "no_ends": keep(rows, "joint", "known_ends", dev),
        "no_start": keep(rows, "joint", "known_initial", dev),
        "no_ends_feedback": keep(rows, "seen_cycle", "known_cycle", dev, masked=True),
        "all_ends_feedback": keep(rows, "seen_cycle", "known_cycle", dev),
    }
    dump(report / "decision.json", v)
    dump(
        report / "receipt.json",
        {
            "dev": dev,
            "methods": doc["input"]["methods"],
            "issued": digest(run / "issued.json"),
            "prior": digest(base / "observations.json"),
            "sensing": digest(base / "monitored.json"),
            "frames": sum(r["frames"] - 2 for r in sensor),
            "trials": len(keys),
            "failed": [k for k, row in doc["records"].items() if row["failed"]],
        },
    )
