"""A no-track input arm for the registered four-cable recordings.

The owner supplies only the camera file for a test recording. The scorer
opens trajectories later. Development and held-out archives are disjoint.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from benchmarks.io import digest, dump, read
from experiments.board import data, model, source
from forge import eye, lead, movie, optical, strip
from forge import film_model as fm
from forge.planar import solve
from forge.sources import DEFAULT, ROOT

HERE = Path(__file__).resolve().parent
LOCK = HERE / "lock.json"
FOLDER = DEFAULT / "movie-run"
RECIPES = (
    "simple",
    "linear",
    "rod",
    "no_turn",
    "reuse",
    "geodesic_rod",
    "geodesic_paired",
    "guided",
    "median",
    "bank",
    "joint",
)
ADAPT = (
    "prior",
    "weighted",
    "viscous",
    "slide",
    "slider",
    "equal_viscous",
    "equal_slide",
    "equal_slider",
    "active",
    "fixed",
)
POLICIES = ("cycle", "active", "balanced", "batch", *strip.FIXED)
SENSED = tuple("seen_" + k for k in POLICIES)
PATHS = (*RECIPES, *("fit_" + k for k in ADAPT), *SENSED)
OBS = (
    "ends",
    "turns",
    "seen",
    "local",
    "warning",
    "query",
    "weights",
    "shapes",
    "responses",
    "sites",
)
MIN = 22


def fingerprint():
    extras = [
        *HERE.glob("*.py"),
        ROOT / "docs/video.md",
        *[ROOT / "native" / p for p in ("eye.mk", "eye.cpp", "trace.cpp")],
        *[
            ROOT / "forge" / p
            for p in ("eye.py", "thread.py", "movie.py", "film_model.py")
        ],
    ]
    return {
        **data.fingerprint(),
        **{str(p.relative_to(ROOT)): digest(p) for p in extras},
    }


def context(dev):
    if not dev and (
        read(LOCK) != fingerprint() or read(data.LOCK) != data.fingerprint()
    ):
        raise ValueError("Source differs from the precommit")
    return {"development": dev, "methods": fingerprint()}


def prior(base):
    """Owner operation. Extract just the two calibration references."""
    info = read(base / "observations.json")
    if (
        info["context"] != digest(base / "context.json")
        or read(base / "context.json")["methods"] != data.fingerprint()
    ):
        raise ValueError("Wrong calibration archive")
    training = {"archive": info["archive"], "maps": info["maps"]}
    path = base / "prior.json"
    if path.exists():
        if read(path) != training:
            raise ValueError("The camera archive has changed")
    else:
        dump(path, training)
    return training


def calibration(base):
    """Forecast access stops at the eight archive files and their camera map."""
    training = read(base / "prior.json")
    if set(training) != {"maps", "archive"}:
        raise ValueError("Unknown camera input")
    z = data.retrieve(
        base / "maps.npz", training["maps"], ("marker", "plane", "lengths", "offset")
    )
    examples = data.training(training, base, True)
    archive = model.memories(examples)
    return (
        z["marker"],
        data.project(training, base),
        archive,
        strip.calibration(archive),
        training,
    )


def fixture_errors(robust, local, h):
    x = eye.unproject(robust["uv"], h)
    b = eye.unproject(local["uv"], h)
    d = np.linalg.norm(x - b, axis=-1)
    velocity = np.linalg.norm(np.diff(x, axis=0, prepend=x[:1]), axis=-1)
    poor = ~robust["ok"] | (robust["contrast"] < 40.0)
    poor |= robust["border"]
    poor[1:] |= robust["rim"][1:, :, 1] < 45.0
    poor[1:] |= robust["contrast"][1] < 40.0
    return (d > 0.008) | (velocity > 0.024) | poor


def hypotheses(a, b, frame, cal):
    """Prior conditioned only on measured fixture movement and frame 0."""
    h, prior, records, _, _ = cal
    ends, routes, notes = fm.routes(a, frame, h, prior, records)
    t = fm.launch(routes["joint"], ends, a["turns"])
    simpler = fm.launch(routes["joint"], fm.commands(b, h), b["turns"])
    match = lead.match(t, records)
    x = {
        "simple": fm.guarded(simpler, lambda: lead.predict(simpler, records)),
        "linear": lead.restore(
            t, optical.chord(ends) + t.start[1] - optical.chord(ends[1])
        ),
        "rod": fm.guarded(t, lambda: solve(t, lead.BASE)[0]),
        "no_turn": fm.guarded(t, lambda: solve(model.off(t), lead.BASE)[0]),
        "reuse": lead.retrieve(t, records, match, match.weights()),
        "joint": fm.guarded(t, lambda: lead.predict(t, records)),
    }
    for name in ("geodesic", "guided", "median", "bank"):
        if routes[name] is None:
            keys = (
                ("geodesic_rod", "geodesic_paired") if name == "geodesic" else (name,)
            )
            for key in keys:
                x[key] = np.full_like(x["linear"], np.nan)
            continue
        other = fm.launch(routes[name], ends, a["turns"])
        corrected = fm.guarded(other, lambda other=other: lead.predict(other, records))
        if name == "geodesic":
            x["geodesic_rod"] = fm.guarded(
                other, lambda other=other: solve(other, lead.BASE)[0]
            )
            x["geodesic_paired"] = corrected
        else:
            x[name] = corrected
    return t, x, notes


def sensing(x, path, cal, ffmpeg):
    """The owner streams one later replay. No later image enters a rod model."""
    _, prior, _, scatter, _ = cal
    values = np.full((len(x), 12), np.nan)
    if not np.isfinite(x).all():
        return {k: x.copy() for k in SENSED}, np.zeros_like(values, bool), values
    count = 0
    for j, gray in enumerate(movie.frames(path, ffmpeg=ffmpeg)):
        if 2 <= j < len(x) - 1:
            p, n = strip.aim(x[j])
            values[j] = strip.detect(strip.pixels(gray, prior.map, p, n))
        count += 1
    if count != len(x):
        raise ValueError("Different video lengths")
    from experiments.board import monitor

    paths, requests = monitor.run_filter(x, scatter, values, POLICIES)
    monitor.verify(x, scatter, values, paths, requests, POLICIES)
    result = {"seen_" + k: paths["slow_rod_" + k] for k in POLICIES}
    return result, requests["cycle"], values


def prefix(x, t, cal, values, images):
    """Check a shortened driver and mask every undesignated optical offset."""
    _, _, records, scatter, _ = cal
    n = min(38, len(t.ends) - 1)
    tt = type(t)(t.start, t.ends[:n], t.angle[:n])
    checks, _ = fm.calibrate(
        tt, cal[1].map, {i: images[i] for i in fm.EXPOSURES}, images[16]
    )
    for key, y in checks.items():
        z = x["fit_" + key]
        if np.isfinite(z).all():
            np.testing.assert_allclose(z[:n], y, rtol=0.0, atol=1.0e-10)
    if not np.isfinite(x["joint"]).all():
        return
    now = lead.predict(tt, records)
    np.testing.assert_allclose(x["joint"][:n], now, rtol=0.0, atol=1.0e-10)
    from experiments.board.monitor import run_filter

    short, _ = run_filter(now, scatter, values[:n], ("cycle",))
    np.testing.assert_allclose(
        x["seen_cycle"][:n], short["slow_rod_cycle"], rtol=0.0, atol=1.0e-10
    )


def predict(path, cal, ffmpeg="ffmpeg"):
    """No track, recording ID, number of frames, or future grip input argument."""
    start = data.clock()
    a, b, images = movie.fixture_input(
        movie.frames(path, ffmpeg=ffmpeg), samples=(*fm.EXPOSURES, 16)
    )
    if len(a["uv"]) < MIN:
        raise ValueError("Need 22 ticks or more for the visual fitting test")
    costs = {"fixtures": data.elapsed(start)}
    begin = data.clock()
    t, x, z = hypotheses(a, b, images[0], cal)
    costs["reconstruct_predict"] = data.elapsed(begin)
    begin = data.clock()
    fit, notes = fm.calibrate(
        t, cal[1].map, {i: images[i] for i in fm.EXPOSURES}, images[16]
    )
    x.update({"fit_" + k: y for k, y in fit.items()})
    costs["identify"] = data.elapsed(begin)
    begin = data.clock()
    updates, query, values = sensing(x["joint"], path, cal, ffmpeg)
    x.update(updates)
    costs["scan"] = data.elapsed(begin)
    begin = data.clock()
    prefix(x, t, cal, values, images)
    costs["audit"] = data.elapsed(begin)
    if sorted(x) != sorted(PATHS):
        raise ValueError("Missing response recipe")
    state = {
        "ends": t.ends,
        "turns": t.angle,
        "seen": a["ok"],
        "local": fm.commands(b, cal[0]),
        "warning": fixture_errors(a, b, cal[0]),
        "query": z["query"],
        "weights": z["weights"],
        "shapes": z["bank"],
        "responses": values,
        "sites": query,
    }
    return (
        x,
        state,
        {
            "costs": costs,
            "notes": notes,
            "angles": a["health"],
            "border": int(a["border"].sum()),
            "frames": len(t.ends),
            "fallback": int(sum(z["fallback"])),
        },
    )


def videos(run, base, folder, dev, ffmpeg):
    mark = context(dev)
    end = data.new(run, "issued")
    start = data.clock()
    cal = calibration(base)
    preparation = data.elapsed(start)
    run.mkdir(parents=True, exist_ok=True)
    meta = {"input": mark, "calibration": cal[-1], "setup": preparation, "records": {}}
    for key in data.names(dev)[1]:
        spec = source.metadata()["records"][key]["videos"]
        path = folder / spec["file"]
        source.fetch(folder, spec["file"], spec)
        sub = run / key
        receipt = sub / "seal.json"
        provenance = {
            "input": mark,
            "prior": cal[-1],
            "file": spec["sha"],
            "ffmpeg": ffmpeg,
        }
        if receipt.exists():
            old = read(receipt)
            if old["source"] != provenance:
                raise ValueError("Different replay inputs")
            issued(run, key, old["record"])
            row = old["record"]
        else:
            begin = data.clock()
            try:
                x, s, log = predict(path, cal, ffmpeg)
            except movie.OpeningFailure as exc:
                if exc.frames < MIN:
                    raise ValueError(
                        "Need 22 ticks or more for the visual fitting test"
                    ) from exc
                row = {
                    "failed": str(exc),
                    "frames": exc.frames,
                    "costs": {"fixtures": data.elapsed(begin)},
                }
            else:
                row = {
                    "failed": "",
                    "predictions": data.deposit(sub / "predictions.npz", **x),
                    "inputs": data.deposit(sub / "camera.npz", **s),
                    **log,
                }
            dump(receipt, {"source": provenance, "record": row})
        meta["records"][key] = row
        print("issued video estimate", key, flush=True)
    dump(end, meta)


def issued(run, key, row):
    if row["failed"]:
        return None, None
    return (
        data.retrieve(run / key / "predictions.npz", row["predictions"], PATHS),
        data.retrieve(run / key / "camera.npz", row["inputs"], OBS),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "prior", "predict", "verify", "score"))
    p.add_argument("--run", type=Path, default=FOLDER)
    p.add_argument(
        "--base",
        type=Path,
        default=data.RUN,
        help="Prior observations and comparison forecasts",
    )
    p.add_argument("--folder", type=Path, default=source.ROOT)
    p.add_argument("--development", action="store_true")
    p.add_argument("--report", type=Path)
    p.add_argument("--ffmpeg", default="ffmpeg")
    a = p.parse_args()
    if a.stage == "freeze":
        if LOCK.exists():
            context(False)
        else:
            dump(LOCK, fingerprint())
    elif a.stage == "prior":
        data.verify(a.development, a.base)
        prior(a.base)
    elif a.stage == "verify":
        from .score import verify

        verify(a.run, a.base, a.folder, a.development)
        print("Film and comparison manifests verified before scoring")
    elif a.stage == "predict":
        videos(a.run, a.base, a.folder, a.development, a.ffmpeg)
    else:
        if not a.report:
            p.error("Supply --report")
        from .score import compare

        compare(a.run, a.base, a.folder, a.report, a.development)


if __name__ == "__main__":
    main()
