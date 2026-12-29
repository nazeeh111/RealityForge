"""Owner-mediated optical queries with delayed prediction updates.

Use only forecasts already sealed by the ordinary predictor. The optical
channel is separate from the five fixture readouts. A second replay uses
a pose reconstructed from one image, retaining no initial free-point labels.
"""

from __future__ import annotations

import numpy as np

from benchmarks.io import dump, read
from forge import strip

from . import data, film, forecast, model, source

SCHEMES = ("camera", "reconstruction")
ROUTE = ("cycle", "balanced", "active", "local", "batch", *strip.FIXED)
HELD = ("active", "cycle", "local", "balanced")
PREFIXES = ("", "rod_", "slow_", "slow_rod_")
KEYS = ("observations", "predictions")


def bases(run, key, submitted):
    r = submitted["records"][key]
    plain = data.retrieve(
        run / "ordinary" / (key + ".npz"), r["ordinary"], forecast.ORDINARY
    )
    image = data.retrieve(
        run / "image" / (key + ".npz"),
        r["image"],
        (*forecast.ROUTES, *forecast.QUERIES),
    )
    return {"camera": plain[model.PRIMARY], "reconstruction": image["joint"]}


def owner(key, projection, forecasts, folder, ffmpeg):
    length = len(forecasts["camera"])
    result = {n: np.empty((length, 12, 97), np.uint8) for n in SCHEMES}
    # All 12 sites are requested each tick by the 12 fixed policies.
    # Record the joint tape once. Two separate wire estimates define
    # different lines. No response label enters the owner.
    witnesses = []
    for t, image in enumerate(film.frames(key, length, 4.0, folder, ffmpeg)):
        if t >= 2 and (t - 2) % 20 == 0:
            witnesses.append(image.copy())
        for name in SCHEMES:
            p, n = strip.aim(forecasts[name][t])
            result[name][t] = strip.pixels(image, projection, p, n)
    return result, np.stack(witnesses)


def run_filter(x, scatter, values, methods=strip.SCHEMES):
    if values.shape != (len(x), 12):
        raise ValueError("Wrong scalar tape")

    def read(t, p, n, query):
        return values[t, query]

    paths, tapes = strip.stream(x, scatter, read, methods)
    paths.update({"rod_" + k: strip.axial(x, v) for k, v in paths.items()})
    paths.update({"slow_" + k: strip.smooth(x, v) for k, v in paths.items()})
    return {"prior": x, **paths}, tapes


def replay_single(x, scatter, values, name):
    def read(t, p, n, query):
        if name != "batch" and len(query) != 1:
            raise ValueError("Reading budget exceeded")
        return values[t, query]

    paths, traces = strip.stream(x, scatter, read, (name,))
    return paths[name], traces[name]


def verify(x, scatter, values, paths, logs, methods):
    n = min(len(x) - 1, 34)
    short, events = run_filter(x[:n], scatter, values[:n], methods)
    forecast.prefix(paths, short)
    for name, tape in events.items():
        if not np.array_equal(logs[name][: n - 1], tape[: n - 1]):
            raise ValueError("Future readings affect the plan")
    # Each isolated policy must reproduce its issued coordinates when
    # every unrequested reading is replaced by infinity.
    for name in methods:
        private = np.where(logs[name], values, np.inf)
        single, plan = replay_single(x, scatter, private, name)
        np.testing.assert_array_equal(paths[name], single)
        np.testing.assert_array_equal(logs[name], plan)
        np.testing.assert_array_equal(paths["rod_" + name], strip.axial(x, single))
        np.testing.assert_array_equal(paths["slow_" + name], strip.smooth(x, single))
        np.testing.assert_array_equal(
            paths["slow_rod_" + name], strip.smooth(x, strip.axial(x, single))
        )
    for name, tape in logs.items():
        counts = tape.sum(1)
        expected = np.ones(len(x) - 3, dtype=int)
        if name == "batch":
            expected = 12 * ((np.arange(len(x) - 3) % 12) == 11)
        if (
            tape[:2].any()
            or tape[-1].any()
            or not np.array_equal(counts[2:-1], expected)
        ):
            raise ValueError("Detector budget broken")


def predict(run, dev, folder=source.ROOT, ffmpeg="ffmpeg"):
    end = data.new(run, "monitored")
    obs = data.following(run, "observations", dev)
    submitted = forecast.check_previous(
        run, dev, "predictions", ["observations", "routes", "answers"]
    )
    meta = forecast.receipt(run, dev, KEYS)
    begin = data.clock()
    proj = data.project(obs, run).map
    scatter = strip.calibration(model.memories(data.training(obs, run, dev)))
    meta["scatter"] = data.deposit(run / "scatter.npz", scatter=scatter)
    meta["fit"] = data.elapsed(begin)
    for key in obs["records"]:
        home = run / "monitor" / key
        x = bases(run, key, submitted)
        stamp = home / "complete.json"
        context = {
            "source": meta["source"],
            "scatter": meta["scatter"],
            "key": key,
            "decoder": ffmpeg,
        }
        if stamp.exists():
            marked = read(stamp)
            if marked["context"] != context:
                raise ValueError("Different optical experiment")
            meta["records"][key] = marked["record"]
            witness(run, key, meta)
            for arm in SCHEMES:
                preds, logs, tape = products(run, key, meta, arm)
                np.testing.assert_array_equal(preds["prior"], x[arm])
                verify(x[arm], scatter, tape, preds, logs, tuple(logs))
            print("verified strips", key, flush=True)
            continue
        start = data.clock()
        profiles, views = owner(key, proj, x, folder, ffmpeg)
        row = {"decode": data.elapsed(start)}
        row["witness"] = data.deposit(home / "witness.npz", luminance=views)
        for name in SCHEMES:
            methods = strip.SCHEMES if name == "camera" else ROUTE
            start = data.clock()
            measured = strip.detect(profiles[name])
            predictions, queries = run_filter(x[name], scatter, measured, methods)
            cost = data.elapsed(start)
            start = data.clock()
            verify(x[name], scatter, measured, predictions, queries, methods)
            check = data.elapsed(start)
            row[name] = {
                "cost": cost,
                "verify": check,
                "signals": data.deposit(
                    home / (name + ".npz"), profiles=profiles[name], values=measured
                ),
                "outputs": data.deposit(home / (name + "-forecast.npz"), **predictions),
                "sites": data.deposit(home / (name + "-queries.npz"), **queries),
            }
        meta["records"][key] = row
        dump(stamp, {"context": context, "record": row})
        print("strips", key, flush=True)
    dump(end, meta)


def products(run, key, doc, mode):
    home = run / "monitor" / key
    if mode not in SCHEMES:
        raise ValueError("Wrong input mode")
    row = doc["records"][key][mode]
    names = strip.SCHEMES if mode == "camera" else ROUTE
    predictions = data.retrieve(
        home / (mode + "-forecast.npz"),
        row["outputs"],
        (*[p + n for p in PREFIXES for n in names], "prior"),
    )
    sites = data.retrieve(home / (mode + "-queries.npz"), row["sites"], names)
    signals = data.retrieve(
        home / (mode + ".npz"), row["signals"], ("profiles", "values")
    )
    np.testing.assert_equal(signals["values"], strip.detect(signals["profiles"]))
    return predictions, sites, signals["values"]


def witness(run, key, doc):
    return data.retrieve(
        run / "monitor" / key / "witness.npz",
        doc["records"][key]["witness"],
        ("luminance",),
    )["luminance"]


def manifest(run, dev):
    return forecast.check_previous(run, dev, "monitored", KEYS)
