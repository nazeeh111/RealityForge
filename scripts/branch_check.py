"""An isolated synthetic test of the frozen-forecast exchange.

Private synthetic blobs have the source schema and checksum convention.
The only substitutions are the roster, acquisition and source paths.
"""

from __future__ import annotations

import argparse
import hashlib
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks.io import dump, read
from experiments.branches import data, evaluate, run
from experiments.branches.fit import METHODS
from experiments.branches.models import Features
from experiments.branches.sensor import Advisor
from experiments.branches.topology import measured
from forge.world import edges


def example(wire, key, frames=23):
    """Asymmetric arms, projected camera axes and an unlabeled interior response."""
    trunk = list(range(13))
    arms = (
        [[4, 13, 14, 15], [8, 16, 17, 18, 19], [8, 20, 21, 22, 23]]
        if wire
        else [[4, 13, 14, 15, 16, 17, 18], [8, 19, 20, 21, 22, 23, 24]]
    )
    chains = [trunk, *arms]
    p = np.zeros((24 if wire else 25, 3))
    z = np.linspace(-1.0, 1.0, 13)
    p[trunk] = np.stack([0.36 * z, 0.05 * z**3 + 1.0, 0.3 + 0.17 * z**2], 1)
    for j, path in enumerate(arms):
        x = np.linspace(0, 1, len(path))
        p[path] = p[path[0]] + np.stack(
            [
                (-0.11 if j == 0 else 0.13) * x,
                (0.05 if j % 2 else -0.06) * x**2,
                -(0.17 + j * 0.019) * x,
            ],
            1,
        )
    t = np.arange(frames)[:, None]
    q = np.linspace(-1, 1, len(p))[None]
    y = np.repeat(p[None], frames, axis=0)
    y[:, :, 2] += 0.012 * np.sin((key + 4) * 0.007 * t + key * 0.12 + q)
    y[:, :, 0] += 0.015 * np.sin(0.1 * t + q)
    y[:, :, 1] += 0.003 * np.cos(0.16 * t + q)
    return chains, y


def fixtures(base):
    source = base / "example"
    source.mkdir(parents=True)
    rows = []
    for group in data.GROUPS:
        for i in range(10):
            k = f"{group}-{i}"
            chains, y = example(group.endswith("wire"), i)
            path = source / (k + ".npz")
            e = edges(chains)
            np.savez(
                path,
                full=y[:, :, [0, 2, 1]] * np.array([1000.0, -1000.0, 1000.0]),
                edge_connection=e,
            )
            b = path.read_bytes()
            rows.append(
                {
                    "key": k,
                    "group": group,
                    "stratum": "4sec" if i < 8 else "2sec",
                    "chunk": i,
                    "clip": 0,
                    "role": "fit" if i < 8 else "test",
                    "path": path.name,
                    "blob": hashlib.sha1(
                        b"blob " + str(len(b)).encode() + b"\0" + b
                    ).hexdigest(),
                }
            )
    return source, rows


def prefix_check(folder, group):
    """Test full outputs after truncation and unrelated measurement changes."""
    a = Advisor.read(read(folder / (group + ".json")))
    chains, y = example(group.endswith("wire"), 9)

    def forecast(track, readings):
        f = Features.build(measured(chains, track))
        h = f.chart
        slot = a.stats["slot"]
        states, forecasts = a.open_loop(f)
        observed = a.observe(f, states, slot, readings[:-1, h.observed_sites[slot]])
        return {**forecasts, **{"s_" + k: p for k, p in observed.items()}}, h

    true, c = forecast(y, y)
    assert len(true) == 2 * len(METHODS) + 3
    v = y.copy()
    v[16:, c.raw.fixed, 1] += 0.05
    m = y.copy()
    m[15:, c.observed_sites[a.stats["slot"]], 0] -= 0.06
    for j, i in enumerate(c.observed_sites):
        if j != a.stats["slot"]:
            m[2:, i, 0] += 1.0
    changed, _ = forecast(v, m)
    short, _ = forecast(y[:16], y[:16])
    for k in true:
        np.testing.assert_allclose(true[k][:16], short[k], rtol=0, atol=1e-10)
        np.testing.assert_allclose(true[k][:16], changed[k][:16], rtol=0, atol=1e-10)
    print(group, "truncated and independent stream tests", len(true))


def exercise(base):
    if base.exists() and any(base.iterdir()):
        raise FileExistsError("Select a new location for a synthetic run")
    source, rows = fixtures(base)
    split = base / "roster.json"
    folder = base / "study"
    dump(split, rows)
    lock = base / "fixture_lock.json"
    dump(lock, {"synthetic": True})
    with ExitStack() as cx:
        for mod in [data, run, evaluate]:
            cx.enter_context(patch.object(mod, "LOCK", lock))
        for mod in [data, evaluate]:
            cx.enter_context(patch.object(mod, "ROSTER", split))
        cx.enter_context(patch.object(data, "get_source", return_value=rows))
        data.stage(folder, source)
        run.train(folder)
        for g in data.GROUPS:
            prefix_check(folder, g)
        run.apply(folder, "open", 1)
        run.apply(folder, "sensor", 1)
        seals = {k: run.seal(folder, k) for k in ("open", "sensor")}
        report = folder / "report"
        evaluate.evaluate(folder, source, report, seals)
        decision = read(report / "decision.json")
        print("Complete synthetic trial. Failed rows", decision["failures"])
        if decision["failures"]:
            raise ValueError("Failed synthetic trajectories")
        p = next((folder / "open").glob("*.npz"))
        with p.open("ab") as stream:
            stream.write(b"tamper")
        try:
            run.seal(folder, "open")
        except ValueError as e:
            if "mismatch" not in str(e):
                raise
            print("Deliberately altered synthetic forecast rejected")
        else:
            raise ValueError("Changed forecast accepted")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    exercise(p.parse_args().work)
