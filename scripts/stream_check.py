"""Withhold the next line until the current C++ estimate has arrived."""

from __future__ import annotations

import argparse
import os
import select
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from benchmarks.io import read
from forge.scan import forecast, program, signal
from forge.sources import ROOT
from forge.stream import compile_model, frames

BINARY = ROOT / "build/stream"


def transmit(doc, stream=None, *, arrivals=None):
    """Return estimates and measured pipe round trips for one receiver."""
    timings = []
    with tempfile.TemporaryDirectory() as path:
        config = Path(path) / "model.rfs"
        config.write_text(compile_model(doc, with_gaps=arrivals is not None))
        cmd = [str(BINARY), str(config)]
        if stream is None and arrivals is None:
            cmd.append("--open")
        process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        assert process.stdin and process.stdout and process.stderr
        pending = bytearray()

        def line():
            while b"\n" not in pending:
                ready, _, _ = select.select([process.stdout], [], [], 60)
                if not ready:
                    raise TimeoutError("No estimate until a future sample")
                packet = os.read(process.stdout.fileno(), 8192)
                if not packet:
                    raise RuntimeError(
                        "Stopped before the expected output: "
                        + process.stderr.read(512).decode()
                    )
                pending.extend(packet)
            j = pending.index(b"\n")
            answer = pending[:j]
            del pending[: j + 1]
            return answer.decode()

        try:
            header = line()
            if not header.startswith("time_s,0.x,0.y,0.z"):
                raise ValueError("Wrong stream header")
            results = [line(), line()]
            for frame in frames(doc, stream, arrivals=arrivals):
                start = perf_counter_ns()
                data = frame.encode()
                if process.stdin.write(data) != len(data):
                    raise OSError("Incomplete packet")
                results.append(line())
                timings.append((perf_counter_ns() - start) * 1e-6)
            process.stdin.close()
            if process.wait(timeout=60) or pending or process.stdout.read(1):
                raise RuntimeError("Receiver termination or output framing error")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            for f in (process.stdin, process.stdout, process.stderr):
                f.close()
    a = np.array([list(map(float, x.split(","))) for x in results])
    t, _ = program(doc)
    if arrivals is None:
        expected = forecast(doc, stream)
    else:
        from forge.delivery import run

        expected = run(doc, arrivals)[0]
    np.testing.assert_allclose(
        a[:, 0], t.dt * np.arange(len(t.driver)), rtol=0, atol=1e-12
    )
    x = a[:, 1:].reshape(expected.shape)
    np.testing.assert_allclose(x, expected, rtol=0, atol=1e-8)
    return {
        "frames": len(a),
        "peak_gap_m": float(abs(x - expected).max()),
        "pipe_median_ms": float(np.median(timings)),
        "pipe_p95_ms": float(np.quantile(timings, 0.95)),
        "pipe_max_ms": float(np.max(timings)),
    }


def audit(doc, sensor=None):
    t, gain = program(doc)
    if sensor:
        z = signal(doc, sensor)
    else:
        z = np.array(doc["observation"])[gain.plan.index(t)]
    return {"grips": transmit(doc), "cycle": transmit(doc, z)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path, nargs="?", default=ROOT / "web/scan.json")
    cli.add_argument("--sensor", type=Path)
    args = cli.parse_args()
    print(audit(read(args.input), args.sensor))
