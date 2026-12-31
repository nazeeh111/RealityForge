"""Compile an addressed sensor fit to C++ and emit a separate test stream.

The model contains two starting poses, grip identities and fitted numeric
coefficients. Only the frames command can emit any later measurements.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from benchmarks.io import read
from forge.scan import deploy, load_capture, program, signal
from forge.world import Trial, edges


def initialize(
    document, calibration, base="revision", *, sensor_sd_mm=0.0, with_gaps=False
):
    """Build from a two-pose prefix without accepting any command suffix."""
    if (
        set(document) != {"format", "units", "up", "dt", "chains", "grips", "start"}
        or document["format"] != "realityforge.start/1"
        or document["units"] != "m"
        or document["up"] != "z"
        or document["dt"] != 0.01
    ):
        raise ValueError("Only the two-pose metric initializer is accepted")
    x = np.asarray(document["start"], float)
    if (
        x.ndim != 3
        or x.shape[0] != 2
        or x.shape[2] != 3
        or not 10 <= x.shape[1] <= 36
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected two complete poses")
    # The common batch compiler requires a minimum duration. Synthetic
    # hold rows are discarded before export. No measured commands enter.
    hold = np.concatenate([x, np.repeat(x[1:], 48, axis=0)])
    t = Trial.measured(document["chains"], document["grips"], hold)
    return compile_model(
        deploy(calibration, t, base, sensor_sd_mm=sensor_sd_mm, with_gaps=with_gaps),
        with_gaps=with_gaps,
    )


def prefix(doc):
    t, _ = program(doc)
    return {
        "format": "realityforge.start/1",
        "units": "m",
        "up": "z",
        "dt": t.dt,
        "chains": t.chains,
        "grips": t.fixed,
        "start": t.start.tolist(),
    }


def fields(values):
    a = np.asarray(values)
    if a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError("Non-numeric stream field")
    return " ".join(map(str, a.reshape(-1).tolist()))


def compile_model(doc, *, with_gaps=False):
    t, h = program(doc)
    w = doc["world"]
    c = w["correction"]
    n, k = t.start.shape[1], h.plan.k
    drive = c["controls"]
    if (
        len(w["members"]) != 4
        or list(drive) != t.fixed
        or t.frame != (drive[0], drive[-1])
        or c["kind"] not in ("driver", "state", "contrast", "raw")
        or not np.isclose(t.dt, 0.01, atol=1e-10, rtol=0)
    ):
        raise ValueError(
            "Requires a 100 Hz four-member program with four ordered grip points"
        )
    raw = [
        "RF-CYCLE-1",
        f"{n} {k}",
        fields(drive),
        fields(h.plan.order),
        fields(edges(t.chains)),
        fields(h.rest),
        fields(t.start),
        fields(w["weights"]),
    ]
    for member in w["members"]:
        m = member["model"]
        if m["settings"][0] != 1:
            raise ValueError("Streaming requires a single substep per observation")
        raw.extend(
            [
                fields([len(m["mass"]), len(m["links"]), len(m["bends"])]),
                fields(m["settings"]),
                fields(m["mass"]),
                fields(m["links"]),
                fields(m["bends"]),
            ]
        )
        if len(m["mass"]) > n:
            raw.append(fields(m["latent"]))
    raw.extend(
        [
            f"{c['kind']} {int(c['yaw'])} {len(c['center'])}",
            *(fields(c[key]) for key in ("center", "scale", "coef", "offset")),
            fields(h.coef),
        ]
    )
    if with_gaps:
        from .delivery import matrices

        raw[0] = "RF-ARRIVALS-1"
        raw.append(fields(matrices(doc, k)))
    return "\n".join(raw) + "\n"


def frames(doc, z=None, *, arrivals=None):
    t, h = program(doc)
    if arrivals is not None:
        if z is not None:
            raise ValueError("Choose a strict or arrival-timed log")
        groups = arrivals.check(len(t.driver)).packets(h.plan.k)
    if z is not None and np.shape(z) != (len(t.driver) - 3, 3):
        raise ValueError("Supply exactly one XYZ per tick, delayed one sample")
    for f in range(2, len(t.driver)):
        action = fields(t.driver[f, t.fixed, 1:])
        if z is not None and f >= 3:
            site = h.plan.order[(f - 3) % h.plan.k]
            action += f" {f - 1} {site} " + fields(z[f - 3])
        if arrivals is not None:
            action += f" {len(groups[f])}"
            for j in groups[f]:
                action += f" {j + 2} {h.plan.order[j % h.plan.k]} " + fields(
                    arrivals.xyz[j]
                )
        yield f"{f} {action}\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["compile", "frames", "prefix", "init"])
    p.add_argument("program", type=Path)
    p.add_argument(
        "--with-gaps",
        action="store_true",
        help="Compile or initialize a receiver for timed arrivals",
    )
    p.add_argument("--sensor", type=Path)
    p.add_argument("--calibrate", nargs=8, type=Path)
    p.add_argument("--base", choices=("preload", "revision"))
    p.add_argument(
        "--sensor-sd-mm",
        type=float,
        help="Optional additive noise standard deviation per axis for init",
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.with_gaps and args.mode not in ("init", "compile"):
        p.error(
            "Use --with-gaps for init or compile and forge.delivery frames to send a log"
        )
    d = read(args.program)
    if args.mode != "init" and (
        args.calibrate or args.base or args.sensor_sd_mm is not None
    ):
        p.error("Only init needs calibration and a base family")
    if args.mode != "frames" and args.sensor:
        p.error("Supply readings only with frames")
    if args.mode == "init":
        if not args.calibrate:
            p.error("Supply eight calibration takes")
        content = initialize(
            d,
            [load_capture(x) for x in args.calibrate],
            args.base or "revision",
            sensor_sd_mm=args.sensor_sd_mm or 0.0,
            with_gaps=args.with_gaps,
        )
    elif args.mode == "prefix":
        import json

        content = json.dumps(prefix(d), allow_nan=False, indent=2) + "\n"
    elif args.mode == "compile":
        content = compile_model(d, with_gaps=args.with_gaps)
    else:
        content = "".join(frames(d, signal(d, args.sensor) if args.sensor else None))
    with args.out.open("x") as f:
        f.write(content)


if __name__ == "__main__":
    main()
