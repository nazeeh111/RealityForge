"""Independently check a geometric cable-placement bracket.

No optimizer or simulator is trusted. Arithmetic uses exact fractions of
the binary64 user input. Square roots are rounded up with integer isqrt.
The claims concern a relaxation with a 5% upper extension bound only.
"""

from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction as Q
from itertools import pairwise
from pathlib import Path

MILLION = 10**6
PRECISION = 10**22
EXTENSION = Q(105, 100)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def scalar(x):
    check(type(x) in (int, float) and abs(x) < 1.0e6, "Invalid numeric input")
    return Q.from_float(float(x))


def vector(row):
    check(isinstance(row, list) and len(row) == 3, "Expected XYZ")
    return tuple(map(scalar, row))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def squared(v):
    return dot(v, v)


def norm_upper(v):
    q = squared(v) * PRECISION**2
    # Integer square root of floor(q) is floor(sqrt(q)).
    z = math.isqrt(q.numerator // q.denominator)
    return Q(z + int(z * z < q), PRECISION)


def verify(world, proof):
    check(
        world["format"] == "realityforge.world/1"
        and world["source"]["kind"] == "depth"
        and world["units"] == "m"
        and world["up"] == "z"
        and not world.get("observation"),
        "Use the original depth world with its static goal",
    )
    t = world["trial"]
    n = len(t["start"][1])
    m = n - 4
    check(
        6 <= n <= 48
        and t["chains"] == [list(range(n))]
        and len(world["shape_goal"]) == n,
        "Expected one ordered cable",
    )
    x = list(map(vector, t["start"][1][1:-1]))
    y = list(map(vector, world["shape_goal"][2:-2]))
    g = [x[0], *y, x[-1]]
    check(
        proof["format"] == "realityforge.reach/1"
        and proof["extension_percent"] == 5
        and proof["interior_points"] == m
        and proof["denominator"] == 10_000_000
        and len(proof["vectors"]) == m + 1
        and len(proof["witness_m"]) == m,
        "Unsupported witness",
    )
    radius = scalar(proof["radius_m"])
    check(0 <= radius <= 1, "Invalid displacement radius")
    lo, hi = proof["minimum_error_um"], proof["witness_error_um"]
    check(type(lo) is int and type(hi) is int and 0 <= lo <= hi, "Invalid bracket")
    p = []
    for row in proof["vectors"]:
        check(
            len(row) == 3 and all(type(z) is int and abs(z) < 2**53 for z in row),
            "Invalid witness vector",
        )
        p.append(tuple(Q(z, 10_000_000) for z in row))
    check(
        all(squared(sub(a, b)) <= 1 for a, b in pairwise(p)),
        "Adjacent difference exceeds one",
    )
    spans = [sub(b, a) for a, b in pairwise(x)]
    check(min(map(squared, spans)) > 0, "Zero length span")
    dual = -radius * norm_upper(p[-1])
    for v, span, (a, b) in zip(p, spans, pairwise(g), strict=True):
        dual += dot(v, sub(b, a)) - norm_upper(v) * EXTENSION * norm_upper(span)
    check(max(0, dual) * MILLION >= lo * m, "Lower bound overclaimed")
    delta = vector(proof["upper_shift_m"])
    check(squared(delta) <= radius**2, "Upper grip outside displacement ball")
    pos = list(map(vector, proof["witness_m"]))
    tip = tuple(a + b for a, b in zip(x[-1], delta, strict=True))
    for (a, b), span in zip(pairwise([x[0], *pos, tip]), spans, strict=True):
        check(
            squared(sub(b, a)) <= EXTENSION**2 * squared(span), "Span extends past cap"
        )
    cost = sum(norm_upper(sub(a, b)) for a, b in zip(pos, y, strict=True))
    check(cost * MILLION <= hi * m, "Witness cost understated")
    return {
        "radius_m": float(radius),
        "extension_percent": 5,
        "interior_points": m,
        "lower_mm": lo / 1000,
        "upper_mm": hi / 1000,
        "gap_mm": (hi - lo) / 1000,
        "scope": "static geometric relaxation",
    }


def read(path):
    if path.stat().st_size > 20_000_000:
        raise ValueError("Input too large")
    return json.loads(path.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("world", type=Path)
    parser.add_argument("proof", type=Path)
    opt = parser.parse_args()
    print(json.dumps(verify(read(opt.world), read(opt.proof)), indent=2))
