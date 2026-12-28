"""Inventory, file embargoes and exact overlap audit. Never a predictor input."""

from __future__ import annotations
import hashlib
import numpy as np
from .split import interval, separated


def audit_names(keep, targets):
    if not all(separated(a, b) for a in keep for b in targets):
        raise ValueError("Embargo failure")
    groups = {}

    def add(key, distance):
        groups[key] = min(groups.get(key, distance), distance)

    if keep[0].specimen.startswith("B"):
        for a in keep:
            group, start, end = interval(a)
            for b in targets:
                other, lo, hi = interval(b)
                if group == other:
                    add(group, max(start - hi, lo - end))
    else:
        for a in keep:
            for b in targets:
                add("file-id-only", abs(int(a.path.stem) - int(b.path.stem)))
    return groups


def windows(y, length=25):
    """Fingerprint contiguous 250 ms chunks, using every start position."""
    x = np.ascontiguousarray(y, dtype="<f8")
    return {
        hashlib.sha256(x[i : i + length]).digest() for i in range(len(x) - length + 1)
    }


def overlaps(fit, target):
    calibration = set().union(*(windows(t) for t in fit))
    earlier = set()
    audit = []
    for y in target:
        keys = windows(y)
        audit.append(
            {"fit": len(keys & calibration), "previous_test": len(keys & earlier)}
        )
        earlier.update(keys)
    return audit
