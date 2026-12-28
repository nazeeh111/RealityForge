"""Partition by specimen first, then by whole five-second recordings."""

import hashlib
import re
from collections import defaultdict
from forge.sources import clips, layout, DEV, TEST, MID, DEFAULT
from forge.world import Trial


def interval(source):
    match = re.fullmatch(r"(.+?)_block\d+_frames(\d+)to(\d+)\.pkl", source.path.name)
    if match:
        return match[1], int(match[2]), int(match[3])
    # One upstream mid-grasp clip ships under an opaque name. It cannot
    # share the training grasp, but we cannot assert a frame-range gap.
    if source.label == "BDLO1_mid_clamp/eval/text.pkl":
        return ("unknown:BDLO1_mid_clamp", -1, -1)
    raise ValueError("No source frame interval " + source.label)


def priority(source):
    return hashlib.sha256(("cable.v1/" + source.label).encode()).hexdigest()


def separated(a, b):
    if not a.specimen.startswith("B"):
        # The numbers do not establish absolute timestamps. Use a file-ID
        # embargo anyway and report the unresolved provenance limitation.
        return abs(int(a.path.stem) - int(b.path.stem)) > 1
    group, start, end = interval(a)
    other, lo, hi = interval(b)
    return group != other or max(start - hi, lo - end) > 500


def partition(name, root=DEFAULT):
    """Choose calibration clips from train by name only, before decoding."""
    candidates = sorted(clips(name, root=root), key=priority)
    if name in DEV:
        # Development targets are from train ONLY. The other four eval
        # directories are never used for architecture choices.
        target = candidates[:8]
        candidates = candidates[8:]
    elif name in TEST:
        target = clips(name, "eval", root=root)
    else:
        raise ValueError(name)
    if name in MID:
        target += clips(name, "eval", middle=True, root=root)
    keep = []
    groups = defaultdict(int)
    for _ in range(8):
        valid = [x for x in candidates if all(separated(x, z) for z in target + keep)]
        if not valid:
            raise ValueError(f"Fewer than eight isolated calibration clips for {name}")

        def bucket(x):
            return interval(x)[0] if name.startswith("B") else "_"

        pick = min(valid, key=lambda x: (groups[bucket(x)], priority(x)))
        keep.append(pick)
        groups[bucket(pick)] += 1
    return keep, target


def load(source):
    y = source.read()
    chains, grips, _ = layout(source.specimen, source.middle)
    return Trial.measured(chains, grips, y), y


def calibration(name, root=DEFAULT):
    keep, _ = partition(name, root)
    trials, data = zip(*(load(x) for x in keep))
    return list(trials), list(data)
