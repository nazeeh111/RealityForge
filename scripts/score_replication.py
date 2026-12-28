"""Output-only compatibility adapter for the frozen replication scorer.

The original score command leaves a partial JSON file on NumPy 2.3.5.
Change only the JSON type of the computed rank. No retraining, prediction,
filtering, threshold adjustment or reordering.
"""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks.io import check_lane, digest, dump, read
from forge.sources import DEFAULT

from . import markerless as base
from . import replication as frozen


def write_report(path, value):
    if path.name == "decision.json":
        rank = value["rank"]
        if (
            isinstance(rank, bool)
            or not isinstance(rank, (np.integer, int))
            or not 1 <= rank <= len(frozen.METHODS)
        ):
            raise ValueError("Expected a finite, one-based method rank")
        value = {**value, "rank": int(rank)}
    dump(path, value)


def evaluate(run, source, report):
    check_lane(run, "test")
    if frozen.freeze() != read(frozen.LOCK) or base.frozen() != read(base.LOCK):
        raise ValueError("Changed replication protocol")
    if report.exists() and any(report.iterdir()):
        raise FileExistsError(
            "Preserve earlier output by selecting an empty report directory"
        )
    items = read(frozen.ROSTER)
    frozen.check_inputs(run, items)
    before = digest(run / "sealed.json")
    with patch.object(frozen, "dump", write_report):
        frozen.evaluate(run, source, items, report)
    after = digest(run / "sealed.json")
    if before != after or read(report / "integrity.json")["seal"] != read(
        run / "sealed.json"
    ):
        raise ValueError("Forecast commitments changed")
    print("Unchanged prediction manifest", before)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=DEFAULT / "track-source")
    p.add_argument("--run", type=Path, default=DEFAULT / "replication")
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    evaluate(args.run, args.source, args.report or args.run / "checked-scores")
