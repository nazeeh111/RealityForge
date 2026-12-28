"""Prepare the embargoed motions, forecast from masked packets and score."""

from __future__ import annotations

import argparse
from pathlib import Path

from forge.sources import DEFAULT

from .data import stage
from .evaluate import score
from .forecast import predict


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=["prepare", "predict", "score"])
    p.add_argument("--source", type=Path, default=DEFAULT)
    p.add_argument("--run", type=Path, default=DEFAULT / "sweep")
    p.add_argument("--report", type=Path)
    p.add_argument("--jobs", type=int, default=1, choices=range(1, 9))
    args = p.parse_args()
    if not args.run.resolve().is_relative_to(DEFAULT.resolve()):
        p.error("Keep raw and inferred motion in work/")
    if args.step == "prepare":
        stage(args.run, args.source)
    elif args.step == "predict":
        predict(args.run, args.jobs)
    else:
        score(args.run, args.report or args.run / "report", args.source)


if __name__ == "__main__":
    main()
