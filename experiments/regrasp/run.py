"""Run each stage in its own process. See docs/regrasp.md."""

import argparse
from pathlib import Path

from . import data, evaluate, forecast


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("command", choices=["prepare", "predict", "neural", "score"])
    arg.add_argument("--run", type=Path, default=data.RUN)
    arg.add_argument("--root", type=Path, default=data.DEFAULT)
    arg.add_argument("--report", type=Path)
    args = arg.parse_args()
    if args.command == "prepare":
        data.prepare(args.run, args.root)
    elif args.command == "score":
        if not args.report:
            arg.error("scoring requires --report and an empty destination")
        evaluate.score_all(args.report, args.run, args.root)
    else:
        forecast.predict(args.run, args.command == "neural")


if __name__ == "__main__":
    main()
