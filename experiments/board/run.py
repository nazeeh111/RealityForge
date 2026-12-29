"""Run the repeated-harness experiment in separate stages."""

import argparse
from pathlib import Path

from benchmarks.io import dump

from . import data, forecast, monitor, source


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=(
            "freeze",
            "prepare",
            "routes",
            "answer",
            "predict",
            "monitor",
            "reference",
            "score",
        ),
    )
    p.add_argument("--run", type=Path, default=data.RUN)
    p.add_argument("--folder", type=Path, default=source.ROOT)
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--development", action="store_true")
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    run, dev = a.run, a.development
    if a.stage == "freeze":
        if data.LOCK.exists():
            data.verify(False, run)
        else:
            dump(data.LOCK, data.fingerprint())
    elif a.stage == "prepare":
        data.prepare(run, a.folder, dev, a.ffmpeg)
    elif a.stage == "routes":
        forecast.routes(run, dev)
    elif a.stage == "answer":
        forecast.answer(run, dev, a.folder)
    elif a.stage == "predict":
        forecast.predict(run, dev)
    elif a.stage == "monitor":
        monitor.predict(run, dev, a.folder, a.ffmpeg)
    elif a.stage == "reference":
        forecast.reference(run, dev, a.folder)
    else:
        from .evaluate import score

        if not a.report:
            p.error("Supply --report and an empty directory")
        score(run, dev, a.folder, a.report)


if __name__ == "__main__":
    main()
