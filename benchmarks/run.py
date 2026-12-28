"""Run one auditable stage per invocation. See docs/reproduce.md."""

from __future__ import annotations
import argparse
from pathlib import Path

from forge.sources import DEFAULT, DEV, TEST, acquire
from .io import prepare, check_lane, dump, read, digest
from .evaluate import committed, evaluate, report
from .predict import predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "fetch",
            "prepare",
            "predict",
            "neural",
            "reference",
            "solo",
            "score",
            "smoke",
        ],
    )
    parser.add_argument("--data", type=Path, default=DEFAULT)
    parser.add_argument("--run", type=Path, default=DEFAULT / "experiment")
    parser.add_argument("--lane", default="dev", choices=["dev", "test"])
    parser.add_argument("--objects", nargs="+", choices=DEV + TEST)
    parser.add_argument(
        "--minimal", action="store_true", help="CPU-only optional DEFT imports"
    )
    parser.add_argument(
        "--portable", action="store_true", help="Export all individual fitted worlds"
    )
    parser.add_argument(
        "--include", nargs="+", choices=["neural", "reference"], default=[]
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    run = args.run
    if args.stage == "fetch":
        acquire(args.data)
        return
    lane = args.lane
    universe = DEV if lane == "dev" else TEST
    names = args.objects or universe
    if args.stage == "smoke":
        lane = "test"
        names = ("DLO2",)
        if not (args.data / "DEFORM").exists():
            acquire(args.data, ("DEFORM",))
    elif not set(names).issubset(universe) or len(set(names)) != len(names):
        parser.error("Choose distinct objects from the selected partition")
    check_lane(run, lane)
    if args.stage in ("prepare", "smoke"):
        prepare(run, lane, args.data, names)
        if args.stage == "prepare":
            return
    if args.stage == "solo":
        from .reference import solo

        for name in names:
            if name.startswith("B"):
                solo(
                    run / "input" / name,
                    run / "solo" / name,
                    name,
                    args.data / "DEFT",
                    args.minimal,
                )
        return
    folder = dict(
        predict="predictions", smoke="quick", neural="neural", reference="reference"
    )
    if args.stage in folder:
        for name in names:
            inp = run / "input" / name
            dest = run / folder[args.stage] / name
            if args.stage == "reference" and not name.startswith("B"):
                continue
            quick = args.stage == "smoke"
            manifest = dest / "predictions.json"
            if manifest.exists():
                old = committed(dest, read(inp / "index.json"), quick)
                if old.get("inputs") != digest(inp / "index.json"):
                    raise ValueError(
                        "Inputs have changed. Choose a fresh run directory."
                    )
                print(name, "verified existing predictions", flush=True)
            else:
                if args.stage == "neural":
                    from .neural import run as neural

                    neural(inp, dest, name)
                elif args.stage == "reference":
                    from .reference import run as reference

                    reference(inp, dest, name, args.data / "DEFT", args.minimal)
                else:
                    predict(inp, dest, name, quick=quick, portable=args.portable)
                old = committed(dest, read(inp / "index.json"), quick)
                old["inputs"] = digest(inp / "index.json")
                dump(manifest, old)
            if quick:
                rows, _ = evaluate(run, name, ["quick"], True)
                if len(rows) != 1 or "failure" in rows[0]:
                    raise ValueError("Smoke replay failed")
                print(rows[0])
                print("Portable world", dest / "000.world.json")
                dump(dest / "score.json", rows[0])
        return
    rows, details = [], {}
    official = lane == "test" and tuple(names) == TEST and "neural" in args.include
    # Refuse to score changed, stale or uncommitted prediction sets.
    parts = {
        n: ["predictions"]
        + [v for v in args.include if v != "reference" or n.startswith("B")]
        for n in names
    }
    for name in names:
        index = run / "input" / name / "index.json"
        for part in parts[name]:
            meta = committed(run / part / name, read(index))
            if meta.get("inputs") != digest(index):
                raise ValueError("Forecast input mismatch")
    for name in names:
        values, details[name] = evaluate(run, name, parts[name])
        rows.extend(values)
    output = args.report or run / "scores"
    report(rows, output, official)
    dump(output / "receipts.json", details)
    dump(
        output / "sources.json",
        {name: read(run / "outcome" / name / "sources.json") for name in names},
    )


if __name__ == "__main__":
    main()
