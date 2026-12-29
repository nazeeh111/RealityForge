"""Generate a local, offline bench viewer from a recording or five CSV files."""

from __future__ import annotations

import argparse
import base64
import csv
from pathlib import Path

import numpy as np

from experiments.tendon.protocol import KEYS, verify
from experiments.tendon.source import split
from forge.bench import LAWS, compile_response, encoded, profiles, read_capture, session
from forge.sources import DEFAULT, ROOT
from forge.wrench import Adapter

WEB = ROOT / "web/bench"


def recorded(case):
    verify()
    train = split("train")
    load = KEYS[case]
    x = split(str(load))[int(case[-1])]
    doc = session(train, x, load, case)
    with (ROOT / "results/tendon/trials.csv").open(newline="") as f:
        published = {
            (r["method"], r["schedule"]): float(r["force_mN"])
            for r in csv.DictReader(f)
            if r["trial"] == case
        }
    for name in ("phase", *LAWS):
        base = profiles(doc, name)
        for key, ticks in doc["schedules"].items():
            fit = Adapter.learn(base[:, ticks], load, x[ticks, :6], "joint")
            y = fit.predict(base)
            start = 2 if key == "start" else 1000
            error = (
                np.linalg.norm(y[start:, :3] - x[start:, :3], axis=-1).mean() * 1000.0
            )
            np.testing.assert_allclose(
                error, published[name + "_joint", key], rtol=0, atol=1e-7
            )
    print("Reproduced", case, "28 registered mean errors")
    return doc


def page(doc):
    def load(file):
        return (WEB / file).read_text()

    html = load("index.html")
    styles = load("style.css")
    for font in sorted((WEB.parent / "fonts").glob("*.woff2")):
        styles = styles.replace(
            "url(../fonts/" + font.name + ")",
            "url(data:font/woff2;base64,"
            + base64.b64encode(font.read_bytes()).decode()
            + ")",
        )
    html = html.replace(
        '<link rel="stylesheet" href="style.css" />',
        "<style>\n" + styles + "\n</style>",
    )
    data = (
        encoded(doc)
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026")
    )
    html = html.replace(
        '<script src="demo.js"></script>',
        "<script>window.RF_BENCH=" + data + ";</script>",
    )
    for f in ("model.js", "plot.js", "app.js"):
        source = load(f)
        if "</script" in source.lower():
            raise ValueError("Unsafe embedded script")
        html = html.replace(
            f'<script src="{f}"></script>', "<script>\n" + source + "\n</script>"
        )
    if "script src=" in html or "url(../" in html or 'href="style.css"' in html:
        raise ValueError("Unbundled resource")
    licenses = (
        (ROOT / "LICENSE").read_text()
        + "\n"
        + (WEB.parent / "fonts/OFL.txt").read_text()
    )
    return html + "\n<!--\n" + licenses.replace("--", "- -") + "\n-->\n"


def save_example(doc, out):
    html = page(doc)
    model = compile_response(doc, "bank", "uniform")
    out.mkdir(parents=True, exist_ok=False)
    (out / "SensorBench.html").write_text(html)
    (out / "session.json").write_text(encoded(doc))
    (out / "bank.response.json").write_text(encoded(model))
    with (out / "angle.csv").open("x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["angle_deg"])
        w.writerows([x] for x in doc["angle"])
    print("Local recording and parameters in", out, "Keep private.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--case", choices=sorted(KEYS))
    group.add_argument(
        "--files",
        nargs=5,
        type=Path,
        metavar=("BARE1", "BARE2", "LOAD1", "LOAD2", "REFERENCE"),
    )
    p.add_argument("--grams", type=float)
    p.add_argument("--out", type=Path, default=DEFAULT / "force-lab")
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a fresh private directory")
    if args.files:
        if args.grams is None:
            p.error("Give the reference load in grams")
        trials = [read_capture(f) for f in args.files]
        doc = session(
            np.stack(trials[:4]), trials[4], args.grams, "Imported bench trial"
        )
    else:
        if args.grams is not None:
            p.error("The published trial has a known nominal mass")
        doc = recorded(args.case or "15g_0")
    save_example(doc, args.out)


if __name__ == "__main__":
    main()
