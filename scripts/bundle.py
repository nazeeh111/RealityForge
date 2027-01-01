"""Build a portable, standalone lab without a server or remote imports."""

from __future__ import annotations

import json
import re
from argparse import ArgumentParser
from base64 import b64encode
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"


def encoded(p):
    return b64encode(p.read_bytes()).decode("ascii")


def bundle(session=None):
    page = (WEB / "index.html").read_text()
    css = (WEB / "lab.css").read_text()
    for font in sorted((WEB / "fonts").glob("*.woff2")):
        css = css.replace(
            "url(fonts/" + font.name + ")",
            "url(data:font/woff2;base64," + encoded(font) + ")",
        )
    page = page.replace(
        '<link rel="stylesheet" href="lab.css">', "<style>\n" + css + "\n</style>"
    )
    payload = {
        name: encoded(WEB / name)
        for name in [
            "solver.wasm",
            "decision.wasm",
            "probe.wasm",
            "example.json",
            "fixture.json",
            "monitor.json",
            "shape.json",
            "scan.json",
            "beam.wasm",
            "banks.wasm",
            "witness.wasm",
            "beam.json",
        ]
    }
    if session:
        payload["session.json"] = encoded(session)
    loader = "<script>window.RF_FILES=" + json.dumps(payload) + ";"
    loader += (
        "window.RF_FILES['session.json']??=window.RF_FILES['example.json'];</script>"
    )
    page = page.replace(
        '<script src="kernel.js">', loader + '\n<script src="kernel.js">'
    )
    for name in [
        "kernel.js",
        "view.js",
        "experiment.js",
        "measure.js",
        "reach.js",
        "scan.js",
        "beam.js",
        "roll.js",
        "banks.js",
        "offset.js",
        "challenge.js",
        "witness.js",
        "repeat.js",
        "app.js",
    ]:
        code = (WEB / name).read_text()
        if "</script" in code.lower():
            raise ValueError("Unsafe literal in bundled script")
        page = page.replace(
            f'<script src="{name}"></script>', "<script>\n" + code + "\n</script>"
        )
    if re.search(r"<script src=|url\(fonts", page):
        raise ValueError("Unbundled asset")
    notices = "\n".join(
        p.read_text()
        for p in [
            ROOT / "LICENSE",
            WEB / "fonts/OFL.txt",
            *sorted((WEB / "licenses").glob("*")),
        ]
    )
    return page.replace(
        "</body>", "<!--\nLicenses\n" + notices.replace("--", "- -") + "\n-->\n</body>"
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--session",
        type=Path,
        help="Private session to embed. Do not distribute recordings.",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "RealityForge.html")
    args = parser.parse_args()
    if args.session and "work" not in args.out.resolve().relative_to(ROOT).parts:
        parser.error("Keep private bundles in the ignored work directory")
    args.out.write_text(bundle(args.session))
