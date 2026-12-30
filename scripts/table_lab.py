"""Build a portable cable-table demo, private replay or own 4 Hz capture."""

from __future__ import annotations

import argparse
import base64
import csv
import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from benchmarks.io import digest, read
from experiments.board import data, film, forecast, model, monitor, source
from forge import optical, strip, table
from forge.planar import Trial, solve
from forge.sources import DEFAULT, ROOT

WEB = ROOT / "web/table"


def safe(doc):
    return (
        table.encoded(doc)
        .strip()
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026")
    )


def content(path):
    return base64.b64encode(path.read_bytes()).decode("ascii")


def page(doc, frames=None):
    styles = (WEB / "table.css").read_text()
    for font in sorted((WEB.parent / "fonts").glob("*.woff2")):
        styles = styles.replace(
            "url(../fonts/" + font.name + ")",
            "url(data:font/woff2;base64," + content(font) + ")",
        )
    page = (WEB / "index.html").read_text()
    page = page.replace(
        '<link rel="stylesheet" href="table.css" />',
        "<style>\n" + styles + "\n</style>",
    )
    data = assets(doc, frames)
    for name in (
        "example",
        "core",
        "draw",
        "reader",
        "feature",
        "plane",
        "stability",
        "lens",
        "project",
        "capture",
        "choice",
        "goal",
        "app",
    ):
        js = data if name == "example" else (WEB / (name + ".js")).read_text()
        if "</script" in js.lower():
            raise ValueError("Unsafe script content")
        page = page.replace(
            f'<script src="{name}.js"></script>', "<script>\n" + js + "\n</script>"
        )
    if re.search(r'script src=|url\(\.\./|href="table.css"', page):
        raise ValueError("Incomplete standalone build")
    licenses = (
        (ROOT / "LICENSE").read_text()
        + "\n"
        + (WEB.parent / "fonts/OFL.txt").read_text()
    )
    return page.replace(
        "</body>", "<!--\n" + licenses.replace("--", "- -") + "\n-->\n</body>"
    )


def assets(doc, frames):
    if frames and len(frames) != len(doc["program"]["ends"]):
        raise ValueError("Wrong number of video frames")
    return (
        "globalThis.RF_TABLE_DATA="
        + safe(doc)
        + ";\n"
        + "globalThis.RF_TABLE_FRAMES="
        + safe(frames or [])
        + ";\n"
        + "globalThis.RF_PLANAR_WASM="
        + json.dumps(content(WEB.parent / "planar.wasm"))
        + ";\n"
        + "globalThis.RF_CONTRAST_WASM="
        + json.dumps(content(WEB.parent / "contrast.wasm"))
        + ";\n"
        + "globalThis.RF_OPTION_WASM="
        + json.dumps(content(WEB.parent / "option.wasm"))
        + ";\n"
        + "globalThis.RF_BUCKLE_WASM="
        + json.dumps(content(WEB.parent / "buckle.wasm"))
        + ";\n"
        + "globalThis.RF_EYE_WASM="
        + json.dumps(content(WEB.parent / "eye.wasm"))
        + ";\n"
        + "globalThis.RF_PATCH_WASM="
        + json.dumps(content(WEB.parent / "patch.wasm"))
        + ";\n"
        + "globalThis.RF_TRACE_WASM="
        + json.dumps(content(WEB.parent / "trace.wasm"))
        + ";\n"
    )


def movie(path, count, ffmpeg="ffmpeg"):
    """Transcode locally to exact frame-addressed JPEGs, checking every PTS."""
    if not path.is_file() or path.suffix.lower() not in (".mp4", ".mov", ".mkv"):
        raise ValueError("Expected a local MP4, MOV or Matroska file")
    args = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-nostats",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-protocol_whitelist",
        "file,pipe",
        "-i",
        str(path.resolve()),
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        "showinfo=checksum=0,scale=w='min(iw,1330)':h=-2:flags=area,format=yuvj420p",
        "-fps_mode",
        "passthrough",
        "-frames:v",
        str(count + 1),
        "-c:v",
        "mjpeg",
        "-q:v",
        "4",
        "-threads",
        "1",
        "-f",
        "image2pipe",
        "-",
    ]
    with tempfile.TemporaryFile() as log:
        p = subprocess.run(args, stdout=subprocess.PIPE, stderr=log, check=False)
        log.seek(0)
        text = log.read().decode("utf8", errors="replace")
    if p.returncode or len(p.stdout) > 180_000_000:
        raise ValueError(
            "Video conversion failed or exceeded 180 MB. Provide a shorter 4 Hz movie."
        )
    sizes = set()
    stamps = []
    for line in text.splitlines():
        if "showinfo" not in line:
            continue
        s = re.search(r"n:\s*(\d+).*?pts_time:\s*([^\s]+).*?\bs:(\d+)x(\d+)", line)
        if s:
            j, v, w, h = s.groups()
            if int(j) != len(stamps) or abs(float(v) - len(stamps) * 0.25) > 0.0001:
                raise ValueError(
                    "Align the movie to the 4 Hz trajectory, starting at zero"
                )
            sizes.add((int(w), int(h)))
            stamps.append(float(v))
    items = p.stdout.split(b"\xff\xd9")
    if (
        len(stamps) != count
        or len(sizes) != 1
        or len(items) != count + 1
        or items[-1]
        or not all(u.startswith(b"\xff\xd8") for u in items[:-1])
    ):
        raise ValueError("Each tick requires one independently decoded image")
    return [
        base64.b64encode(j + b"\xff\xd9").decode("ascii") for j in items[:-1]
    ], sizes.pop()


def trace(x, mask, z):
    """The line is drawn at acquisition time. Its correction arrives later."""
    rows = [None] * len(x)
    for t, j in zip(*np.nonzero(mask), strict=True):
        if rows[t] is not None:
            raise ValueError("Choose a single-reading policy")
        origin, n = strip.aim(x[t])
        i, k = strip.ADDRESSES[j]
        value = float(z[t, j]) if np.isfinite(z[t, j]) else None
        rows[t] = {
            "cable": i,
            "node": k,
            "center": origin[j].tolist(),
            "normal": n[j].tolist(),
            "mm": value,
        }
    return rows


def recorded(run, report, key, folder, with_film=True, ffmpeg="ffmpeg"):
    """Load a verified benchmark replay, never an upstream fit or overlay."""
    metadata = source.metadata()["records"]
    if key not in metadata or metadata[key]["role"] == "calibration":
        raise ValueError("Use a scored recording ID from this run")
    dev = metadata[key]["role"] == "development"
    docs = forecast.manifests(run, dev)
    obs = docs[0]
    inventory = read(report / "receipt.json")
    if inventory["dev"] != dev or inventory["seals"] != {
        name: digest(run / (name + ".json"))
        for name in (
            "observations",
            "routes",
            "answers",
            "predictions",
            "references",
            "monitored",
        )
    }:
        raise ValueError("Use the report belonging to this prediction bundle")
    paths, images, _, features = forecast.products(run, key, docs)
    y = data.checked_track(key, folder)
    turns = data.field(obs, run, key, "turns")["turns"]
    t = Trial.measured(y, optical.rotations(turns, 1))
    doc = table.session(t, key, "development" if dev else "recorded", y)
    maps = data.retrieve(run / "maps.npz", obs["maps"])
    scale = [film.WIDTH, film.HEIGHT]
    doc["plane"] = (maps["plane"] / scale).tolist()
    doc["fixture"] = (maps["marker"] / scale).tolist()
    doc["turn_source"] = "camera, delayed 250 ms"
    doc["hypotheses"] = table.alternatives(features["bank"], features["weights"])
    doc["paths"] = {
        "paired": paths[model.PRIMARY].tolist(),
        "joint": images["joint"].tolist(),
        "springs": paths["direct"].tolist(),
        "grips": paths["xy_paired"].tolist(),
        "selected": images["selected"].tolist(),
    }
    np.testing.assert_allclose(
        solve(t, table.lead.BASE)[0], paths["cam_base"], atol=1.0e-9, rtol=0
    )
    registered = monitor.manifest(run, dev)
    for mode, tag in [("camera", "scan"), ("reconstruction", "recovery")]:
        outs, sites, z = monitor.products(run, key, registered, mode)
        doc["paths"][tag] = outs["slow_rod_cycle"].tolist()
        doc["trace"][tag] = trace(outs["prior"], sites["cycle"], z)
        with (report / ("scan_" + mode + ".csv")).open(newline="") as f:
            row = next(
                r
                for r in csv.DictReader(f)
                if r["record"] == key and r["method"] == "slow_rod_cycle"
            )
        e = np.linalg.norm(
            1000.0 * (outs["slow_rod_cycle"] - y)[2:, :, strip.TARGETS], axis=-1
        )
        np.testing.assert_allclose(
            e.mean(), float(row["unread_mm"]), rtol=0.0, atol=1.0e-8
        )
        print(tag, "unqueried nodes", round(float(e.mean()), 4), "mm")
    frames = None
    if with_film:
        spec = metadata[key]["videos"]
        path = folder / spec["file"]
        source.cached(path, spec)
        frames, size = movie(path, len(y), ffmpeg)
        if size != (film.WIDTH, film.HEIGHT):
            raise ValueError("Unexpected image dimensions")
    return doc, frames


def capture(path, video, calibration, ffmpeg):
    t, y, angles = table.read_capture(path)
    doc = table.session(t, "Imported capture", "capture", y)
    if angles:
        doc["turn_source"] = "provided in CSV"
    frames = None
    if video:
        frames, (width, height) = movie(video, len(t.ends), ffmpeg)
        h, rms = table.camera(calibration, width, height)
        doc["plane"] = doc["fixture"] = h.tolist()
        doc["projection_rms"] = rms
        print("Reprojection RMS on fit targets", round(rms, 2), "pixels")
    return doc, frames


def write(doc, frames, out):
    if not out.resolve().is_relative_to(DEFAULT.resolve()) or out.exists():
        raise ValueError("Use a new directory under the ignored work/ tree")
    t, law = table.parse(doc["program"])
    y, info = solve(t, law)
    html = page(doc, frames)
    out.mkdir(parents=True)
    (out / "CableTable.html").write_text(html, encoding="utf8")
    (out / "session.json").write_text(table.encoded(doc))
    (out / "program.planar.json").write_text(table.encoded(doc["program"]))
    table.write_tracks(out / "mechanics.csv", y)
    if doc["observations"] is not None:
        table.write_tracks(
            out / "capture.csv",
            np.array(doc["observations"]),
            None if doc["kind"] == "camera" else t.angle,
        )
    print(
        "Keep private",
        out / "CableTable.html",
        "ticks",
        len(y),
        "maximum strain",
        round(float(info[:, :, 4].max()), 4),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument(
        "--build", action="store_true", help="rebuild the synthetic offline lab"
    )
    choice.add_argument("--case", help="scored clip identifier")
    choice.add_argument("--capture", type=Path, help="4 Hz track CSV")
    choice.add_argument(
        "--example",
        action="store_true",
        help="export synthetic CSV and simulator template",
    )
    p.add_argument("--run", type=Path, default=data.RUN)
    p.add_argument("--report", type=Path, default=DEFAULT / "board-results")
    p.add_argument("--out", type=Path, default=DEFAULT / "table-lab")
    p.add_argument("--folder", type=Path, default=source.ROOT)
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--movie", type=Path)
    p.add_argument("--targets", type=Path)
    p.add_argument("--ffmpeg", default="ffmpeg")
    a = p.parse_args()
    if (a.movie is not None) != (a.targets is not None) or a.movie and not a.capture:
        p.error("For private footage pair --capture with --movie and --targets")
    if a.build:
        doc = table.demo()
        html = page(doc)
        (WEB / "example.js").write_text(assets(doc, None))
        (ROOT / "CableTable.html").write_text(html)
        return
    if a.out.exists() or not a.out.resolve().is_relative_to(DEFAULT.resolve()):
        p.error("Please use a new --out directory under work/")
    if a.case:
        doc, frames = recorded(
            a.run, a.report, a.case, a.folder, not a.no_video, a.ffmpeg
        )
    elif a.capture:
        doc, frames = capture(a.capture, a.movie, a.targets, a.ffmpeg)
    else:
        doc, frames = table.demo(), None
    write(doc, frames, a.out)


if __name__ == "__main__":
    main()
