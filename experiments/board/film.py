"""Stream luminance frames with an independent integer frame clock check."""

from __future__ import annotations

import re
import subprocess
import tempfile

import numpy as np

from .source import ROOT, cached, metadata

HEIGHT, WIDTH = 1000, 1330


def frames(key, n, fps, folder=ROOT, ffmpeg="ffmpeg"):
    """Require one presentation timestamp for every supplied track sample.

    The source_frames counter refers to a longer upstream acquisition. The
    distributed videos were already cut to the tracks. Do not skip the
    first ten frames a second time.
    """
    spec = metadata()["records"][key]["videos"]
    path = folder / spec["file"]
    cached(path, spec)
    args = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "info",
        "-nostats",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        "showinfo=checksum=0,format=gray",
        "-fps_mode",
        "passthrough",
        "-threads",
        "1",
        "-f",
        "rawvideo",
        "-",
    ]
    with (
        tempfile.TemporaryFile() as log,
        subprocess.Popen(args, stdout=subprocess.PIPE, stderr=log) as proc,
    ):
        try:
            for j in range(n):
                raw = proc.stdout.read(WIDTH * HEIGHT)
                if len(raw) != WIDTH * HEIGHT:
                    raise ValueError(f"Missing video frame at sample {j}")
                yield np.frombuffer(raw, np.uint8).reshape(HEIGHT, WIDTH)
            if proc.stdout.read(1):
                raise ValueError("Video longer than motion or unexpected resolution")
            if proc.wait() != 0:
                raise ValueError("Decoder failure")
        finally:
            if proc.poll() is None:
                proc.terminate()
        log.seek(0)
        rows = log.read().decode("utf8", errors="replace").splitlines()
    matched = []
    for line in rows:
        m = re.search(
            r"n:\s*(\d+)\s+pts:\s*[-\d]+\s+pts_time:\s*([^\s]+).*?\bs:(\d+)x(\d+)", line
        )
        if m and "showinfo" in line:
            idx, stamp, w, h = m.groups()
            matched.append([int(idx), float(stamp), int(w), int(h)])
    if len(matched) != n:
        raise ValueError(f"Expected {n} presentation stamps, got {len(matched)}")
    values = np.asarray(matched)
    if not (
        np.array_equal(values[:, 0], np.arange(n))
        and np.all(values[:, 2:] == [WIDTH, HEIGHT])
        and np.all(np.abs(values[:, 1] - np.arange(n) / fps) < 0.0001)
    ):
        raise ValueError("Expected a matching 4 Hz video clock and resolution")
