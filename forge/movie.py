"""Frame-timestamp validation and unlabeled input processing.

The movie reader takes a video path only, never a trajectory, frame count or
future controller sequence. A separate detector can inspect earlier readings.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import eye, optical


def frames(path, *, ffmpeg="ffmpeg", limit=2000):
    path = Path(path)
    if not path.is_file() or path.suffix.lower() not in (".mp4", ".mov", ".mkv"):
        raise ValueError("Use a local 4 Hz board capture")
    args = [
        ffmpeg,
        "-hide_banner",
        "-nostdin",
        "-nostats",
        "-loglevel",
        "info",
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
        "showinfo=checksum=0,format=gray",
        "-fps_mode",
        "passthrough",
        "-threads",
        "1",
        "-f",
        "rawvideo",
        "-",
    ]
    n = 0
    size = 1330 * 1000
    with (
        tempfile.TemporaryFile() as messages,
        subprocess.Popen(args, stderr=messages, stdout=subprocess.PIPE) as proc,
    ):
        try:
            while True:
                view = proc.stdout.read(size)
                if not view:
                    break
                if len(view) != size or n >= limit:
                    raise ValueError(
                        "Use a 1330 by 1000 video with at most 2,000 complete samples"
                    )
                yield np.frombuffer(view, np.uint8).reshape(1000, 1330)
                n += 1
            if proc.wait() or n < 3:
                raise ValueError("Could not decode the full movie")
        finally:
            if proc.poll() is None:
                proc.terminate()
        messages.seek(0)
        rows = messages.read().decode("utf8", errors="replace").splitlines()
    seen = 0
    for line in rows:
        if "showinfo" not in line:
            continue
        m = re.search(
            r"n:\s*(\d+)\s+pts:\s*[-\d]+\s+pts_time:\s*([^\s]+).*?\bs:(\d+)x(\d+)", line
        )
        if m:
            j, t, w, h = m.groups()
            if (
                int(j) != seen
                or (int(w), int(h)) != (1330, 1000)
                or not abs(float(t) - seen * 0.25) <= 0.0001
            ):
                raise ValueError("Use the 4 Hz 1330 by 1000 fixture camera profile")
            seen += 1
    if seen != n:
        raise ValueError("Video has unverified timestamps")


class OpeningFailure(ValueError):
    """A scored failure on a fully validated movie, never a clock error."""

    def __init__(self, reason, count):
        super().__init__(reason)
        self.frames = count


class Tape:
    """Save only localized fixture spectra, positions and evidence flags."""

    def __init__(self, plates=True):
        self.detector = eye.Tracker(plates)
        self.xy = []
        self.signal = []
        self.ok = []
        self.origins = []
        self.crops = []
        self.rim = []
        self.border = []

    def add(self, img):
        p, quality, valid = self.detector.feed(img)
        self.xy.append(p.copy())
        self.signal.append(quality.copy())
        self.ok.append(valid.copy())
        self.rim.append(
            np.zeros((5, 4))
            if self.detector.quality is None
            else self.detector.quality.copy()
        )
        # At most 101 by 61 pixels per fixture reach the angle estimator.
        # White padding here would manufacture contrast. Replicate the
        # edge of the available image and flag clipped samples instead.
        origins = np.rint(p)
        u, v = origins.astype(int).T
        x = u[:, None, None] + np.arange(-50, 51)[None, None]
        y = v[:, None, None] + np.arange(-30, 31)[None, :, None]
        self.border.append((u < 50) | (u > 1279) | (v < 30) | (v > 969))
        patch = img[y.clip(0, 999), x.clip(0, 1329)]
        self.crops.append(patch)
        self.origins.append(origins + (optical.REGION - [50, 30]))

    def finish(self):
        uv = np.stack(self.xy)
        turns, contrast, health = eye.turn_tape(
            np.stack(self.crops), np.stack(self.origins), uv
        )
        return {
            "uv": uv,
            "turns": turns,
            "contrast": contrast,
            "ok": np.stack(self.ok),
            "quality": np.stack(self.signal),
            "rim": np.stack(self.rim),
            "border": np.stack(self.border),
            "health": health,
        }


def fixture_input(sequence, *, samples=(3, 6, 9, 12, 15), local=True):
    robust = Tape(True)
    simple = Tape(False) if local else None
    frames = {}
    stream = iter(sequence)
    for i, img in enumerate(stream):
        if i == 0 or i in samples:
            frames[i] = img.copy()
        try:
            robust.add(img)
            if local:
                simple.add(img)
        except ValueError as error:
            if i or str(error) not in (
                "Could not find five fixtures",
                "No reliable fixture match in the starting image",
            ):
                raise
            # Exhaust the timestamp-checking iterator even on a bad start.
            n = 1 + sum(1 for _ in stream)
            raise OpeningFailure(str(error), n) from error
    if len(robust.xy) < 3:
        raise ValueError("No motion")
    return robust.finish(), simple.finish() if local else None, frames
