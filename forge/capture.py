"""Local, metric capture. No image upload and no time interpolation."""

from __future__ import annotations
import argparse
import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import numpy as np
from .world import Trial, check_tree, edges


def check_time(times):
    v = np.asarray(times, dtype=float)
    if v.ndim != 1 or len(v) < 3 or not np.isfinite(v).all():
        raise ValueError("Need at least three finite frame times")
    steps = np.diff(v)
    dt = float(np.median(steps))
    if not 0.0001 <= dt <= 0.1 or np.max(np.abs(steps - dt)) > max(1e-6, 0.005 * dt):
        raise ValueError(
            "Clock gap, duplicate, or non-uniform sampling. Use original uniform captures."
        )
    return dt


@dataclass
class Capture:
    label: str
    chains: list
    grips: list
    dt: float
    xyz: np.ndarray
    source: dict

    def trial(self):
        if not self.label or not isinstance(self.source, dict):
            raise ValueError("Supply a label and measurement provenance")
        if (
            self.xyz.ndim != 3
            or self.xyz.shape[2] != 3
            or not (3 <= len(self.xyz) <= 20000)
        ):
            raise ValueError("Need 3 to 20000 complete frames of 3D positions")
        if not np.isfinite(self.xyz).all() or abs(self.xyz).max() > 100:
            raise ValueError("Positions missing or outside ±100 m. No silent filling.")
        return Trial.measured(self.chains, self.grips, self.xyz, self.dt)

    def to_dict(self):
        self.trial()
        return dict(
            format="realityforge.capture/1",
            units="m",
            up="z",
            label=self.label,
            chains=self.chains,
            grips=self.grips,
            dt=self.dt,
            xyz=self.xyz.tolist(),
            source=self.source,
        )

    @classmethod
    def parse(cls, d):
        if (d.get("format"), d.get("units"), d.get("up")) != (
            "realityforge.capture/1",
            "m",
            "z",
        ):
            raise ValueError("Expected a metric, z-up RealityForge capture")
        obj = cls(
            d["label"],
            d["chains"],
            d["grips"],
            float(d["dt"]),
            np.asarray(d["xyz"], dtype=float),
            d["source"],
        )
        obj.trial()
        return obj

    def quality(self):
        self.trial()
        a, b = edges(self.chains).T
        l = np.linalg.norm(self.xyz[:, b] - self.xyz[:, a], axis=2)
        median = np.median(l, axis=0)
        errors = np.abs(l - median) / np.maximum(median, 0.001)
        return dict(
            frames=len(self.xyz),
            landmarks=self.xyz.shape[1],
            dt_s=self.dt,
            shortest_edge_mm=float(median.min() * 1000),
            peak_link_change_fraction=float(errors.max()),
            inspect_tracking=bool(errors.max() > 0.15 or median.min() < 0.001),
        )


def read_points(path, n, dimensions):
    expected = ["time_s"] + [f"{i}.{axis}" for i in range(n) for axis in dimensions]
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        rows = csv.reader(f)
        if next(rows, None) != expected:
            raise ValueError("Expected header " + ",".join(expected))
        data = []
        for i, row in enumerate(rows, 2):
            if i > 20001 or len(row) != len(expected):
                raise ValueError(f"Invalid row {i} or capture too long")
            data.append([float(x) for x in row])
    d = np.asarray(data)
    if not len(d) or not np.isfinite(d).all():
        raise ValueError("Missing or non-finite input. Split the capture at gaps.")
    check_time(d[:, 0])
    return d[:, 0], d[:, 1:].reshape(len(d), n, len(dimensions))


@dataclass(frozen=True)
class Rectified:
    focal_px: float
    baseline_m: float
    cx: float
    cy: float
    width_px: int
    height_px: int
    vertical_px: float = 1.5
    min_disparity_px: float = 4.0
    pixel_sigma: float = 0.5

    def __post_init__(self):
        if (
            type(self.width_px) is not int
            or type(self.height_px) is not int
            or not 1 <= self.width_px <= 16000
            or not 1 <= self.height_px <= 16000
            or not 0 <= self.cx < self.width_px
            or not 0 <= self.cy < self.height_px
            or not np.isfinite(list(asdict(self).values())).all()
            or self.focal_px <= 0
            or self.baseline_m <= 0
            or self.vertical_px < 0
            or self.pixel_sigma <= 0
            or self.min_disparity_px <= 0
        ):
            raise ValueError("Invalid rectified stereo calibration or tolerance")

    def triangulate(self, left, right):
        """Common intrinsics, horizontal baseline, depth +y, vertical +z."""
        l = np.asarray(left, dtype=float)
        r = np.asarray(right, dtype=float)
        if (
            l.shape != r.shape
            or l.ndim != 3
            or l.shape[2] != 2
            or not np.isfinite(l).all()
            or not np.isfinite(r).all()
        ):
            raise ValueError("Need complete, corresponding image coordinates")
        for pixels in (l, r):
            if np.any(pixels < 0) or np.any(pixels >= [self.width_px, self.height_px]):
                raise ValueError("Crop or camera resolution does not match calibration")
        d = l[..., 0] - r[..., 0]
        vertical = np.abs(l[..., 1] - r[..., 1])
        if np.any(vertical > self.vertical_px) or np.any(d < self.min_disparity_px):
            raise ValueError(
                "Check rectification, landmark IDs, disparity and synchronized frames"
            )
        scale = self.baseline_m / d
        depth = self.focal_px * scale
        out = np.stack(
            (
                (l[..., 0] - self.cx) * scale,
                depth,
                (self.cy - 0.5 * (l[..., 1] + r[..., 1])) * scale,
            ),
            axis=-1,
        )
        # Delta method under independent, equal-variance horizontal pixel noise.
        sigma = depth / d * np.sqrt(2.0) * self.pixel_sigma
        return out, dict(
            peak_vertical_error_px=float(vertical.max()),
            minimum_disparity_px=float(d.min()),
            worst_depth_sigma_mm=float(sigma.max() * 1000),
        )


def centroids(image, colors, tolerance=38.0, diameter=28.0):
    """Distinct calibrated marker colors on a contrasting background only."""
    rgb = np.asarray(image)
    palette = np.asarray(colors, float)
    if (
        rgb.ndim != 3
        or rgb.shape[2] != 3
        or rgb.size > 40_000_000
        or palette.ndim != 2
        or palette.shape[1] != 3
        or not 3 <= len(palette) <= 96
        or not np.all((palette >= 0) & (palette <= 255))
        or not 0 < tolerance <= 80
        or not 2 <= diameter <= 150
    ):
        raise ValueError("Invalid RGB image or marker palette")
    distances = np.linalg.norm(palette[:, None] - palette[None, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    if np.min(distances) <= 2 * tolerance:
        raise ValueError("Marker colors are not separated at this tolerance")
    coords = []
    # Bounded, tile-wise pass keeps memory independent of image size.
    for i, color in enumerate(palette):
        found = []
        for start in range(0, len(rgb), 128):
            diff = rgb[start : start + 128].astype(np.float32) - color.astype(
                np.float32
            )
            v, u = np.nonzero(
                np.einsum("ijk,ijk->ij", diff, diff) <= tolerance * tolerance
            )
            if len(v):
                found.append(np.column_stack([u, v + start]))
            if sum(map(len, found)) > diameter**2:
                raise ValueError(f"Too much matching area for marker {i}")
        if not found or sum(map(len, found)) < 4:
            raise ValueError(f"Missing or undersampled marker {i}")
        p = np.concatenate(found)
        if np.ptp(p, axis=0).max() > diameter:
            raise ValueError(f"Ambiguous region for marker {i}")
        # A second disconnected patch of the same color is ambiguous even
        # if both patches would fit inside the nominal marker box.
        pool = set(map(tuple, p))
        stack = [pool.pop()]
        while stack:
            u, v = stack.pop()
            for key in ((u - 1, v), (u + 1, v), (u, v - 1), (u, v + 1)):
                if key in pool:
                    pool.remove(key)
                    stack.append(key)
        if pool:
            raise ValueError(f"Disconnected color patches for marker {i}")
        coords.append(p.mean(0))
    return np.asarray(coords)


def images(path, config):
    from PIL import Image

    folder = Path(path)
    with (folder / "times.csv").open(newline="") as f:
        rows = csv.reader(f)
        if next(rows, None) != ["time_s", "file"]:
            raise ValueError("Expected time_s,file")
        data = list(rows)
    if len(data) > 20000:
        raise ValueError("Capture too long")
    times = np.array([float(t) for t, _ in data])
    check_time(times)
    if len({row[1] for row in data}) != len(data):
        raise ValueError("Repeated frame name")
    pts = []
    for t, name in data:
        frame = folder / name
        if (
            Path(name).name != name
            or frame.suffix.lower() != ".png"
            or frame.is_symlink()
            or not frame.is_file()
        ):
            raise ValueError("Use local PNG basenames only")
        with Image.open(frame) as im:
            if im.size != (config["rig"]["width_px"], config["rig"]["height_px"]):
                raise ValueError("PNG does not match the rectified calibration size")
            if im.width * im.height > 13_000_000:
                raise ValueError("Frame exceeds 13 megapixels")
            pts.append(centroids(im.convert("RGB"), **config["markers"]))
    return times, np.stack(pts)


def convert(config, left, right=None):
    chains = config["chains"]
    n = max(i for path in chains for i in path) + 1
    check_tree(chains, n)
    if right is None:
        if "rig" in config or "markers" in config:
            raise ValueError("A stereo rig requires both views")
        times, xyz = read_points(left, n, "xyz")
        provenance = dict(kind="import", measurement="metric landmark coordinates")
    else:
        rig = Rectified(**config["rig"])
        views = [
            images(p, config) if "markers" in config else read_points(p, n, "uv")
            for p in (left, right)
        ]
        (times, l), (other, r) = views
        if times.shape != other.shape or np.max(
            np.abs(times - other)
        ) > 0.1 * check_time(times):
            raise ValueError("Stereo timestamps do not agree within 0.1 frame")
        xyz, info = rig.triangulate(l, r)
        provenance = dict(
            kind="stereo",
            assumed_rig=asdict(rig),
            measured="two image centroids per marker",
            inferred="triangulated points in the left-camera frame",
            quality=info,
        )
    result = Capture(
        config["label"], chains, config["grips"], check_time(times), xyz, provenance
    )
    result.trial()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("input", type=Path)
    p.add_argument("--right", type=Path)
    p.add_argument("--out", required=True, type=Path)
    opt = p.parse_args()
    result = convert(json.loads(opt.config.read_text()), opt.input, opt.right)
    with opt.out.open("x") as f:
        json.dump(result.to_dict(), f, allow_nan=False)
    print(json.dumps(result.quality(), indent=2))


if __name__ == "__main__":
    main()
