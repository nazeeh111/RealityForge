"""Infer a single visible, non-branching tube from aligned depth and a mask.

No trajectory or material parameter can be observed from this input. The
depth scale, camera convention and use of a background plane are explicit.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from itertools import pairwise, product

import numpy as np


def unit(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.min(n) < 1.0e-10 or not np.isfinite(n).all():
        raise ValueError("Degenerate direction")
    return x / n


def orient(depth, k, mask, up):
    """Local camera basis with an optional user-provided up direction."""
    if up is not None:
        if np.shape(up) != (3,):
            raise ValueError("Supply a 3-D camera-space up direction")
        n = unit(np.asarray(up, float))
        center = np.zeros(3)
        status = {"orientation": "supplied", "background_inlier_fraction": None}
    else:
        y, x = np.where(mask)
        rows = np.arange(max(0, y.min() - 36), min(depth.shape[0], y.max() + 37))
        cols = np.arange(max(0, x.min() - 36), min(depth.shape[1], x.max() + 37))
        yy, xx = np.meshgrid(rows, cols, indexing="ij")
        z = depth[yy, xx]
        ok = ~mask[yy, xx] & np.isfinite(z) & (z > 0.1) & (z < 6.0)
        xyz = rays(yy[ok], xx[ok], k) * z[ok, None]
        if len(xyz) < 900:
            raise ValueError("Too little background. Supply a calibrated up direction")
        rng = np.random.default_rng(182)
        sample = rng.choice(xyz, size=min(len(xyz), 4500), replace=False)
        a, b, c = sample[:768].reshape(3, 256, 3)
        raw = np.cross(a - b, c - b)
        good = np.linalg.norm(raw, axis=1) > 1.0e-6
        if not good.any():
            raise ValueError("Degenerate background")
        normals = unit(raw[good])
        residual = sample @ normals.T - np.sum(a[good] * normals, 1)
        best = int(np.argmax((abs(residual) < 0.003).sum(0)))
        n = normals[best]
        center = a[good][best]
        for _ in range(4):
            keep = np.abs((xyz - center) @ n) < 0.003
            if keep.mean() < 0.42:
                raise ValueError(
                    "Ambiguous background. Set the camera-space up direction"
                )
            center = xyz[keep].mean(0)
            eig, vec = np.linalg.eigh(np.cov(xyz[keep].T))
            if eig[1] < 0.005**2:
                raise ValueError("Plane has insufficient area")
            n = vec[:, 0]
        if center @ n > 0:
            n = -n
        status = {
            "orientation": "background plane assumed horizontal",
            "background_inlier_fraction": float(keep.mean()),
            "inlier_rms_mm": float(1000 * np.sqrt(max(0, eig[0]))),
        }
    # Positive x follows the projection of camera right onto the plane.
    ref = np.eye(3)[1 if abs(n[0]) > 0.98 else 0]
    e = unit(ref - n * (n @ ref))
    rotation = np.column_stack([e, np.cross(n, e), n])
    return center, rotation, status


def rays(v, u, k):
    return np.column_stack(
        [(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones(len(u))]
    )


def checked(depth, k, mask, scale):
    if not np.isfinite(scale) or not 0 < scale <= 1.0:
        raise ValueError("Supply depth units in metres per stored value")
    if (
        depth.ndim != 2
        or depth.dtype.kind not in "uif"
        or mask.shape != depth.shape
        or depth.size > 4_500_000
    ):
        raise ValueError(
            "Use aligned 2-D metric depth and mask arrays up to 4.5 megapixels"
        )
    k = np.asarray(k, dtype=float)
    if k.shape == (1, 3, 3):
        k = k[0]
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or not np.allclose(k[[0, 1, 2, 2, 2], [1, 0, 0, 1, 2]], [0, 0, 0, 0, 1])
        or not (0 <= k[0, 2] < depth.shape[1] and 0 <= k[1, 2] < depth.shape[0])
    ):
        raise ValueError("Expected one rectified pinhole calibration")
    if not np.isin(mask, [0, 1, 255]).all():
        raise ValueError("Supply a binary foreground mask")
    use = mask != 0
    if not 160 <= use.sum() <= 150000 or use[[0, -1]].any() or use[:, [0, -1]].any():
        raise ValueError(
            "Need a complete, uncropped silhouette of 160 to 150,000 pixels"
        )
    return depth.astype(float) * scale, k, use


def order(mask):
    """Bilateral distance coordinate on the silhouette's 8-connected graph."""
    v, u = np.where(mask)
    ix = {p: i for i, p in enumerate(zip(v.tolist(), u.tolist()))}
    neighbors = [[] for _ in ix]
    for (y, x), i in ix.items():
        for a, b in ((1, 0), (0, 1), (1, 1), (1, -1)):
            j = ix.get((y + a, x + b))
            if j is not None:
                w = 1.0 if a * b == 0 else 2.0**0.5
                neighbors[i].append((j, w))
                neighbors[j].append((i, w))

    def distance(index):
        result = [float("inf")] * len(ix)
        result[index] = 0.0
        queue = [(0.0, index)]
        while queue:
            d, i = heapq.heappop(queue)
            if d > result[i]:
                continue
            for j, w in neighbors[i]:
                cost = d + w
                if cost < result[j]:
                    result[j] = cost
                    heapq.heappush(queue, (cost, j))
        return np.array(result)

    d = distance(0)
    if not np.isfinite(d).all():
        raise ValueError("Disconnected mask. Check occlusion and marker correspondence")
    a = int(d.argmax())
    left = distance(a)
    b = int(left.argmax())
    right = distance(b)
    length = left[b]
    width = len(v) / length
    if length / width < 5.0 or width < 3.0:
        raise ValueError("Expected a slender open silhouette with resolved thickness")
    excess = left + right - length
    if np.quantile(excess, 0.97) > 1.35 * width:
        raise ValueError(
            "Branch, loop or crossing hypothesis. Inspect this silhouette manually"
        )
    t = (left - right + length) / (2 * length)
    if a > b:
        t = 1.0 - t
    return np.clip(t, 0.0, 1.0), length, width


def smooth(x, steps=2):
    for _ in range(steps):
        y = x.copy()
        y[1:-1] = (x[:-2] + 2.0 * x[1:-1] + x[2:]) * 0.25
        x = y
    return x


def resample(p, count):
    q = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if q[-1] < 0.02 or np.min(np.diff(q)) < 1.0e-6:
        raise ValueError("Degenerate or tiny centerline")
    t = np.linspace(0, q[-1], count)
    return np.stack([np.interp(t, q, v) for v in p.T], axis=1)


def refine_coordinate(uv, initial, groups):
    """Remove endpoint skew from the two corner-seeded silhouette distances.

    Alternate between section medians and nearest-line arclength. Extend
    each terminal tangent before projection so the clipped end sections
    do not draw the recovered axis toward opposite mask corners.
    """
    q = initial
    for _ in range(3):
        labels = np.minimum(np.floor(q * groups).astype(int), groups - 1)
        parts = [uv[labels == j] for j in range(groups)]
        if min(map(len, parts)) < 5:
            raise ValueError("Disconnected or pinched cross-section")
        path = np.array([np.median(x, axis=0) for x in parts])
        path[0] = 2.0 * path[1] - path[2]
        path[-1] = 2.0 * path[-2] - path[-3]
        path = smooth(path)
        closest = np.full(len(uv), np.inf)
        offset = np.zeros(len(uv))
        total = 0.0
        for j, (a, b) in enumerate(pairwise(path)):
            segment = b - a
            size = np.linalg.norm(segment)
            if size < 1.0e-4:
                raise ValueError("Ambiguous section order")
            along = ((uv - a) @ segment) / size
            if j > 0:
                along = np.maximum(0, along)
            if j < len(path) - 2:
                along = np.minimum(size, along)
            dist = np.linalg.norm(uv - a - (along / size)[:, None] * segment, axis=1)
            keep = dist < closest
            closest[keep] = dist[keep]
            offset[keep] = total + along[keep]
            total += size
        if np.ptp(offset) < 1:
            raise ValueError("Degenerate arclength")
        q = (offset - offset.min()) / np.ptp(offset)
    return q


def sections(depth, k, mask, train, coord, length, width):
    v, u = np.where(mask)
    groups = int(np.clip(round(length / (0.46 * width)), 14, 75))
    coord = refine_coordinate(np.column_stack((u, v)), coord, groups)
    idx = np.minimum(np.floor(coord * groups).astype(int), groups - 1)
    direct = rays(v, u, k)
    estimates = []
    clouds = []
    for j in range(groups):
        region = idx == j
        ok = region & train
        if np.count_nonzero(ok) < 6 or ok.sum() < region.sum() * 0.3:
            raise ValueError("Insufficient in-mask depth for a section")
        a = depth[v[ok], u[ok]]
        z = np.median(a)
        reliable = np.abs(a - z) < max(0.008, 2.5 * width * z / k[0, 0])
        if reliable.mean() < 0.65:
            raise ValueError(
                "Depth discontinuity. Inspect occlusions or multiple objects"
            )
        cloud = direct[ok][reliable] * a[reliable, None]
        clouds.append(cloud)
        estimates.append(np.median(cloud, 0))
    surface = smooth(np.array(estimates))
    # Cylindrical cross sections are seen from one side. For a point
    # of lateral offset q the surface-to-axis displacement along the
    # viewing normal is sqrt(r^2-q^2). Use a common robust radius.
    center = surface.copy()
    for _ in range(3):
        tangent = unit(np.gradient(center, axis=0))
        side = unit(np.cross(tangent, center))
        inward = unit(np.cross(side, tangent))
        widths = []
        for i, points in enumerate(clouds):
            x = points @ side[i]
            lo, hi = np.quantile(x, [0.05, 0.95])
            widths.append((hi - lo) / 1.8)
        radius = float(np.median(widths))
        if not 0.0008 < radius < 0.12 or np.quantile(widths, 0.9) > 1.9 * radius:
            raise ValueError("Unresolved radius or multiple arms in the same section")
        p = surface.copy()
        baseline = surface.copy()
        for i, points in enumerate(clouds):
            v = (points - surface[i]) @ side[i]
            lateral = np.mean(np.quantile(v, [0.05, 0.95]))
            z = (points - surface[i]) @ inward[i]
            height = np.median(
                z + np.sqrt(np.maximum(0.0, radius**2 - (v - lateral) ** 2))
            )
            p[i] += lateral * side[i] + height * inward[i]
            # Same lateral recentering and smoothing, a constant offset
            # instead of the estimated depth of a circular cross section.
            baseline[i] += lateral * side[i] + radius * inward[i]
        center = smooth(p)
    return center, surface, radius, groups, smooth(baseline)


def nearest(p, line):
    """Euclidean distance to the closest point of a piecewise linear curve."""
    d = np.full(len(p), np.inf)
    for a, b in pairwise(line):
        v = b - a
        u = np.clip(((p - a) @ v) / max(1.0e-12, v @ v), 0.0, 1.0)
        d = np.minimum(d, np.linalg.norm(p - a - u[:, None] * v, axis=1))
    return d


def first_depth(direction, line, r):
    """First optical z intersection of each (x,y,1) ray with the tube.

    The boundary consists of open cylinder sides and spherical caps.
    Taking the first intersection in the union also handles a curve that
    projects onto itself. Rays that miss all capsules return +infinity.
    """
    if np.min(line[:, 2]) <= r or not np.allclose(direction[:, 2], 1.0):
        raise ValueError("Expected positive optical depth and normalized directions")
    best = np.full(len(direction), np.inf)

    def roots(u, p):
        aa = np.einsum("ij,ij->i", u, u)
        b = u @ p
        delta = b * b - aa * (p @ p - r * r)
        t = (b - np.sqrt(np.maximum(0.0, delta))) / np.maximum(aa, 1.0e-24)
        return t, (aa > 1.0e-16) & (delta >= 0.0) & (t > 0.0)

    for p in line:
        z, valid = roots(direction, p)
        best = np.where(valid, np.minimum(z, best), best)
    for a, b in pairwise(line):
        v = unit(b - a)
        h = direction @ v
        k = a @ v
        z, valid = roots(direction - h[:, None] * v, a - k * v)
        s = z * h - k
        valid &= (s >= 0.0) & (s <= np.linalg.norm(b - a))
        best = np.where(valid, np.minimum(z, best), best)
    return best


def visible_diagnostic(direction, observed, line, r):
    first = first_depth(direction, line, r)
    err = np.abs(first - observed)
    ok = np.isfinite(first)
    return {
        "ray_hits": int(ok.sum()),
        "misses": int((~ok).sum()),
        "median_hit_mm": float(np.median(err[ok]) * 1000) if ok.any() else None,
        "truncated_mm": float(np.minimum(err, 2 * r).mean() * 1000),
    }


def footprint(line, r, k, mask):
    """Intersect integer pixel rays with the entire capped-tube union."""
    # Convex hulls of projected endpoint cubes enclose each capsule for
    # positive depths. No prediction can escape these image-space bounds.
    corners = line[:, None] + r * np.array(list(product((-1.0, 1.0), repeat=3)))
    if np.min(corners[..., 2]) <= 0:
        raise ValueError("Tube intersects camera plane")
    pixel = corners.reshape(-1, 3) @ k.T
    uv = pixel[:, :2] / pixel[:, 2:]
    x0, y0 = np.maximum(0, np.floor(uv.min(0)).astype(int))
    x1, y1 = np.minimum(mask.shape[::-1], np.ceil(uv.max(0)).astype(int) + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    overlap = area = 0
    rows = max(1, 64000 // (x1 - x0))
    for top in range(y0, y1, rows):
        y, x = np.mgrid[top : min(y1, top + rows), x0:x1]
        looking = unit(rays(y.ravel(), x.ravel(), k))
        inside = np.zeros(len(looking), dtype=bool)
        for a, b in pairwise(line):
            delta = b - a
            q = looking @ a
            h = looking @ delta
            t = np.clip(
                (q * h - a @ delta) / np.maximum(1.0e-16, delta @ delta - h * h),
                0.0,
                1.0,
            )
            d = a @ a + 2 * t * (a @ delta) + t * t * (delta @ delta) - (q + t * h) ** 2
            inside |= (d <= r * r) & (q + t * h > 0)
        overlap += int((mask[y, x].ravel() & inside).sum())
        area += int(inside.sum())
    return float(overlap / (mask.sum() + area - overlap))


@dataclass
class Reconstruction:
    axis: np.ndarray
    surface: np.ndarray
    ray_shift: np.ndarray
    recentered: np.ndarray
    radius: float
    report: dict
    rotation: np.ndarray
    origin: np.ndarray


def reconstruct_depth(depth, k, mask, scale, up=None, count=19):
    if not 6 <= count <= 48:
        raise ValueError("Use 6 to 48 landmarks")
    d, k, m = checked(depth, k, mask, scale)
    v, u = np.where(m)
    coord, length, width = order(m)
    # Split by pixel, independently of the stored depth. Only the scorer
    # consults the validation depths. The *entire* mask is supplied.
    concealed = (u + 2 * v) % 5 == 0
    valid = np.isfinite(d[v, u]) & (d[v, u] > 0.10) & (d[v, u] < 6.0)
    usable = valid & ~concealed
    if usable.sum() < 0.55 * len(v):
        raise ValueError(
            "Too many absent or implausible depth samples. Check the scale"
        )
    center, surface, r, n, control = sections(d, k, m, usable, coord, length, width)
    axis = resample(center, count)
    fixed = resample(control, count)
    raw = resample(surface, count)
    # Independent depth-only baseline with the identical inferred radius.
    ray_shift = resample(surface + r * unit(surface), count)
    point, rotation, reference = orient(d, k, m, up)
    origin = axis.mean(0)
    if up is None:
        origin -= rotation[:, 2] * ((origin - point) @ rotation[:, 2])
    local = (axis - origin) @ rotation
    base = (raw - origin) @ rotation
    report = {
        **reference,
        "landmarks": count,
        "support_assumed": up is None,
        "sections": n,
        "foreground_pixels": len(v),
        "fit_pixels": int(usable.sum()),
        "withheld": int(concealed.sum()),
        "depth_per_unit_m": float(scale),
        "radius_mm": r * 1000.0,
        "start_arc_mm": float(
            np.linalg.norm(np.diff(local, axis=0), axis=1).sum() * 1000
        ),
        "height_range_mm": [
            float(1000 * z) for z in [local[:, 2].min(), local[:, 2].max()]
        ],
        "mask_iou": footprint(axis, r, k, m),
        "ray_mask_iou": footprint(ray_shift, r, k, m),
        "recentered_mask_iou": footprint(fixed, r, k, m),
        "surface_mask_iou": footprint(raw, r, k, m),
    }
    keep = concealed & valid
    report["scored_pixels"] = int(keep.sum())
    if keep.any():
        xyz = rays(v[keep], u[keep], k) * d[v[keep], u[keep], None]
        for name, path in [
            ("corrected", axis),
            ("surface", raw),
            ("ray_shift", ray_shift),
            ("recentered", fixed),
        ]:
            error = np.abs(nearest(xyz, path) - r) * 1000.0
            report[name] = {
                s + "_mm": float(val)
                for s, val in zip(
                    ("median", "p90", "mean"),
                    [np.median(error), np.quantile(error, 0.90), np.mean(error)],
                )
            }
            report[name]["visible"] = visible_diagnostic(
                rays(v[keep], u[keep], k), xyz[:, 2], path, r
            )
    return Reconstruction(
        local,
        base,
        (ray_shift - origin) @ rotation,
        (fixed - origin) @ rotation,
        r,
        report,
        rotation,
        origin,
    )
