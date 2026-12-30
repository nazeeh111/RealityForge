// Rectify the five retained analysis frames, leaving all replay photographs
// and all original endpoint readings untouched. XY in metres, pixels at centers.
(function (root) {
  "use strict";
  const V = root.RF_VIDEO,
    K = root.RF_TABLE;
  const { check, diff, dist, clamp } = K;
  const cross = (a, b) => a[0] * b[1] - a[1] * b[0];
  function multiply(A, B) {
    return A.map((row) =>
      B[0].map((_, j) => row.reduce((v, x, i) => v + x * B[i][j], 0)),
    );
  }
  function inv(H) {
    const [[a, b, c], [d, e, f], [g, h, i]] = H;
    const Q = [
      [e * i - f * h, c * h - b * i, b * f - c * e],
      [f * g - d * i, a * i - c * g, c * d - a * f],
      [d * h - e * g, b * g - a * h, a * e - b * d],
    ];
    const det = a * Q[0][0] + b * Q[1][0] + c * Q[2][0];
    check(
      Number.isFinite(det) && Math.abs(det) > 1e-12,
      "Choose a rectangle with four distinct corners.",
    );
    return Q.map((row) => row.map((v) => v / det));
  }
  function project(H, [u, v]) {
    const denom = H[2][0] * u + H[2][1] * v + H[2][2];
    check(
      Number.isFinite(denom) && Math.abs(denom) > 1e-8,
      "This point is outside the calibrated plane.",
    );
    return [
      (H[0][0] * u + H[0][1] * v + H[0][2]) / denom,
      (H[1][0] * u + H[1][1] * v + H[1][2]) / denom,
    ];
  }
  function quad(pts, w, h) {
    check(
      Array.isArray(pts) &&
        pts.length === 4 &&
        pts.every(
          (p) =>
            Array.isArray(p) &&
            p.length === 2 &&
            p[0] >= 0 &&
            p[1] >= 0 &&
            p[0] <= w - 1 &&
            p[1] <= h - 1,
        ),
      "Click all four corners inside the image.",
    );
    for (let i = 0; i < 4; i++) {
      const a = pts[i],
        b = pts[(i + 1) % 4],
        c = pts[(i + 2) % 4];
      check(
        dist(a, b) > 24 && cross(diff(b, a), diff(c, b)) > 0.024 * w * h,
        "Mark a large rectangle clockwise from the upper left.",
      );
    }
    const [a, b, c, d] = pts,
      p = diff(b, c),
      q = diff(d, c),
      r = diff(diff(a, b), q),
      det = cross(p, q);
    const g = cross(r, q) / det,
      k = cross(p, r) / det;
    const z = [1, 1 + g, 1 + k, 1 + g + k];
    check(
      Math.min(...z) > 0.13 * Math.max(...z),
      "Extreme perspective. Use a more overhead view.",
    );
    return [0, 1]
      .map((i) => [b[i] * (1 + g) - a[i], d[i] * (1 + k) - a[i], a[i]])
      .concat([[g, k, 1]]);
  }
  function survey(points, w, h, widthMM, heightMM, legacyRasterOrigin = false) {
    check(
      [widthMM, heightMM].every(
        (v) => Number.isFinite(v) && v >= 50 && v <= 8000,
      ) && Math.max(widthMM / heightMM, heightMM / widthMM) <= 7,
      "Supply two table lengths between 50 and 8,000 mm with aspect ratio at most 7.",
    );
    const H = quad(points, w, h);
    const W = widthMM / 1000,
      D = heightMM / 1000;
    const ppm = (Math.min(960, Math.max(w, h)) - 1) / Math.max(W, D);
    const rw = Math.floor(W * ppm + 1e-8) + 1,
      rh = Math.floor(D * ppm + 1e-8) + 1;
    const raw = multiply(H, [
      [1 / (W * ppm), 0, 0],
      [0, 1 / (D * ppm), 0],
      [0, 0, 1],
    ]);
    const toBoard = inv(raw);
    const plane = multiply(
      [
        [1 / w, 0, 0.5 / w],
        [0, 1 / h, 0.5 / h],
        [0, 0, 1],
      ],
      multiply(raw, [
        [ppm, 0, 0],
        [0, -ppm, legacyRasterOrigin ? rh - 1 : D * ppm],
        [0, 0, 1],
      ]),
    );
    // Luminance sampling uses a single bilinear footprint per output pixel.
    // Retain only the lookup table for this calibration operation.
    let footprint = null;
    function warp(image) {
      check(image.length === w * h, "The image size changed.");
      if (!footprint) {
        const a = new Int32Array(rw * rh),
          dx = new Float32Array(a.length),
          dy = new Float32Array(a.length);
        for (let v = 0, i = 0; v < rh; v++)
          for (let u = 0; u < rw; u++, i++) {
            const [x0, y0] = project(raw, [u, v]);
            const x = clamp(x0, 0, w - 1),
              y = clamp(y0, 0, h - 1),
              k = Math.min(w - 2, Math.floor(x)),
              l = Math.min(h - 2, Math.floor(y));
            a[i] = l * w + k;
            dx[i] = x - k;
            dy[i] = y - l;
          }
        footprint = { a, dx, dy };
      }
      const { a, dx, dy } = footprint,
        out = new Uint8Array(a.length);
      for (let i = 0; i < a.length; i++) {
        const p = a[i],
          x = dx[i],
          y = dy[i];
        out[i] = Math.round(
          (image[p] * (1 - x) + image[p + 1] * x) * (1 - y) +
            (image[p + w] * (1 - x) + image[p + w + 1] * x) * y,
        );
      }
      return out;
    }
    return { raw, plane, toBoard, warp, w: rw, h: rh, ppm };
  }
  function rectify(kit, tape, corners, width, height) {
    const map = survey(corners, tape.w, tape.h, width, height);
    const { w, h, plane, ppm } = map;
    const out = V.reader(kit, w, h, tape.mode);
    for (const [t, image] of tape.pictures)
      out.pictures.set(t, map.warp(image));
    out.ends.push(
      ...tape.ends.map((pair, t) =>
        pair.map((p) => {
          const v = project(map.toBoard, p);
          check(
            v[0] >= 0 && v[1] >= 0 && v[0] < w && v[1] < h,
            "At " +
              (0.25 * t).toFixed(2) +
              " s an endpoint is outside the marked board. Choose a wider rectangle.",
          );
          return v;
        }),
      ),
    );
    out.notes.push(...tape.notes.map((pair) => pair.slice()));
    out.survey = {
      origin: "lower-left",
      corners,
      width,
      height,
      sourceWidth: tape.w,
      sourceHeight: tape.h,
    };
    out.plane = plane;
    out.separation = (1000 * dist(...out.ends[0])) / ppm;
    return out;
  }
  Object.assign(V, { survey, rectify, project, inv });
})(globalThis);
