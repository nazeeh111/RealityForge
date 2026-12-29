// Translation and orientation matching for arbitrary endpoint details.
// Read the previous and current frames only. Ask for a point on ambiguity.
(function (root) {
  "use strict";
  const K = root.RF_TABLE;
  function tracker(raw = root.RF_PATCH_WASM) {
    const api = new WebAssembly.Instance(
      new WebAssembly.Module(
        Uint8Array.from(atob(raw), (s) => s.charCodeAt(0)),
      ),
      { math: { sin: Math.sin, cos: Math.cos } },
    ).exports;
    return function locate(w, h, last, next, points, velocity) {
      K.check(
        [w, h].every((k) => Number.isInteger(k) && k >= 64 && k <= 1920) &&
          last.length === w * h &&
          next.length === w * h &&
          [velocity, points].every(
            (m) =>
              Array.isArray(m) &&
              m.length === 2 &&
              m.every(
                (p) =>
                  Array.isArray(p) &&
                  p.length === 2 &&
                  p.every(Number.isFinite),
              ),
          ),
        "Use two visible end features.",
      );
      const x = Number(api.__heap_base.value),
        y = x + w * h,
        ptr = Math.ceil((y + w * h) / 8) * 8,
        out = ptr + 96;
      const pages = Math.ceil(
        (out + 112 - api.memory.buffer.byteLength) / 65536,
      );
      if (pages > 0) api.memory.grow(pages);
      const buf = api.memory.buffer;
      new Uint8Array(buf, x, w * h).set(last);
      new Uint8Array(buf, y, w * h).set(next);
      const control = new Float64Array(buf, ptr, 12),
        size = Math.max(w, h);
      for (let k = 0; k < 2; k++) {
        const [u, v] = K.plus(points[k], velocity[k], 0.65);
        control.set(
          [
            ...points[k],
            K.clamp(u, 0, w - 1),
            K.clamp(v, 0, h - 1),
            K.clamp(size * 0.026, 8, 48),
            K.clamp(size * 0.081, 28, 140),
          ],
          k * 6,
        );
      }
      K.check(
        api.rf_patch(w, h, x, y, 2, ptr, out) === 0,
        "Check image boundaries and tracking points.",
      );
      const scores = [0, 1].map((i) =>
        Array.from(new Float64Array(buf, out + 56 * i, 7)),
      );
      let code = (scores[0][6] ? 2 : 0) | (scores[1][6] ? 4 : 0);
      const xy = scores.map((r) => r.slice(0, 2));
      if (K.dist(...xy) < Math.max(8, size * 0.025)) code = 6;
      return { xy, code, scores, area: [0, 0], rival: [0, 0] };
    };
  }
  root.RF_VIDEO.tracker = tracker;
})(globalThis);
