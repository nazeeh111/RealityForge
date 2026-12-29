// Native canvas renderer for the wide and zoomed force trace.
(function (root) {
  "use strict";
  const ink = "#24434c",
    tick = "#52686f",
    teal = "#007380",
    amber = "#b36b19",
    violet = "#7652a4";
  function step(range, divisions) {
    const base = Math.pow(10, Math.floor(Math.log10(range / divisions)));
    return (
      base *
      ([1, 2, 2.5, 5, 10].find((v) => v * base >= range / divisions) || 10)
    );
  }
  function bounds(series, lo, hi) {
    let a = Infinity,
      b = -Infinity;
    for (const f of series)
      for (let i = lo; i <= hi; i++) {
        const v = f(i);
        if (v === null) continue;
        a = Math.min(a, v);
        b = Math.max(b, v);
      }
    const s = step(Math.max(0.01, (b - a) * 1.12), 5);
    if (b === a) return [a - s, b + s, s];
    return [
      Math.floor((a - 0.04 * (b - a)) / s) * s,
      Math.ceil((b + 0.04 * (b - a)) / s) * s,
      s,
    ];
  }
  function draw(ctx, w, h, o) {
    const compact = w < 475,
      tiny = w < 355;
    const left = tiny ? 43 : 55,
      right = w - 10,
      top = 22,
      bottom = h - 108,
      base = h - 76,
      end = h - 24;
    const first = o.zoom
      ? Math.max(o.cut, Math.min(o.t - 250, o.count - 500))
      : 0;
    const last = o.zoom ? first + 499 : o.count - 1;
    const maxTick = last + 1;
    const x = (i) => left + ((right - left) * (i - first)) / (maxTick - first);
    const times = o.zoom ? (compact ? 2 : 1) : compact ? 20 : 10;
    const spacing = times / o.dt;
    const yValues = [o.pred];
    if (o.truth) yValues.push(o.truth);
    if (o.other) yValues.push(...o.other);
    const [low, high, dy] = bounds(yValues, first, last);
    const y = (v) => bottom - ((v - low) * (bottom - top)) / (high - low);
    const a = (v) => (base + end) / 2 - (v * (end - base)) / 120;
    function line(x1, y1, x2, y2, color, width = 1) {
      ctx.beginPath();
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    }
    function dot(x1, y1, color, r) {
      ctx.beginPath();
      ctx.fillStyle = color;
      ctx.arc(x1, y1, r, 0, Math.PI * 2);
      ctx.fill();
    }
    function label(s, xx, yy, align = "left", color = tick, size = 11) {
      ctx.font = size + "px 'IBM Plex Sans', sans-serif";
      ctx.fillStyle = color;
      ctx.textAlign = align;
      ctx.textBaseline = "middle";
      ctx.fillText(s, xx, yy);
    }
    function trace(f, vertical, min, color, width, dash = []) {
      ctx.lineWidth = width;
      ctx.strokeStyle = color;
      ctx.setLineDash(dash);
      ctx.beginPath();
      let start = true;
      for (let i = Math.max(min, first); i <= last; i++) {
        const q = f(i);
        if (q == null) {
          start = true;
          continue;
        }
        if (start) ctx.moveTo(x(i), vertical(q));
        else ctx.lineTo(x(i), vertical(q));
        start = false;
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.clearRect(0, 0, w, h);
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    if (first < o.cut) {
      ctx.fillStyle = "#edf3f6";
      ctx.fillRect(left, top, x(o.cut) - left, bottom - top);
      ctx.fillRect(left, base, x(o.cut) - left, end - base);
      line(x(o.cut), top, x(o.cut), bottom, "#bad2d6");
      if (w >= 540) label("Calibrate", left + 6, 9, "left", tick, 10);
    }
    for (
      let i = Math.ceil(first / spacing) * spacing;
      i <= maxTick;
      i += spacing
    ) {
      const xx = x(i);
      line(xx, top, xx, bottom, "#e9eef0");
      line(xx, base, xx, end, "#e9eef0");
      label(
        String(Math.round(i * o.dt)) + " s",
        xx,
        end + 15,
        i + spacing * 0.42 > maxTick
          ? "right"
          : i < first + 0.25 * spacing
            ? "left"
            : "center",
        tick,
        compact ? 10 : 11,
      );
    }
    const digits =
      dy >= 1
        ? Number(!Number.isInteger(dy))
        : Math.min(
            5,
            Math.ceil(-Math.log10(dy)) +
              Number(dy.toExponential(1).startsWith("2.5")),
          );
    for (let i = 0; i <= Math.round((high - low) / dy); i++) {
      const val = low + dy * i,
        yy = y(val);
      line(left, yy, right, yy, Math.abs(val) < 1e-10 ? "#c4d2d4" : "#e5ecee");
      label(
        (Math.abs(val) < 1e-10 ? 0 : val).toFixed(digits),
        left - 7,
        yy,
        "right",
        tick,
        tiny ? 10 : 11,
      );
    }
    label(o.unit, left - 7, 9, "right", ink, 10);
    label("Nominal angle", left, base - 13, "left", ink, 11);
    label(o.angle[o.t].toFixed(1) + "°", right, base - 13, "right", ink, 11);
    for (const v of [-45, 0, 45]) {
      line(left, a(v), right, a(v), v ? "#edf0f1" : "#cbd9dc");
      label(v + "°", left - 7, a(v), "right", tick, 10);
    }
    if (o.truth) trace(o.truth, y, 0, amber, 1);
    if (o.other)
      for (const alt of o.other) trace(alt, y, o.cut, violet, 1.15, [5, 4]);
    trace(o.pred, y, o.cut, teal, 1.85);
    trace((i) => o.angle[i], a, 0, "#546d77", 1.35);
    if (first < o.cut) {
      for (const t of o.picked) {
        line(x(t), top - 3, x(t), top + 3, "#436b7c", 1.5);
        if (o.truth && o.picked.length <= 32)
          dot(x(t), y(o.truth(t)), "#436b7c", 2.4);
      }
      if (o.next !== undefined) {
        ctx.setLineDash([3, 3]);
        line(x(o.next), top + 6, x(o.next), bottom, violet, 1.2);
        ctx.setLineDash([]);
        dot(x(o.next), top, violet, 3.3);
      }
    }
    const cursor = x(o.t);
    line(cursor, top, cursor, bottom, ink, 1);
    line(cursor, base, cursor, end, ink, 1);
    if (o.truth) dot(cursor, y(o.truth(o.t)), amber, 3.7);
    if (o.other)
      for (const alt of o.other) dot(cursor, y(alt(o.t)), violet, 2.5);
    dot(cursor, y(o.pred(o.t)), "#fff", 4.8);
    dot(cursor, y(o.pred(o.t)), teal, 3.25);
    dot(cursor, a(o.angle[o.t]), ink, 2.7);
    label(
      (o.t * o.dt).toFixed(2) + " s",
      cursor,
      9,
      cursor > right - 38 ? "right" : cursor < left + 44 ? "left" : "center",
      ink,
      11,
    );
    return (px) =>
      Math.min(
        o.count - 1,
        Math.max(
          o.cut,
          Math.round(
            first + ((px - left) * (maxTick - first)) / (right - left),
          ),
        ),
      );
  }
  root.RF_draw = draw;
})(globalThis);
