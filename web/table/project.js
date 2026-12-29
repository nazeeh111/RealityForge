// Portable data only. Recompute the applied program before accepting an
// experiment. Never load executable text or URLs from a project.
(function (root) {
  "use strict";
  const K = root.RF_TABLE;
  const format = "rf-table-project/1";
  function geometry(doc, key) {
    const h = doc.hypotheses;
    if (key === "observed") return null;
    K.check(h, "No alternative starting geometry in this session.");
    if (key === "average") return K.fit(h).shape;
    if (key === "updated" && doc.observations) {
      const [i, j] = h.query;
      return K.fit(h, doc.observations[0][i][j]).shape;
    }
    K.check(
      typeof key === "string" && /^[0-7]$/.test(key) && h.shapes[+key],
      "Unknown starting route.",
    );
    return h.shapes[+key];
  }
  function applied(doc, m) {
    const p = doc.program,
      n = p.ends.length,
      cables = p.start[0].length;
    const integer = (x, a, b) => Number.isInteger(x) && x >= a && x <= b;
    K.check(
      m &&
        integer(m.handle, -1, cables - 1) &&
        integer(m.cable, 0, cables - 1) &&
        integer(m.point, 0, 15) &&
        integer(m.tick, 0, n - 1) &&
        typeof m.geometry === "string" &&
        Array.isArray(m.bends) &&
        m.bends.length === cables &&
        m.bends.every((x) => integer(x, -80, 80)) &&
        integer(m.dx, -120, 120) &&
        integer(m.dy, -120, 120) &&
        integer(m.yaw, -90, 90) &&
        integer(m.onset, 2, n - 1) &&
        typeof m.method === "string" &&
        (m.method === "live" || Object.hasOwn(doc.paths, m.method)) &&
        [m.photo, m.other, m.reference].every((v) => typeof v === "boolean") &&
        Array.isArray(m.sides) &&
        m.sides.length === cables &&
        m.sides.every((v) => integer(v, -1, 1)),
      "Invalid experiment settings.",
    );
    const shape = geometry(doc, m.geometry);
    const target = K.validate(m.program);
    const rebuilt = K.branch(
      K.displaced(p, {
        shape,
        cable: m.cable,
        handle: m.handle,
        bends: m.bends,
        dx: m.dx,
        dy: m.dy,
        yaw: m.yaw,
        onset: m.onset,
        material: target.law,
      }),
      m.sides,
    );
    for (const part of ["turns", "start", "ends"]) {
      const v = rebuilt[part].flat(Infinity),
        u = target[part].flat(Infinity);
      K.check(
        u.length === v.length && u.every((q, i) => Math.abs(q - v[i]) < 1e-9),
        "Edits and stored program disagree.",
      );
    }
    K.check(
      JSON.stringify(target.branch) === JSON.stringify(rebuilt.branch),
      "Conflicting bending assumption.",
    );
    if (m.method !== "live")
      K.check(
        !m.dx && !m.dy && !m.yaw && !m.bends.some(Boolean),
        "Stored estimates cannot describe a new intervention.",
      );
    return rebuilt;
  }
  function read(file) {
    K.check(
      file?.format === format && file.source?.format === "rf-planar-session/1",
      "Use a saved table project.",
    );
    const doc = K.session(file.source),
      film = file.frames;
    K.check(
      Array.isArray(film) &&
        (!film.length ||
          (film.length === doc.program.ends.length &&
            doc.plane &&
            film.every(
              (s) =>
                typeof s === "string" &&
                s.length > 10 &&
                s.startsWith("/9j/") &&
                s.length < 8e6 &&
                /^[A-Za-z0-9+/]+={0,2}$/.test(s),
            ))),
      "Invalid project movie.",
    );
    K.check(
      film.reduce((a, s) => a + s.length, 0) <= 230000000,
      "The movie exceeds the local replay limit.",
    );
    const program = applied(doc, file.settings);
    return { doc, frames: film, settings: { ...file.settings, program } };
  }
  K.projects = { read, applied, format };
})(globalThis);
