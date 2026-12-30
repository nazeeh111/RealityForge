// A private import lasts only as long as the modal. Original pixels are
// read locally. Release the movie on cancel, replacement or completion.
(function (root) {
  "use strict";
  const K = root.RF_TABLE,
    V = root.RF_VIDEO;
  function waitFor(media, event, signal, act) {
    return new Promise((resolve, reject) => {
      const cleanup = () => {
        clearTimeout(timer);
        media.removeEventListener(event, ok);
        media.removeEventListener("error", bad);
        signal.removeEventListener("abort", stop);
      };
      const ok = () => {
        cleanup();
        resolve();
      };
      const stop = () => {
        cleanup();
        reject(new Error("Import cancelled."));
      };
      const bad = () => {
        cleanup();
        reject(
          new Error(
            "Could not read the video. Use a local MP4 or WebM supported by this browser.",
          ),
        );
      };
      const timer = setTimeout(bad, 20000);
      if (signal.aborted) {
        stop();
        return;
      }
      media.addEventListener(event, ok, { once: true });
      media.addEventListener("error", bad, { once: true });
      signal.addEventListener("abort", stop, { once: true });
      try {
        act();
      } catch (err) {
        cleanup();
        reject(err);
      }
    });
  }
  async function openVideo(file, signal) {
    const movie = document.createElement("video");
    movie.preload = "auto";
    movie.playsInline = true;
    movie.muted = true;
    const url = URL.createObjectURL(file);
    let closed = false;
    function release() {
      if (closed) return;
      closed = true;
      movie.pause();
      movie.removeAttribute("src");
      movie.load();
      URL.revokeObjectURL(url);
    }
    signal.addEventListener("abort", release, { once: true });
    try {
      await waitFor(movie, "loadeddata", signal, () => {
        movie.src = url;
        movie.load();
      });
      K.check(
        Number.isFinite(movie.duration) &&
          movie.duration >= 1 &&
          movie.duration <= 60.002,
        "Trim your movie to between 1 and 60 seconds.",
      );
      const scale = Math.min(
        1,
        960 / Math.max(movie.videoWidth, movie.videoHeight),
      );
      const w = Math.round(movie.videoWidth * scale),
        h = Math.round(movie.videoHeight * scale);
      K.check(
        Math.min(w, h) >= 100,
        "Use a larger movie with both ends visible.",
      );
      const count = Math.min(240, Math.ceil(4 * movie.duration - 0.002));
      return {
        w,
        h,
        count,
        release,
        async draw(ctx, i) {
          if (i)
            await waitFor(movie, "seeked", signal, () => {
              movie.currentTime = 0.25 * i;
            });
          K.check(
            !signal.aborted &&
              movie.readyState >= 2 &&
              Math.abs(movie.currentTime - 0.25 * i) < 0.05,
            "Could not seek to a requested sample. Try a constant-rate movie.",
          );
          ctx.drawImage(movie, 0, 0, w, h);
        },
      };
    } catch (err) {
      release();
      throw err;
    }
  }
  // Pure rendering is also exercised in the offscreen drawing tests.
  function preview(ctx, frame, r, marked = {}) {
    const { width: w, height: h } = ctx.canvas;
    ctx.save();
    ctx.putImageData(frame, 0, 0);
    ctx.fillStyle = "rgba(10,25,28,.22)";
    ctx.fillRect(0, 0, w, h);
    const k = Math.max(w, h) / 760,
      c = Math.max(0.6, k);
    function line(points, color, width, style = []) {
      ctx.beginPath();
      ctx.lineCap = ctx.lineJoin = "round";
      ctx.setLineDash(style);
      ctx.lineWidth = width * c;
      ctx.strokeStyle = color;
      points.forEach(([x, y], j) =>
        j ? ctx.lineTo(x + 0.5, y + 0.5) : ctx.moveTo(x + 0.5, y + 0.5),
      );
      ctx.stroke();
    }
    function dot([x, y], radius, ink, edge) {
      ctx.beginPath();
      ctx.setLineDash([]);
      ctx.arc(x + 0.5, y + 0.5, radius * c, 0, Math.PI * 2);
      ctx.fillStyle = ink;
      ctx.fill();
      ctx.strokeStyle = edge;
      ctx.lineWidth = 2 * c;
      ctx.stroke();
    }
    if (r) {
      if (r.difference > 4) {
        line(r.other.xy, "#241734", 5, [6 * c, 5 * c]);
        line(r.other.xy, "#ebd7ff", 2.3, [6 * c, 5 * c]);
      }
      line(r.main.xy, "#0c3335", 6);
      line(r.main.xy, "#47f7ce", 2.8);
      r.main.xy.slice(1, -1).forEach((p) => dot(p, 2.4, "#143538", "#6ef1d4"));
      if (r.point) dot(r.point, 6, "#784390", "#fff");
      dot(r.main.xy[0], 8, "#d22439", "#fff");
      dot(r.main.xy[15], 8, "#2454dc", "#fff");
    }
    for (const [i, xy] of Object.entries(marked))
      dot(xy, 7, i === "0" ? "#d22439" : "#2454dc", "#fff");
    ctx.restore();
  }
  function bind({ load, run, pause }) {
    const $ = (name) => document.getElementById(name);
    const dialog = $("captureDialog"),
      canvas = $("preview");
    let active = null,
      kit = null;
    const render = () =>
      new Promise((resolve) => requestAnimationFrame(resolve));
    function status(msg, error = false) {
      $("progressMsg").className = error ? "issue" : "";
      $("progressMsg").textContent = msg;
    }
    function announce(q) {
      const a = q.shape;
      if (!a) return;
      const support = a.main.support;
      const uncertain = support < 0.6 || a.main.visible < 0.5;
      const diverges = a.difference > 4;
      $("fitClip").disabled = q.source.count < 17;
      if ($("fitClip").disabled) $("fitClip").checked = false;
      $("undoPoint").disabled = !a.point;
      $("takeClip").disabled = uncertain && !a.point;
      $("fitReason").textContent = $("fitClip").disabled
        ? "Use at least 4.25 s for a fit."
        : "Fit four images over 3 s. Compare 24 settings. Later images supply endpoint motion only.";
      const values = Number($("caliper").value);
      const length =
        values > 0
          ? Math.round((a.main.length * values) / K.dist(...q.tape.ends[0])) +
            " mm estimated length. "
          : "";
      const count = q.tape.notes.filter((pair) =>
        pair.some((v) => v && v !== "initial point"),
      ).length;
      status(
        length +
          q.source.count +
          " samples. " +
          (count ? count + " frames need review. " : "") +
          (uncertain
            ? "Weak trace. Choose the correct contrast or guide it with one click."
            : diverges
              ? "Two possible routes. If the solid line misses, click the cable at the bend."
              : "Check the solid line. Click a missed bend to correct it."),
        uncertain,
      );
    }
    function retrace(q, point = null) {
      try {
        const route = q.tape.route({
          point,
          light: $("brightness").value === "light",
          ridge: $("ridgeClip").checked,
        });
        q.shape = route;
        preview(canvas.getContext("2d"), q.first, route);
        announce(q);
      } catch (err) {
        q.shape = null;
        $("undoPoint").disabled = false;
        $("takeClip").disabled = true;
        status(err.message, true);
      }
    }
    function cleanup() {
      if (!active) return;
      active.stop.abort();
      active.source?.release();
      active.first = null;
      active = null;
      canvas.onclick = null;
      canvas.width = canvas.height = 1;
      $("clipFile").value = "";
    }
    function reset() {
      cleanup();
      $("selectFilm").hidden = false;
      $("surveyForm").hidden = true;
      $("survey").textContent = "Correct a tilted camera";
      $("clipReview").hidden =
        $("captureData").hidden =
        $("barMeter").hidden =
          true;
      $("progressMsg").textContent = "";
      $("brightness").value = "dark";
      $("ridgeClip").checked = false;
      $("caliper").value = "";
      $("caliper").readOnly = false;
      $("fitClip").checked = true;
      $("fitClip").disabled = false;
      $("takeClip").disabled = true;
      $("stepName").textContent = "Record one cable";
    }
    function repair(q, image, result, tick) {
      return new Promise((resolve, reject) => {
        const todo = [0, 1].filter((i) => result.code & (2 << i));
        const labels = q.custom
            ? ["first endpoint", "second endpoint"]
            : ["red tag", "blue tag"],
          marked = {};
        const ctx = canvas.getContext("2d");
        canvas.width = q.source.w;
        canvas.height = q.source.h;
        const abort = () => reject(new Error("Cancelled"));
        q.stop.signal.addEventListener("abort", abort, { once: true });
        function ask() {
          $("stepName").textContent =
            q.custom && !tick ? "Mark the two ends" : "Check an endpoint";
          status(
            "At " +
              (tick * 0.25).toFixed(2) +
              " s, click the center of the " +
              labels[todo[0]] +
              ". If it is hidden, trim the clip.",
            true,
          );
          preview(ctx, image, null, marked);
        }
        ask();
        canvas.onclick = (e) => {
          marked[todo.shift()] = point(e);
          if (todo.length) {
            ask();
            return;
          }
          q.stop.signal.removeEventListener("abort", abort);
          canvas.onclick = null;
          resolve(marked);
        };
      });
    }
    function point(e) {
      const r = canvas.getBoundingClientRect();
      return [
        K.clamp(
          ((e.clientX - r.left) * canvas.width) / r.width - 0.5,
          0,
          canvas.width - 1,
        ),
        K.clamp(
          ((e.clientY - r.top) * canvas.height) / r.height - 0.5,
          0,
          canvas.height - 1,
        ),
      ];
    }
    function showTrace(q) {
      $("clipReview").hidden = false;
      $("surveyForm").hidden = true;
      $("stepName").textContent = q.tape.survey
        ? "Check the rectified trace"
        : "Check the first frame";
      canvas.width = q.first.width;
      canvas.height = q.first.height;
      canvas.onclick = (e) => retrace(q, point(e));
      $("survey").textContent = q.tape.survey
        ? "Use original camera"
        : "Correct a tilted camera";
      retrace(q);
    }
    function drawCorners(q) {
      const ctx = canvas.getContext("2d");
      preview(ctx, q.original, null);
      ctx.save();
      ctx.lineWidth = 3;
      ctx.strokeStyle = "#1c4646";
      ctx.beginPath();
      q.corners.forEach(([x, y], i) =>
        i ? ctx.lineTo(x, y) : ctx.moveTo(x, y),
      );
      if (q.corners.length === 4) ctx.closePath();
      ctx.stroke();
      q.corners.forEach(([x, y], i) => {
        ctx.beginPath();
        ctx.arc(x, y, 9, 0, Math.PI * 2);
        ctx.fillStyle = "#163838";
        ctx.fill();
        ctx.font = "bold 13px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillStyle = "white";
        ctx.fillText(String(i + 1), x, y);
      });
      ctx.restore();
      $("applySurvey").disabled = q.corners.length !== 4;
      $("undoCorner").disabled = q.corners.length === 0;
      status(
        [
          "Mark the upper left corner.",
          "Mark the upper right corner.",
          "Mark the lower right corner.",
          "Mark the lower left corner.",
          "Enter the measured width and height of the rectangle.",
        ][q.corners.length],
      );
    }
    $("survey").onclick = () => {
      const q = active;
      if (!q) return;
      if (q.tape.survey) {
        q.tape = q.raw;
        q.first = q.original;
        $("caliper").value = q.unwarpedValue;
        $("caliper").readOnly = q.example;
        showTrace(q);
        return;
      }
      q.original = q.first;
      q.raw = q.tape;
      q.corners = [];
      q.unwarpedValue = $("caliper").value;
      $("clipReview").hidden = true;
      $("surveyForm").hidden = false;
      $("stepName").textContent = "Measure the plane";
      canvas.onclick = (e) => {
        if (q.corners.length < 4) {
          q.corners.push(point(e));
          drawCorners(q);
        }
      };
      drawCorners(q);
    };
    $("undoCorner").onclick = () => {
      if (active?.corners) {
        active.corners.pop();
        drawCorners(active);
      }
    };
    $("cancelSurvey").onclick = () => {
      if (active) showTrace(active);
    };
    $("applySurvey").onclick = () => {
      const q = active;
      if (!q?.corners) return;
      try {
        const tape = V.rectify(
          kit,
          q.raw,
          q.corners.slice(),
          +$("tableWidth").value,
          +$("tableHeight").value,
        );
        const gray = tape.pictures.get(0);
        const frame = canvas.getContext("2d").createImageData(tape.w, tape.h);
        for (let i = 0; i < gray.length; i++) {
          frame.data[4 * i] =
            frame.data[4 * i + 1] =
            frame.data[4 * i + 2] =
              gray[i];
          frame.data[4 * i + 3] = 255;
        }
        q.tape = tape;
        q.first = frame;
        $("caliper").value = String(tape.separation);
        $("caliper").readOnly = true;
        showTrace(q);
      } catch (err) {
        status(err.message, true);
      }
    };
    async function read(file) {
      reset();
      const q = (active = {
        stop: new AbortController(),
        example: !file,
        frames: [],
      });
      $("selectFilm").hidden = true;
      $("captureData").hidden = false;
      $("stepName").textContent = "Reading endpoints";
      status("Opening locally…");
      try {
        kit ??= V.instruments();
        const src = file
          ? await openVideo(file, q.stop.signal)
          : { w: 768, h: 436, count: 48, draw: V.demo, release() {} };
        if (q !== active) {
          src.release();
          return;
        }
        q.source = src;
        if (q.example) {
          $("caliper").value = "544";
          $("caliper").readOnly = true;
        }
        const { w, h } = src;
        const work = document.createElement("canvas");
        work.width = canvas.width = w;
        work.height = canvas.height = h;
        const ctx = work.getContext("2d", { willReadFrequently: true });
        const meter = $("barMeter");
        meter.hidden = false;
        meter.max = src.count;
        meter.value = 0;
        q.custom = !!file && $("featureMode").checked;
        const tape = (q.tape = V.reader(
          kit,
          w,
          h,
          q.custom ? "features" : "tags",
        ));
        let volume = 0;
        for (let t = 0; t < src.count; t++) {
          if (q !== active) return;
          await src.draw(ctx, t);
          if (q !== active) return;
          const image = ctx.getImageData(0, 0, w, h);
          const compressed = work.toDataURL("image/jpeg", 0.84);
          K.check(
            compressed.startsWith("data:image/jpeg;base64,"),
            "JPEG frame storage unavailable.",
          );
          volume += compressed.length;
          K.check(
            volume <= 95000000,
            "Trim the movie. Decoded playback exceeds the local memory budget.",
          );
          q.frames.push(compressed.split(",")[1]);
          if (!t) q.first = image;
          const evidence = tape.measure(image.data);
          const marked = evidence.code
            ? await repair(q, image, evidence, t)
            : {};
          if (q !== active) return;
          tape.accept(image.data, evidence, marked);
          meter.value = t + 1;
          if (t % 3 === 0 || evidence.code) {
            $("stepName").textContent = "Reading endpoints";
            preview(canvas.getContext("2d"), image, null, {
              0: tape.ends[t][0],
              1: tape.ends[t][1],
            });
            status(
              "Reading sample " +
                (t + 1) +
                " of " +
                src.count +
                " on this device.",
            );
            await render();
          }
        }
        if (q !== active) return;
        src.release();
        $("stepName").textContent = q.example
          ? "Check the practice pattern"
          : "Check the first frame";
        meter.hidden = true;
        $("clipReview").hidden = false;
        canvas.onclick = (e) => retrace(q, point(e));
        retrace(q);
        if (!q.example) $("caliper").focus();
      } catch (err) {
        if (q !== active) return;
        reset();
        status(err.message, true);
      }
    }
    $("newVideo").onclick = () => {
      pause();
      reset();
      dialog.showModal();
    };
    $("closeCapture").onclick = () => dialog.close();
    dialog.onclose = cleanup;
    $("startOver").onclick = reset;
    $("chooseFilm").onclick = () => $("clipFile").click();
    $("clipFile").onchange = () => {
      const file = $("clipFile").files?.[0];
      if (file) read(file);
    };
    $("exampleVideo").onclick = () => read(null);
    $("ridgeClip").onchange = $("brightness").onchange = () => {
      if (active) retrace(active, active.shape?.point);
    };
    $("undoPoint").onclick = () => {
      if (active) retrace(active);
    };
    $("caliper").oninput = () => {
      if (active) announce(active);
    };
    $("takeClip").onclick = async () => {
      const q = active;
      if (!q?.shape) return;
      $("takeClip").disabled = true;
      status("Tracing the cable and checking the model…");
      await render();
      if (q !== active) return;
      try {
        const doc = V.build(q.tape, q.shape, Number($("caliper").value), run, {
          fit: $("fitClip").checked,
          example: q.example,
        });
        load(doc, q.frames);
        dialog.close();
      } catch (err) {
        $("takeClip").disabled = false;
        status(err.message, true);
      }
    };
  }
  Object.assign(V, { openVideo, preview, bind });
})(globalThis);
