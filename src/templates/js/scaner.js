/*
scaner.js: camera preview, the three scan steps, and the Solve / Scramble buttons
==================================================================================

The scan reads the six faces of the cube from two photos taken by one camera
that looks at a corner of the cube. Photo 1 shows the U, F and L faces; the
robot then turns the cube over and photo 2 shows D, R and B.

Steps
1. Preview and capture. The live preview is the MJPEG stream of the local
   preview server (http://127.0.0.1:5001/stream). Coloured dots show where the
   27 stickers of the selected photo are expected. "Capture image" keeps the
   current camera frame in the backend (`save_frame`) and shows it in the box.
2. Adjust points. Each photo shows its 27 points. Drag a point onto the middle
   of its sticker. "Restore default points" puts back the built-in layout.
   "Next" saves the points (`save_points`) and asks the backend to detect the
   colours (`color_detector`).
3. Paint points. Each point shows the detected colour. Stickers the detector
   was unsure about have a dashed red ring. Pick a colour and click a point to
   fix it. "Use to calibrate" also teaches the detector the confirmed colours.
   "Next" validates the cube (`solve(mapping)`): if it is a valid cube the 3D
   view and the backend state become the scanned cube, otherwise the reason is
   shown and nothing changes.

Coordinates
Points are kept in pixels of the photo they belong to (the camera resolution
when it was taken). The backend stores them together with that resolution and
scales them when the resolution changes (see src/positions.py). The built-in
layout is defined once for 1920x1080 and scaled the same way.

Buttons outside the scan panel
- Solve: asks the backend for a solution of the current cube state and runs it.
- Scramble: asks for a random scramble and runs it.
Both do nothing while the robot, the gallery or the motor test is busy
(`window.canStartAction()`).

Public API (attached to `window`)
- window.showScanView()            -> open step 1
- window.stopPreviewLoopCam()      -> close the preview stream connection
- window.setBaseResolution(w, h)   -> the camera resolution changed
- window.sleep(ms)                 -> promise that resolves after ms

Copyright (c) 2025 Facundo Gauna & Ulises Carnevale. MIT License.
*/

(() => {
  "use strict";

  const STREAM_URL = "http://127.0.0.1:5001/stream";
  const STREAM_FPS = 12;
  const STREAM_QUALITY = 70;
  const STREAM_MAX_WIDTH = 1280;

  const DOT_RADIUS = 7;      // px on screen
  const HIT_RADIUS = 14;     // px on screen

  // Built-in sticker layout for a 1920x1080 photo. Photo 2 uses the same
  // places for D (instead of U), R (instead of F) and B (instead of L).
  const DEFAULT_RESOLUTION = [1920, 1080];
  const DEFAULT_LAYOUT = {
    A: [[702, 276], [886, 185], [1038, 117], [851, 356], [1034, 270], [1193, 186], [1031, 476], [1215, 353], [1368, 265]],
    B: [[1112, 629], [1299, 503], [1447, 412], [1127, 804], [1285, 681], [1422, 581], [1132, 949], [1273, 825], [1403, 727]],
    C: [[628, 421], [768, 514], [940, 634], [668, 589], [800, 691], [962, 809], [705, 740], [825, 835], [988, 964]],
  };
  const PHOTO_FACES = [["U", "F", "L"], ["D", "R", "B"]];

  const FACE_TO_COLOR = { U: "B", R: "O", F: "Y", D: "G", L: "R", B: "W" };
  const COLOR_CSS = { W: "#ffffff", Y: "#ffd500", R: "#d0021b", O: "#ff8c00", B: "#1450d8", G: "#009e60" };
  const COLOR_NAMES = { W: "white", Y: "yellow", R: "red", O: "orange", B: "blue", G: "green" };

  // ----- state ----------------------------------------------------------------
  let cameraRes = { w: DEFAULT_RESOLUTION[0], h: DEFAULT_RESOLUTION[1] };
  let photos = [null, null];          // { url, w, h }
  let selectedPhoto = 0;
  let points = [null, null];          // { "U1": [x, y], ... } in photo pixels
  let colors = [{}, {}];              // { "U1": "B" | null }
  let uncertain = new Set();
  let mode = "adjust";                // "adjust" | "paint"
  let selectedColor = null;
  let useForCalibration = false;
  let guidePositions = [null, null];  // positions shown on the preview
  let previewImg = null;
  let cleanups = [];                  // run when the panel content is replaced

  const api = () => window.pywebview && window.pywebview.api;

  // ----- helpers ----------------------------------------------------------------
  function scalePositions(positions, from, to) {
    const sx = to[0] / from[0];
    const sy = to[1] / from[1];
    const out = {};
    for (const k in positions) out[k] = [positions[k][0] * sx, positions[k][1] * sy];
    return out;
  }

  function defaultPositions(idx, w, h) {
    const base = {};
    ["A", "B", "C"].forEach((slot, i) => {
      const face = PHOTO_FACES[idx][i];
      DEFAULT_LAYOUT[slot].forEach((xy, n) => { base[`${face}${n + 1}`] = xy.slice(); });
    });
    return scalePositions(base, DEFAULT_RESOLUTION, [w, h]);
  }

  // The images use `object-fit: cover`; this gives the mapping from photo
  // pixels to element pixels for an element of size cw x ch.
  function coverTransform(cw, ch, w, h) {
    const s = Math.max(cw / w, ch / h);
    return { s, ox: (cw - w * s) / 2, oy: (ch - h * s) / 2 };
  }

  function runCleanups() {
    cleanups.forEach(fn => { try { fn(); } catch (e) { console.warn(e); } });
    cleanups = [];
  }

  // Keep a canvas the size of its parent and redraw it when that changes.
  function fitCanvas(canvas, draw) {
    const parent = canvas.parentElement;
    const resize = () => {
      const w = Math.max(1, Math.round(parent.clientWidth));
      const h = Math.max(1, Math.round(parent.clientHeight));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      draw();
    };
    if (typeof ResizeObserver !== "undefined") {
      const ro = new ResizeObserver(resize);
      ro.observe(parent);
      cleanups.push(() => ro.disconnect());
    } else {
      window.addEventListener("resize", resize);
      cleanups.push(() => window.removeEventListener("resize", resize));
    }
    resize();
    return resize;
  }

  // Messages sit in a box with its own background (see .scan-message in
  // styles.css), so they read the same in the light and the dark theme.
  // `text` may be a string or a list of short lines.
  function setMessage(text, isError = false) {
    const el = document.getElementById("scan-message");
    if (!el) return;
    const lines = (Array.isArray(text) ? text : [text]).filter(Boolean);
    el.textContent = lines.join("\n");
    el.className = "scan-message " + (isError ? "scan-message-error" : "scan-message-info");
    el.setAttribute("role", isError ? "alert" : "status");
    el.style.display = lines.length ? "" : "none";
  }

  // The photos are always taken as the guide shows, so every centre has its
  // face's fixed colour and cannot be painted.
  const isCentre = (label) => label.endsWith("5");
  function setFixedCentres() {
    for (let idx = 0; idx < 2; idx++) {
      for (const label in points[idx]) if (isCentre(label)) colors[idx][label] = FACE_TO_COLOR[label[0]];
    }
  }

  // Put a red ring on the stickers that need a look and redraw both photos.
  function markStickers(labels) {
    uncertain = new Set(labels || []);
    drawPhoto(0);
    drawPhoto(1);
  }

  function errorText(res, fallback) {
    return (res && res.error) ? res.error : fallback;
  }

  // ----- preview stream ---------------------------------------------------------
  function startPreview(img) {
    previewImg = img;
    if (img.getAttribute("src") !== STREAM_URL) img.src = STREAM_URL;
  }

  function stopPreviewLoopCam() {
    if (!previewImg) return;
    try {
      previewImg.removeAttribute("src");
    } catch (e) {
      console.warn("stopPreviewLoopCam:", e);
    }
    previewImg = null;
  }

  async function updateStreamParams() {
    const a = api();
    if (!a || typeof a.set_stream_params !== "function") return;
    const width = Math.min(cameraRes.w, STREAM_MAX_WIDTH);
    const height = Math.round(width * cameraRes.h / cameraRes.w);
    try {
      const res = await a.set_stream_params(width, height, STREAM_FPS, STREAM_QUALITY);
      if (!res || !res.ok) console.warn("set_stream_params:", res);
    } catch (e) {
      console.warn("set_stream_params failed:", e);
    }
  }

  // ----- drawing ----------------------------------------------------------------
  function drawDot(ctx, x, y, fill, ring) {
    ctx.beginPath();
    ctx.arc(x, y, DOT_RADIUS, 0, Math.PI * 2);
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = "rgba(0,0,0,0.75)";
    ctx.stroke();
    if (ring) {
      ctx.beginPath();
      ctx.setLineDash([4, 3]);
      ctx.arc(x, y, DOT_RADIUS + 5, 0, Math.PI * 2);
      ctx.strokeStyle = "#ff1744";
      ctx.lineWidth = 2.5;
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  // Dots in the colour of their face: shows which sticker goes where.
  function drawGuide(canvas, positions, w, h) {
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!positions) return;
    const t = coverTransform(canvas.width, canvas.height, w, h);
    for (const label in positions) {
      const [x, y] = positions[label];
      drawDot(ctx, t.ox + x * t.s, t.oy + y * t.s, COLOR_CSS[FACE_TO_COLOR[label[0]]], false);
    }
  }

  function drawPhoto(idx) {
    const canvas = document.querySelector(`.img-wrapper[data-index="${idx}"] canvas`);
    if (!canvas || !points[idx] || !photos[idx]) return;
    if (mode === "adjust") {
      drawGuide(canvas, points[idx], photos[idx].w, photos[idx].h);
      return;
    }
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const t = coverTransform(canvas.width, canvas.height, photos[idx].w, photos[idx].h);
    for (const label in points[idx]) {
      const [x, y] = points[idx][label];
      const letter = colors[idx][label];
      const fill = letter ? COLOR_CSS[letter] : "rgba(128,128,128,0.6)";
      drawDot(ctx, t.ox + x * t.s, t.oy + y * t.s, fill, !letter || uncertain.has(label));
    }
  }

  function hitTest(idx, canvas, event) {
    const rect = canvas.getBoundingClientRect();
    const mx = event.clientX - rect.left;
    const my = event.clientY - rect.top;
    const t = coverTransform(canvas.width, canvas.height, photos[idx].w, photos[idx].h);
    let best = null;
    let bestDist = HIT_RADIUS;
    for (const label in points[idx]) {
      const [x, y] = points[idx][label];
      const d = Math.hypot(mx - (t.ox + x * t.s), my - (t.oy + y * t.s));
      if (d <= bestDist) { best = label; bestDist = d; }
    }
    return { label: best, mx, my, t };
  }

  // ----- step 1: preview and capture ------------------------------------------------
  async function loadGuidePositions() {
    const a = api();
    for (let idx = 0; idx < 2; idx++) {
      let pos = null;
      try {
        const res = a ? await a.load_points(idx, cameraRes.w, cameraRes.h) : null;
        if (res && res.ok) pos = res.positions;
      } catch (e) {
        console.warn("load_points:", e);
      }
      guidePositions[idx] = pos || defaultPositions(idx, cameraRes.w, cameraRes.h);
    }
  }

  function showScanView() {
    const panelTitle = document.getElementById("panel-title");
    const panelContent = document.getElementById("panel-content");
    if (!panelTitle || !panelContent) {
      console.error("panel elements missing");
      return;
    }
    runCleanups();
    photos = [null, null];
    points = [null, null];
    colors = [{}, {}];
    uncertain = new Set();
    selectedPhoto = 0;
    mode = "adjust";

    panelTitle.textContent = "Scan: step 1";
    // .scan-body scrolls when the panel is small; .scan-footer (message and
    // Next) always stays in view under it and never covers it.
    panelContent.innerHTML = `
      <div class="scan-layout">
        <div class="scan-body">
          <div class="camera-view">
            <img id="previewImg" alt="Camera preview">
            <canvas class="points-canvas" id="previewCanvas" style="pointer-events:none;"></canvas>
          </div>
          <button class="action-btn capture-btn" id="captureBtn">Capture image</button>
          <div class="photos-container">
            <div class="photo-box selected" data-index="0" title="Photo 1: U, F and L faces"></div>
            <div class="photo-box" data-index="1" title="Photo 2: D, R and B faces"></div>
          </div>
        </div>
        <div class="scan-footer">
          <p id="scan-message" class="scan-message" style="display:none;"></p>
          <button class="action-btn next-btn" id="step1Next" disabled>Next</button>
        </div>
      </div>
    `;

    const img = document.getElementById("previewImg");
    const canvas = document.getElementById("previewCanvas");
    const captureBtn = document.getElementById("captureBtn");
    const boxes = Array.from(panelContent.querySelectorAll(".photo-box"));
    const nextBtn = document.getElementById("step1Next");

    startPreview(img);
    img.addEventListener("error", () => setMessage("No camera image. Check the camera in Settings.", true));
    img.addEventListener("load", () => setMessage(""));

    const redraw = fitCanvas(canvas, () =>
      drawGuide(canvas, guidePositions[selectedPhoto], cameraRes.w, cameraRes.h));
    loadGuidePositions().then(redraw);

    const select = (idx) => {
      selectedPhoto = idx;
      boxes.forEach((b, i) => b.classList.toggle("selected", i === idx));
      redraw();
    };
    boxes.forEach((box, i) => box.addEventListener("click", () => select(i)));

    captureBtn.addEventListener("click", async () => {
      captureBtn.disabled = true;
      try {
        const res = await api().save_frame(selectedPhoto);
        if (!res || !res.ok) throw new Error(errorText(res, "Could not capture the image"));
        const [w, h] = res.resolution;
        photos[selectedPhoto] = { url: res.data_url, w, h };
        boxes[selectedPhoto].style.backgroundImage = `url("${res.data_url}")`;
        nextBtn.disabled = !(photos[0] && photos[1]);
        setMessage("");
        if (!photos[1 - selectedPhoto]) select(1 - selectedPhoto);
      } catch (e) {
        console.error("capture failed:", e);
        setMessage(e.message || String(e), true);
      } finally {
        captureBtn.disabled = false;
      }
    });

    nextBtn.addEventListener("click", showAdjustPointsView);
  }

  // ----- step 2: adjust points ------------------------------------------------------
  async function loadPhotoPositions(idx) {
    const { w, h } = photos[idx];
    try {
      const res = await api().load_points(idx, w, h);
      if (res && res.ok) return res.positions;
      if (res && !res.missing) console.warn("load_points:", res.error);
    } catch (e) {
      console.warn("load_points:", e);
    }
    return defaultPositions(idx, w, h);
  }

  function attachDrag(idx, canvas) {
    let dragging = null;
    canvas.addEventListener("pointerdown", (e) => {
      if (mode !== "adjust") return;
      const hit = hitTest(idx, canvas, e);
      if (!hit.label) return;
      dragging = hit.label;
      canvas.setPointerCapture?.(e.pointerId);
      e.preventDefault();
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      const { mx, my, t } = hitTest(idx, canvas, e);
      const { w, h } = photos[idx];
      const x = (mx - t.ox) / t.s;
      const y = (my - t.oy) / t.s;
      points[idx][dragging] = [Math.max(0, Math.min(w - 1, x)), Math.max(0, Math.min(h - 1, y))];
      drawPhoto(idx);
    });
    const end = () => { dragging = null; };
    canvas.addEventListener("pointerup", end);
    canvas.addEventListener("pointercancel", end);
    canvas.addEventListener("click", (e) => {
      if (mode !== "paint" || !selectedColor) return;
      const { label } = hitTest(idx, canvas, e);
      if (!label) return;
      if (isCentre(label)) {
        setMessage("The centres are fixed: each one keeps the colour the guide shows.");
        return;
      }
      colors[idx][label] = selectedColor;
      uncertain.delete(label);
      drawPhoto(idx);
    });
  }

  async function showAdjustPointsView() {
    stopPreviewLoopCam();
    runCleanups();
    mode = "adjust";
    selectedColor = null;

    const panelTitle = document.getElementById("panel-title");
    const panelContent = document.getElementById("panel-content");
    panelTitle.textContent = "Adjust points: step 2";
    const wrapper = (idx) => `
      <div class="img-wrapper" data-index="${idx}" style="aspect-ratio:${photos[idx].w} / ${photos[idx].h};">
        <img src="${photos[idx].url}" alt="Photo ${idx + 1}">
        <canvas class="points-canvas"></canvas>
      </div>`;
    const colorButtons = Object.keys(COLOR_CSS).map(c =>
      `<button class="color-btn" data-color="${c}" title="${COLOR_NAMES[c]}" style="background:${COLOR_CSS[c]};"></button>`
    ).join("");
    panelContent.innerHTML = `
      <div class="scan-layout">
        <div class="scan-body">
          <div class="image-step2">${wrapper(0)}${wrapper(1)}</div>
        </div>
        <div class="scan-footer">
          <div class="color-buttons-container" style="display:none;">${colorButtons}</div>
          <p id="scan-message" class="scan-message" style="display:none;"></p>
          <div class="calibrate-row">
            <button id="restore-defaults" class="action-btn">Restore default points</button>
            <button id="use-calibrate-btn" class="action-btn calibrate-btn" aria-pressed="false" style="display:none;">Use to calibrate</button>
          </div>
          <button class="action-btn next-btn" id="step2Next">Next</button>
        </div>
      </div>
    `;

    for (let idx = 0; idx < 2; idx++) {
      points[idx] = await loadPhotoPositions(idx);
      colors[idx] = {};
    }
    uncertain = new Set();

    document.querySelectorAll(".img-wrapper").forEach((el) => {
      const idx = Number(el.dataset.index);
      const canvas = el.querySelector("canvas");
      fitCanvas(canvas, () => drawPhoto(idx));
      attachDrag(idx, canvas);
    });

    document.getElementById("restore-defaults").addEventListener("click", () => {
      for (let idx = 0; idx < 2; idx++) {
        points[idx] = defaultPositions(idx, photos[idx].w, photos[idx].h);
        drawPhoto(idx);
      }
    });

    const nextBtn = document.getElementById("step2Next");
    const onNext = async () => {
      nextBtn.disabled = true;
      try {
        if (mode === "adjust") await goToPaintMode();
        else await saveColorsClick();
      } finally {
        nextBtn.disabled = false;
      }
    };
    nextBtn.addEventListener("click", onNext);
  }

  // ----- step 3: paint points -------------------------------------------------------
  async function goToPaintMode() {
    const a = api();
    for (let idx = 0; idx < 2; idx++) {
      const res = await a.save_points(idx, points[idx], photos[idx].w, photos[idx].h);
      if (!res || !res.ok) {
        setMessage(errorText(res, "The points could not be saved."), true);
        return;
      }
    }

    mode = "paint";
    document.getElementById("panel-title").textContent = "Paint points: step 3";
    document.getElementById("restore-defaults").style.display = "none";

    const calibrateBtn = document.getElementById("use-calibrate-btn");
    const showCalibrate = () => {
      calibrateBtn.classList.toggle("active", useForCalibration);
      calibrateBtn.setAttribute("aria-pressed", String(useForCalibration));
      calibrateBtn.textContent = useForCalibration ? "Calibrating: ON" : "Use to calibrate";
    };
    calibrateBtn.style.display = "";
    showCalibrate();
    calibrateBtn.addEventListener("click", () => { useForCalibration = !useForCalibration; showCalibrate(); });

    const container = document.querySelector(".color-buttons-container");
    container.style.display = "";
    const buttons = Array.from(container.querySelectorAll(".color-btn"));
    buttons.forEach(btn => btn.addEventListener("click", () => {
      buttons.forEach(b => b.classList.toggle("selected", b === btn));
      selectedColor = btn.dataset.color;
    }));

    let res = null;
    try {
      res = await a.color_detector();
    } catch (e) {
      res = { ok: false, error: e.message || String(e) };
    }
    if (res && res.ok) {
      for (let idx = 0; idx < 2; idx++) {
        for (const label in points[idx]) colors[idx][label] = res.colors[label] || null;
      }
      uncertain = new Set(res.uncertain || []);
      const notes = [];
      if (uncertain.size) {
        notes.push(`Check the ${uncertain.size} sticker(s) with a red ring. `
          + "To fix one, pick a colour below and click the sticker.");
      }
      (res.center_warnings || []).forEach(w => notes.push(w));
      setMessage(notes);
    } else {
      setMessage(["Automatic detection didn't work: " + errorText(res, "unknown error"),
                  "Paint the stickers by hand: pick a colour below and click each sticker."], true);
    }
    setFixedCentres();
    drawPhoto(0);
    drawPhoto(1);
  }

  async function saveColorsClick() {
    const mapping = {};
    let missing = 0;
    for (let idx = 0; idx < 2; idx++) {
      for (const label in points[idx]) {
        const c = colors[idx][label];
        if (c) mapping[label] = c;
        else missing += 1;
      }
    }
    if (missing) {
      setMessage(`${missing} sticker(s) have no colour yet (grey dots). Paint them first.`, true);
      return false;
    }
    if (!window.canStartAction()) {
      setMessage("Wait until the robot stops moving.", true);
      return false;
    }
    try {
      const res = await api().solve(mapping);
      if (!res || !res.ok) {
        const lines = [errorText(res, "These colours are not a real cube.")];
        const labels = (res && res.labels) || [];
        if (labels.length && !lines[0].includes("red ring")) {
          lines.push("The stickers to check have a red ring.");
        }
        markStickers(labels);
        setMessage(lines, true);
        return false;
      }
      window.rubik.drawCube(window.rubik.invert(res.solution || ""));

      if (useForCalibration) {
        const cal = await api().calibrate_colors(mapping);
        if (!cal || !cal.ok) alert("The colours were not saved for calibration: " + errorText(cal, "unknown error"));
        useForCalibration = false;
      }
      if (window.refreshStatus) window.refreshStatus();
      completeScan(res.solution || "");
      return true;
    } catch (e) {
      console.error("Error saving colours:", e);
      setMessage("The colours could not be checked: " + (e.message || e), true);
      return false;
    }
  }

  function completeScan(solution) {
    runCleanups();
    const count = solution ? solution.trim().split(/\s+/).length : 0;
    const text = count
      ? `Solution found: ${count} moves. Press Solve to run it on the robot.`
      : "The cube is already solved.";
    document.getElementById("panel-title").textContent = "Scan complete";
    document.getElementById("panel-content").innerHTML = `
      <div class="scan-complete-container">
        <img src="patterns/pattern0.svg" alt="Scan complete">
        <h2>Scan completed</h2>
        <p>${text}</p>
        <button class="action-btn" id="rescanBtn">Rescan</button>
      </div>
    `;

    document.getElementById("rescanBtn").addEventListener("click", showScanView);
  }

  // ----- Solve and Scramble buttons -------------------------------------------------
  async function runSolve() {
    if (!window.canStartAction()) return;
    const res = await api().solve();
    if (!res || !res.ok) {
      alert("Could not solve the cube: " + errorText(res, "unknown error"));
      return;
    }
    if (!res.solution) {
      alert("The cube is already solved.");
      return;
    }
    await window.rubik.sequence(res.solution);
  }

  async function runScramble() {
    if (!window.canStartAction()) return;
    const res = await api().scramble();
    if (!res || !res.ok) {
      alert("Could not make a scramble: " + errorText(res, "unknown error"));
      return;
    }
    await window.rubik.sequence(res.moves);
  }

  document.addEventListener("DOMContentLoaded", () => {
    const scanBtn = document.getElementById("scan-btn");
    if (scanBtn) scanBtn.addEventListener("click", showScanView);
    const solveBtn = document.getElementById("solve-btn");
    if (solveBtn) solveBtn.addEventListener("click", () => runSolve().catch(e => alert("Error: " + (e.message || e))));
    const scrambleBtn = document.getElementById("scramble-btn");
    if (scrambleBtn) scrambleBtn.addEventListener("click", () => runScramble().catch(e => alert("Error: " + (e.message || e))));
  });

  // ----- exports ----------------------------------------------------------------
  window.showScanView = showScanView;
  window.stopPreviewLoopCam = stopPreviewLoopCam;

  window.setBaseResolution = async function (w, h) {
    cameraRes = { w: Number(w) || DEFAULT_RESOLUTION[0], h: Number(h) || DEFAULT_RESOLUTION[1] };
    guidePositions = [null, null];
    await updateStreamParams();
    if (document.getElementById("previewCanvas")) {
      await loadGuidePositions();
      const canvas = document.getElementById("previewCanvas");
      if (canvas) drawGuide(canvas, guidePositions[selectedPhoto], cameraRes.w, cameraRes.h);
    }
  };

  window.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "hidden") stopPreviewLoopCam();
    else {
      const img = document.getElementById("previewImg");
      if (img) startPreview(img);
    }
  });
  window.addEventListener("beforeunload", stopPreviewLoopCam);

  window.sleep = (ms) => new Promise(resolve => setTimeout(resolve, ms));
})();
