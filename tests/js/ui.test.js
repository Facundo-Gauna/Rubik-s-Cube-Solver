// End-to-end test of the page: index.html runs in jsdom with the real
// JavaScript, and window.pywebview.api is the real Python API (tests/js/api_bridge.py)
// with a fake camera and no robot. WebGL and 2D canvas drawing are replaced by
// no-ops; the three.js scene graph itself is real, so the colours of the 3D
// cube can be compared with the backend's cube state.
//
// Needs the devDependency jsdom (`npm install`) and the project's Python
// environment (`uv sync`). The Python in .venv is used when it exists;
// set PYTHON to choose another one. Without them the test is skipped.

"use strict";

const { test, before, after } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const readline = require("node:readline");
const { spawn, spawnSync } = require("node:child_process");

let jsdom = null;
try { jsdom = require("jsdom"); } catch (e) { /* skipped below */ }

const ROOT = path.resolve(__dirname, "..", "..");
const TEMPLATES = path.join(ROOT, "src", "templates");
const VENV_PYTHON = process.platform === "win32"
  ? path.join(ROOT, ".venv", "Scripts", "python.exe")
  : path.join(ROOT, ".venv", "bin", "python");
const PYTHON = process.env.PYTHON || (fs.existsSync(VENV_PYTHON) ? VENV_PYTHON : "python3");

function pythonReady() {
  const r = spawnSync(PYTHON, ["-c", "import cv2, kociemba, numpy, flask, serial"], { encoding: "utf8" });
  return r.status === 0;
}

const SKIP = !jsdom ? "jsdom is not installed (run npm install)"
  : (!pythonReady() ? `Python with the app dependencies not found (${PYTHON}); run uv sync` : false);

// In CI the page test must run, never be skipped silently.
if (SKIP && process.env.REQUIRE_PAGE_TESTS) throw new Error("Page tests cannot run: " + SKIP);

// ----- bridge to the Python API ------------------------------------------------
class Bridge {
  constructor() {
    this.proc = spawn(PYTHON, [path.join(__dirname, "api_bridge.py")], { stdio: ["pipe", "pipe", "inherit"] });
    this.next = 1;
    this.pending = new Map();
    this.calls = [];
    readline.createInterface({ input: this.proc.stdout }).on("line", (line) => {
      const msg = JSON.parse(line);
      const p = this.pending.get(msg.id);
      this.pending.delete(msg.id);
      if (!p) return;
      if ("error" in msg) p.reject(new Error(msg.error));
      else p.resolve(msg.result);
    });
  }
  call(method, args = []) {
    const id = this.next++;
    const entry = { method, args };
    this.calls.push(entry);
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve: (r) => { entry.result = r; resolve(r); }, reject });
      this.proc.stdin.write(JSON.stringify({ id, method, args }) + "\n");
    });
  }
  close() { this.proc.stdin.end(); }
}

// ----- page -------------------------------------------------------------------
let bridge, dom, win, doc, alerts;

// A 2D context that draws nothing but remembers, since the last clearRect,
// the colour of every stroke: the scanner's red rings are "#ff1744" strokes.
function fake2dContext(canvas) {
  canvas._strokes = canvas._strokes || [];
  const t = {
    clearRect() { canvas._strokes = []; },
    stroke() { canvas._strokes.push(t.strokeStyle); },
  };
  return new Proxy(t, { get: (o, k) => (k in o ? o[k] : () => {}), set: (o, k, v) => { o[k] = v; return true; } });
}
const RING = "#ff1744";
const rings = (idx) => (doc.querySelector(`.img-wrapper[data-index="${idx}"] canvas`)._strokes || [])
  .filter(s => s === RING).length;

class LocalLoader extends (jsdom ? jsdom.ResourceLoader : Object) {
  fetch(url) {
    if (!url.startsWith("http://app.local/")) return null;
    const file = path.join(TEMPLATES, decodeURIComponent(new URL(url).pathname));
    if (!file.endsWith(".js")) return Promise.resolve(Buffer.from(""));
    return Promise.resolve(fs.readFileSync(file));
  }
}

async function waitFor(fn, what, timeout = 20000) {
  const t0 = Date.now();
  for (;;) {
    let v;
    try { v = await fn(); } catch (e) { v = false; }
    if (v) return v;
    if (Date.now() - t0 > timeout) throw new Error("timed out waiting for " + what);
    await new Promise(r => setTimeout(r, 25));
  }
}

const $ = (sel) => doc.querySelector(sel);
const click = (sel) => {
  const el = typeof sel === "string" ? $(sel) : sel;
  assert.ok(el, `element ${sel} exists`);
  el.dispatchEvent(new win.MouseEvent("click", { bubbles: true }));
};
const title = () => $("#panel-title").textContent;

async function backendColors() {
  return (await bridge.call("get_cube_state")).color_str;
}

async function waitIdle() {
  await new Promise(r => setTimeout(r, 50));
  await waitFor(() => win.rubik.idle && win.canStartAction(), "the cube to stop", 60000);
}

// Scan the cube reached by `moves` through the three steps of the panel.
async function scan(moves, { calibrate = false, swap = null } = {}) {
  click("#scan-btn");
  assert.equal(title(), "Scan: step 1");
  for (const idx of [0, 1]) {
    await bridge.call("test:photo", [moves, idx, swap]);
    click(doc.querySelectorAll(".photo-box")[idx]);
    click("#captureBtn");
    await waitFor(() => doc.querySelectorAll(".photo-box")[idx].style.backgroundImage.includes("data:image"), "photo " + idx);
  }
  assert.equal($("#step1Next").disabled, false);
  click("#step1Next");
  await waitFor(() => title() === "Adjust points: step 2" && $("#step2Next"), "step 2");
  await waitFor(() => bridge.calls.filter(c => c.method === "load_points").length >= 2, "points");
  await new Promise(r => setTimeout(r, 50));
  click("#step2Next");
  await waitFor(() => title() === "Paint points: step 3" && !$("#step2Next").disabled, "step 3");
  if (calibrate) click("#use-calibrate-btn");
  await finishScan();
}

// Press Next on step 3 and wait for "Scan complete" or an error box.
async function finishScan() {
  click("#step2Next");
  await waitFor(() => title() === "Scan complete" || ($("#scan-message")
    && $("#scan-message").classList.contains("scan-message-error") && !$("#step2Next").disabled), "the scan to end");
}

// Paint one sticker by hand, as the user does: pick a colour, click the dot.
function paint(idx, label, color) {
  click(`.color-btn[data-color="${color}"]`);
  const canvas = doc.querySelector(`.img-wrapper[data-index="${idx}"] canvas`);
  const saved = bridge.calls.filter(c => c.method === "save_points" && c.args[0] === idx).pop();
  // A canvas the size of the photo, so photo pixels are canvas pixels.
  canvas.width = saved.args[2];
  canvas.height = saved.args[3];
  const [x, y] = saved.args[1][label];
  canvas.dispatchEvent(new win.MouseEvent("click", { bubbles: true, clientX: x, clientY: y }));
}

// Loads index.html in jsdom with pywebview.api going to the bridge.
// With webgl: false the three.js renderer throws, as it does when WebGL is missing.
function openPage({ webgl = true } = {}) {
  const html = fs.readFileSync(path.join(TEMPLATES, "index.html"), "utf8");
  return new jsdom.JSDOM(html, {
    url: "http://app.local/index.html",
    runScripts: "dangerously",
    resources: new LocalLoader(),
    pretendToBeVisual: true,
    beforeParse(window) {
      window.HTMLCanvasElement.prototype.getContext = function (type) { return type === "2d" ? fake2dContext(this) : null; };
      window.alert = (m) => alerts.push(String(m));
      window.console.error = () => {};
      // three.js needs WebGL: keep its scene graph, replace only the renderer.
      let three;
      function FakeRenderer(opts) {
        if (!webgl) throw new Error("Error creating WebGL context.");
        this.domElement = (opts && opts.canvas) || window.document.createElement("canvas");
        this.shadowMap = {};
      }
      ["setSize", "setPixelRatio", "setClearColor", "render", "dispose"].forEach(m => { FakeRenderer.prototype[m] = () => {}; });
      Object.defineProperty(window, "THREE", {
        configurable: true,
        get() { if (three && three.WebGLRenderer !== FakeRenderer) three.WebGLRenderer = FakeRenderer; return three; },
        set(v) { three = v; },
      });
      const api = new Proxy({}, {
        get: (t, name) => (typeof name !== "string" || name === "then") ? undefined
          : (...args) => bridge.call(name, args),
      });
      window.pywebview = { api };
    },
  });
}

before(async () => {
  if (SKIP) return;
  bridge = new Bridge();
  alerts = [];
  dom = openPage();
  win = dom.window;
  doc = win.document;
  await waitFor(() => win.rubik && win.showScanView && win.doPattern && doc.readyState === "complete", "the page");
  await waitFor(() => bridge.calls.some(c => c.method === "set_move_duration"), "the settings start-up");
  await new Promise(r => setTimeout(r, 100));
  win.rubik.setMoveDuration(5);
});

after(() => {
  if (win) win.close();
  if (bridge) bridge.close();
});

test("the solved cube on screen matches the backend", { skip: SKIP }, async () => {
  assert.equal(win.rubik.colorString(), await backendColors());
  assert.equal(win.rubik.colorString(), await bridge.call("test:expected", [""]));
});

test("scan a solved cube and use it to calibrate", { skip: SKIP }, async () => {
  await scan("", { calibrate: true });
  assert.equal(title(), "Scan complete");
  assert.match($(".scan-complete-container p").textContent, /already solved/);
  const st = await bridge.call("get_status");
  assert.equal(st.calibration.calibrated, true);
  const saved = bridge.calls.filter(c => c.method === "save_points");
  assert.equal(saved.length, 2);
  assert.deepEqual(saved.map(c => [c.args[0], c.args[2], c.args[3]]), [[0, 1920, 1080], [1, 1920, 1080]]);
  assert.equal(Object.keys(saved[0].args[1]).length, 27);
});

test("scan a scrambled cube: the 3D view shows it and Solve solves it", { skip: SKIP }, async () => {
  const scramble = "R U F' D2 L B' U2 R'";
  await scan(scramble);
  assert.equal(title(), "Scan complete");
  const expected = await bridge.call("test:expected", [scramble]);
  assert.equal(await backendColors(), expected);
  assert.equal(win.rubik.colorString(), expected);
  assert.match($(".scan-complete-container p").textContent, /Solution found: \d+ moves/);

  const before = bridge.calls.length;
  click("#solve-btn");
  await waitFor(() => bridge.calls.length > before + 1, "the solve to start");
  await waitIdle();
  const solved = await bridge.call("test:expected", [""]);
  assert.equal(await backendColors(), solved);
  assert.equal(win.rubik.colorString(), solved);
  // U is done with the 7-move helper unless "use real U" is on.
  const sent = bridge.calls.slice(before).filter(c => c.method === "send_sequence").map(c => c.args[0]);
  assert.ok(sent.length > 0 && sent.every(m => !m.startsWith("U")), "no U move is sent to a robot without U motor");
});

test("an impossible scan is refused and changes nothing", { skip: SKIP }, async () => {
  const beforeColors = await backendColors();
  await scan("", { swap: ["U1", "F1"] });
  assert.equal(title(), "Paint points: step 3");
  assert.match($("#scan-message").textContent, /not a real cube/);
  assert.equal(await backendColors(), beforeColors);
  assert.equal(win.rubik.colorString(), beforeColors);
});

test("a wrong sticker gets a red ring, and fixing it by hand is accepted", { skip: SKIP }, async () => {
  // The camera sees U1 and F1 swapped, like a sticker misread under a shadow.
  await scan("", { swap: ["U1", "F1"] });
  const msg = $("#scan-message");
  assert.equal(title(), "Paint points: step 3");
  assert.ok(msg.classList.contains("scan-message-error"));
  assert.equal(msg.getAttribute("role"), "alert");
  assert.match(msg.textContent, /not a real cube/);
  assert.match(msg.textContent, /red ring/);
  assert.ok(msg.textContent.length < 200, msg.textContent);
  const res = bridge.calls.filter(c => c.method === "solve").pop().result;
  assert.ok(res.labels.includes("U1") && res.labels.includes("F1"), JSON.stringify(res.labels));
  assert.equal(rings(0), res.labels.filter(lb => "UFL".includes(lb[0])).length);

  // Centres are fixed: clicking one changes nothing.
  paint(0, "U5", "W");
  assert.match(msg.textContent, /centres are fixed/);
  paint(0, "U1", "B");
  paint(0, "F1", "Y");
  assert.equal(rings(0), res.labels.filter(lb => "UFL".includes(lb[0])).length - 2);
  await finishScan();
  assert.equal(title(), "Scan complete");
  assert.match($(".scan-complete-container p").textContent, /already solved/);
});

test("Scramble moves the cube and keeps screen and backend together", { skip: SKIP }, async () => {
  const before = bridge.calls.length;
  click("#scramble-btn");
  await waitFor(() => bridge.calls.slice(before).some(c => c.method === "send_sequence"), "the scramble to start");
  await waitIdle();
  const colors = await backendColors();
  assert.notEqual(colors, await bridge.call("test:expected", [""]));
  assert.equal(win.rubik.colorString(), colors);
});

test("a pattern is reached from any state", { skip: SKIP }, async () => {
  await win.doPattern(2);
  await waitIdle();
  const colors = await backendColors();
  assert.equal(win.rubik.colorString(), colors);
  await win.doPattern(0);
  await waitIdle();
  assert.equal(await backendColors(), await bridge.call("test:expected", [""]));
  assert.equal(win.rubik.colorString(), await backendColors());
});

test("buttons do nothing while the cube is moving", { skip: SKIP }, async () => {
  win.rubik.setMoveDuration(200);
  const run = win.rubik.sequence("R2 L2");
  await new Promise(r => setTimeout(r, 30));
  const before = bridge.calls.length;
  click("#scramble-btn");
  click("#solve-btn");
  await run;
  await waitIdle();
  assert.equal(bridge.calls.slice(before).filter(c => c.method === "scramble" || c.method === "solve").length, 0);
  win.rubik.setMoveDuration(5);
  assert.equal(win.rubik.colorString(), await backendColors());
});

test("settings: status, motor test without robot, custom moves and reset", { skip: SKIP }, async () => {
  click("#settings-btn");
  await waitFor(() => $("#test-motors-btn"), "the settings panel");
  await waitFor(() => /simulation|Simulat/i.test($("#status-arduino-text").textContent), "the robot status");

  alerts.length = 0;
  click("#test-motors-btn");
  await waitFor(() => alerts.length > 0, "the motor test answer");
  assert.match(alerts[0], /Connect the Arduino first/);
  assert.equal(win.appMode, "idle");

  click("#reset-btn");
  await waitFor(async () => (await backendColors()) === await bridge.call("test:expected", [""]), "the reset");
  assert.equal(win.rubik.colorString(), await backendColors());

  $("#custom-moves-input").value = "R F2 X";
  click("#custom-moves-apply");
  await waitIdle();
  assert.match($("#sequence-summary").textContent, /Invalid move/);

  $("#custom-moves-input").value = "R F2 D'";
  click("#custom-moves-apply");
  await waitFor(() => bridge.calls.some(c => c.method === "send_sequence" && c.args[0] === "D'"), "the custom moves");
  await waitIdle();
  assert.equal(await backendColors(), await bridge.call("test:expected", ["R F2 D'"]));
  assert.equal(win.rubik.colorString(), await backendColors());
});

test("the pattern slideshow runs patterns and stops on request", { skip: SKIP }, async () => {
  win.galleryMs = 10;
  click("#patterns-btn");
  await waitFor(() => doc.getElementById("pattern-18"), "the patterns panel");
  click(doc.getElementById("pattern-18"));
  await waitFor(() => win.appMode === "gallery", "the slideshow");
  const before = bridge.calls.length;
  await waitFor(() => bridge.calls.slice(before).filter(c => c.method === "pattern_moves").length >= 2, "two patterns", 30000);
  // other buttons are ignored while the slideshow runs
  const n = bridge.calls.length;
  click("#scramble-btn");
  await new Promise(r => setTimeout(r, 50));
  assert.equal(bridge.calls.slice(n).filter(c => c.method === "scramble").length, 0);
  win.dispatchEvent(new win.KeyboardEvent("keydown", { key: "Escape" }));
  await waitFor(() => win.appMode === "idle", "the slideshow to stop", 30000);
  await waitIdle();
  assert.equal(await backendColors(), await bridge.call("test:expected", [""]));
  assert.equal(win.rubik.colorString(), await backendColors());
});

test("without WebGL the page says so and only Settings can be used", { skip: SKIP }, async () => {
  const page = openPage({ webgl: false });
  try {
    const w = page.window;
    await waitFor(() => w.document.readyState === "complete" && w.document.getElementById("webgl-error"), "the WebGL message");
    assert.match(w.document.getElementById("webgl-error").textContent, /WebGL is not available/);
    assert.equal(w.rubik, null);
    assert.equal(w.canStartAction(), false);
    for (const id of ["solve-btn", "scramble-btn", "patterns-btn", "scan-btn"]) {
      assert.equal(w.document.getElementById(id).disabled, true, id);
    }
    assert.equal(w.document.getElementById("settings-btn").disabled, false);
  } finally {
    page.window.close();
  }
});
