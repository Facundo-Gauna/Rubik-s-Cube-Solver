/*
settings.js — UI settings panel and local persistence
====================================================

This module builds and manages the "Settings" panel of the web UI
and exposes a small public API used by other modules.

Responsibilities
- Render the Settings panel HTML and wire its event handlers.
- Persist user preferences to localStorage (resolution, velocity, theme, etc.).
- Provide small helper functions used by the UI (theme toggle, status dots).
- Interact with the Python backend via `window.pywebview.api` for actions
  such as changing camera resolution, setting move duration, connecting the
  Arduino or requesting shutdown.
- Expose simple status updaters for other modules to call: `setArduinoStatus`
  and `setCalibratedStatus`.

Public API (attached to window)
- window.showSettingsView()        -> Build and show settings panel (main entry)
- window.setArduinoStatus(status)  -> Update the robot indicator (status from get_status)
- window.setCalibratedStatus(cal)  -> Update the colour calibration indicator
- window.refreshStatus()           -> Ask the backend for its status and update both

At start-up (once pywebview is ready) the saved resolution, move duration and
U setting are applied, so they work without opening this panel, and the
status bar is refreshed every few seconds.

Design notes / behaviour
- Settings are stored under localStorage key "rubik_app_settings" as JSON.
- Sliders use a debounced backend update strategy to avoid spamming the API.
- The module is resilient: it checks DOM nodes before binding and tries to
  avoid adding duplicate listeners by storing temporary handler references.
- Accessibility: resolution buttons and the panel container include basic
  ARIA attributes; the theme button is updated with `aria-pressed`.

Usage
- The file attaches a DOMContentLoaded handler which binds the settings button
  to `showSettingsView()` and wires the theme toggle in the top bar.

------------------------------------------------------------------

Copyright (c) 2025 Facundo Gauna & Ulises Carnevale. MIT License.
*/

(() => {
  "use strict";

  // Local storage key and default values for the settings panel.
  // Keep defaults in JS to allow the UI to function without backend state.
  const STORE_KEY = "rubik_app_settings";
  const DEFAULTS = {
    resolution: "1920x1080",
    durationMs: 400,
    galleryDisplayMs: 45000,
    theme: "dark",
    useRealU: false
  };
  // Same limits as config.py (MIN/MAX_MOVE_DURATION_MS).
  const MIN_DURATION_MS = 100;
  const MAX_DURATION_MS = 5000;
  const STATUS_POLL_MS = 3000;
  const REPOSITORY = "https://github.com/Facundo-Gauna/Rubik-s-Cube-Solver";

  // Supported streaming/base resolutions presented in the UI.
  const RESOLUTIONS = ["1920x1080", "1280x720", "960x540"];
  const DEBOUNCE_DELAY_MS = 400; // debounce for sending duration updates

  /* ---------------------- Utilities ---------------------- */
  // Small DOM helpers used throughout the module.
  const q = (sel, root = document) => root.querySelector(sel);
  const qa = (sel, root = document) => Array.from((root || document).querySelectorAll(sel));
  const on = (el, ev, fn, opts) => el && el.addEventListener(ev, fn, opts);

  // Debounce with clear method (used for coalescing backend calls)
  function debounce(fn, wait) {
    let t = null;
    const wrapper = (...args) => {
      clearTimeout(t);
      t = setTimeout(() => fn(...args), wait);
    };
    wrapper.clear = () => { clearTimeout(t); t = null; };
    return wrapper;
  }

  /* ---------------------- Storage helpers ---------------------- */
  // readSettings / writeSettings: tiny wrappers around localStorage with
  // defensive JSON parsing to avoid throwing on corrupt data.
  function readSettings() {
    try {
      return JSON.parse(localStorage.getItem(STORE_KEY) || "{}");
    } catch (e) {
      console.warn("readSettings parse error:", e);
      return {};
    }
  }
  function writeSettings(obj) {
    try {
      localStorage.setItem(STORE_KEY, JSON.stringify(obj || {}));
    } catch (e) {
      console.warn("writeSettings error:", e);
    }
  }

  // Convenience getters/setters that fall back to DEFAULTS when keys don't exist.
  function getSetting(key) {
    const s = readSettings();
    return (s && s[key] !== undefined) ? s[key] : DEFAULTS[key];
  }
  function setSetting(key, val) {
    const s = readSettings();
    s[key] = val;
    writeSettings(s);
  }

  /* ---------------------- Panel elements ---------------------- */
  // Cached references to the central panel title/content nodes. The UI may
  // call showSettingsView() before the application fully initializes, so
  // findPanelElements is defensive.
  let panelTitleEl = null;
  let panelContentEl = null;
  function findPanelElements() {
    panelTitleEl = document.getElementById("panel-title") || document.querySelector(".panel-title");
    panelContentEl = document.getElementById("panel-content") || document.querySelector(".panel-content");
    return !!(panelTitleEl && panelContentEl);
  }

  /* ---------------------- Status Updaters (public) ---------------------- */
  const GOOD = "rgba(22, 210, 41, 0.49)";
  const BAD = "rgba(210, 22, 22, 0.49)";
  const WARN = "rgba(230, 170, 20, 0.6)";

  function setDot(dotId, textId, color, text) {
    const dot = document.getElementById(dotId);
    const label = document.getElementById(textId);
    if (dot) dot.style.backgroundColor = color;
    if (label) label.textContent = text;
  }

  // `status` is the "arduino" object of get_status(), or a boolean.
  function setArduinoStatus(status, connecting = false) {
    if (typeof status === "boolean") status = { connected: status };
    status = status || {};
    if (connecting) return setDot("status-arduino-dot", "status-arduino-text", WARN, "Connecting to Arduino...");
    if (!status.connected) return setDot("status-arduino-dot", "status-arduino-text", BAD, "Arduino not connected (simulation)");
    if (status.firmware === "v2") return setDot("status-arduino-dot", "status-arduino-text", GOOD, "Arduino connected");
    setDot("status-arduino-dot", "status-arduino-text", WARN, "Arduino connected (old firmware: update it)");
  }

  // `cal` is the "calibration" object of get_status(), or a boolean.
  function setCalibratedStatus(cal) {
    if (typeof cal === "boolean") cal = { calibrated: cal };
    cal = cal || {};
    if (!cal.calibrated) return setDot("status-calibrated-dot", "status-calibrated-text", BAD, "Colors not calibrated");
    if (cal.needs_recalibration) return setDot("status-calibrated-dot", "status-calibrated-text", WARN, "Calibrate colors again");
    setDot("status-calibrated-dot", "status-calibrated-text", GOOD, "Colors calibrated");
  }

  async function refreshStatus() {
    try {
      const api = await window.whenApiReady();
      const st = await api.get_status();
      if (!st || !st.ok) return null;
      setArduinoStatus(st.arduino, st.connecting);
      setCalibratedStatus(st.calibration);
      return st;
    } catch (e) {
      console.warn("get_status failed:", e);
      return null;
    }
  }

  /* ---------------------- Theme helpers ---------------------- */
  // Toggle dark/light mode and persist preference.
  function applyTheme(theme) {
    const t = (theme === "light") ? "light" : "dark";
    if (t === "light") {
      document.body.classList.add("light-mode");
      document.body.classList.remove("dark-mode");
    } else {
      document.body.classList.add("dark-mode");
      document.body.classList.remove("light-mode");
    }
    setSetting("theme", t);
    const themeBtn = document.getElementById("theme-toggle-btn");
    if (themeBtn) {
      themeBtn.setAttribute("aria-pressed", t === "light" ? "true" : "false");
      themeBtn.classList.toggle("theme-light", t === "light");
    }
  }

  // Apply initial theme on module load (defensive wrapper).
  (function _applyInitialTheme() {
    try {
      const saved = getSetting("theme");
      applyTheme(saved || DEFAULTS.theme);
    } catch (e) {
      console.warn("applyInitialTheme error:", e);
    }
  })();

  /* ---------------------- HTML builder ---------------------- */
  // Build the inner HTML for the settings panel. Kept as a template string
  // so it is easy to insert by showSettingsView(). Buttons have ARIA hints.
  function buildSettingsHtml() {
    const resButtonsHtml = RESOLUTIONS.map(r => `<button type="button" class="res-btn" data-res="${r}" aria-pressed="false">${r}</button>`).join("");

     return `
      <div class="settings-panel compact-wrap" id="settings-root" role="region" aria-label="Settings panel">
        <div class="settings-grid">
          <div class="full">
            <button id="reset-btn" class="main-btn btn-compact" type="button">Reset cube</button>
          </div>

          <div><button id="arduino-btn" class="main-btn btn-compact" type="button">Connect Arduino</button></div>
          <div><button id="cam-btn" class="main-btn btn-compact" type="button">Switch Camera</button></div>

          <div class="full">
            <div class="res-buttons" role="group" aria-label="Resolutions">
              ${resButtonsHtml}
            </div>
          </div>

          <div class="full">
            <div class="vel-row">
              <button id="vel-minus" class="vel-small" type="button" aria-label="Decrease velocity">-</button>
              <div class="vel-pill">
                <input id="vel-slider" type="range" min="100" max="2000" step="10" />
                <div class="vel-center">
                  <div class="vel-name">Rotation Velocity</div>
                  <div class="vel-value" id="vel-value">--</div>
                </div>
              </div>
              <button id="vel-plus" class="vel-small vel-blue" type="button" aria-label="Increase velocity">+</button>
            </div>
          </div>

          <div class="full">
            <div class="vel-row">
              <div style="width:100%;">
                <div class="vel-pill gallery-pill">
                  <input id="gallery-slider" type="range" min="1000" max="120000" step="500" />
                  <div class="vel-center">
                    <div class="vel-name">Gallery time</div>
                    <div class="vel-value" id="gallery-value">--</div>
                  </div>
                </div>
              </div>
            </div>
          </div>

          <div class="full">
            <div class="custom-moves-panel">
              <input id="custom-moves-input" type="text" placeholder="Sequence of Moves (e.g. U F2 R')" aria-label="Custom moves string" />
              <div style="display:flex; gap:8px;">
                <button id="custom-moves-apply" class="main-btn btn-compact" type="button">Apply</button>
                <button id="custom-moves-cancel" class="main-btn btn-compact" type="button">Clear</button>
              </div>
            </div>
          </div>

          <button id="test-motors-btn" class="main-btn btn-compact" type="button">Test Motors</button>
          <button id="u-presence-btn" class="main-btn btn-compact" type="button" aria-pressed="false">U: ?</button>

          <div class="full sanjo-grow">
            <div class="sanjo-image" role="img" aria-label="San Jose logo">
              <img src="patterns/sanjo.png" alt="San Jose logo" />
            </div>
          </div>

          <div class="full settings-footer">
            <div class="footer-buttons" role="group" aria-label="Footer actions">
              <button id="info-btn" class="main-btn info-btn btn-compact" type="button">Info / GitHub</button>
              <button id="exit-btn" class="main-btn exit-btn btn-compact" type="button">Exit</button>
            </div>
          </div>

        </div>
      </div>
    `;
  }

  /* ---------------------- Backend settings ---------------------- */
  function clampDuration(ms) {
    const n = Math.round(Number(ms));
    if (!Number.isFinite(n)) return DEFAULTS.durationMs;
    return Math.min(MAX_DURATION_MS, Math.max(MIN_DURATION_MS, n));
  }

  // The animation and the robot use the same duration per quarter turn.
  async function sendDuration(ms) {
    const value = clampDuration(ms);
    // rubik is null when the 3D view could not start (no WebGL).
    if (window.rubik) {
      try { window.rubik.setMoveDuration(value); } catch (e) { console.warn("rubik.setMoveDuration error:", e); }
    }
    try {
      const api = await window.whenApiReady();
      const res = await api.set_move_duration(value);
      if (res && !res.ok) console.warn("set_move_duration:", res.error);
    } catch (e) {
      console.warn("set_move_duration failed:", e);
    }
  }
  const sendDurationDebounced = debounce(sendDuration, DEBOUNCE_DELAY_MS);

  async function applyResolution(resText) {
    const [w, h] = String(resText || DEFAULTS.resolution).split("x").map(Number);
    try {
      const api = await window.whenApiReady();
      const res = await api.set_camera_resolution(w, h);
      if (!res || !res.ok) {
        console.warn("set_camera_resolution:", res && res.error);
        return;
      }
      if (!res.exact) console.warn(`The camera gives ${res.resolution.join("x")} instead of ${w}x${h}`);
      if (window.setBaseResolution) await window.setBaseResolution(res.resolution[0], res.resolution[1]);
    } catch (e) {
      console.warn("Resolution change error:", e);
    }
  }

  /* ---------------------- Main: showSettingsView (builds HTML + wires handlers) ---------------------- */
  function showSettingsView() {
    // Stop preview loop (if running in other modules) so camera connection isn't
    // double-used while settings are open.
    if (window.stopPreviewLoopCam) window.stopPreviewLoopCam();

    if (!findPanelElements()) {
      console.error("settings: missing panel-title or panel-content elements");
      return;
    }

    panelTitleEl.textContent = "Settings";
    panelContentEl.innerHTML = buildSettingsHtml();

    // Keep layout consistent while settings is open
    panelContentEl.classList.add("settings-open");

    // Cache newly created elements we will wire handlers for
    const resetBtn = q("#reset-btn", panelContentEl);
    const arduinoBtn = q("#arduino-btn", panelContentEl);
    const camBtn = q("#cam-btn", panelContentEl);
    const testBtn = q("#test-motors-btn", panelContentEl);
    const uBtn = q("#u-presence-btn", panelContentEl);
    const resBtns = qa(".res-btn", panelContentEl);
    const velSlider = q("#vel-slider", panelContentEl);
    const velValueEl = q("#vel-value", panelContentEl);
    const velMinus = q("#vel-minus", panelContentEl);
    const velPlus = q("#vel-plus", panelContentEl);
    const infoBtn = q("#info-btn", panelContentEl);
    const exitBtn = q("#exit-btn", panelContentEl);
    const customInput = q("#custom-moves-input", panelContentEl);
    const customApply = q("#custom-moves-apply", panelContentEl);
    const customCancel = q("#custom-moves-cancel", panelContentEl);
    const gallerySlider = q("#gallery-slider", panelContentEl);
    const galleryValueEl = q("#gallery-value", panelContentEl);

    // -------- init resolution UI --------
    const selectedRes = getSetting("resolution") || DEFAULTS.resolution;
    resBtns.forEach(b => b.classList.toggle("selected", b.dataset.res === selectedRes));
    const resContainer = q(".res-buttons", panelContentEl);
    if (resContainer) {
      // Click handler changes the stored value and asks backend to change
      // the camera resolution. If succeeded we update the local base resolution
      resContainer.addEventListener("click", async (ev) => {
        const btn = ev.target.closest(".res-btn");
        if (!btn) return;
        resBtns.forEach(x => x.classList.remove("selected"));
        btn.classList.add("selected");
        setSetting("resolution", btn.dataset.res);
        await applyResolution(btn.dataset.res);
      });
    }

    // -------- velocity slider (rotation duration) --------
    // Duration is stored in ms. We reflect the saved value in the slider and
    // propagate changes to both the front-end Rubik controller and the
    // backend via a debounced call to avoid spamming the API.
    let dur = clampDuration(getSetting("durationMs"));
    if (velSlider) {
      velSlider.min = String(MIN_DURATION_MS);
      velSlider.max = "2000";
      velSlider.value = dur;
    }
    if (velValueEl) velValueEl.textContent = `${dur} ms`;

    function setDuration(ms) {
      dur = clampDuration(ms);
      if (velSlider) velSlider.value = dur;
      if (velValueEl) velValueEl.textContent = `${dur} ms`;
      setSetting("durationMs", dur);
      sendDurationDebounced(dur);
    }

    if (velSlider) {
      // while dragging only the label changes; the value is sent when released
      on(velSlider, "input", (e) => { if (velValueEl) velValueEl.textContent = `${e.target.value} ms`; });
      on(velSlider, "change", (e) => setDuration(Number(e.target.value)));
    }
    if (velMinus) on(velMinus, "click", () => setDuration(dur - 50));
    if (velPlus) on(velPlus, "click", () => setDuration(dur + 50));

    // -------- gallery slider (pattern gallery timing) --------
    window.galleryMs =  Number(getSetting("galleryDisplayMs") || DEFAULTS.galleryDisplayMs);

    if (gallerySlider) gallerySlider.value = String(window.galleryMs);
    if (galleryValueEl) galleryValueEl.textContent = formatMsReadable(window.galleryMs);

    const saveGallerySettingDebounced = debounce((v) => setSetting("galleryDisplayMs", v), 250);

    function setGalleryMs(ms) {
      const v = Math.min(120000, Math.max(100, Math.round(Number(ms))));
      window.galleryMs = v;
    
      if (gallerySlider) gallerySlider.value = String(v);
      if (galleryValueEl) galleryValueEl.textContent = formatMsReadable(v);
    
      saveGallerySettingDebounced(v);
    }

    if (gallerySlider) {
      on(gallerySlider, "input", (e) => {
        const ms = Number(e.target.value);
        if (galleryValueEl) galleryValueEl.textContent = formatMsReadable(ms);
        setGalleryMs(ms);
      });
    
      on(gallerySlider, "change", (e) => setGalleryMs(Number(e.target.value)));
      on(gallerySlider, "mouseup", () => setGalleryMs(Number(gallerySlider.value)));
      on(gallerySlider, "touchend", () => setGalleryMs(Number(gallerySlider.value)));
    }

    function formatMsReadable(ms) {
      if (ms >= 60000) return (ms / 60000).toFixed(2) + " min";
      if (ms >= 1000) return (ms / 1000).toFixed(1) + " s";
      return ms + " ms";
    }

    // -------- reset button (reset cube state) --------
    if (resetBtn) {
      on(resetBtn, "click", async () => {
        try {
          if (!window.canStartAction()) return;
          await rubik.resetCube();
        } catch (e) {
          console.error("Reset error:", e);
          alert("Error resetting the cube: " + e);
        }
      });
    }

    // -------- arduino connect --------
    if (arduinoBtn) {
      on(arduinoBtn, "click", async () => {
        if (!window.canStartAction()) return;
        arduinoBtn.disabled = true;
        arduinoBtn.textContent = "Connecting...";
        setArduinoStatus(null, true);
        try {
          const res = await window.pywebview.api.connect_arduino();
          arduinoBtn.textContent = res && res.ok ? "Arduino connected" : "Not found";
          if (res && res.ok) await sendDuration(getSetting("durationMs"));
        } catch (e) {
          console.error("connect_arduino error:", e);
          arduinoBtn.textContent = "Not found";
        } finally {
          await refreshStatus();
          arduinoBtn.disabled = false;
          setTimeout(() => { arduinoBtn.textContent = "Connect Arduino"; }, 1500);
        }
      });
    }

    // -------- camera switch --------
    if (camBtn) {
      on(camBtn, "click", async () => {
        camBtn.disabled = true;
        try {
          const res = await window.pywebview.api.switch_camera();
          camBtn.textContent = res && res.ok ? `Camera ${res.index}` : "No camera found";
          if (res && res.ok) await applyResolution(getSetting("resolution"));
        } catch (e) {
          console.error("switch_camera error:", e);
          camBtn.textContent = "Switch failed";
        } finally {
          camBtn.disabled = false;
          setTimeout(() => { camBtn.textContent = "Switch Camera"; }, 1500);
        }
      });
    }

    // -------- test motors --------
    if (testBtn) {
      on(testBtn, "click", async () => {
        if (!window.canStartAction()) return;
        window.appMode = window.AppModes.TESTING;
        testBtn.disabled = true;
        testBtn.textContent = "Testing...";
        try {
          const res = await window.pywebview.api.test_motors();
          if (res && res.ok) alert("Motor test finished. Each motor turned once and back.");
          else if (res && res.simulated) alert("Connect the Arduino first.");
          else alert("Motor test failed: " + ((res && res.error) || "unknown error") + ". Check the connections.");
        } catch (e) {
          alert("Motor test failed: " + e);
        } finally {
          window.appMode = window.AppModes.IDLE;
          testBtn.disabled = false;
          testBtn.textContent = "Test Motors";
        }
      });
    }

    // -------- U move display (local preference) --------
    // OFF (default): the 3D cube shows each U as the 13 moves the robot really
    // makes, because the robot has no U motor. ON: U is shown as one turn.
    // The robot does the same thing in both cases.
    if (uBtn) {
      function updateUToggleUI() {
        uBtn.setAttribute("aria-pressed", window.UsageU ? "true" : "false");
        if (window.UsageU) {
          uBtn.textContent = "U: ON ✓";
          uBtn.style.background = "#4caf50";
        } else {
          uBtn.textContent = "U: OFF ✕";
          uBtn.style.background = "#d72828ff";
        }
      }

      // initialize UI
      updateUToggleUI();

      // toggle handler (pure local preference change)
      on(uBtn, "click", (ev) => {
        try {
          if (!rubik.idle) return;
          window.UsageU = !window.UsageU;
          setSetting("useRealU", window.UsageU);
          updateUToggleUI();
        } catch (e) {
          console.warn("u-toggle click handler error:", e);
        }
      });
    }

    // -------- info / github -> open repository in a new tab/window --------
    if (infoBtn) on(infoBtn, "click", () => { try { window.open(REPOSITORY, "_blank"); } catch (e) { location.href = REPOSITORY; } });

    // -------- exit -> request Python backend to shutdown application --------
    if (exitBtn) on(exitBtn, "click", async () => {
      try {
        if (panelContentEl) panelContentEl.classList.remove("settings-open");
        await window.pywebview.api.shutdown();
      } catch (e) {
        console.warn("shutdown error:", e);
      }
    });

    // -------- custom Moves input handling (text box & apply/cancel) --------
    if (customInput) {
      on(customInput, "focus", () => { rubik.turnKeys(false); panelContentEl.classList.add("typing-moves"); });
      on(customInput, "blur", () => { setTimeout(() => rubik.turnKeys(true), 40); panelContentEl.classList.remove("typing-moves"); });
      on(customInput, "keydown", (ev) => {
        ev.stopPropagation();
        if (ev.key === "Enter") { ev.preventDefault(); if (window.canStartAction()) rubik.customMoves(customInput.value || ""); }
        else if (ev.key === "Escape") { ev.preventDefault(); customInput.blur(); }
      });
    }
    if (customCancel) on(customCancel, "click", () => { if (customInput) { customInput.value = ""; customInput.focus(); } });
    if (customApply) on(customApply, "click", async () => {
      if (!window.canStartAction()) return;
      await rubik.customMoves(customInput ? customInput.value || "" : "");
    });
  }

  /* ---------------------- Theme toggle button binding ---------------------- */
  function bindThemeToggleButton() {
    const themeBtn = document.getElementById("theme-toggle-btn");
    if (!themeBtn) return;
    const current = getSetting("theme") || DEFAULTS.theme;
    themeBtn.setAttribute("aria-pressed", current === "light" ? "true" : "false");
    themeBtn.classList.toggle("theme-light", current === "light");
    themeBtn.addEventListener("click", () => {
      const now = getSetting("theme") || DEFAULTS.theme;
      const next = now === "light" ? "dark" : "light";
      applyTheme(next);
    });
  }

  // Bind the main settings button once the DOM is ready.
  document.addEventListener("DOMContentLoaded", () => {
    const trigger = document.getElementById("settings-btn");
    if (trigger && !trigger._settingsBound) {
      trigger.addEventListener("click", showSettingsView);
      trigger._settingsBound = true;
    }
    bindThemeToggleButton();
  });

  /* ---------------------- Expose public API ---------------------- */
  window.showSettingsView = showSettingsView;
  window.setCalibratedStatus = setCalibratedStatus;
  window.setArduinoStatus = setArduinoStatus;
  window.refreshStatus = refreshStatus;

  // Saved preferences apply from the start, without opening the panel.
  window.UsageU = Boolean(getSetting("useRealU"));
  window.galleryMs = Number(getSetting("galleryDisplayMs") || DEFAULTS.galleryDisplayMs);
  setArduinoStatus(null, true);
  setCalibratedStatus(false);

  window.whenApiReady().then(async () => {
    await applyResolution(getSetting("resolution"));
    await sendDuration(getSetting("durationMs"));
    await refreshStatus();
    setInterval(refreshStatus, STATUS_POLL_MS);
  });

})();
