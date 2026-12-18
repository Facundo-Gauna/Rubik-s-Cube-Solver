/*
app-state.js: small shared state for the page modules
=====================================================

- `window.whenApiReady()` resolves once pywebview has injected
  `window.pywebview.api` (the "pywebviewready" event), so modules can call
  the backend at start-up without racing it.
- `window.appMode` says what the app is doing besides single sequences:
  "idle", "gallery" (the pattern slideshow drives the cube) or "testing"
  (motor test). `window.canStartAction()` is true when nothing is running
  and the 3D cube exists, so two features never move the cube at the same time.

Copyright (c) 2025 Facundo Gauna & Ulises Carnevale. MIT License.
*/

(function () {
  "use strict";

  const MODES = Object.freeze({ IDLE: "idle", GALLERY: "gallery", TESTING: "testing" });
  window.AppModes = MODES;
  window.appMode = MODES.IDLE;

  let readyPromise = null;
  window.whenApiReady = function () {
    if (readyPromise) return readyPromise;
    readyPromise = new Promise(resolve => {
      if (window.pywebview && window.pywebview.api) return resolve(window.pywebview.api);
      window.addEventListener("pywebviewready", () => resolve(window.pywebview.api), { once: true });
    });
    return readyPromise;
  };

  window.canStartAction = function () {
    // No 3D view (WebGL missing) means no cube to move.
    const r = window.rubik;
    return window.appMode === MODES.IDLE && !!r && r.idle;
  };
})();
