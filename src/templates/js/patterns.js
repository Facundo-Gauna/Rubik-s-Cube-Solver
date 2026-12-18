/*
patterns.js: pattern gallery and slideshow ("vidriera")
=======================================================

Shows the pattern thumbnails. Clicking one makes the robot build that
pattern; the last thumbnail starts or stops the slideshow, which shows every
pattern in turn until it is stopped (button again or Esc) and then solves the
cube.

How a pattern is reached
- Each entry of `patterns` is the move sequence that builds the pattern from
  a solved cube.
- The backend computes the moves from the cube's *current* state to that
  pattern (`pattern_moves`, Kociemba two-phase), so it works from any state:
  after a scramble, after a scan or after another pattern. Earlier versions
  kept a hand-written "inverse" of every pattern and assumed the cube was in
  the last pattern shown, which broke as soon as anything else moved it.
- Pattern 0 is the solved cube.

Copyright (c) 2025 Facundo Gauna & Ulises Carnevale. MIT License.
*/

(function () {
  "use strict";

  const patterns = [
    "", // 0: solved cube
    "F2 B2 U2 D2 R2 L2",
    "R' L' U2 F2 D2 F2 R L B2 U2 B2 U2",
    "U B D' F2 D B' U' R2 D F2 D' R2 D F2 D' R2",
    "L' B' D U R U' R' D2 R2 D L D' L' R' F U",
    "U2 R2 L2 U2 R2 L2",
    "U D R L' F' B U D' R2 U R2 L2 D2 F2 B2 D",
    "F U F R L2 B D' R D2 L D' B R2 L F U F",
    "R2 L' D F2 R' D' R' L U' D R D B2 R' U D2",
    "F L F U' R U F2 L2 U' L' B D' B' L2 U",
    "U D' R L' F B' U D'",
    "F R' U L F' L' F U' R U L' U' L F'",
    "F D F' D2 L' B' U L D R U L' F' U L U2",
    "F L' D F' U' B U F U' F R' F2 L U' R' D2",
    "R2 F2 L2 R2 F2 L2",
    "L2 F2 D' L2 B2 D' U' R2 B2 U' L' B2 L D L B' D L' U",
    "F2 D2 F' L2 D2 U2 R2 B' U2 F2",
    "F B' U F U F U L B L2 B' U F' L U L' B",
  ];
  const GALLERY_INDEX = patterns.length; // the last thumbnail starts/stops the slideshow

  let selectedImg = null;
  let galleryStopRequested = false;
  let galleryWake = null; // resolves the slideshow's current wait early

  function markThumbnail(img, active) {
    if (!img) return;
    img.classList.toggle("pattern-active", !!active);
    if (active) {
      img.setAttribute("aria-pressed", "true");
      img.style.borderColor = "#FFD700";
      img.style.boxShadow = "0 6px 18px rgba(255,215,0,0.6)";
      img.style.transform = "scale(1.08)";
    } else {
      img.removeAttribute("aria-pressed");
      img.style.borderColor = "#ccc";
      img.style.boxShadow = "0 2px 6px rgba(0,0,0,0.15)";
      img.style.transform = "scale(1)";
    }
  }

  function selectThumbnail(id) {
    if (selectedImg) markThumbnail(selectedImg, false);
    selectedImg = document.getElementById(`pattern-${id}`);
    markThumbnail(selectedImg, true);
  }

  // Build pattern `id` from whatever state the cube is in. Returns true on success.
  async function doPattern(id) {
    const res = await window.pywebview.api.pattern_moves(patterns[id]);
    if (!res || !res.ok) {
      alert("Cannot build this pattern: " + ((res && res.error) || "unknown error"));
      return false;
    }
    const ok = await rubik.sequence(res.moves);
    if (ok) selectThumbnail(id);
    return ok;
  }

  function showPatternsView() {
    if (window.stopPreviewLoopCam) window.stopPreviewLoopCam();

    const panelTitle = document.getElementById("panel-title");
    const panelContent = document.getElementById("panel-content");
    if (!panelTitle || !panelContent) return console.warn("panel-title/panel-content are null");

    panelTitle.textContent = "Patterns";
    panelContent.innerHTML = `<div class="patterns-container" role="list"></div>`;
    const container = panelContent.querySelector(".patterns-container");
    panelContent.style.overflowY = "auto";
    selectedImg = null;

    for (let i = 0; i <= GALLERY_INDEX; i++) {
      const img = document.createElement("img");
      img.className = "pattern pattern-img";
      img.src = `patterns/pattern${i}.svg`;
      img.alt = i === GALLERY_INDEX ? "Start or stop the slideshow" : `Pattern ${i}`;
      img.id = `pattern-${i}`;
      img.loading = "lazy";
      img.setAttribute("role", "listitem");
      img.style.outline = "none";
      if (i === GALLERY_INDEX) img.title = "Start / stop the slideshow (Esc stops it too)";

      img.addEventListener("mouseenter", () => {
        if (selectedImg !== img) {
          img.style.transform = "scale(1.03)";
          img.style.boxShadow = "0 8px 18px rgba(0,0,0,0.12)";
        }
      });
      img.addEventListener("mouseleave", () => {
        if (selectedImg !== img) {
          img.style.transform = "scale(1)";
          img.style.boxShadow = "0 2px 6px rgba(0,0,0,0.15)";
        }
      });

      img.addEventListener("click", async () => {
        if (i === GALLERY_INDEX) {
          if (window.appMode === window.AppModes.GALLERY) stopGallery();
          else await startGallery();
          return;
        }
        if (!window.canStartAction()) return;
        await doPattern(i);
      });

      container.appendChild(img);
    }
    if (window.appMode === window.AppModes.GALLERY) markThumbnail(document.getElementById(`pattern-${GALLERY_INDEX}`), true);
  }

  function interruptibleSleep(ms) {
    return new Promise(resolve => {
      const t = setTimeout(resolve, ms);
      galleryWake = () => { clearTimeout(t); resolve(); };
    });
  }

  function onGalleryKey(ev) {
    if (ev.key === "Escape") stopGallery();
  }

  async function startGallery() {
    if (!window.canStartAction()) return;
    window.appMode = window.AppModes.GALLERY;
    galleryStopRequested = false;
    window.addEventListener("keydown", onGalleryKey);
    markThumbnail(document.getElementById(`pattern-${GALLERY_INDEX}`), true);
    try {
      while (!galleryStopRequested) {
        for (let i = 1; i < patterns.length && !galleryStopRequested; i++) {
          if (!(await doPattern(i))) { galleryStopRequested = true; break; }
          await interruptibleSleep(window.galleryMs || 3000);
        }
      }
      // leave the cube solved
      await doPattern(0);
    } finally {
      window.removeEventListener("keydown", onGalleryKey);
      galleryWake = null;
      window.appMode = window.AppModes.IDLE;
      markThumbnail(document.getElementById(`pattern-${GALLERY_INDEX}`), false);
    }
  }

  // The running pattern finishes first; then the cube is solved.
  function stopGallery() {
    galleryStopRequested = true;
    if (galleryWake) galleryWake();
  }

  window.showPatternsView = showPatternsView;
  window.doPattern = doPattern;
  window.startVidriera = startGallery;
  window.stopVidriera = stopGallery;

  document.addEventListener("DOMContentLoaded", () => {
    const btn = document.getElementById("patterns-btn");
    if (btn) btn.addEventListener("click", showPatternsView);
  });
})();
