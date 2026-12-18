"""Open the real page in the app's window and check that no button is hidden.

Used by tests/test_layout.py, one process per window size. It starts the
page with pywebview and Qt, like ``src/main.py`` does on Linux, with a fake
camera and no robot, and goes through the main screen and the three scanner
steps (also with an error message on screen). At every step:

* the bottom bar and the scanner's footer (colour buttons, message, Next)
  must be fully visible without scrolling;
* every other button is scrolled into view the way a user would (up or down
  in a box that scrolls, never sideways).

"Visible" means that its middle and a point near each of its edges are the
button itself: not cut by the window, not covered by a message or another
element.

Usage::

    python tests/layout_check.py --width 1280 --height 800 [--fullscreen] [--theme light|dark]
                                 [--shots DIR]

Prints one line ``RESULT {...}`` with the problems found (an empty list when
all is well). ``--shots`` saves a picture of the screen at each step with
ImageMagick's ``import`` (only for looking at it; the test does not need it).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

# Software rendering, so WebGL works on a virtual screen too.
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS",
                      "--use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader "
                      "--ignore-gpu-blocklist --disable-gpu-compositing")
os.environ.setdefault("QTWEBENGINE_DISABLE_SANDBOX", "1")
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")

import numpy as np  # noqa: E402
import webview  # noqa: E402

import api as api_mod  # noqa: E402
import cube_model as cm  # noqa: E402
from api import API, CameraController  # noqa: E402
from config import FACE_TO_COLOR, POLYGON_POSITIONS_PATH_1, POLYGON_POSITIONS_PATH_2  # noqa: E402
from control import ArduinoConnector, MotorController  # noqa: E402
from cube_solver import mapping_from_colorstr  # noqa: E402
from detector import ColorDetector  # noqa: E402
from synthetic import render, repo_positions  # noqa: E402

RES = (1280, 720)

# Every button and control the user presses, by step.
CHECK_JS = r"""
(() => {
  const problems = [];
  const shown = (el) => {
    const st = getComputedStyle(el);
    if (st.display === 'none' || st.visibility === 'hidden') return false;
    const r = el.getBoundingClientRect();
    return r.width >= 1 && r.height >= 1 && (el.offsetParent !== null || st.position === 'fixed');
  };
  const nameOf = (el) => el.id || (el.dataset && (el.dataset.color || el.dataset.index)) ||
                         (el.textContent || '').trim().slice(0, 24) || el.className;
  // The middle and a point near each edge (not the corners: round buttons
  // do not reach their corners) must be the element itself.
  const covered = (el) => {
    const r = el.getBoundingClientRect();
    const inset = Math.min(3, r.width / 4, r.height / 4);
    const cx = r.left + r.width / 2, cy = r.top + r.height / 2;
    const pts = [[cx, cy], [r.left + inset, cy], [r.right - inset, cy],
                 [cx, r.top + inset], [cx, r.bottom - inset]];
    for (const [x, y] of pts) {
      if (x < 0 || y < 0 || x >= innerWidth || y >= innerHeight) return 'outside the window';
      const top = document.elementFromPoint(x, y);
      if (!top || !(top === el || el.contains(top))) {
        return 'covered by ' + (top ? (top.id || top.className || top.tagName) : 'nothing');
      }
    }
    return null;
  };
  const scrollers = (el) => {
    const out = [];
    for (let p = el.parentElement; p; p = p.parentElement) out.push([p, p.scrollLeft, p.scrollTop]);
    return out;
  };
  const noScroll = (p) => ['hidden', 'clip'].includes(getComputedStyle(p).overflowY);

  // 1. Always in view, without scrolling: the bottom bar, and the scanner's
  //    footer (colours, message, Next).
  const fixed = '.bottom-bar button, #step1Next, #step2Next, #scan-message, .scan-footer button';
  for (const el of document.querySelectorAll(fixed)) {
    if (!shown(el)) continue;
    const why = covered(el);
    if (why) problems.push({button: nameOf(el), why: why + ' (without scrolling)'});
  }
  // 2. Everything else may need scrolling up or down, never sideways.
  const els = document.querySelectorAll('button, .photo-box, .color-btn, input, select, .pattern, .img-wrapper canvas');
  for (const el of els) {
    if (!shown(el)) continue;
    const before = scrollers(el);
    el.scrollIntoView({block: 'nearest', inline: 'nearest'});
    if (before.some(([p, left]) => p.scrollLeft !== left)) {
      problems.push({button: nameOf(el), why: 'only reachable by scrolling sideways'});
      continue;
    }
    if (before.some(([p, , top]) => p.scrollTop !== top && noScroll(p))) {
      problems.push({button: nameOf(el), why: 'cut off in a box that cannot be scrolled'});
      continue;
    }
    const why = covered(el);
    if (why) problems.push({button: nameOf(el), why});
  }
  return problems;
})()
"""


class FakeCapture:
    def __init__(self):
        self.frame = np.zeros((RES[1], RES[0], 3), np.uint8)

    def isOpened(self):
        return True

    def read(self):
        return True, self.frame

    def set(self, prop, value):
        return True

    def get(self, prop):
        return {3: RES[0], 4: RES[1]}.get(prop, 0)

    def release(self):
        pass


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=800)
    p.add_argument("--fullscreen", action="store_true")
    p.add_argument("--theme", choices=["light", "dark"], default="dark")
    p.add_argument("--shots")
    args = p.parse_args(argv)

    tmp = Path(tempfile.mkdtemp(prefix="rubik-layout-"))
    pos = (tmp / "positions1.json", tmp / "positions2.json")
    shutil.copy(POLYGON_POSITIONS_PATH_1, pos[0])
    shutil.copy(POLYGON_POSITIONS_PATH_2, pos[1])
    api_mod.POSITION_PATHS = pos
    api_mod.IMAGE_PATHS = (tmp / "image1.png", tmp / "image2.png")
    api_mod.PICTURES_DIR = tmp
    api_mod.POSITIONS_DIR = tmp
    cam = CameraController(opener=lambda i: FakeCapture() if i == 0 else None)
    cam.open_next()
    motors = MotorController(connector=ArduinoConnector(list_ports=lambda: []), boot_wait_s=0)
    motors.connect()
    api = API(camera=cam, motor_controller=motors, detector=ColorDetector(calib_path=tmp / "cal.json"),
              start_background=False, connect_motors=False, window_closer=lambda: None)

    # A solved cube with two stickers swapped: the scan ends with an error message.
    mapping = mapping_from_colorstr("".join(FACE_TO_COLOR[f] for f in cm.SOLVED))
    mapping["U1"], mapping["F1"] = mapping["F1"], mapping["U1"]
    photos = render(mapping, repo_positions(RES), RES, noise=2)

    result = {"size": [args.width, args.height], "fullscreen": args.fullscreen,
              "theme": args.theme, "steps": {}, "error": None}

    def shot(name):
        if args.shots and shutil.which("import"):
            Path(args.shots).mkdir(parents=True, exist_ok=True)
            subprocess.run(["import", "-window", "root", str(Path(args.shots) / f"{name}.png")], check=False)

    def run(w):
        try:
            js = w.evaluate_js

            def wait_for(code, what, timeout=20.0):
                end = time.time() + timeout
                while time.time() < end:
                    if js(code):
                        return
                    time.sleep(0.2)
                raise RuntimeError("timed out waiting for " + what)

            def check(step):
                time.sleep(0.6)
                result["steps"][step] = js(CHECK_JS)
                js("document.getElementById('panel-content').scrollTop = 0")
                shot(step)

            wait_for("!!(window.rubik && window.showScanView && document.readyState === 'complete')", "the page")
            light = js("document.body.classList.contains('light-mode')")
            if (args.theme == "light") != bool(light):
                js("document.getElementById('theme-toggle-btn').click()")
            check("main")
            js("document.getElementById('settings-btn').click()")
            check("settings")
            js("document.getElementById('patterns-btn').click()")
            check("patterns")
            js("document.getElementById('scan-btn').click()")
            wait_for("!!document.getElementById('captureBtn')", "scanner step 1")
            for i in range(2):
                api._set_frame(photos[i])
                js(f"document.querySelectorAll('.photo-box')[{i}].click()")
                time.sleep(0.3)
                js("document.getElementById('captureBtn').click()")
                wait_for(f"document.querySelectorAll('.photo-box')[{i}].style.backgroundImage.includes('data:image')",
                         f"photo {i + 1}")
            check("scan-step1")
            js("document.getElementById('step1Next').click()")
            wait_for("!!document.getElementById('step2Next') && document.querySelectorAll('.img-wrapper').length === 2",
                     "scanner step 2")
            time.sleep(1.0)
            check("scan-step2")
            js("document.getElementById('step2Next').click()")
            wait_for("document.getElementById('panel-title').textContent.includes('step 3')", "scanner step 3")
            time.sleep(1.5)
            check("scan-step3")
            js("document.getElementById('step2Next').click()")
            wait_for("(document.getElementById('scan-message') || {}).className === "
                     "'scan-message scan-message-error'", "the error message")
            check("scan-step3-error")
        except Exception as e:  # reported, not raised: the window must close
            result["error"] = f"{type(e).__name__}: {e}"
        finally:
            print("RESULT " + json.dumps(result), flush=True)
            w.destroy()

    kwargs = dict(title="layout check", url=str(ROOT / "src" / "templates" / "index.html"), js_api=api,
                  width=args.width, height=args.height, fullscreen=args.fullscreen, min_size=(1024, 700))
    win = webview.create_window(**kwargs)
    threading.Timer(120, lambda: os._exit(3)).start()   # never hang a test run
    webview.start(run, win, gui="qt")
    api.shutdown()
    shutil.rmtree(tmp, ignore_errors=True)
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
