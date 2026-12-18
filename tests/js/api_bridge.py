"""Run the real backend API for the page tests in tests/js/ui.test.js.

The page test loads index.html in jsdom and replaces ``window.pywebview.api``
with a proxy that sends every call here as one JSON line on stdin::

    {"id": 1, "method": "solve", "args": [...]}

and reads ``{"id": 1, "result": ...}`` (or ``"error"``) from stdout.

The API runs exactly as in the app but with a fake camera, no robot
(simulated mode) and files in a temporary folder. Two extra methods drive the
test:

- ``test:photo`` ``[moves, idx, swap]``: put in front of the camera photo
  ``idx`` of the cube reached by ``moves`` from solved, optionally with two
  stickers swapped (a sticker misread, which gives an impossible cube).
- ``test:expected`` ``[moves]``: colour string of that cube.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "src"))
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402

import api as api_mod  # noqa: E402
import cube_model as cm  # noqa: E402
from api import API, CameraController  # noqa: E402
from config import FACE_TO_COLOR, POLYGON_POSITIONS_PATH_1, POLYGON_POSITIONS_PATH_2  # noqa: E402
from control import ArduinoConnector, MotorController  # noqa: E402
from cube_solver import mapping_from_colorstr  # noqa: E402
from detector import ColorDetector  # noqa: E402
from synthetic import render, repo_positions  # noqa: E402


class FakeCapture:
    def __init__(self):
        self.frame = np.zeros((1080, 1920, 3), np.uint8)

    def isOpened(self):
        return True

    def read(self):
        return True, self.frame

    def set(self, prop, value):
        return True

    def get(self, prop):
        return {3: 1920, 4: 1080}.get(prop, 0)

    def release(self):
        pass


class ClosedCapture(FakeCapture):
    def isOpened(self):
        return False


def colors_for(moves: str) -> str:
    return "".join(FACE_TO_COLOR[f] for f in cm.apply_moves(cm.SOLVED, moves))


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="rubik-ui-"))
    pos = (tmp / "positions1.json", tmp / "positions2.json")
    shutil.copy(POLYGON_POSITIONS_PATH_1, pos[0])
    shutil.copy(POLYGON_POSITIONS_PATH_2, pos[1])
    api_mod.POSITION_PATHS = pos
    api_mod.IMAGE_PATHS = (tmp / "image1.png", tmp / "image2.png")
    api_mod.PICTURES_DIR = tmp
    api_mod.POSITIONS_DIR = tmp

    cam = CameraController(opener=lambda i: FakeCapture() if i == 0 else ClosedCapture())
    cam.open_next()
    motors = MotorController(connector=ArduinoConnector(list_ports=lambda: []), boot_wait_s=0)
    motors.connect()
    api = API(camera=cam, motor_controller=motors, detector=ColorDetector(calib_path=tmp / "cal.json"),
              start_background=False, connect_motors=False, window_closer=lambda: None)

    def extra(method, args):
        if method == "test:photo":
            moves, idx = args[0], int(args[1])
            mapping = mapping_from_colorstr(colors_for(moves))
            if len(args) > 2 and args[2]:
                a, b = args[2]
                mapping[a], mapping[b] = mapping[b], mapping[a]
            api._set_frame(render(mapping, repo_positions(), noise=2, seed=idx)[idx])
            return True
        if method == "test:expected":
            return colors_for(args[0])
        raise AttributeError(method)

    for line in sys.stdin:
        msg = json.loads(line)
        try:
            method, args = msg["method"], msg.get("args", [])
            if method.startswith("test:"):
                result = extra(method, args)
            elif method.startswith("_") or not callable(getattr(api, method, None)):
                raise AttributeError(f"{method} is not part of the page API")
            else:
                result = getattr(api, method)(*args)
            out = {"id": msg["id"], "result": result}
        except Exception as e:  # the page sees a rejected promise, like in pywebview
            out = {"id": msg["id"], "error": f"{type(e).__name__}: {e}"}
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()
    api.shutdown()
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
