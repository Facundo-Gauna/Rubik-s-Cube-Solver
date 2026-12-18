"""Tests for src/api.py without camera or robot (fakes and the firmware emulator)."""

import json
import shutil
import time
import urllib.request

import cv2
import numpy as np
import pytest

import api as api_mod
import cube_model as cm
from api import API, CameraController
from config import FACE_TO_COLOR, POLYGON_POSITIONS_PATH_1, POLYGON_POSITIONS_PATH_2
from control import ArduinoConnector, MotorController
from cube_solver import mapping_from_colorstr
from detector import ColorDetector
from synthetic import render, repo_positions


class FakeCapture:
    def __init__(self, frames, size=(1920, 1080)):
        self.frames = frames
        self.i = 0
        self.size = list(size)
        self.open = True

    def isOpened(self):
        return self.open

    def read(self):
        if not self.frames:
            return False, None
        f = self.frames[self.i % len(self.frames)]
        self.i += 1
        time.sleep(0.005)
        return True, f

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_FRAME_WIDTH and value in (1920, 1280, 960):
            self.size[0] = int(value)
        if prop == cv2.CAP_PROP_FRAME_HEIGHT and value in (1080, 720, 540):
            self.size[1] = int(value)
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return self.size[0]
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return self.size[1]
        return 0

    def release(self):
        self.open = False


def closed_capture():
    c = FakeCapture([])
    c.open = False
    return c


def solved_colors():
    return mapping_from_colorstr("".join(FACE_TO_COLOR[f] for f in cm.SOLVED))


@pytest.fixture
def paths(tmp_path, monkeypatch):
    pos1, pos2 = tmp_path / "positions1.json", tmp_path / "positions2.json"
    shutil.copy(POLYGON_POSITIONS_PATH_1, pos1)
    shutil.copy(POLYGON_POSITIONS_PATH_2, pos2)
    monkeypatch.setattr(api_mod, "POSITION_PATHS", (pos1, pos2))
    monkeypatch.setattr(api_mod, "IMAGE_PATHS", (tmp_path / "image1.png", tmp_path / "image2.png"))
    monkeypatch.setattr(api_mod, "PICTURES_DIR", tmp_path)
    monkeypatch.setattr(api_mod, "POSITIONS_DIR", tmp_path)
    return tmp_path


def simulated_motors():
    return MotorController(connector=ArduinoConnector(list_ports=lambda: []), boot_wait_s=0)


def make_api(paths, frames=None, motors=None, start=False):
    frames = frames if frames is not None else [np.zeros((1080, 1920, 3), np.uint8)]
    cam = CameraController(opener=lambda i: FakeCapture(frames) if i == 0 else closed_capture())
    cam.open_next()
    motors = motors or simulated_motors()
    motors.connect()
    det = ColorDetector(calib_path=paths / "cal.json")
    a = API(camera=cam, motor_controller=motors, detector=det, start_background=False,
            connect_motors=False, window_closer=lambda: None)
    return a


def grab(a, frame):
    a._set_frame(frame)


def test_nothing_internal_is_exposed_to_the_page(paths):
    a = make_api(paths)
    public = [n for n in dir(a) if not n.startswith("_")]
    for name in public:
        assert callable(getattr(a, name)), f"{name} would be walked by pywebview"


def test_status(paths):
    st = make_api(paths).get_status()
    assert st["ok"] and st["arduino"]["simulated"] and st["camera"]["open"]
    assert st["camera"]["resolution"] == [1920, 1080]
    assert st["calibration"]["calibrated"] is False


def test_save_frame(paths):
    a = make_api(paths)
    assert not a.save_frame(0)["ok"]  # no frame yet
    grab(a, np.full((1080, 1920, 3), 100, np.uint8))
    r = a.save_frame(1)
    assert r["ok"] and r["data_url"].startswith("data:image/jpeg;base64,")
    assert r["resolution"] == [1920, 1080]
    assert (paths / "image2.png").exists()
    assert a.save_frame(5)["ok"] is False and a.save_frame("x")["ok"] is False


def test_points_round_trip_and_scaling(paths):
    a = make_api(paths)
    r = a.load_points(0, 1280, 720)
    assert r["ok"] and r["resolution"] == [1280, 720]
    assert r["positions"]["U1"] == pytest.approx([468, 184], abs=0.01)
    pos = {k: [v[0] + 1, v[1]] for k, v in r["positions"].items()}
    assert a.save_points(0, pos, 1280, 720)["ok"]
    doc = json.loads((paths / "positions1.json").read_text())
    assert doc["version"] == 2 and doc["resolution"] == [1280, 720]
    r2 = a.load_points(0, 1920, 1080)
    assert r2["positions"]["U1"] == pytest.approx([(469) * 1.5, 184 * 1.5], abs=0.02)


def test_save_points_rejects_wrong_labels(paths):
    a = make_api(paths)
    r = a.save_points(0, {"D1": [1, 1]}, 1920, 1080)
    assert not r["ok"] and "missing" in r["error"]


def test_load_points_missing_file(paths):
    (paths / "positions2.json").unlink()
    r = make_api(paths).load_points(1)
    assert not r["ok"] and r["missing"]


def test_detection_needs_both_photos(paths):
    a = make_api(paths)
    r = a.color_detector()
    assert not r["ok"] and "both photos" in r["error"]


def take_photos(a, colors, resolution=(1920, 1080)):
    imgs = render(colors, repo_positions(resolution), resolution, noise=2, seed=1)
    for i, img in enumerate(imgs):
        grab(a, img)
        assert a.save_frame(i)["ok"]


def test_calibrate_detect_and_solve(paths):
    a = make_api(paths)
    take_photos(a, solved_colors())
    r = a.calibrate_colors(None)
    assert r["ok"] and r["calibration"]["calibrated"]
    scramble = "R U F' D2 L B' U2 R'"
    facelets = cm.apply_moves(cm.SOLVED, scramble)
    truth = mapping_from_colorstr("".join(FACE_TO_COLOR[f] for f in facelets))
    take_photos(a, truth)
    det = a.color_detector()
    assert det["ok"] and det["colors"] == truth
    s = a.solve(det["colors"])
    assert s["ok"] and s["facelets"] == facelets
    assert cm.apply_moves(facelets, s["solution"]) == cm.SOLVED


def test_detection_with_smaller_photos(paths):
    a = make_api(paths)
    take_photos(a, solved_colors(), (1280, 720))
    assert a.calibrate_colors()["ok"]
    assert a.color_detector()["colors"] == solved_colors()


def test_solve_invalid_scan_keeps_state(paths):
    a = make_api(paths)
    a.send_sequence("R")
    before = a.get_cube_state()["facelets"]
    m = solved_colors()
    m["U1"], m["U3"] = m["F1"], m["U1"]
    r = a.solve(m)
    assert not r["ok"] and r["facelets"] == before
    assert a.solve("nope")["ok"] is False


def test_send_sequence_simulated_updates_state(paths):
    a = make_api(paths)
    r = a.send_sequence("R U")
    assert r == {"ok": True, "simulated": True, "moves": ["R", "U"]}
    assert a.get_cube_state()["facelets"] == cm.apply_moves(cm.SOLVED, "R U")
    bad = a.send_sequence("R K")
    assert not bad["ok"] and "Invalid move" in bad["error"]
    assert a.get_cube_state()["facelets"] == cm.apply_moves(cm.SOLVED, "R U")


def test_solve_current_state_and_reset(paths):
    a = make_api(paths)
    a.send_sequence("F R")
    s = a.solve()
    assert s["ok"] and cm.apply_moves(s["facelets"], s["solution"]) == cm.SOLVED
    assert a.reset_cube_state()["solved"]
    assert a.solve()["solution"] == ""


def test_pattern_moves(paths):
    a = make_api(paths)
    a.send_sequence("R U' L")
    r = a.pattern_moves("F2 B2 U2 D2 R2 L2")
    assert r["ok"]
    a.send_sequence(r["moves"])
    assert a.get_cube_state()["facelets"] == cm.apply_moves(cm.SOLVED, "F2 B2 U2 D2 R2 L2")
    assert not a.pattern_moves("Z")["ok"]


def test_robot_busy_is_refused(paths):
    a = make_api(paths)
    a._motion_lock.acquire()
    try:
        assert a.send_sequence("R")["error"] == "The robot is busy"
        assert a.test_motors()["error"] == "The robot is busy"
    finally:
        a._motion_lock.release()


def test_test_motors_needs_robot(paths):
    r = make_api(paths).test_motors()
    assert not r["ok"] and r["simulated"]


def test_scramble_is_valid(paths):
    a = make_api(paths)
    r = a.scramble(25)
    assert r["ok"] and len(cm.parse_moves(r["moves"])) == 25
    assert len(cm.parse_moves(a.scramble(10**6)["moves"])) == api_mod.MAX_SCRAMBLE_MOVES
    assert a.scramble("x")["ok"] is False
    # scramble does not change the state: the page runs it with send_sequence
    assert a.get_cube_state()["solved"]


def test_camera_resolution(paths):
    a = make_api(paths)
    r = a.set_camera_resolution(1280, 720)
    assert r["ok"] and r["resolution"] == [1280, 720] and r["exact"]
    assert not a.set_camera_resolution(123, 45)["ok"]


def test_stream_params_are_clamped(paths):
    r = make_api(paths).set_stream_params(10, 10, 100, 1)
    assert r == {"ok": True, "width": 160, "height": 120, "fps": 30, "quality": 10}


def test_switch_camera(paths):
    a = make_api(paths)
    r = a.switch_camera()  # index 1 is not a camera, it comes back to 0
    assert r["ok"] and r["index"] == 0


def test_move_duration(paths):
    a = make_api(paths)
    assert a.set_move_duration(50)["move_duration_ms"] == api_mod.MIN_MOVE_DURATION_MS
    assert a.set_move_duration("abc")["ok"] is False


def test_with_emulated_robot(paths, serial_v2):
    motors = MotorController(serial_factory=lambda p, b: serial_v2,
                             connector=ArduinoConnector(list_ports=lambda: [
                                 type("P", (), {"device": "/dev/ttyACM0", "vid": 0x2341, "pid": 1})()]),
                             boot_wait_s=0, identify_timeout_s=0.5)
    a = make_api(paths, motors=motors)
    assert a.get_status()["arduino"]["firmware"] == "v2"
    r = a.send_sequence("R U2")
    assert r["ok"] and r["simulated"] is False
    assert a.set_move_duration(600)["step_delay_us"] == 300
    assert a.test_motors()["ok"]
    assert a.get_cube_state()["facelets"] == cm.apply_moves(cm.SOLVED, "R U2")
    assert serial_v2.finish() == 0


def test_robot_error_keeps_state_of_confirmed_moves(paths):
    from control import MotorError

    class Failing(MotorController):
        def send_sequence(self, seq):
            raise MotorError("no reply", confirmed=1)
    m = Failing(connector=ArduinoConnector(list_ports=lambda: []), boot_wait_s=0)
    a = make_api(paths, motors=m)
    r = a.send_sequence("R F")
    assert not r["ok"] and r["confirmed_moves"] == ["R"]
    assert a.get_cube_state()["facelets"] == cm.apply_move(cm.SOLVED, "R")


def test_background_threads_and_preview_server(paths, monkeypatch):
    monkeypatch.setattr(api_mod, "MJPEG_PORT", 0)  # any free port
    frames = [np.full((1080, 1920, 3), v, np.uint8) for v in (40, 80)]
    cam = CameraController(opener=lambda i: FakeCapture(frames))
    a = API(camera=cam, motor_controller=simulated_motors(), detector=ColorDetector(calib_path=paths / "c.json"),
            start_background=True, connect_motors=True, window_closer=lambda: None)
    try:
        for _ in range(100):
            if a._last_jpeg is not None and a._server._server is not None:
                break
            time.sleep(0.05)
        assert a._last_jpeg is not None
        port = a._server._server.port
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
            assert json.loads(resp.read()) == {"ok": True}
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/snapshot", timeout=2) as resp:
            assert resp.headers["Content-Type"] == "image/jpeg"
            img = cv2.imdecode(np.frombuffer(resp.read(), np.uint8), cv2.IMREAD_COLOR)
            assert img.shape == (1080, 1920, 3)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/stream", timeout=2) as resp:
            chunk = resp.read(200)
            assert b"--frame" in chunk and b"image/jpeg" in chunk
        assert "Access-Control-Allow-Origin" not in resp.headers
    finally:
        assert a.shutdown()["ok"]
    assert not cam.is_open
    assert a.shutdown()["ok"]  # second call is harmless
