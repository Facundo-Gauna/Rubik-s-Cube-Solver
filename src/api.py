"""api.py: the Python side of the user interface.

pywebview exposes every public method of :class:`API` to JavaScript as
``window.pywebview.api.<name>()``. Each method returns a plain ``dict`` with
an ``ok`` key, so the page always gets an answer it can show instead of an
exception. Everything that is not meant for the page is stored in attributes
whose names start with ``_``: pywebview does not expose those (it walks every
other attribute recursively, which used to publish the camera, motor and
solver objects to the page).

What lives here
- ``CameraController``: opens a camera with OpenCV, changes resolution, and
  cycles to the next camera.
- ``PreviewServer``: a small Flask app on 127.0.0.1 with ``/health``,
  ``/stream`` (MJPEG for the live preview) and ``/snapshot``.
- ``API``: the methods called by the page (photos, positions, colour
  detection and calibration, solving, moves, settings).

Threads
- Capture thread: reads frames at the camera's own rate and keeps the newest
  one in memory.
- Encoder thread: turns the newest frame into a small JPEG for the preview at
  the preview rate (a few frames per second), so the preview does not slow
  down capture.
- Flask thread: serves the preview.
- Motor thread: the first connection to the robot runs in the background so
  the window opens at once.
- pywebview calls each API method in its own thread; robot commands are
  serialised by a lock and a second sequence is refused while one runs.

The cube state kept by ``CubeSolver`` is only changed after the robot has
confirmed a move (or at once in simulated mode), so it always matches the
physical cube as far as the program knows.

Copyright (c) 2025 Facundo Gauna & Ulises Carnevale. MIT License.
"""

from __future__ import annotations

import base64
import logging
import queue
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

import cube_model
from config import (
    CALIBRATIONS_PATH, CAMERA_FPS, CAMERA_RESOLUTION, IMG1_PATH, IMG2_PATH,
    MAX_MOVE_DURATION_MS, MIN_MOVE_DURATION_MS, MJPEG_FPS, MJPEG_HOST,
    MJPEG_JPEG_QUALITY, MJPEG_PORT, PICTURES_DIR, POLYGON_POSITIONS_PATH_1,
    POLYGON_POSITIONS_PATH_2, POSITIONS_DIR, SUPPORTED_RESOLUTIONS,
)
from control import MotorController, MotorError
from cube_solver import CubeSolver
from detector import ColorDetector, DetectionError
from positions import (
    load_positions, positions_for_image, save_positions, scale_positions,
    validate_positions,
)

logger = logging.getLogger(__name__)

try:  # optional, faster JPEG encoding
    from turbojpeg import TurboJPEG
    _TURBOJPEG = TurboJPEG()
except Exception:  # pragma: no cover - depends on the system library
    _TURBOJPEG = None

POSITION_PATHS = (POLYGON_POSITIONS_PATH_1, POLYGON_POSITIONS_PATH_2)
IMAGE_PATHS = (IMG1_PATH, IMG2_PATH)
MAX_CAMERA_INDEX = 6
MAX_SCRAMBLE_MOVES = 100


def _err(message: str, **extra: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {"ok": False, "error": message}
    out.update(extra)
    return out


def encode_jpeg(frame: np.ndarray, quality: int) -> Optional[bytes]:
    quality = int(max(10, min(95, quality)))
    if _TURBOJPEG is not None:
        try:
            return _TURBOJPEG.encode(frame, quality=quality)
        except Exception:  # pragma: no cover - fall back to OpenCV
            pass
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok else None


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------

class CameraController:
    """Thin wrapper around ``cv2.VideoCapture``.

    ``opener`` builds a capture object from an index; tests pass a fake.
    All methods are safe to call from several threads.
    """

    def __init__(self,
                 resolution: Tuple[int, int] = CAMERA_RESOLUTION,
                 fps: int = CAMERA_FPS,
                 opener: Callable[[int], Any] = cv2.VideoCapture,
                 max_index: int = MAX_CAMERA_INDEX):
        self._opener = opener
        self._max_index = max_index
        self._lock = threading.RLock()
        self.cap = None
        self.index = -1
        self.requested_resolution = tuple(resolution)
        self.fps = fps

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self.cap is not None and bool(self.cap.isOpened())

    def _configure(self, cap) -> None:
        w, h = self.requested_resolution
        for prop, value in ((cv2.CAP_PROP_FRAME_WIDTH, w), (cv2.CAP_PROP_FRAME_HEIGHT, h),
                            (cv2.CAP_PROP_FPS, self.fps), (cv2.CAP_PROP_BUFFERSIZE, 1)):
            try:
                cap.set(prop, value)
            except Exception:  # some drivers refuse some properties
                pass

    def resolution(self) -> Tuple[int, int]:
        """Resolution the camera actually delivers (may differ from the request)."""
        with self._lock:
            if self.cap is None:
                return tuple(self.requested_resolution)
            try:
                w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            except Exception:
                w = h = 0
            if w <= 0 or h <= 0:
                return tuple(self.requested_resolution)
            return w, h

    def open_next(self) -> bool:
        """Open the first working camera after the current one (wrapping round)."""
        with self._lock:
            start = self.index + 1
            order = [(start + k) % self._max_index for k in range(self._max_index)]
            for i in order:
                if i == self.index and self.is_open:
                    continue
                try:
                    cap = self._opener(i)
                except Exception:
                    continue
                if cap is None or not cap.isOpened():
                    try:
                        cap.release()
                    except Exception:
                        pass
                    continue
                self.release()
                self._configure(cap)
                self.cap = cap
                self.index = i
                w, h = self.resolution()
                logger.info("Camera %d opened at %dx%d", i, w, h)
                return True
            return self.is_open

    initialize = open_next

    def read(self) -> Optional[np.ndarray]:
        with self._lock:
            cap = self.cap
        if cap is None:
            return None
        try:
            ok, frame = cap.read()
        except Exception:
            return None
        return frame if ok else None

    def set_resolution(self, w: int, h: int) -> Tuple[int, int]:
        with self._lock:
            self.requested_resolution = (int(w), int(h))
            if self.cap is not None:
                self._configure(self.cap)
            return self.resolution()

    def release(self) -> None:
        with self._lock:
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass
            self.cap = None


# ---------------------------------------------------------------------------
# Preview server
# ---------------------------------------------------------------------------

class PreviewServer(threading.Thread):
    """Runs the Flask preview app with Werkzeug in a daemon thread."""

    def __init__(self, app, host: str, port: int):
        super().__init__(daemon=True, name="preview-server")
        self._app = app
        self._host = host
        self._port = port
        self._server = None
        self.error: Optional[str] = None

    def run(self) -> None:
        from werkzeug.serving import make_server
        try:
            self._server = make_server(self._host, self._port, self._app, threaded=True)
            self._server.serve_forever()
        except Exception as e:  # e.g. the port is already in use
            self.error = str(e)
            logger.error("Preview server stopped: %s", e)

    def shutdown(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# API exposed to the page
# ---------------------------------------------------------------------------

class API:
    """Methods called from JavaScript. See the module docstring."""

    def __init__(self,
                 camera: Optional[CameraController] = None,
                 motor_controller: Optional[MotorController] = None,
                 detector: Optional[ColorDetector] = None,
                 start_background: bool = True,
                 connect_motors: bool = True,
                 window_closer: Optional[Callable[[], None]] = None):
        self._camera = camera if camera is not None else CameraController()
        self._motors = motor_controller if motor_controller is not None else MotorController()
        self._detector = detector if detector is not None else ColorDetector(calib_path=CALIBRATIONS_PATH)
        self._solver = CubeSolver()
        self._window_closer = window_closer

        self._running = True
        self._frame_lock = threading.Lock()
        self._last_frame: Optional[np.ndarray] = None
        self._photos: List[Optional[np.ndarray]] = [None, None]

        self._motion_lock = threading.Lock()  # one robot command at a time
        self._connecting = False

        # preview / encoder state
        self._stream_cond = threading.Condition()
        self._last_jpeg: Optional[bytes] = None
        self._last_jpeg_seq = 0
        self._encoder_queue: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=1)
        self._stream_size = (640, 360)
        self._stream_fps = MJPEG_FPS
        self._stream_quality = MJPEG_JPEG_QUALITY
        self._stream_clients = 0
        self._max_stream_clients = 2
        self._last_enqueue = 0.0

        self._threads: List[threading.Thread] = []
        self._server: Optional[PreviewServer] = None

        for d in (PICTURES_DIR, POSITIONS_DIR):
            try:
                d.mkdir(parents=True, exist_ok=True)
            except OSError as e:  # pragma: no cover - read-only install
                logger.warning("Cannot create %s: %s", d, e)

        if connect_motors:
            self._start_thread(self._connect_motors_background, "motor-connect")
        if start_background:
            try:
                self._camera.open_next()
            except Exception as e:  # pragma: no cover - driver problems
                logger.warning("No camera: %s", e)
            self._start_thread(self._capture_loop, "capture")
            self._start_thread(self._encoder_loop, "encoder")
            self._server = PreviewServer(self._create_flask_app(), MJPEG_HOST, MJPEG_PORT)
            self._server.start()
            logger.info("Preview at http://%s:%d/stream", MJPEG_HOST, MJPEG_PORT)

    # ----- helpers ---------------------------------------------------------
    def _start_thread(self, target: Callable[[], None], name: str) -> None:
        t = threading.Thread(target=target, name=name, daemon=True)
        self._threads.append(t)
        t.start()

    def _connect_motors_background(self) -> None:
        self._connecting = True
        try:
            with self._motion_lock:
                self._motors.connect()
        except Exception as e:  # pragma: no cover - unexpected driver error
            logger.warning("Robot connection failed: %s", e)
        finally:
            self._connecting = False

    def _set_frame(self, frame: np.ndarray) -> None:
        with self._frame_lock:
            self._last_frame = frame

    def _get_frame(self) -> Optional[np.ndarray]:
        with self._frame_lock:
            return None if self._last_frame is None else self._last_frame.copy()

    # ----- background loops --------------------------------------------------
    def _capture_loop(self) -> None:
        while self._running:
            frame = self._camera.read()
            if frame is None:
                time.sleep(0.1)
                continue
            self._set_frame(frame)
            now = time.monotonic()
            if now - self._last_enqueue >= 1.0 / max(1, self._stream_fps):
                self._last_enqueue = now
                try:
                    self._encoder_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._encoder_queue.put_nowait(frame)
                except queue.Full:  # pragma: no cover - single producer
                    pass

    def _encode_preview(self, frame: np.ndarray) -> Optional[bytes]:
        tw, th = self._stream_size
        h, w = frame.shape[:2]
        # keep the camera's aspect ratio; the requested size is a maximum
        scale = min(tw / w, th / h, 1.0)
        if scale < 1.0:
            frame = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))),
                               interpolation=cv2.INTER_AREA)
        return encode_jpeg(frame, self._stream_quality)

    def _encoder_loop(self) -> None:
        while self._running:
            try:
                frame = self._encoder_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            jpeg = self._encode_preview(frame)
            if jpeg is None:
                continue
            with self._stream_cond:
                self._last_jpeg = jpeg
                self._last_jpeg_seq += 1
                self._stream_cond.notify_all()

    # ----- Flask app -------------------------------------------------------------
    def _create_flask_app(self):
        from flask import Flask, Response, jsonify

        app = Flask(__name__)

        @app.route("/health")
        def _health():
            return jsonify({"ok": True})

        @app.route("/stream")
        def _stream():
            with self._stream_cond:
                if self._stream_clients >= self._max_stream_clients:
                    return Response("Too many preview clients", status=429)
                self._stream_clients += 1

            def frames():
                last_seq = -1
                try:
                    while self._running:
                        with self._stream_cond:
                            self._stream_cond.wait_for(
                                lambda: not self._running or self._last_jpeg_seq != last_seq, timeout=1.0)
                            jpeg, seq = self._last_jpeg, self._last_jpeg_seq
                        if not jpeg or seq == last_seq:
                            continue
                        last_seq = seq
                        yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                               + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                finally:
                    with self._stream_cond:
                        self._stream_clients = max(0, self._stream_clients - 1)

            return Response(frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

        @app.route("/snapshot")
        def _snapshot():
            frame = self._get_frame()
            if frame is None:
                return Response("No image", status=503)
            jpeg = encode_jpeg(frame, 90)
            if jpeg is None:
                return Response("Encode failed", status=500)
            return Response(jpeg, mimetype="image/jpeg")

        return app

    # ===== methods called from the page ========================================

    # ----- status ------------------------------------------------------------------
    def get_status(self) -> Dict[str, Any]:
        """Everything the status bar and the settings panel show."""
        w, h = self._camera.resolution()
        return {
            "ok": True,
            "arduino": self._motors.status().to_dict(),
            "connecting": self._connecting,
            "camera": {"open": self._camera.is_open, "index": self._camera.index,
                       "resolution": [w, h]},
            "calibration": self._detector.status(),
            "photos": [p is not None for p in self._photos],
            "preview_error": self._server.error if self._server else None,
        }

    # ----- photos and positions -------------------------------------------------
    def save_frame(self, idx: int = 0) -> Dict[str, Any]:
        """Keep the current frame as photo ``idx`` (0 or 1) and return a preview."""
        try:
            idx = int(idx)
        except (TypeError, ValueError):
            return _err("idx must be 0 or 1")
        if idx not in (0, 1):
            return _err("idx must be 0 or 1")
        frame = self._get_frame()
        if frame is None:
            return _err("No camera image available. Check the camera and try again.")
        self._photos[idx] = frame
        path = IMAGE_PATHS[idx]
        saved = False
        try:
            saved = bool(cv2.imwrite(str(path), frame, [cv2.IMWRITE_PNG_COMPRESSION, 3]))
        except Exception as e:  # pragma: no cover - disk problems
            logger.warning("Could not write %s: %s", path, e)
        jpeg = encode_jpeg(frame, 90)
        data_url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii") if jpeg else ""
        h, w = frame.shape[:2]
        return {"ok": True, "path": str(path), "saved_to_disk": saved,
                "data_url": data_url, "resolution": [w, h]}

    def load_points(self, idx: int, width: Optional[int] = None, height: Optional[int] = None) -> Dict[str, Any]:
        """Positions of photo ``idx`` scaled to ``width x height``.

        Without a size the positions are scaled to the photo taken in this
        session, or to the camera resolution.
        """
        try:
            idx = int(idx)
            path = POSITION_PATHS[idx]
        except (TypeError, ValueError, IndexError):
            return _err("idx must be 0 or 1")
        try:
            positions, resolution = load_positions(path)
            validate_positions({k: list(v) for k, v in positions.items()}, idx)
        except FileNotFoundError:
            return _err("No saved positions", missing=True)
        except ValueError as e:
            return _err(f"Saved positions are not valid: {e}")
        if width and height:
            target = (int(width), int(height))
        elif self._photos[idx] is not None:
            ph, pw = self._photos[idx].shape[:2]
            target = (pw, ph)
        else:
            target = self._camera.resolution()
        scaled = scale_positions(positions, resolution, target)
        return {"ok": True, "positions": {k: [x, y] for k, (x, y) in scaled.items()},
                "resolution": list(target)}

    def save_points(self, idx: int, positions: Dict[str, Any], width: int, height: int) -> Dict[str, Any]:
        """Save the 27 positions of photo ``idx``, measured on a ``width x height`` image."""
        try:
            idx = int(idx)
            path = POSITION_PATHS[idx]
        except (TypeError, ValueError, IndexError):
            return _err("idx must be 0 or 1")
        try:
            validate_positions(positions, idx)
            save_positions(path, positions, (int(width), int(height)))
        except (ValueError, TypeError) as e:
            return _err(f"Positions not saved: {e}")
        except OSError as e:
            return _err(f"Positions not saved: {e}")
        return {"ok": True, "path": str(path)}

    def _photos_and_positions(self):
        if any(p is None for p in self._photos):
            raise DetectionError("Take both photos first.")
        positions = []
        for idx, photo in enumerate(self._photos):
            try:
                positions.append(positions_for_image(POSITION_PATHS[idx], photo.shape, idx))
            except FileNotFoundError:
                raise DetectionError(f"Positions for photo {idx + 1} are missing. Save the points first.")
            except ValueError as e:
                raise DetectionError(f"Positions for photo {idx + 1} are not valid: {e}")
        return list(self._photos), positions

    # ----- colours -------------------------------------------------------------
    def color_detector(self) -> Dict[str, Any]:
        """Detect the 54 colours in the two photos of this session."""
        try:
            images, positions = self._photos_and_positions()
            result = self._detector.detect(images, positions)
        except DetectionError as e:
            return _err(str(e))
        except Exception as e:  # pragma: no cover - unexpected
            logger.exception("Colour detection failed")
            return _err(f"Colour detection failed: {e}")
        out = result.to_dict()
        out["ok"] = True
        out["calibration"] = self._detector.status()
        return out

    def calibrate_colors(self, mapping: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """Calibrate with the two photos and the colours the user confirmed."""
        if mapping is not None and not isinstance(mapping, dict):
            return _err("mapping must be an object")
        try:
            images, positions = self._photos_and_positions()
            self._detector.calibrate(images, positions, mapping)
        except DetectionError as e:
            return _err(str(e))
        except Exception as e:  # pragma: no cover - unexpected
            logger.exception("Calibration failed")
            return _err(f"Calibration failed: {e}")
        return {"ok": True, "calibration": self._detector.status()}

    # ----- camera ----------------------------------------------------------------
    def set_camera_resolution(self, w: int, h: int) -> Dict[str, Any]:
        try:
            w, h = int(w), int(h)
        except (TypeError, ValueError):
            return _err("width and height must be numbers")
        if (w, h) not in SUPPORTED_RESOLUTIONS:
            return _err(f"Unsupported resolution {w}x{h}")
        actual = self._camera.set_resolution(w, h)
        return {"ok": True, "requested": [w, h], "resolution": list(actual),
                "exact": tuple(actual) == (w, h)}

    def set_stream_params(self, width: int = 640, height: int = 360,
                          fps: int = MJPEG_FPS, quality: int = MJPEG_JPEG_QUALITY) -> Dict[str, Any]:
        try:
            w = max(160, min(1920, int(width)))
            h = max(120, min(1080, int(height)))
            fps = max(1, min(30, int(fps)))
            quality = max(10, min(95, int(quality)))
        except (TypeError, ValueError):
            return _err("stream parameters must be numbers")
        self._stream_size = (w, h)
        self._stream_fps = fps
        self._stream_quality = quality
        return {"ok": True, "width": w, "height": h, "fps": fps, "quality": quality}

    def switch_camera(self) -> Dict[str, Any]:
        ok = self._camera.open_next()
        w, h = self._camera.resolution()
        if not ok:
            return _err("No camera found", index=self._camera.index)
        return {"ok": True, "index": self._camera.index, "resolution": [w, h]}

    # ----- robot -----------------------------------------------------------------
    def connect_arduino(self) -> Dict[str, Any]:
        if not self._motion_lock.acquire(blocking=False):
            return _err("The robot is busy")
        try:
            status = self._motors.connect()
        finally:
            self._motion_lock.release()
        return {"ok": status.connected, "status": status.to_dict(),
                **({} if status.connected else {"error": "No robot found; running in simulated mode"})}

    def set_move_duration(self, ms: int) -> Dict[str, Any]:
        try:
            ms = int(ms)
        except (TypeError, ValueError):
            return _err("duration must be a number")
        ms = max(MIN_MOVE_DURATION_MS, min(MAX_MOVE_DURATION_MS, ms))
        with self._motion_lock:  # wait for a running sequence
            try:
                stored = self._motors.set_move_duration(ms)
            except MotorError as e:
                return _err(str(e), move_duration_ms=self._motors.move_duration_ms)
        return {"ok": True, "move_duration_ms": stored, "step_delay_us": self._motors.step_delay_us}

    def send_sequence(self, moves: str) -> Dict[str, Any]:
        """Run moves on the robot and update the cube state.

        Answers ``{"ok": True, "simulated": bool, "moves": [...]}``. When the
        robot does not confirm, ``ok`` is False and the cube state is left as
        only advanced by the moves the robot confirmed before the error
        (``confirmed_moves``). Moves sent in the same line as the failing one
        may or may not have been done: check the cube.
        """
        try:
            tokens = cube_model.parse_moves(str(moves))
        except ValueError as e:
            return _err(str(e))
        if not self._motion_lock.acquire(blocking=False):
            return _err("The robot is busy")
        try:
            try:
                physical = self._motors.send_sequence(tokens)
            except MotorError as e:
                logger.warning("Robot error: %s", e)
                done = tokens[:e.confirmed]
                if done:
                    self._solver.cube_state.apply_sequence(" ".join(done))
                return _err(str(e), confirmed_moves=done)
            self._solver.cube_state.apply_sequence(" ".join(tokens))
        finally:
            self._motion_lock.release()
        return {"ok": True, "simulated": not physical and bool(tokens), "moves": tokens}

    def test_motors(self) -> Dict[str, Any]:
        if not self._motion_lock.acquire(blocking=False):
            return _err("The robot is busy")
        try:
            if not self._motors.connected:
                return _err("The robot is not connected", simulated=True)
            self._motors.test_all_motors()
        except MotorError as e:
            return _err(str(e))
        finally:
            self._motion_lock.release()
        return {"ok": True}

    def scramble(self, num_moves: int = 20) -> Dict[str, Any]:
        """A random scramble (not executed; the page runs it move by move)."""
        try:
            n = max(1, min(MAX_SCRAMBLE_MOVES, int(num_moves)))
        except (TypeError, ValueError):
            return _err("num_moves must be a number")
        moves = self._motors.scramble(n)
        return {"ok": True, "moves": " ".join(moves)}

    # ----- cube state and solving -----------------------------------------------
    def _state_dict(self) -> Dict[str, Any]:
        cs = self._solver.cube_state
        return {"facelets": cs.face_status, "color_str": cs.color_status, "solved": cs.is_solved()}

    def solve(self, mapping: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """Solve a scanned mapping (``{'U1': 'B', ...}``) or, without one, the current state.

        A scanned mapping becomes the new cube state when it is valid. When it
        is not, ``error`` is a short message for the user and ``labels`` the
        scanner points to check.
        """
        if mapping is not None and not isinstance(mapping, dict):
            return _err("mapping must be an object")
        ok, message = self._solver.solve(mapping)
        if not ok:
            return _err(message, labels=list(self._solver.last_problem), **self._state_dict())
        return {"ok": True, "message": message, "solution": self._solver.cube_state.solution,
                **self._state_dict()}

    def pattern_moves(self, pattern: str) -> Dict[str, Any]:
        """Moves from the current state to ``solved + pattern``."""
        try:
            cube_model.parse_moves(str(pattern))
        except ValueError as e:
            return _err(str(e))
        ok, result = self._solver.moves_to_pattern(str(pattern))
        if not ok:
            return _err(result)
        return {"ok": True, "moves": result}

    def get_cube_state(self) -> Dict[str, Any]:
        return {"ok": True, **self._state_dict()}

    def reset_cube_state(self) -> Dict[str, Any]:
        """Tell the program the physical cube is solved (nothing moves)."""
        self._solver.cube_state.reset_state()
        return {"ok": True, **self._state_dict()}

    # ----- shutdown --------------------------------------------------------------
    def shutdown(self) -> Dict[str, Any]:
        """Stop the threads, release the camera and the robot, close the window."""
        if not self._running:
            return {"ok": True}
        self._running = False
        with self._stream_cond:
            self._stream_cond.notify_all()
        if self._server is not None:
            self._server.shutdown()
        self._camera.release()
        try:
            self._motors.disconnect()
        except Exception:  # pragma: no cover
            pass
        closer = self._window_closer or _close_webview_window
        try:
            closer()
        except Exception:  # pragma: no cover - no window in tests
            pass
        return {"ok": True}


def _close_webview_window() -> None:  # pragma: no cover - needs a GUI
    import webview
    for w in list(webview.windows):
        w.destroy()
