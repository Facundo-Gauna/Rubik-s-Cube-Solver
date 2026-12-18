"""
control.py — serial link to the robot's Arduino
===============================================

* ``ArduinoConnector`` lists serial ports that look like an Arduino (by USB
  VID/PID, then by description keywords).
* ``MotorController`` opens the port, identifies the firmware and sends
  commands, one at a time, waiting for the reply of each.

Protocol (see docs/serial-protocol.md)
--------------------------------------

Firmware v2 (``src/arduino/controller``) answers every command with exactly
one line:

* ``R U' F2 ...`` -> ``OK`` once every move is done, or ``ERR <reason>``
  (then nothing moved);
* ``T``           -> ``OK`` after the motor test;
* ``S<ms>``       -> ``OK S<ms> <step_delay_us>``;
* ``S?``          -> ``OK RUBIK v2 <step_delay_us>``.

The original firmware ("legacy") is still supported: it answers ``SERR`` to
``S?`` (that is how it is recognised), ``OK`` to moves and ``T``, and two
lines to ``S<ms>``. Its speed formula has a bug that makes every move take
about 3.3 s after any ``S`` command, so the speed is **not** sent to it; the
app logs a warning asking to flash the new firmware.

Rules that keep the link in sync
--------------------------------

* All serial I/O goes through one lock, so a speed change can never be
  written in the middle of a move sequence.
* Before each command the input buffer is emptied, so a late reply from an
  earlier command cannot be taken as the answer to this one.
* Replies are matched exactly (``OK`` / ``OK ...`` / ``ERR ...``), never with
  "contains ok".
* The time to wait for ``OK`` is computed from the moves sent and the motor
  speed (a ``U`` costs 13 face turns because the robot has no U motor).
* When no Arduino is found the controller runs in *simulated* mode and says
  so in ``status()``; it never pretends that the robot moved.

-------------------------------------------------------------------------------

Copyright (c) 2025 Facundo Gauna & Ulises Carnevale. Licensed under MIT License.
"""

from __future__ import annotations

import logging
import random
import threading
import time
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence, Tuple, Union

import cube_model
from config import DEFAULT_MOVE_DURATION_MS, MAX_MOVE_DURATION_MS, MIN_MOVE_DURATION_MS

try:  # pyserial is needed for the real robot, not for the tests
    import serial
    import serial.tools.list_ports
except ImportError:  # pragma: no cover
    serial = None

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

DEFAULT_BAUD = 115200

# Must match src/arduino/controller/protocol.h
STEP_90 = 800
DEFAULT_STEP_DELAY_US = 65
MIN_STEP_DELAY_US = 65
MAX_STEP_DELAY_US = 2000
SETTLE_MS = 100
WAIT_TIME_MS = 20
LEGACY_STEP_DELAY_US = MAX_STEP_DELAY_US  # worst case for the old firmware

# Longest line sent at once. Long sequences are split; the firmware buffer is
# 256 bytes (1024 in the legacy firmware).
MAX_MOVES_PER_LINE = 20

# Time the Arduino Mega needs to reboot after the port is opened (opening the
# port resets the board) and the time given to it to answer "S?".
BOOT_WAIT_S = 2.0
IDENTIFY_TIMEOUT_S = 2.5

FIRMWARE_V2 = "v2"
FIRMWARE_LEGACY = "legacy"
FIRMWARE_UNKNOWN = "unknown"


class MotorError(RuntimeError):
    """A command could not be completed (no reply, ERR reply, I/O error).

    ``confirmed`` is the number of moves of the sequence that the robot had
    already confirmed when the error happened (0 for other commands).
    """

    def __init__(self, message: str, confirmed: int = 0):
        super().__init__(message)
        self.confirmed = confirmed


class ArduinoConnectorError(MotorError):
    """No usable serial port."""


# ---------------------------------------------------------------------------
# Timing model (same formulas as the firmware)
# ---------------------------------------------------------------------------

def step_delay_for_duration(duration_ms: int) -> int:
    """Python copy of ``rubik::step_delay_for_duration`` in protocol.h."""
    overhead = SETTLE_MS + WAIT_TIME_MS
    if duration_ms <= overhead:
        return MIN_STEP_DELAY_US
    sd = (duration_ms - overhead) * 1000 // (2 * STEP_90)
    return int(min(MAX_STEP_DELAY_US, max(MIN_STEP_DELAY_US, sd)))


def turn_time_s(quarter_turns: int, step_delay_us: int) -> float:
    """Seconds the firmware needs for one motor turn of ``quarter_turns`` x 90°."""
    return (2 * STEP_90 * quarter_turns * step_delay_us) / 1e6 + (SETTLE_MS + WAIT_TIME_MS) / 1000.0


def sequence_time_s(moves: Iterable[str], step_delay_us: int) -> float:
    """Expected seconds to execute ``moves`` on the robot."""
    total = 0.0
    for mv in moves:
        quarters = 2 if mv.endswith("2") else 1
        if mv[0] == "U":
            # L R B2 F2 L' R' (D) L R B2 F2 L' R'
            total += 8 * turn_time_s(1, step_delay_us) + 4 * turn_time_s(2, step_delay_us)
            total += turn_time_s(quarters, step_delay_us)
        else:
            total += turn_time_s(quarters, step_delay_us)
    return total


def reply_timeout_s(expected_s: float) -> float:
    """Generous timeout around an expected duration."""
    return expected_s * 1.5 + 2.0


def random_scramble(num_moves: int, rng: Optional[random.Random] = None) -> List[str]:
    """Random scramble with no two consecutive moves on the same face."""
    rng = rng or random.Random()
    moves: List[str] = []
    last_face = ""
    for _ in range(max(0, int(num_moves))):
        face = rng.choice([f for f in "URFDLB" if f != last_face])
        moves.append(face + rng.choice(["", "'", "2"]))
        last_face = face
    return moves


# ---------------------------------------------------------------------------
# Port discovery
# ---------------------------------------------------------------------------

class ArduinoConnector:
    """Find serial ports that look like an Arduino."""

    DEFAULT_ACCEPTED_VID_PID: Sequence[Tuple[int, Optional[int]]] = (
        (0x2341, None),     # Official Arduino
        (0x2A03, None),     # Arduino.org
        (0x1A86, 0x7523),   # CH340 (common Mega clones)
        (0x0403, 0x6001),   # FTDI
        (0x10C4, 0xEA60),   # CP210x
        (0x067B, 0x2303),   # Prolific
    )
    DEFAULT_KEYWORDS: Sequence[str] = ("arduino", "mega", "ch340", "usb-serial", "usb serial")

    def __init__(self,
                 accepted_vid_pid: Optional[Sequence[Tuple[int, Optional[int]]]] = None,
                 keywords: Optional[Sequence[str]] = None,
                 list_ports: Optional[Callable[[], list]] = None):
        self.accepted_vid_pid = tuple(accepted_vid_pid or self.DEFAULT_ACCEPTED_VID_PID)
        self.keywords = tuple(k.lower() for k in (keywords or self.DEFAULT_KEYWORDS))
        self._list_ports = list_ports

    def _ports(self) -> list:
        if self._list_ports is not None:
            return list(self._list_ports())
        if serial is None:
            return []
        return list(serial.tools.list_ports.comports())

    def _matches_vid_pid(self, vid, pid) -> bool:
        if vid is None:
            return False
        return any(vid == v and (p is None or pid == p) for v, p in self.accepted_vid_pid)

    @staticmethod
    def _score(p) -> tuple:
        s = 0
        if getattr(p, "serial_number", None):
            s += 100
        if getattr(p, "product", None):
            s += 10
        if getattr(p, "manufacturer", None):
            s += 5
        dev = (getattr(p, "device", "") or "").lower()
        if dev.startswith(("/dev/ttyacm", "/dev/ttyusb")) or "usbserial" in dev or "cu.usb" in dev:
            s += 1
        return (-s, len(dev))

    def list_candidates(self) -> List[str]:
        """Device names of likely Arduino ports, best first."""
        ports = self._ports()
        found = [p for p in ports if self._matches_vid_pid(getattr(p, "vid", None), getattr(p, "pid", None))]
        if not found:
            for p in ports:
                text = " ".join(str(getattr(p, a, "") or "") for a in
                                ("description", "product", "manufacturer", "hwid")).lower()
                if any(k in text for k in self.keywords):
                    found.append(p)
        found.sort(key=self._score)
        return [p.device for p in found]


# ---------------------------------------------------------------------------
# Motor controller
# ---------------------------------------------------------------------------

def _open_serial(port: str, baudrate: int):
    if serial is None:  # pragma: no cover
        raise ArduinoConnectorError("pyserial is not installed")
    return serial.Serial(port, baudrate, timeout=0.1, write_timeout=2.0)


@dataclass
class ControllerStatus:
    connected: bool
    simulated: bool
    port: Optional[str]
    firmware: Optional[str]
    move_duration_ms: int
    step_delay_us: Optional[int]

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class MotorController:
    """Sends commands to the robot and waits for each reply.

    The blocking methods (``send_sequence``, ``test_all_motors``) may take
    seconds or minutes: call them from a worker thread, never from the UI.
    """

    def __init__(self,
                 port: Optional[str] = None,
                 baudrate: int = DEFAULT_BAUD,
                 serial_factory: Callable[[str, int], object] = _open_serial,
                 connector: Optional[ArduinoConnector] = None,
                 boot_wait_s: float = BOOT_WAIT_S,
                 identify_timeout_s: float = IDENTIFY_TIMEOUT_S):
        self.requested_port = port
        self.baudrate = baudrate
        self._serial_factory = serial_factory
        self._connector = connector or ArduinoConnector()
        self._boot_wait_s = boot_wait_s
        self._identify_timeout_s = identify_timeout_s
        self._io_lock = threading.RLock()

        self.ser = None
        self.port: Optional[str] = None
        self.firmware: Optional[str] = None
        self.simulated = True
        self.move_duration_ms = DEFAULT_MOVE_DURATION_MS
        self.step_delay_us: Optional[int] = None

    # ----- connection --------------------------------------------------------
    @property
    def connected(self) -> bool:
        return self.ser is not None and not self.simulated

    def status(self) -> ControllerStatus:
        return ControllerStatus(
            connected=self.connected,
            simulated=self.simulated,
            port=self.port,
            firmware=self.firmware,
            move_duration_ms=self.move_duration_ms,
            step_delay_us=self.step_delay_us,
        )

    def connect(self) -> ControllerStatus:
        """Find the robot and open it. Falls back to simulated mode.

        A port is used when its firmware answers ``S?`` (v2 or legacy). If
        nothing answers and there is exactly one candidate port, it is used
        anyway as ``unknown`` firmware, with a warning.
        """
        with self._io_lock:
            self.disconnect()
            candidates = [self.requested_port] if self.requested_port else self._connector.list_candidates()
            if not candidates:
                logger.warning("No Arduino found; running in simulated mode")
                return self.status()
            fallback = None
            for port in candidates:
                try:
                    ser = self._serial_factory(port, self.baudrate)
                except Exception as e:
                    logger.warning("Cannot open %s: %s", port, e)
                    continue
                firmware, delay = self._identify(ser)
                if firmware is not None:
                    self._attach(ser, port, firmware, delay)
                    return self.status()
                if len(candidates) == 1:
                    fallback = (ser, port)
                else:
                    self._safe_close(ser)
            if fallback is not None:
                logger.warning("The device on %s did not identify itself; using it anyway. "
                               "Flash src/arduino/controller to get the v2 protocol.", fallback[1])
                self._attach(fallback[0], fallback[1], FIRMWARE_UNKNOWN, None)
            else:
                logger.warning("No robot answered; running in simulated mode")
            return self.status()

    def _attach(self, ser, port: str, firmware: str, delay: Optional[int]) -> None:
        self.ser = ser
        self.port = port
        self.firmware = firmware
        self.simulated = False
        self.step_delay_us = delay if firmware == FIRMWARE_V2 else None
        logger.info("Robot connected on %s (firmware %s)", port, firmware)
        if firmware == FIRMWARE_LEGACY:
            logger.warning("Old firmware detected: moves work, but the speed setting is ignored "
                           "because of a bug in that firmware. Flash src/arduino/controller.")
        if firmware == FIRMWARE_V2:
            try:
                self._send_speed(self.move_duration_ms)
            except MotorError as e:
                logger.warning("Could not set the move duration: %s", e)

    def _identify(self, ser) -> Tuple[Optional[str], Optional[int]]:
        """Send ``S?`` once the board has booted and read its answer."""
        if self._boot_wait_s:
            time.sleep(self._boot_wait_s)
        deadline = time.monotonic() + self._identify_timeout_s
        try:
            self._reset_input(ser)
            ser.write(b"S?\n")
            ser.flush()
            while time.monotonic() < deadline:
                line = self._readline(ser)
                if line is None:
                    continue
                if line.startswith("OK RUBIK"):
                    parts = line.split()
                    delay = None
                    if len(parts) >= 4 and parts[3].isdigit():
                        delay = int(parts[3])
                    return FIRMWARE_V2, delay
                if line == "SERR":
                    return FIRMWARE_LEGACY, None
        except Exception as e:
            logger.debug("Identify failed: %s", e)
        return None, None

    def disconnect(self) -> None:
        with self._io_lock:
            if self.ser is not None:
                self._safe_close(self.ser)
            self.ser = None
            self.port = None
            self.firmware = None
            self.simulated = True
            self.step_delay_us = None

    close = disconnect

    @staticmethod
    def _safe_close(ser) -> None:
        try:
            ser.close()
        except Exception:
            pass

    # ----- low level I/O -----------------------------------------------------
    @staticmethod
    def _reset_input(ser) -> None:
        try:
            ser.reset_input_buffer()
        except Exception:
            pass

    @staticmethod
    def _readline(ser) -> Optional[str]:
        raw = ser.readline()
        if not raw:
            return None
        return raw.decode("ascii", errors="replace").strip()

    def _command(self, line: str, timeout_s: float, accept: Callable[[str], bool]) -> str:
        """Send one line and return the first reply that ``accept`` likes.

        ``ERR ...`` replies raise ``MotorError``. Other lines (for example the
        second line the legacy firmware prints after ``S``) are logged and
        skipped.
        """
        if self.ser is None:
            raise MotorError("robot not connected")
        ser = self.ser
        try:
            self._reset_input(ser)
            ser.write((line + "\n").encode("ascii"))
            ser.flush()
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                reply = self._readline(ser)
                if reply is None:
                    continue
                if accept(reply):
                    return reply
                if reply.startswith("ERR") or reply == "SERR":
                    raise MotorError(f"robot rejected {line!r}: {reply}")
                logger.debug("Ignoring line from robot: %r", reply)
        except MotorError:
            raise
        except Exception as e:
            raise MotorError(f"serial error while sending {line!r}: {e}") from e
        raise MotorError(f"no reply to {line!r} after {timeout_s:.1f} s")

    def _timing_delay(self) -> int:
        if self.firmware == FIRMWARE_V2 and self.step_delay_us:
            return self.step_delay_us
        return LEGACY_STEP_DELAY_US

    # ----- commands ------------------------------------------------------------
    def send_sequence(self, sequence: Union[str, Sequence[str]]) -> bool:
        """Execute moves on the robot.

        Returns ``True`` when the robot confirmed every move and ``False`` in
        simulated mode (nothing moved). Raises ``ValueError`` for invalid move
        text and ``MotorError`` when the robot does not confirm.
        """
        text = sequence if isinstance(sequence, str) else " ".join(sequence)
        moves = cube_model.parse_moves(text)
        if self.simulated:
            if moves:
                logger.debug("[simulated] %s", " ".join(moves))
            return False
        if not moves:
            return True
        with self._io_lock:
            delay = self._timing_delay()
            for start in range(0, len(moves), MAX_MOVES_PER_LINE):
                chunk = moves[start:start + MAX_MOVES_PER_LINE]
                timeout = reply_timeout_s(sequence_time_s(chunk, delay))
                try:
                    self._command(" ".join(chunk), timeout, lambda r: r == "OK")
                except MotorError as e:
                    raise MotorError(f"{e} ({start} of {len(moves)} moves were confirmed)",
                                     confirmed=start) from e
        return True

    def test_all_motors(self) -> bool:
        """Run the firmware test (each motor 360° and back). ``False`` when simulated."""
        if self.simulated:
            return False
        with self._io_lock:
            expected = 10 * turn_time_s(4, self._timing_delay())
            self._command("T", reply_timeout_s(expected), lambda r: r == "OK")
        return True

    def set_move_duration(self, ms: int) -> int:
        """Set the time of one quarter turn. Returns the value stored.

        It is sent to firmware v2 at once (waiting for any running sequence to
        finish first). The legacy firmware is left at its default speed.
        """
        ms = int(min(MAX_MOVE_DURATION_MS, max(MIN_MOVE_DURATION_MS, int(ms))))
        self.move_duration_ms = ms
        if self.connected and self.firmware == FIRMWARE_V2:
            with self._io_lock:
                self._send_speed(ms)
        return ms

    def _send_speed(self, ms: int) -> None:
        reply = self._command(f"S{ms}", 3.0, lambda r: r.startswith("OK S"))
        parts = reply.split()
        if len(parts) >= 3 and parts[2].isdigit():
            self.step_delay_us = int(parts[2])
        else:
            self.step_delay_us = step_delay_for_duration(ms)

    @staticmethod
    def scramble(num_moves: int) -> List[str]:
        return random_scramble(num_moves)


if __name__ == "__main__":  # pragma: no cover - manual check with the robot
    import argparse

    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Talk to the robot from the command line")
    parser.add_argument("--port", help="serial port (default: auto-detect)")
    parser.add_argument("--test", action="store_true", help="run the motor test")
    parser.add_argument("moves", nargs="*", help="moves to send, e.g. R U R' U'")
    args = parser.parse_args()

    ctrl = MotorController(port=args.port)
    print(ctrl.connect().to_dict())
    if args.test:
        print("Test:", ctrl.test_all_motors())
    if args.moves:
        print("Moves:", ctrl.send_sequence(" ".join(args.moves)))
    ctrl.disconnect()
