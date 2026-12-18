"""Run the Arduino firmware on this computer and talk to it like a serial port.

``build_emulator`` compiles ``src/arduino/controller/controller.ino`` together
with ``tests/firmware/arduino_stub/Arduino.h`` (a fake Arduino that records
pin changes instead of moving motors). ``EmulatedSerial`` starts that program
and offers the small part of the pyserial API that ``control.py`` uses.

Motor events come back as ``(face, clockwise, pulses, time_us)`` where
``time_us`` is the firmware's virtual clock (sum of all its delays), so the
speed formulas can be checked without hardware.
"""

from __future__ import annotations

import queue
import shutil
import subprocess
import threading
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
STUB_DIR = ROOT / "tests" / "firmware" / "arduino_stub"
EMULATOR_CPP = ROOT / "tests" / "firmware" / "emulator.cpp"
SKETCH = ROOT / "src" / "arduino" / "controller" / "controller.ino"


def compiler() -> Optional[str]:
    return shutil.which("g++") or shutil.which("clang++")


def build_emulator(out: Path, sketch: Path = SKETCH, extra_flags: Tuple[str, ...] = ()) -> Path:
    cxx = compiler()
    if cxx is None:
        raise RuntimeError("no C++ compiler available")
    cmd = [cxx, "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", *extra_flags,
           "-I", str(STUB_DIR), "-I", str(sketch.parent),
           f'-DSKETCH="{sketch}"', "-x", "c++", str(EMULATOR_CPP), "-o", str(out)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return out


Event = Tuple[str, bool, int, int]


class EmulatedSerial:
    """Minimal pyserial-like wrapper around the emulator process."""

    def __init__(self, binary: Path, read_timeout: float = 0.5):
        self.proc = subprocess.Popen([str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, bufsize=0)
        self.timeout = read_timeout
        self.lines: "queue.Queue[bytes]" = queue.Queue()
        self.events: List[Event] = []
        self.written: List[bytes] = []
        self.is_open = True
        self.overlap_errors: Optional[int] = None
        threading.Thread(target=self._pump_out, daemon=True).start()
        threading.Thread(target=self._pump_err, daemon=True).start()

    def _pump_out(self):
        for raw in iter(self.proc.stdout.readline, b""):
            self.lines.put(raw)

    def _pump_err(self):
        for raw in iter(self.proc.stderr.readline, b""):
            text = raw.decode().strip()
            if text.startswith("EV "):
                _, face, d, pulses, t = text.split()
                self.events.append((face, d == "1", int(pulses), int(t)))
            elif text.startswith("END overlap_errors="):
                self.overlap_errors = int(text.split("=")[1])

    # pyserial API used by control.py
    def write(self, data: bytes) -> int:
        self.written.append(bytes(data))
        self.proc.stdin.write(data)
        self.proc.stdin.flush()
        return len(data)

    def flush(self) -> None:
        pass

    def readline(self) -> bytes:
        try:
            return self.lines.get(timeout=self.timeout)
        except queue.Empty:
            return b""

    def reset_input_buffer(self) -> None:
        while True:
            try:
                self.lines.get_nowait()
            except queue.Empty:
                return

    def close(self) -> None:
        if self.is_open:
            self.is_open = False
            try:
                self.proc.stdin.close()
            except Exception:
                pass
            self.proc.wait(timeout=5)

    def finish(self) -> int:
        """Close the emulator and return how many overlapping-move errors it saw."""
        self.close()
        for _ in range(100):
            if self.overlap_errors is not None:
                break
            threading.Event().wait(0.01)
        return self.overlap_errors if self.overlap_errors is not None else -1
