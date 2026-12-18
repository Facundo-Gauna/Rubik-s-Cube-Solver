"""Tests for src/control.py (serial link to the robot).

Two kinds of serial ports are used:
* ``ScriptedSerial``: answers from a script, to test timeouts and odd replies.
* ``EmulatedSerial``: the real firmware (new or original) running in an
  emulator, see tests/firmware_emulator.py.
"""

import random
from types import SimpleNamespace

import pytest

import control
import cube_model as cm
from control import (
    FIRMWARE_LEGACY, FIRMWARE_UNKNOWN, FIRMWARE_V2, ArduinoConnector, MotorController, MotorError,
    random_scramble, reply_timeout_s, sequence_time_s, step_delay_for_duration, turn_time_s,
)


class ScriptedSerial:
    """Fake port. ``responder(line) -> list of reply lines``."""

    def __init__(self, responder):
        self.responder = responder
        self.pending = []
        self.written = []
        self.closed = False

    def write(self, data):
        line = data.decode().rstrip("\n")
        self.written.append(line)
        self.pending.extend(self.responder(line))
        return len(data)

    def flush(self):
        pass

    def readline(self):
        if self.pending:
            return (self.pending.pop(0) + "\n").encode()
        return b""

    def reset_input_buffer(self):
        self.pending.clear()

    def close(self):
        self.closed = True


def ports(*devices):
    return lambda: [SimpleNamespace(device=d, vid=0x2341, pid=0x42, serial_number="x", product="Mega",
                                    manufacturer="Arduino", description="", hwid="") for d in devices]


def controller(factory, devices=("/dev/ttyACM0",), **kw):
    return MotorController(serial_factory=factory, connector=ArduinoConnector(list_ports=ports(*devices)),
                           boot_wait_s=0, identify_timeout_s=0.3, **kw)


# ----- timing model ---------------------------------------------------------

def test_step_delay_formula():
    assert step_delay_for_duration(400) == 175
    assert step_delay_for_duration(50) == control.MIN_STEP_DELAY_US
    assert step_delay_for_duration(10**6) == control.MAX_STEP_DELAY_US


def test_sequence_time_counts_the_u_macro():
    d = 65
    assert sequence_time_s(["R"], d) == pytest.approx(turn_time_s(1, d))
    u = sequence_time_s(["U"], d)
    assert u == pytest.approx(9 * turn_time_s(1, d) + 4 * turn_time_s(2, d))
    assert u > 2.0  # about 2.9 s at full speed: the old 0.56 s timeout was far too short
    assert reply_timeout_s(u) > u


def test_random_scramble():
    rng = random.Random(0)
    moves = random_scramble(200, rng)
    assert len(moves) == 200
    cm.parse_moves(" ".join(moves))
    assert all(a[0] != b[0] for a, b in zip(moves, moves[1:]))
    assert random_scramble(0) == []


# ----- port discovery -------------------------------------------------------

def test_connector_prefers_known_vid_pid_and_keywords():
    plist = [
        SimpleNamespace(device="/dev/ttyS0", vid=None, pid=None, description="ttyS0", hwid=""),
        SimpleNamespace(device="/dev/ttyUSB0", vid=0x1A86, pid=0x7523, description="USB2.0-Serial", hwid=""),
    ]
    assert ArduinoConnector(list_ports=lambda: plist).list_candidates() == ["/dev/ttyUSB0"]
    plist2 = [SimpleNamespace(device="COM5", vid=None, pid=None, description="Arduino Mega 2560", hwid="")]
    assert ArduinoConnector(list_ports=lambda: plist2).list_candidates() == ["COM5"]
    assert ArduinoConnector(list_ports=lambda: []).list_candidates() == []


# ----- connection -------------------------------------------------------------

def test_no_port_means_simulated():
    mc = controller(lambda p, b: None, devices=())
    st = mc.connect()
    assert st.simulated and not st.connected
    assert mc.send_sequence("R U") is False
    assert mc.test_all_motors() is False


def test_simulated_still_rejects_invalid_moves():
    mc = controller(lambda p, b: None, devices=())
    mc.connect()
    with pytest.raises(ValueError):
        mc.send_sequence("R Q")


def test_port_that_cannot_open_is_skipped():
    def factory(port, baud):
        raise OSError("busy")
    st = controller(factory).connect()
    assert st.simulated


def test_unknown_device_on_single_port_is_used_with_warning():
    ser = ScriptedSerial(lambda line: ["OK"] if line != "S?" else [])
    mc = controller(lambda p, b: ser)
    st = mc.connect()
    assert st.connected and st.firmware == FIRMWARE_UNKNOWN
    assert mc.send_sequence("R") is True


def test_silent_ports_are_closed_when_there_are_several():
    made = []

    def factory(port, baud):
        s = ScriptedSerial(lambda line: [])
        made.append(s)
        return s
    st = controller(factory, devices=("/dev/a", "/dev/b")).connect()
    assert st.simulated
    assert all(s.closed for s in made)


def test_second_port_that_answers_is_chosen():
    def factory(port, baud):
        if port == "/dev/a":
            return ScriptedSerial(lambda line: [])
        return ScriptedSerial(lambda line: ["OK RUBIK v2 65"] if line == "S?" else
                              (["OK S400 175"] if line.startswith("S") else ["OK"]))
    mc = controller(factory, devices=("/dev/a", "/dev/b"))
    st = mc.connect()
    assert st.port == "/dev/b" and st.firmware == FIRMWARE_V2
    assert st.step_delay_us == 175  # the default duration was sent on connect


# ----- replies -------------------------------------------------------------------

def v2_script(extra=None):
    def respond(line):
        if extra:
            r = extra(line)
            if r is not None:
                return r
        if line == "S?":
            return ["OK RUBIK v2 65"]
        if line.startswith("S"):
            ms = int(line[1:])
            return [f"OK S{ms} {step_delay_for_duration(ms)}"]
        return ["OK"]
    return respond


def test_noise_lines_are_skipped():
    ser = ScriptedSerial(v2_script(lambda line: ["debug: hello", "OK"] if line == "R" else None))
    mc = controller(lambda p, b: ser)
    mc.connect()
    assert mc.send_sequence("R") is True


def test_err_reply_raises():
    ser = ScriptedSerial(v2_script(lambda line: ["ERR invalid command at column 0"] if line == "F" else None))
    mc = controller(lambda p, b: ser)
    mc.connect()
    with pytest.raises(MotorError, match="ERR"):
        mc.send_sequence("F")


def test_timeout_raises_and_reports_confirmed_moves(monkeypatch):
    monkeypatch.setattr(control, "reply_timeout_s", lambda expected: 0.2)
    calls = {"n": 0}

    def extra(line):
        if line.startswith(("R", "F")) and line != "S?":
            calls["n"] += 1
            return ["OK"] if calls["n"] == 1 else []
        return None
    ser = ScriptedSerial(v2_script(extra))
    mc = controller(lambda p, b: ser)
    mc.connect()
    seq = ["R"] * 20 + ["F"] * 5
    with pytest.raises(MotorError) as info:
        mc.send_sequence(seq)
    assert info.value.confirmed == 20
    assert "20 of 25" in str(info.value)


def test_long_sequences_are_split():
    ser = ScriptedSerial(v2_script())
    mc = controller(lambda p, b: ser)
    mc.connect()
    seq = random_scramble(45, random.Random(1))
    assert mc.send_sequence(seq) is True
    lines = [w for w in ser.written if w not in ("S?",) and not w.startswith("S")]
    assert [len(w.split()) for w in lines] == [20, 20, 5]
    assert " ".join(lines) == " ".join(seq)


def test_invalid_moves_are_never_sent():
    ser = ScriptedSerial(v2_script())
    mc = controller(lambda p, b: ser)
    mc.connect()
    before = list(ser.written)
    with pytest.raises(ValueError):
        mc.send_sequence("R U X")
    assert ser.written == before


def test_empty_sequence_sends_nothing():
    ser = ScriptedSerial(v2_script())
    mc = controller(lambda p, b: ser)
    mc.connect()
    before = list(ser.written)
    assert mc.send_sequence("") is True
    assert ser.written == before


def test_set_move_duration_clamps_and_sends_to_v2():
    ser = ScriptedSerial(v2_script())
    mc = controller(lambda p, b: ser)
    mc.connect()
    assert mc.set_move_duration(10) == control.MIN_MOVE_DURATION_MS
    assert mc.set_move_duration(10**6) == control.MAX_MOVE_DURATION_MS
    assert mc.set_move_duration(1000) == 1000
    assert ser.written[-1] == "S1000" and mc.step_delay_us == 550


def test_disconnect():
    ser = ScriptedSerial(v2_script())
    mc = controller(lambda p, b: ser)
    mc.connect()
    mc.disconnect()
    assert ser.closed and mc.simulated and mc.status().port is None


# ----- with the real firmware in the emulator -------------------------------------

def test_with_new_firmware(serial_v2):
    mc = controller(lambda p, b: serial_v2)
    st = mc.connect()
    assert st.firmware == FIRMWARE_V2 and st.step_delay_us == 175  # 400 ms default
    assert mc.send_sequence("R U F2 D' L B2") is True
    assert mc.set_move_duration(1000) == 1000 and mc.step_delay_us == 550
    assert mc.test_all_motors() is True
    assert serial_v2.finish() == 0
    faces = [e[0] for e in serial_v2.events]
    assert faces[:1] == ["R"] and len(faces) == 1 + 13 + 4 + 10


def test_moves_reach_the_motors_in_order(serial_v2):
    mc = controller(lambda p, b: serial_v2)
    mc.connect()
    seq = random_scramble(30, random.Random(5))
    seq = [m for m in seq if m[0] != "U"]
    mc.send_sequence(seq)
    serial_v2.finish()
    got = [f + ("2" if p == 1600 else ("" if cw else "'")) for f, cw, p, _ in serial_v2.events]
    assert got == seq


def test_with_original_firmware(serial_legacy):
    mc = controller(lambda p, b: serial_legacy)
    st = mc.connect()
    assert st.firmware == FIRMWARE_LEGACY
    assert st.step_delay_us is None
    assert mc.send_sequence("R U' F2") is True
    # the speed is not sent to the old firmware, because of its bug
    mc.set_move_duration(800)
    assert not any(w.startswith(b"S4") or w.startswith(b"S8") for w in serial_legacy.written)
    assert serial_legacy.finish() == 0
