"""Tests of the robot firmware without the robot.

* ``protocol.h`` is compiled and unit tested on this computer.
* The whole sketch runs in an emulator (``tests/firmware``) that records
  which motor turns, in which direction, how many pulses and when. The new
  firmware is compared move by move with the original one, so the motors do
  exactly what they did before for every valid command.

What this can't check (see docs/hardware-testing.md): that the motors keep up
at the default speed, the real wiring and the real timing of the Mega.
"""

import subprocess

import pytest

import cube_model as cm
from control import step_delay_for_duration
from firmware_emulator import ROOT, EmulatedSerial, compiler

QUARTER = 800
SETTLE_US = 120_000


def test_protocol_host_unit_tests(tmp_path):
    cxx = compiler()
    if cxx is None:
        pytest.skip("no C++ compiler")
    exe = tmp_path / "test_protocol"
    subprocess.run([cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                    "-I", str(ROOT / "src" / "arduino" / "controller"),
                    str(ROOT / "tests" / "firmware" / "test_protocol.cpp"), "-o", str(exe)],
                   check=True, capture_output=True, text=True)
    out = subprocess.run([str(exe)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "ALL OK" in out.stdout


def run(binary, text):
    """Feed ``text`` to a fresh emulator; return (reply lines, events, overlap errors)."""
    ser = EmulatedSerial(binary, read_timeout=0.05)
    ser.write(text.encode())
    overlaps = ser.finish()
    lines = []
    while True:
        raw = ser.readline()
        if not raw:
            break
        lines.append(raw.decode().strip())
    return lines, [e[:3] for e in ser.events], overlaps, ser.events


def test_identify_and_defaults(emulator_v2):
    lines, events, overlaps, _ = run(emulator_v2, "S?\n")
    assert lines == ["OK RUBIK v2 65"]
    assert events == [] and overlaps == 0


@pytest.mark.parametrize("ms", [150, 300, 400, 1000, 5000])
def test_speed_command_matches_python_formula(emulator_v2, ms):
    lines, _, _, _ = run(emulator_v2, f"S{ms}\n")
    assert lines == [f"OK S{ms} {step_delay_for_duration(ms)}"]


@pytest.mark.parametrize("ms", [300, 400, 1000])
def test_quarter_turn_takes_the_requested_time(emulator_v2, ms):
    # Events are stamped when the driver is disabled, so the time between two
    # events is one whole move (wait + pulses + settle).
    _, _, _, events = run(emulator_v2, f"S{ms}\nR\nR\nR2\n")
    quarter = events[1][3] - events[0][3]
    half = events[2][3] - events[1][3]
    sd = step_delay_for_duration(ms)
    assert quarter == 2 * QUARTER * sd + SETTLE_US
    assert abs(quarter - ms * 1000) < 2 * QUARTER
    assert half == 2 * 2 * QUARTER * sd + SETTLE_US


@pytest.mark.parametrize("move, face, cw, pulses", [
    ("R", "R", True, 800), ("R'", "R", False, 800), ("R2", "R", True, 1600),
    ("L", "L", True, 800), ("F'", "F", False, 800), ("B2", "B", True, 1600),
    ("D", "D", True, 800), ("D'", "D", False, 800),
])
def test_single_moves(emulator_v2, move, face, cw, pulses):
    lines, events, overlaps, _ = run(emulator_v2, move + "\n")
    assert lines == ["OK"]
    assert events == [(face, cw, pulses)]
    assert overlaps == 0


def macro(cw, d_pulses):
    x1 = [("L", cw, 800), ("R", cw, 800), ("B", cw, 1600), ("F", cw, 1600),
          ("L", not cw, 800), ("R", not cw, 800)]
    return x1 + [("D", cw, d_pulses)] + x1


@pytest.mark.parametrize("move, cw, d_pulses", [("U", True, 800), ("U'", False, 800), ("U2", True, 1600)])
def test_u_is_done_with_the_macro(emulator_v2, move, cw, d_pulses):
    lines, events, overlaps, _ = run(emulator_v2, move + "\n")
    assert lines == ["OK"]
    assert events == macro(cw, d_pulses)
    assert overlaps == 0


def test_u_macro_events_have_the_effect_of_u(emulator_v2):
    for move in ("U", "U'", "U2"):
        _, events, _, _ = run(emulator_v2, move + "\n")
        state = cm.SOLVED
        for face, cw, pulses in events:
            token = face + ("2" if pulses == 1600 else ("" if cw else "'"))
            state = cm.apply_move(state, token)
        assert state == cm.apply_move(cm.SOLVED, move)


def test_invalid_line_moves_nothing(emulator_v2):
    lines, events, _, _ = run(emulator_v2, "R U X F\nR2'\nhello\n")
    assert lines == ["ERR invalid command at column 4", "ERR invalid command at column 0",
                     "ERR invalid command at column 0"]
    assert events == []


def test_windows_line_endings_and_blank_lines(emulator_v2):
    lines, events, _, _ = run(emulator_v2, "R\r\n\r\n   \nS?\r\n")
    assert lines == ["OK", "OK RUBIK v2 65"]
    assert events == [("R", True, 800)]


def test_line_too_long(emulator_v2):
    long_line = " ".join(["R"] * 200)  # 399 characters
    lines, events, _, _ = run(emulator_v2, long_line + "\nF\n")
    assert lines == ["ERR line too long", "OK"]
    assert events == [("F", True, 800)]


def test_longest_line_the_app_sends_fits(emulator_v2):
    line = " ".join(["U2"] * 20)  # MAX_MOVES_PER_LINE moves of the longest kind
    lines, events, overlaps, _ = run(emulator_v2, line + "\n")
    assert lines == ["OK"] and len(events) == 20 * 13 and overlaps == 0


def test_motor_test_command(emulator_v2):
    lines, events, overlaps, _ = run(emulator_v2, "T\n")
    assert lines == ["OK"]
    assert events == [(f, d, 3200) for f in "DFBLR" for d in (True, False)]
    assert overlaps == 0


@pytest.mark.parametrize("seq", [
    "R U R' U'",
    "F2 B2 U2 D2 R2 L2",
    "U B D' F2 D B' U' R2 D F2 D' R2 D F2 D' R2",
    " ".join(cm.VALID_MOVES),
])
def test_same_motor_moves_as_the_original_firmware(emulator_v2, emulator_legacy, seq):
    _, new, overlaps_new, _ = run(emulator_v2, seq + "\n")
    _, old, overlaps_old, _ = run(emulator_legacy, seq + "\n")
    assert new == old
    assert overlaps_new == 0 and overlaps_old == 0


def test_original_firmware_speed_bug(emulator_legacy):
    """The original "S" command made every move about 15 times slower."""
    lines, _, _, events = run(emulator_legacy, "S400\nR\n")
    assert lines[0].startswith("SOK")
    assert events[0][3] >= 2 * QUARTER * 2000  # step delay stuck at the 2000 us maximum


def test_original_firmware_does_not_identify(emulator_legacy):
    lines, _, _, _ = run(emulator_legacy, "S?\n")
    assert lines == ["SERR"]
