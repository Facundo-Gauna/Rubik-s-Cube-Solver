"""Shared pytest set-up.

* Makes ``src/`` importable the same way the app does (``python src/main.py``).
* Builds the firmware emulators once per test run (skipped when there is no
  C++ compiler).
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
TESTS = ROOT / "tests"
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import firmware_emulator  # noqa: E402


@pytest.fixture(scope="session")
def emulator_v2(tmp_path_factory):
    """Path of the emulator built from the current firmware (src/arduino/controller)."""
    if firmware_emulator.compiler() is None:
        pytest.skip("no C++ compiler")
    out = tmp_path_factory.mktemp("fw") / "controller_v2"
    return firmware_emulator.build_emulator(out)


@pytest.fixture(scope="session")
def emulator_legacy(tmp_path_factory):
    """Path of the emulator built from the original firmware (tests/firmware/legacy_controller.ino)."""
    if firmware_emulator.compiler() is None:
        pytest.skip("no C++ compiler")
    out = tmp_path_factory.mktemp("fw") / "controller_legacy"
    return firmware_emulator.build_emulator(
        out, sketch=firmware_emulator.ROOT / "tests" / "firmware" / "legacy_controller.ino",
        extra_flags=("-Wno-unused-parameter", "-Wno-unused-variable", "-Wno-sign-compare",
                     "-Wno-unused-but-set-variable"))


@pytest.fixture
def serial_v2(emulator_v2):
    ser = firmware_emulator.EmulatedSerial(emulator_v2)
    yield ser
    ser.close()


@pytest.fixture
def serial_legacy(emulator_legacy):
    ser = firmware_emulator.EmulatedSerial(emulator_legacy)
    yield ser
    ser.close()
