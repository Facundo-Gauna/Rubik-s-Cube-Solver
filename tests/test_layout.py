"""The page in the real window: no button is hidden, cut or covered.

Runs tests/layout_check.py (the app's page in pywebview with Qt, a fake
camera and no robot) at the smallest window the app allows, at the normal
window of ``--no-fullscreen``, at a common laptop size and in full screen,
in both themes. It goes through the main screen, Settings, Patterns and the
three scanner steps, also with an error message on screen.

Each run opens a real window for some seconds, so these tests only run when
asked::

    RUBIK_LAYOUT_TESTS=1 uv run pytest tests/test_layout.py
    # on Linux without opening windows on your screen:
    RUBIK_LAYOUT_TESTS=1 xvfb-run -a -s "-screen 0 1920x1080x24" uv run pytest tests/test_layout.py

They need Linux with a screen (real or Xvfb) and Qt (installed by ``uv sync``).
"""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent

CASES = [
    # (width, height, fullscreen, theme)
    (1024, 700, False, "dark"),     # smallest window (min_size in main.py)
    (1024, 700, False, "light"),
    (1280, 800, False, "dark"),     # --no-fullscreen
    (1366, 768, False, "light"),    # common laptop screen
    (1920, 1080, True, "dark"),     # full screen (the default)
    (1920, 1080, True, "light"),
]


def _skip_reason():
    if os.environ.get("RUBIK_LAYOUT_TESTS") != "1":
        return "set RUBIK_LAYOUT_TESTS=1 to run the window layout tests"
    if not sys.platform.startswith("linux"):
        return "the layout tests use Qt on Linux"
    if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        return "no screen (use xvfb-run)"
    if importlib.util.find_spec("PySide6") is None or importlib.util.find_spec("qtpy") is None:
        return "Qt (PySide6) is not installed: run uv sync"
    return None


@pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or "")
@pytest.mark.parametrize("width,height,fullscreen,theme", CASES)
def test_every_button_can_be_seen_and_pressed(width, height, fullscreen, theme):
    cmd = [sys.executable, str(HERE / "layout_check.py"), "--width", str(width), "--height", str(height),
           "--theme", theme] + (["--fullscreen"] if fullscreen else [])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert lines, f"no result (exit {proc.returncode}):\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
    result = json.loads(lines[-1][len("RESULT "):])
    assert result["error"] is None, result["error"]
    expected = {"main", "settings", "patterns", "scan-step1", "scan-step2", "scan-step3", "scan-step3-error"}
    assert set(result["steps"]) == expected
    problems = {step: found for step, found in result["steps"].items() if found}
    assert not problems, json.dumps(problems, indent=1)
