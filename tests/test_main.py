"""Start-up choices of main.py: command-line flags and the window toolkit."""

import pytest

import main


def test_flags_defaults():
    args = main.create_arg_parser().parse_args([])
    assert args.fullscreen is True
    assert args.resizable is True
    assert args.gui is None
    assert args.debug is False


def test_flags_parsed():
    args = main.create_arg_parser().parse_args(["--no-fullscreen", "--no-resize", "--gui", "gtk", "--debug"])
    assert (args.fullscreen, args.resizable, args.gui, args.debug) == (False, False, "gtk", True)


def test_unknown_gui_is_refused():
    with pytest.raises(SystemExit):
        main.create_arg_parser().parse_args(["--gui", "tk"])


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_windows_and_macos_use_the_system_web_view(platform, monkeypatch):
    monkeypatch.setattr(main, "_has_module", lambda name: False)
    assert main.pick_gui(None, platform) is None


def test_linux_prefers_qt(monkeypatch):
    monkeypatch.setattr(main, "_has_module", lambda name: name in {"qtpy", "PySide6", "gi"})
    assert main.pick_gui(None, "linux") == "qt"


def test_linux_accepts_pyqt6(monkeypatch):
    monkeypatch.setattr(main, "_has_module", lambda name: name in {"qtpy", "PyQt6"})
    assert main.pick_gui(None, "linux") == "qt"


def test_linux_falls_back_to_gtk(monkeypatch):
    monkeypatch.setattr(main, "_has_module", lambda name: name == "gi")
    assert main.pick_gui(None, "linux") == "gtk"


def test_qtpy_alone_is_not_enough(monkeypatch):
    monkeypatch.setattr(main, "_has_module", lambda name: name == "qtpy")
    with pytest.raises(RuntimeError, match="uv sync"):
        main.pick_gui(None, "linux")


def test_requested_gui_wins(monkeypatch):
    monkeypatch.setattr(main, "_has_module", lambda name: False)
    assert main.pick_gui("gtk", "linux") == "gtk"


def test_installed_environment_has_qt_on_linux():
    # `uv sync` installs PySide6 on Linux, so the default must work there.
    if not main.sys.platform.startswith("linux"):
        pytest.skip("Linux only")
    assert main.pick_gui(None) == "qt"


def test_missing_toolkit_stops_before_the_camera_opens(monkeypatch):
    def fail(*a, **k):
        raise AssertionError("API must not be created")
    monkeypatch.setattr(main, "API", fail)
    monkeypatch.setattr(main, "_has_module", lambda name: False)
    monkeypatch.setattr(main.sys, "platform", "linux")
    assert main.main(["--no-fullscreen"]) == 4
