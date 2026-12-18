"""
main.py — Application entry point for Rubik's Cube Solver webview UI
=================================================================

This module launches the pywebview-based GUI and wires the Python <-> JS API.

Features & behavior:
 - Creates a single webview window hosting `templates/index.html`.
 - CLI flags: --debug, --fullscreen/--no-fullscreen (fullscreen is the
   default), --resizable/--no-resize, --html, --gui (qt or gtk, Linux only).
 - On Linux the window uses Qt (PySide6, installed by `uv sync`) when it is
   available; the check runs before the camera and the robot are opened.
 - Camera, preview server, solver and robot live in the API object
   (``api.py``), which exposes the methods the page calls.
 - Provides robust startup/shutdown: ensures API.shutdown() is called on exit,
   handles SIGINT/SIGTERM, and logs exceptions.
 - Debug mode is explicitly opt-in (`--debug`)

------------------------------------------------------------------

Copyright (c) 2025 Facundo Gauna & Ulises Carnevale. MIT License.
"""

from __future__ import annotations

import argparse
import atexit
import importlib.util
import logging
import signal
import sys
from pathlib import Path
from typing import Optional, Sequence

import webview

from api import API

DEFAULT_HTML = "templates/index.html"

# if --debug is used.
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("main")


def create_arg_parser() -> argparse.ArgumentParser:
    """
    Build and return the CLI argument parser.
    """
    p = argparse.ArgumentParser(
        description="Rubik's Cube Solver",
        allow_abbrev=False,
    )

    p.add_argument("--debug", action="store_true", help="Enable webview debug mode.")
    p.add_argument("--fullscreen", action=argparse.BooleanOptionalAction, default=True,
                   help="Start in fullscreen (default). Use --no-fullscreen for a normal window.")

    # Explicit flags for enabling/disabling resizable mode
    p.add_argument("--resizable", dest="resizable", action="store_true", help="Allow window resizing.")
    p.add_argument("--no-resize", dest="resizable", action="store_false", help="Disable window resizing.")
    p.set_defaults(resizable=True)

    # HTML entrypoint
    p.add_argument(
        "--html",
        default=DEFAULT_HTML,
        help="HTML file to load in the webview."
    )

    # Window toolkit (only matters on Linux)
    p.add_argument(
        "--gui",
        choices=["qt", "gtk"],
        default=None,
        help="Window toolkit on Linux. Default: Qt if installed (uv sync installs it), else GTK.",
    )

    return p


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def pick_gui(requested: Optional[str] = None, platform: Optional[str] = None) -> Optional[str]:
    """
    Choose the pywebview backend.

    Windows and macOS use the system web view, so None (pywebview's default)
    is returned. On Linux pywebview tries GTK first and prints long errors when
    it is missing, so Qt is chosen explicitly when it is installed.
    Raises RuntimeError with what to install when no toolkit is available.
    """
    if requested:
        return requested
    platform = platform or sys.platform
    if not platform.startswith("linux"):
        return None
    if _has_module("qtpy") and (_has_module("PySide6") or _has_module("PyQt6")):
        return "qt"
    if _has_module("gi"):
        return "gtk"
    raise RuntimeError(
        "No window toolkit found for pywebview. Run `uv sync` in the project folder "
        "(it installs Qt/PySide6), or see 'Installation' in README.md."
    )


def _install_signal_handlers(shutdown_callable):
    """
    Install safe signal handlers for SIGINT & SIGTERM.

    When triggered, the handler:
      - Logs the event
      - Calls the provided shutdown function
      - Exits cleanly using SystemExit
    """
    def _handler(signum, frame):
        logger.info("Received signal %s, initiating shutdown...", signum)
        try:
            shutdown_callable()
        except Exception as e:
            logger.exception("Error during shutdown handler: %s", e)
        raise SystemExit(0)

    for sig_name in ("SIGINT", "SIGTERM"):
        if hasattr(signal, sig_name):
            signal.signal(getattr(signal, sig_name), _handler)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """
    Main entry point.

    Supports direct CLI invocation or programmatic use via:
        main(["--fullscreen"])

    Returns integer exit code.
    """
    args = create_arg_parser().parse_args(argv)

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.debug("Debug mode enabled (verbose logging + webview debugging).")

    # Resolve HTML path relative to this file if not absolute
    html_path = Path(args.html)
    if not html_path.is_absolute():
        html_path = (Path(__file__).parent / html_path).resolve()

    if not html_path.exists():
        logger.error("HTML file not found: %s", html_path)
        return 2

    # Check the window toolkit before the camera and the robot are opened.
    try:
        gui = pick_gui(args.gui)
    except RuntimeError as e:
        logger.error("%s", e)
        return 4

    api: Optional[API] = None
    try:
        api = API()
    except Exception as e:
        logger.exception("Failed to initialize API: %s", e)
        return 3

    # Shutdown wrapper
    def _shutdown_safely():
        nonlocal api
        if api:
            try:
                api.shutdown()
            except Exception as e:
                logger.exception("Exception during API.shutdown(): %s", e)
            finally:
                api = None

    # Register shutdown handlers
    atexit.register(_shutdown_safely)
    _install_signal_handlers(_shutdown_safely)

    window_title = "Rubik's Cube Solver"
    window_url = str(html_path)

    try:
        create_kwargs = {
            "title": window_title,
            "url": window_url,
            "js_api": api,
            "resizable": bool(args.resizable),
            "fullscreen": bool(args.fullscreen),
            # Size of the normal window (--no-fullscreen); the layout needs about 1024x700.
            "width": 1280,
            "height": 800,
            "min_size": (1024, 700),
        }

        logger.info(
            "Creating window: %s fullscreen=%s resizable=%s",
            window_url,
            create_kwargs["fullscreen"],
            create_kwargs["resizable"],
        )

        webview.create_window(**create_kwargs)

        logger.info("Starting webview (gui=%s, debug=%s)...", gui or "system", args.debug)
        webview.start(gui=gui, debug=args.debug)

    except SystemExit:
        # Triggered by signal handlers — normal exit path
        logger.info("Shutdown requested (SystemExit).")
    except Exception as e:
        logger.exception("Unhandled exception while running webview: %s", e)
        try:
            _shutdown_safely()
        except Exception:
            pass
        return 1
    finally:
        # Final shutdown attempt
        try:
            _shutdown_safely()
        except Exception:
            logger.exception("Error during final shutdown.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
