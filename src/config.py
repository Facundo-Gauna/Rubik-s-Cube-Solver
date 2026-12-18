"""config.py — project configuration
------------------------------------

Central place for the constants shared by the backend modules.

All paths are computed from the location of this file, so the application
works no matter which directory it is started from (``python src/main.py``
from the repository root, or ``python main.py`` from ``src/``).

Values that the user can change while the app runs (camera resolution, move
duration) are *defaults* here; the running value lives in ``api.API``.

-------------------------------------------------------------------------------

Copyright (c) 2025 Facundo Gauna & Ulises Carnevale. Licensed under MIT License.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

# ---------------- Rubik cube conventions ----------------
#
# Facelet strings use the Kociemba order: 9 stickers of U, then R, F, D, L, B.
# Inside each face the stickers are numbered 1..9 row by row, as seen when
# looking straight at that face (see docs/architecture.md for the diagram).

FACE_ORDER: List[str] = ['U', 'R', 'F', 'D', 'L', 'B']

# Colour of each face's centre sticker on this robot. The robot never turns
# the middle layers, so centres never move and this mapping is fixed.
FACE_TO_COLOR: Dict[str, str] = {'U': 'B', 'R': 'O', 'F': 'Y', 'D': 'G', 'L': 'R', 'B': 'W'}
COLOR_TO_FACE: Dict[str, str] = {c: f for f, c in FACE_TO_COLOR.items()}
COLOR_ORDER: List[str] = [FACE_TO_COLOR[f] for f in FACE_ORDER]

FACES_INIT_STATE: str = "".join(f * 9 for f in FACE_ORDER)
COLOR_INIT_STATE: str = "".join(FACE_TO_COLOR[f] * 9 for f in FACE_ORDER)

# Index of each centre sticker in a 54-character facelet string.
CENTER_INDICES: Dict[str, int] = {f: i * 9 + 4 for i, f in enumerate(FACE_ORDER)}

# Faces visible in each photograph taken by the robot's single camera.
IMAGE_FACES: Tuple[Tuple[str, ...], Tuple[str, ...]] = (('U', 'F', 'L'), ('D', 'R', 'B'))

# Fallback reference colours (BGR) used until the user calibrates.
CANONICAL_BGR: Dict[str, Tuple[int, int, int]] = {
    'R': (30, 30, 200),
    'O': (10, 120, 200),
    'Y': (0, 200, 200),
    'G': (0, 150, 40),
    'B': (180, 50, 0),
    'W': (200, 200, 200),
}

# ---------------- Face rotations in the photos ----------------
# How each face appears turned in the photos, in 90-degree clockwise turns,
# when the photos are taken as the guide shows (measured on the robot).
# scan_check.py uses it to know which facelet each scanner point shows.
# tests/test_scan_check.py checks it against a real scan from the README.
FACE_ROTATIONS: Dict[str, int] = {'U': 0, 'R': 2, 'F': 0, 'D': 3, 'L': 0, 'B': 2}

# ---------------- Capture ----------------
# Default capture resolution. Higher resolution gives the detector more pixels
# per sticker but costs CPU. 1280x720 is a good choice for slow machines.
CAMERA_RESOLUTION: Tuple[int, int] = (1920, 1080)
CAMERA_FPS: int = 30
SUPPORTED_RESOLUTIONS: Tuple[Tuple[int, int], ...] = ((1920, 1080), (1280, 720), (960, 540))

# Resolution that old positions files (written before the files stored their
# resolution) were clicked at.
LEGACY_POSITIONS_RESOLUTION: Tuple[int, int] = (1920, 1080)

# ---------------- Filesystem paths ----------------
ROOT: Path = Path(__file__).resolve().parent
PICTURES_DIR: Path = ROOT / "templates" / "pictures"
POSITIONS_DIR: Path = ROOT / "positions"

IMG1_PATH: Path = PICTURES_DIR / "image1.png"
IMG2_PATH: Path = PICTURES_DIR / "image2.png"

# Calibrated colour references (CIE-Lab) are stored here.
CALIBRATIONS_PATH: Path = POSITIONS_DIR / "calibrations.json"
# Sticker positions for photo 1 (U, F, L) and photo 2 (D, R, B).
POLYGON_POSITIONS_PATH_1: Path = POSITIONS_DIR / "positions1.json"
POLYGON_POSITIONS_PATH_2: Path = POSITIONS_DIR / "positions2.json"

# ---------------- MJPEG / preview settings ----------------
# Local preview server used by the UI. It only listens on localhost.
MJPEG_HOST: str = "127.0.0.1"
MJPEG_PORT: int = 5001
MJPEG_FPS: int = 6              # preview frames per second
MJPEG_JPEG_QUALITY: int = 30    # 0..100, lower = less CPU, more artefacts

# ---------------- Motors ----------------
DEFAULT_MOVE_DURATION_MS: int = 400
MIN_MOVE_DURATION_MS: int = 100
MAX_MOVE_DURATION_MS: int = 5000
