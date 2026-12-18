"""positions.py — sticker position files
---------------------------------------

The scanner stores, for each of the two photographs, the pixel position of
every visible sticker (27 per photo). Those pixels only make sense at the
resolution the photo had when the points were clicked, so the files now
record it::

    {
      "version": 2,
      "resolution": [1920, 1080],
      "positions": {"U1": [702, 276], "U2": [886, 185], ...}
    }

Files written by older versions were a plain ``{"U1": [x, y], ...}`` map and
were always clicked on 1920x1080 frames; they are still read and treated as
such (``config.LEGACY_POSITIONS_RESOLUTION``).

When positions are used on a photo of another size, they are scaled to it.

-------------------------------------------------------------------------------

Copyright (c) 2025 Facundo Gauna & Ulises Carnevale. Licensed under MIT License.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

from config import IMAGE_FACES, LEGACY_POSITIONS_RESOLUTION

Point = Tuple[float, float]
PositionMap = Dict[str, Point]

_LABEL_RE = re.compile(r"^[URFDLB][1-9]$")


def expected_labels(image_index: int) -> list[str]:
    """Labels that must appear in photo ``image_index`` (0 or 1)."""
    faces = IMAGE_FACES[image_index]
    return [f"{face}{i}" for face in faces for i in range(1, 10)]


def validate_positions(positions: dict, image_index: Optional[int] = None) -> PositionMap:
    """Return a clean ``label -> (x, y)`` map or raise ``ValueError``.

    Every value must be two finite numbers. When ``image_index`` is given, the
    map must contain exactly the 27 labels of that photo.
    """
    if not isinstance(positions, dict):
        raise ValueError("positions must be an object mapping labels to [x, y]")
    clean: PositionMap = {}
    for label, value in positions.items():
        if not isinstance(label, str) or not _LABEL_RE.match(label):
            raise ValueError(f"invalid sticker label: {label!r}")
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError(f"position of {label} must be [x, y]")
        try:
            x, y = float(value[0]), float(value[1])
        except (TypeError, ValueError):
            raise ValueError(f"position of {label} must be numeric") from None
        if not (x == x and y == y) or x < 0 or y < 0:  # NaN or negative
            raise ValueError(f"position of {label} is out of range")
        clean[label] = (x, y)
    if image_index is not None:
        expected = set(expected_labels(image_index))
        missing = sorted(expected - clean.keys())
        extra = sorted(clean.keys() - expected)
        if missing or extra:
            parts = []
            if missing:
                parts.append("missing " + ", ".join(missing))
            if extra:
                parts.append("unexpected " + ", ".join(extra))
            raise ValueError(f"photo {image_index + 1} positions: " + "; ".join(parts))
    return clean


def _parse_resolution(value: Iterable) -> Tuple[int, int]:
    try:
        w, h = (int(v) for v in value)
    except (TypeError, ValueError):
        raise ValueError("resolution must be [width, height]") from None
    if w <= 0 or h <= 0:
        raise ValueError("resolution must be positive")
    return w, h


def parse_positions_document(data: dict) -> Tuple[PositionMap, Tuple[int, int]]:
    """Read either file format. Returns ``(positions, resolution)``."""
    if not isinstance(data, dict):
        raise ValueError("positions file must contain a JSON object")
    if "positions" in data:
        positions = validate_positions(data["positions"])
        resolution = _parse_resolution(data.get("resolution", LEGACY_POSITIONS_RESOLUTION))
    else:
        positions = validate_positions(data)
        resolution = tuple(LEGACY_POSITIONS_RESOLUTION)
    return positions, resolution


def make_positions_document(positions: dict, resolution: Iterable) -> dict:
    clean = validate_positions(positions)
    w, h = _parse_resolution(resolution)
    return {
        "version": 2,
        "resolution": [w, h],
        "positions": {k: [round(x, 2), round(y, 2)] for k, (x, y) in sorted(clean.items())},
    }


def scale_positions(positions: PositionMap, src: Iterable, dst: Iterable) -> PositionMap:
    """Scale pixel positions from resolution ``src`` to resolution ``dst``."""
    sw, sh = _parse_resolution(src)
    dw, dh = _parse_resolution(dst)
    if (sw, sh) == (dw, dh):
        return dict(positions)
    fx, fy = dw / sw, dh / sh
    return {k: (x * fx, y * fy) for k, (x, y) in positions.items()}


def load_positions(path: Path) -> Tuple[PositionMap, Tuple[int, int]]:
    """Load a positions file. Raises ``FileNotFoundError`` or ``ValueError``."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return parse_positions_document(data)


def save_positions(path: Path, positions: dict, resolution: Iterable) -> None:
    doc = make_positions_document(positions, resolution)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    tmp.replace(path)


def positions_for_image(path: Path, image_shape, image_index: Optional[int] = None) -> PositionMap:
    """Load positions and scale them to an image of shape ``(h, w[, c])``."""
    positions, resolution = load_positions(path)
    if image_index is not None:
        validate_positions({k: list(v) for k, v in positions.items()}, image_index)
    h, w = int(image_shape[0]), int(image_shape[1])
    return scale_positions(positions, resolution, (w, h))
