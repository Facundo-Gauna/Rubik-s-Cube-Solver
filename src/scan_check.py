"""
scan_check.py: from the scanner's colours to a cube
====================================================

The scanner takes two photos, always as the guide shows: photo 1 with the
blue centre on top, yellow at the bottom right and red at the bottom left
(faces U, F and L); photo 2 with green on top, orange at the bottom right and
white at the bottom left (faces D, R and B). The centres are fixed: every
face keeps the centre colour in ``config.FACE_TO_COLOR``.

Each face appears turned in the photos. ``config.FACE_ROTATIONS`` says by how
many quarter turns (measured on the robot), so every scanner point ("U1",
"R3", ...) shows one fixed facelet of the cube. That table is used as it is,
nothing is guessed.

``scan_to_cube`` checks a scan and, when it is not a real cube, raises
``ScanError`` with one short message that says what to do and the points to
check (the page draws a red ring around them).

Copyright (c) 2025 Facundo Gauna & Ulises Carnevale. MIT License.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Sequence

import cube_model
from config import COLOR_TO_FACE, FACE_ORDER, FACE_ROTATIONS, FACE_TO_COLOR

COLOR_NAMES: Dict[str, str] = {"W": "white", "Y": "yellow", "R": "red", "O": "orange",
                               "B": "blue", "G": "green"}
LABELS: List[str] = [f"{f}{i}" for f in FACE_ORDER for i in range(1, 10)]
CENTRES: List[str] = [f"{f}5" for f in FACE_ORDER]

# _ROT_MAP[r][i]: which point of a face (0..8) goes to facelet i of that face
# when the face appears turned r quarter turns clockwise in the photo.
_ROT_MAP = {
    0: (0, 1, 2, 3, 4, 5, 6, 7, 8),
    1: (6, 3, 0, 7, 4, 1, 8, 5, 2),
    2: (8, 7, 6, 5, 4, 3, 2, 1, 0),
    3: (2, 5, 8, 1, 4, 7, 0, 3, 6),
}

# LABEL_OF[k]: scanner point that shows facelet k (Kociemba order).
LABEL_OF: List[str] = [
    f"{face}{_ROT_MAP[FACE_ROTATIONS[face] % 4][i] + 1}"
    for face in FACE_ORDER for i in range(9)
]
FACELET_OF: Dict[str, int] = {label: k for k, label in enumerate(LABEL_OF)}


def mapping_from_colorstr(color_str: str) -> Dict[str, str]:
    """What the scanner points show for a cube (54 colour letters, URFDLB
    order) photographed as the guide shows: ``{'U1': 'B', ...}``."""
    if len(color_str) != 54:
        raise ValueError("color_str must be 54 characters")
    return {label: color_str[FACELET_OF[label]] for label in LABELS}


class ScanError(ValueError):
    """A scan that is not a cube. ``labels`` are the points to check."""

    def __init__(self, message: str, labels: Sequence[str] = ()):
        super().__init__(message)
        self.labels = list(labels)


@dataclass
class Scan:
    facelets: str      # 54 face letters, Kociemba order
    color_str: str     # 54 colour letters, Kociemba order


def _join(parts: Sequence[str]) -> str:
    return ", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]


def _piece_labels(facelets: str) -> List[str]:
    """Points of the corners and edges that cannot exist or appear twice."""
    bad: List[str] = []

    def check(groups, names):
        seen: Dict[frozenset, List[Sequence[int]]] = {}
        for idxs in groups:
            seen.setdefault(frozenset(facelets[i] for i in idxs), []).append(idxs)
        valid = {frozenset(n) for n in names}
        for cols, with_cols in seen.items():
            if cols not in valid or len(with_cols) > 1:
                for idxs in with_cols:
                    bad.extend(LABEL_OF[i] for i in idxs)

    check(cube_model.CORNER_FACELETS, cube_model.CORNER_COLORS)
    check(cube_model.EDGE_FACELETS, cube_model.EDGE_COLORS)
    return bad


_INVALID = {
    -2: "Some edge pieces don't exist on a real cube, or appear twice. Check the stickers with a red ring.",
    -4: "Some corner pieces don't exist on a real cube, or appear twice. Check the stickers with a red ring.",
    -3: "One edge piece is flipped, which can't happen on a real cube. Usually two stickers of one edge "
        "were painted the other way round.",
    -5: "One corner piece is twisted, which can't happen on a real cube. Usually the stickers of one corner "
        "were painted in the wrong order.",
    -6: "Two pieces seem swapped, which can't happen on a real cube. Check the colours again.",
}


def scan_to_cube(mapping: Dict[str, str]) -> Scan:
    """Convert ``{'U1': 'B', ...}`` from the scanner into a valid cube.

    Raises ScanError with a short message for people (and the points to check)
    when the colours cannot be a real cube.
    """
    missing = [lb for lb in LABELS if lb not in mapping or not mapping[lb]]
    if missing:
        raise ScanError(f"{len(missing)} sticker(s) have no colour yet. Paint them first.", missing)
    colors = {lb: str(mapping[lb]).upper() for lb in LABELS}
    unknown = [lb for lb in LABELS if colors[lb] not in COLOR_TO_FACE]
    if unknown:
        raise ScanError(f"Unknown colour on {len(unknown)} sticker(s).", unknown)

    wrong_centres = [lb for lb in CENTRES if colors[lb] != FACE_TO_COLOR[lb[0]]]
    if wrong_centres:
        parts = [f"{lb} {COLOR_NAMES[FACE_TO_COLOR[lb[0]]]}" for lb in wrong_centres]
        raise ScanError("The centres are fixed: " + _join(parts) + ". Take the photos as the guide "
                        "shows.", wrong_centres)

    counts = Counter(colors.values())
    wrong = {c: counts.get(c, 0) for c in FACE_TO_COLOR.values() if counts.get(c, 0) != 9}
    if wrong:
        parts = [f"{n} {COLOR_NAMES[c]}" for c, n in sorted(wrong.items(), key=lambda kv: -kv[1])]
        raise ScanError("Each colour must appear 9 times, but there are " + _join(parts)
                        + ". Find the stickers painted with the wrong colour.")

    color_str = "".join(colors[lb] for lb in LABEL_OF)
    facelets = "".join(COLOR_TO_FACE[c] for c in color_str)
    code = cube_model.verify(facelets)
    if code != 0:
        raise ScanError("These colours are not a real cube. " + _INVALID.get(code, "Check the colours again."),
                        _piece_labels(facelets))
    return Scan(facelets=facelets, color_str=color_str)
