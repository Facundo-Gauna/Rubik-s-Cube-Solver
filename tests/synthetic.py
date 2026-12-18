"""Synthetic photos of a cube, used to test the colour detector.

Each photo is drawn with the 27 stickers of its three faces as filled squares
at the positions from ``src/positions``. Lighting problems seen on the robot
are imitated: a colour cast, a brightness gradient, sensor noise, specular
reflections and JPEG compression.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from config import POLYGON_POSITIONS_PATH_1, POLYGON_POSITIONS_PATH_2
from positions import load_positions, scale_positions

# Typical sticker colours (BGR) under neutral light.
STICKER_BGR: Dict[str, Tuple[int, int, int]] = {
    "R": (45, 30, 185),
    "O": (25, 115, 240),
    "Y": (35, 210, 230),
    "G": (70, 165, 25),
    "B": (175, 80, 15),
    "W": (225, 228, 230),
}


def repo_positions(resolution=(1920, 1080)):
    out = []
    for path in (POLYGON_POSITIONS_PATH_1, POLYGON_POSITIONS_PATH_2):
        pos, res = load_positions(path)
        out.append(scale_positions(pos, res, resolution))
    return out


def render(colors: Dict[str, str], positions, resolution=(1920, 1080), *,
           cast=(1.0, 1.0, 1.0), gradient=0.0, noise=0.0, specular=0,
           jpeg: Optional[int] = None, seed: int = 0):
    """Return the two photos for a ``label -> colour`` map."""
    rng = np.random.default_rng(seed)
    w, h = resolution
    images = []
    for pos in positions:
        img = np.full((h, w, 3), 25, np.float32)
        pts = np.array(list(pos.values()))
        d = np.hypot(pts[:, None, 0] - pts[None, :, 0], pts[:, None, 1] - pts[None, :, 1])
        np.fill_diagonal(d, np.inf)
        half = max(3, int(np.median(d.min(axis=1)) * 0.38))
        for label, (x, y) in pos.items():
            x, y = int(round(x)), int(round(y))
            img[max(0, y - half):y + half, max(0, x - half):x + half] = STICKER_BGR[colors[label]]
            for _ in range(specular):
                sx = x + int(rng.integers(-half // 2, half // 2 + 1))
                sy = y + int(rng.integers(-half // 2, half // 2 + 1))
                cv2.circle(img, (sx, sy), max(2, half // 6), (255, 255, 255), -1)
        img *= np.array(cast, np.float32)[None, None, :]
        if gradient:
            ramp = np.linspace(1.0 - gradient, 1.0 + gradient, w, dtype=np.float32)
            img *= ramp[None, :, None]
        if noise:
            img += rng.normal(0, noise, img.shape).astype(np.float32)
        img = np.clip(img, 0, 255).astype(np.uint8)
        if jpeg:
            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg])
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        images.append(img)
    return images
