"""
detector.py — colour detector for the Rubik's-cube stickers
===========================================================

The robot takes two photographs: photo 1 shows faces U, F and L and photo 2
shows D, R and B. For each photo the user clicked once where every sticker is
(see ``positions.py``). This module turns those two photos into the 54 sticker
colours.

How it works
------------

1. **Pre-processing** (``preprocess``). The same steps are used for detection
   and for calibration, so calibrated colours and measured colours are always
   comparable:

   * optional gray-world white balance (corrects a global colour cast),
   * optional CLAHE on the L channel (evens out brightness),
   * conversion to CIE-L*a*b* (L 0..100, a/b around 0).

2. **Measuring** (``measure_stickers``). Around every clicked point a square
   region is taken (its size follows the distance between neighbouring
   points). Inside a centred disc, very bright and unsaturated pixels
   (specular reflections) are dropped, outliers are removed with an IQR test
   and the median L*a*b* is kept.

3. **Assigning colours** (``assign_colors``). A cube always has 9 stickers of
   each colour. The centres are fixed (the photos are taken as the guide
   shows, so each face keeps the centre colour in ``config.FACE_TO_COLOR``).
   The remaining 48 stickers are assigned *together* so that each colour gets
   exactly 8 of them, choosing the assignment with the smallest total
   CIEDE2000 distance to the calibrated reference colours (Hungarian
   algorithm). Stickers whose colour was close to a second option are
   reported as *uncertain* so the UI can ask the user to check them.

   The measured centre colours are compared with their references only to
   warn when the cube seems to be placed in the wrong orientation or the
   calibration no longer fits the lighting.

Calibration
-----------

``calibrate`` measures the stickers of two photos whose colours are known
(either a dictionary ``label -> colour`` validated by the user, or a solved
cube) and stores the median L*a*b* of every colour. The file also records the
pre-processing used, so the detector always measures the same way::

    {"version": 2,
     "preprocess": {"gray_world": true, "clahe": true},
     "centroids": {"R": [L, a, b], ...}}

Older files only contained the ``centroids`` map. They had been measured with
gray-world on and CLAHE off, so those settings are used with them, and
``needs_recalibration`` is set to suggest calibrating again.

Limitations
-----------

* The approach still depends on stable lighting. Calibrate again when the
  lighting changes.
* Red and orange are the closest pair; poor lighting can mix them up. The
  "8 of each colour" rule prevents most of these mistakes, and the uncertain
  list points at the rest.

-------------------------------------------------------------------------------

Copyright (c) 2025 Facundo Gauna & Ulises Carnevale. Licensed under MIT License.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import CALIBRATIONS_PATH, CANONICAL_BGR, FACE_ORDER, FACE_TO_COLOR, IMAGE_FACES

logger = logging.getLogger(__name__)

COLORS: Tuple[str, ...] = tuple(FACE_TO_COLOR[f] for f in FACE_ORDER)
CALIBRATION_VERSION = 2
LEGACY_PREPROCESS = {"gray_world": True, "clahe": False}
DEFAULT_PREPROCESS = {"gray_world": True, "clahe": True}

# A sticker is "uncertain" when the colour it got is not its nearest colour,
# or when the second nearest colour is closer than this (CIEDE2000 units).
UNCERTAIN_MARGIN = 6.0
# A centre further than this from its fixed colour triggers a note.
CENTER_WARNING_DISTANCE = 25.0


class DetectionError(RuntimeError):
    """Raised when the photos or positions cannot be used for detection."""


# ---------------------------------------------------------------------------
# Colour maths
# ---------------------------------------------------------------------------

def bgr_to_lab(bgr: np.ndarray) -> np.ndarray:
    """Convert uint8 BGR pixels (any shape ``(..., 3)``) to CIE-L*a*b* floats."""
    arr = np.asarray(bgr, dtype=np.uint8)
    shape = arr.shape
    lab = cv2.cvtColor(arr.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float64)
    lab[:, 0] *= 100.0 / 255.0
    lab[:, 1] -= 128.0
    lab[:, 2] -= 128.0
    return lab.reshape(shape)


def ciede2000_matrix(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """CIEDE2000 distance between every row of ``lab1`` (n,3) and ``lab2`` (m,3).

    Returns an ``(n, m)`` array. Implementation follows Sharma, Wu & Dalal
    (2005), "The CIEDE2000 color-difference formula: implementation notes".
    """
    a = np.asarray(lab1, dtype=np.float64).reshape(-1, 1, 3)
    b = np.asarray(lab2, dtype=np.float64).reshape(1, -1, 3)
    L1, a1, b1 = a[..., 0], a[..., 1], a[..., 2]
    L2, a2, b2 = b[..., 0], b[..., 1], b[..., 2]

    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    C_bar = (C1 + C2) / 2.0
    C_bar7 = C_bar ** 7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7)))
    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.hypot(a1p, b1)
    C2p = np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    h1p = np.where((a1p == 0) & (b1 == 0), 0.0, h1p)
    h2p = np.where((a2p == 0) & (b2 == 0), 0.0, h2p)

    dLp = L2 - L1
    dCp = C2p - C1p
    dhp = h2p - h1p
    dhp = np.where(dhp > 180.0, dhp - 360.0, dhp)
    dhp = np.where(dhp < -180.0, dhp + 360.0, dhp)
    prod = C1p * C2p
    dhp = np.where(prod == 0, 0.0, dhp)
    dHp = 2.0 * np.sqrt(prod) * np.sin(np.radians(dhp) / 2.0)

    Lp_bar = (L1 + L2) / 2.0
    Cp_bar = (C1p + C2p) / 2.0
    hsum = h1p + h2p
    hdiff = np.abs(h1p - h2p)
    hp_bar = np.where(
        prod == 0,
        hsum,
        np.where(hdiff <= 180.0, hsum / 2.0,
                 np.where(hsum < 360.0, (hsum + 360.0) / 2.0, (hsum - 360.0) / 2.0)),
    )
    T = (1.0 - 0.17 * np.cos(np.radians(hp_bar - 30.0))
         + 0.24 * np.cos(np.radians(2.0 * hp_bar))
         + 0.32 * np.cos(np.radians(3.0 * hp_bar + 6.0))
         - 0.20 * np.cos(np.radians(4.0 * hp_bar - 63.0)))
    d_theta = 30.0 * np.exp(-(((hp_bar - 275.0) / 25.0) ** 2))
    Cp_bar7 = Cp_bar ** 7
    R_C = 2.0 * np.sqrt(Cp_bar7 / (Cp_bar7 + 25.0 ** 7))
    Lm = (Lp_bar - 50.0) ** 2
    S_L = 1.0 + 0.015 * Lm / np.sqrt(20.0 + Lm)
    S_C = 1.0 + 0.045 * Cp_bar
    S_H = 1.0 + 0.015 * Cp_bar * T
    R_T = -np.sin(np.radians(2.0 * d_theta)) * R_C

    fL = dLp / S_L
    fC = dCp / S_C
    fH = dHp / S_H
    return np.sqrt(np.maximum(0.0, fL * fL + fC * fC + fH * fH + R_T * fC * fH))


def ciede2000(lab1: Sequence[float], lab2: Sequence[float]) -> float:
    """CIEDE2000 distance between two CIE-L*a*b* colours."""
    return float(ciede2000_matrix(np.asarray(lab1)[None, :], np.asarray(lab2)[None, :])[0, 0])


# ---------------------------------------------------------------------------
# Assignment (Hungarian algorithm, no scipy needed)
# ---------------------------------------------------------------------------

def solve_assignment(cost: np.ndarray) -> np.ndarray:
    """Minimum-cost assignment for an ``n x m`` cost matrix with ``n <= m``.

    Returns an array ``col`` of length ``n`` where row ``i`` is assigned to
    column ``col[i]``; every column is used at most once.
    """
    cost = np.asarray(cost, dtype=np.float64)
    n, m = cost.shape
    if n > m:
        raise ValueError("cost matrix must have at least as many columns as rows")
    if not np.all(np.isfinite(cost)):
        raise ValueError("cost matrix must be finite")
    INF = float("inf")
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    p = np.zeros(m + 1, dtype=np.int64)   # p[j] = row (1-based) matched to column j
    way = np.zeros(m + 1, dtype=np.int64)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, INF)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            cur = cost[i0 - 1] - u[i0] - v[1:]
            free = ~used[1:]
            better = free & (cur < minv[1:])
            minv[1:][better] = cur[better]
            way[1:][better] = j0
            cand = np.where(free, minv[1:], INF)
            j1 = int(np.argmin(cand)) + 1
            delta = cand[j1 - 1]
            used_idx = np.nonzero(used)[0]
            u[p[used_idx]] += delta
            v[used_idx] -= delta
            minv[1:][free] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    result = np.full(n, -1, dtype=np.int64)
    for j in range(1, m + 1):
        if p[j] != 0:
            result[p[j] - 1] = j - 1
    return result


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def apply_gray_world(img: np.ndarray) -> np.ndarray:
    """Gray-world white balance: scale B, G and R so their means are equal."""
    imgf = img.astype(np.float32)
    means = imgf.reshape(-1, 3).mean(axis=0)
    if np.any(means <= 0):
        return img.copy()
    target = means.mean()
    imgf *= (target / means)[None, None, :]
    return np.clip(imgf, 0, 255).astype(np.uint8)


@dataclass
class PreprocessedImage:
    lab: np.ndarray   # H x W x 3, CIE-L*a*b* floats
    hsv: np.ndarray   # H x W x 3, uint8 (OpenCV HSV)


def preprocess(img: np.ndarray, gray_world: bool, clahe: bool) -> PreprocessedImage:
    """Apply the configured pre-processing once and convert to Lab and HSV."""
    if img is None or not isinstance(img, np.ndarray) or img.ndim != 3 or img.shape[2] != 3:
        raise DetectionError("image must be a BGR colour image")
    work = apply_gray_world(img) if gray_world else img
    lab_cv = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
    if clahe:
        clahe_obj = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab_cv = lab_cv.copy()
        lab_cv[:, :, 0] = clahe_obj.apply(lab_cv[:, :, 0])
        work = cv2.cvtColor(lab_cv, cv2.COLOR_LAB2BGR)
    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    lab = lab_cv.astype(np.float32)
    lab[:, :, 0] *= 100.0 / 255.0
    lab[:, :, 1] -= 128.0
    lab[:, :, 2] -= 128.0
    return PreprocessedImage(lab=lab, hsv=hsv)


def roi_size_for(positions: Mapping[str, Tuple[float, float]], roi_factor: float) -> int:
    """Side of the square measured around each point, from neighbour spacing."""
    pts = np.array(list(positions.values()), dtype=np.float64)
    if len(pts) < 2:
        return 20
    d = np.hypot(pts[:, None, 0] - pts[None, :, 0], pts[:, None, 1] - pts[None, :, 1])
    np.fill_diagonal(d, np.inf)
    median_nn = float(np.median(d.min(axis=1)))
    return int(max(8, min(64, median_nn * roi_factor)))


def robust_median_lab(lab_roi: np.ndarray, hsv_roi: np.ndarray) -> np.ndarray:
    """Median Lab of a region, ignoring reflections and outliers."""
    h, w = lab_roi.shape[:2]
    lab = lab_roi.reshape(-1, 3).astype(np.float64)
    s = hsv_roi[:, :, 1].reshape(-1)
    v = hsv_roi[:, :, 2].reshape(-1)
    yy, xx = np.ogrid[:h, :w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    r = min(h, w) * 0.4
    disc = (((xx - cx) ** 2 + (yy - cy) ** 2) <= r * r).reshape(-1)
    mask = disc & ((s > 30) | (v < 240))
    if mask.sum() < max(1, int(0.05 * lab.shape[0])):
        mask = disc if disc.any() else np.ones_like(disc)
    sel = lab[mask]
    q1 = np.percentile(sel, 25, axis=0)
    q3 = np.percentile(sel, 75, axis=0)
    iqr = np.where(q3 - q1 == 0, 1.0, q3 - q1)
    good = np.all((sel >= q1 - 1.5 * iqr) & (sel <= q3 + 1.5 * iqr), axis=1)
    if good.sum() > max(1, int(0.2 * sel.shape[0])):
        sel = sel[good]
    return np.median(sel, axis=0)


def measure_stickers(pre: PreprocessedImage,
                     positions: Mapping[str, Tuple[float, float]],
                     roi_factor: float = 0.28) -> Dict[str, np.ndarray]:
    """Median Lab of every labelled point. Raises if a point is outside the image."""
    h, w = pre.lab.shape[:2]
    size = roi_size_for(positions, roi_factor)
    r = max(1, size // 2)
    out: Dict[str, np.ndarray] = {}
    for label, (x, y) in positions.items():
        xi, yi = int(round(x)), int(round(y))
        if not (0 <= xi < w and 0 <= yi < h):
            raise DetectionError(
                f"sticker {label} at ({xi}, {yi}) is outside the {w}x{h} photo; "
                "check the positions or the camera resolution")
        x0, x1 = max(0, xi - r), min(w, xi + r + 1)
        y0, y1 = max(0, yi - r), min(h, yi + r + 1)
        out[label] = robust_median_lab(pre.lab[y0:y1, x0:x1], pre.hsv[y0:y1, x0:x1])
    return out


# ---------------------------------------------------------------------------
# Colour assignment
# ---------------------------------------------------------------------------

@dataclass
class DetectionResult:
    colors: Dict[str, str]                      # label -> colour letter (54 entries)
    labs: Dict[str, List[float]]                # label -> measured Lab
    uncertain: List[str] = field(default_factory=list)
    center_warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "colors": dict(self.colors),
            "labs": {k: [round(float(x), 2) for x in v] for k, v in self.labs.items()},
            "uncertain": list(self.uncertain),
            "center_warnings": list(self.center_warnings),
        }


def assign_colors(labs: Mapping[str, Sequence[float]],
                  centroids: Mapping[str, Sequence[float]],
                  face_to_color: Mapping[str, str] = FACE_TO_COLOR,
                  uncertain_margin: float = UNCERTAIN_MARGIN) -> DetectionResult:
    """Assign a colour to all 54 stickers, 9 of each colour.

    ``labs`` must contain every label U1..B9. The centres are fixed: each one
    takes its face's colour from ``face_to_color`` (the photos are taken as
    the guide shows). The other 48 stickers are solved together, 8 per
    colour. When a centre does not look like its colour, one short note is
    added (the cube is probably not placed as the guide shows, or the light
    changed).
    """
    labels = [f"{f}{i}" for f in FACE_ORDER for i in range(1, 10)]
    missing = [lb for lb in labels if lb not in labs]
    if missing:
        raise DetectionError("missing measurements for: " + ", ".join(missing))
    colors = list(COLORS)
    missing_c = [c for c in colors if c not in centroids]
    if missing_c:
        raise DetectionError("calibration has no reference for: " + ", ".join(missing_c))
    ref = np.array([centroids[c] for c in colors], dtype=np.float64)

    result_colors: Dict[str, str] = {}
    uncertain: List[str] = []
    warnings: List[str] = []
    odd: List[str] = []
    for face in FACE_ORDER:
        label = f"{face}5"
        expected = face_to_color[face]
        result_colors[label] = expected
        d = ciede2000_matrix(np.asarray(labs[label], dtype=np.float64)[None, :], ref)[0]
        if colors[int(np.argmin(d))] != expected or d[colors.index(expected)] > CENTER_WARNING_DISTANCE:
            odd.append(label)
    if odd:
        warnings.append(
            "The centre of " + ", ".join(odd) + " doesn't look like its colour. Check that the cube "
            "is placed as the guide shows, or calibrate again.")

    others = [lb for lb in labels if not lb.endswith("5")]
    sample = np.array([labs[lb] for lb in others], dtype=np.float64)
    dist = ciede2000_matrix(sample, ref)                 # 48 x 6
    per_color = len(others) // len(colors)               # 8
    cost = np.repeat(dist, per_color, axis=1)            # 48 x 48
    assignment = solve_assignment(cost)
    for row, label in enumerate(others):
        ci = int(assignment[row]) // per_color
        result_colors[label] = colors[ci]
        ordered = np.sort(dist[row])
        nearest = int(np.argmin(dist[row]))
        if ci != nearest or (ordered[1] - ordered[0]) < uncertain_margin:
            uncertain.append(label)

    return DetectionResult(
        colors={lb: result_colors[lb] for lb in labels},
        labs={lb: [float(x) for x in labs[lb]] for lb in labels},
        uncertain=[lb for lb in labels if lb in uncertain],
        center_warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Detector with persistent calibration
# ---------------------------------------------------------------------------

def canonical_centroids() -> Dict[str, List[float]]:
    letters = list(CANONICAL_BGR)
    lab = bgr_to_lab(np.array([CANONICAL_BGR[c] for c in letters], dtype=np.uint8))
    return {c: lab[i].tolist() for i, c in enumerate(letters)}


class ColorDetector:
    """Detects sticker colours and keeps the colour calibration on disk."""

    def __init__(self,
                 calib_path: Optional[Path] = None,
                 roi_factor: float = 0.28,
                 gray_world: bool = DEFAULT_PREPROCESS["gray_world"],
                 clahe: bool = DEFAULT_PREPROCESS["clahe"]):
        self.calib_path = Path(calib_path) if calib_path else CALIBRATIONS_PATH
        self.roi_factor = roi_factor
        self.gray_world = gray_world
        self.clahe = clahe
        self.centroids_lab: Dict[str, List[float]] = canonical_centroids()
        self.calibrated = False
        self.needs_recalibration = False
        self._load_calibration()

    # ----- calibration file -------------------------------------------------
    def _load_calibration(self) -> None:
        if not self.calib_path.exists():
            return
        try:
            data = json.loads(self.calib_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            logger.warning("Ignoring unreadable calibration file %s: %s", self.calib_path, e)
            return
        if not isinstance(data, dict):
            logger.warning("Ignoring calibration file %s: not an object", self.calib_path)
            return
        if "centroids" in data:
            centroids = data.get("centroids", {})
            pre = data.get("preprocess", {})
            gray_world = bool(pre.get("gray_world", self.gray_world))
            clahe = bool(pre.get("clahe", self.clahe))
            legacy = False
        else:
            centroids = data
            gray_world = LEGACY_PREPROCESS["gray_world"]
            clahe = LEGACY_PREPROCESS["clahe"]
            legacy = True
        clean: Dict[str, List[float]] = {}
        for c in COLORS:
            v = centroids.get(c) if isinstance(centroids, dict) else None
            try:
                vals = [float(x) for x in v]
            except (TypeError, ValueError):
                vals = []
            if len(vals) != 3:
                logger.warning("Calibration file %s has no valid value for %s; ignoring it",
                               self.calib_path, c)
                return
            clean[c] = vals
        self.centroids_lab = clean
        self.gray_world = gray_world
        self.clahe = clahe
        self.calibrated = True
        self.needs_recalibration = legacy
        if legacy:
            logger.info("Loaded an old-format calibration; calibrating again is recommended")

    def save_calibration(self) -> None:
        doc = {
            "version": CALIBRATION_VERSION,
            "preprocess": {"gray_world": self.gray_world, "clahe": self.clahe},
            "centroids": {c: [round(float(x), 3) for x in self.centroids_lab[c]] for c in COLORS},
        }
        self.calib_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.calib_path.with_suffix(self.calib_path.suffix + ".tmp")
        tmp.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        tmp.replace(self.calib_path)

    # ----- measuring ---------------------------------------------------------
    def measure(self,
                images: Sequence[np.ndarray],
                positions: Sequence[Mapping[str, Tuple[float, float]]]) -> Dict[str, np.ndarray]:
        """Measure the median Lab of every sticker in both photos."""
        if len(images) != 2 or len(positions) != 2:
            raise DetectionError("two photos and two position maps are required")
        labs: Dict[str, np.ndarray] = {}
        for idx, (img, pos) in enumerate(zip(images, positions)):
            if img is None:
                raise DetectionError(f"photo {idx + 1} is missing")
            wrong = [lb for lb in pos if lb[0] not in IMAGE_FACES[idx]]
            if wrong:
                raise DetectionError(
                    f"photo {idx + 1} positions contain stickers of other faces: {', '.join(sorted(wrong))}")
            pre = preprocess(img, self.gray_world, self.clahe)
            labs.update(measure_stickers(pre, pos, self.roi_factor))
        return labs

    # ----- public API ----------------------------------------------------------
    def detect(self,
               images: Sequence[np.ndarray],
               positions: Sequence[Mapping[str, Tuple[float, float]]]) -> DetectionResult:
        """Detect the 54 sticker colours from the two photos."""
        labs = self.measure(images, positions)
        return assign_colors(labs, self.centroids_lab)

    def calibrate(self,
                  images: Sequence[np.ndarray],
                  positions: Sequence[Mapping[str, Tuple[float, float]]],
                  known_colors: Optional[Mapping[str, str]] = None) -> Dict[str, List[float]]:
        """Measure reference colours from photos whose colours are known.

        ``known_colors`` maps labels to colour letters (as validated by the
        user in the scanner). When omitted the cube is assumed to be solved.
        Every colour needs at least one sticker. The new calibration is saved
        to disk and used from now on.
        """
        # A new calibration always uses the default pre-processing, so an old
        # file measured with other settings is fully replaced.
        self.gray_world = DEFAULT_PREPROCESS["gray_world"]
        self.clahe = DEFAULT_PREPROCESS["clahe"]
        labs = self.measure(images, positions)
        if known_colors is None:
            known_colors = {lb: FACE_TO_COLOR[lb[0]] for lb in labs}
        groups: Dict[str, List[np.ndarray]] = {c: [] for c in COLORS}
        for label, color in known_colors.items():
            color = str(color).upper()
            if color not in groups:
                raise DetectionError(f"unknown colour {color!r} for {label}")
            if label not in labs:
                raise DetectionError(f"no measurement for {label}")
            groups[color].append(labs[label])
        empty = [c for c, v in groups.items() if not v]
        if empty:
            raise DetectionError("calibration needs at least one sticker of: " + ", ".join(empty))
        centroids: Dict[str, List[float]] = {}
        for c, vals in groups.items():
            arr = np.array(vals, dtype=np.float64)
            if len(arr) >= 4:
                q1 = np.percentile(arr, 25, axis=0)
                q3 = np.percentile(arr, 75, axis=0)
                iqr = np.where(q3 - q1 == 0, 1.0, q3 - q1)
                keep = np.all((arr >= q1 - 1.5 * iqr) & (arr <= q3 + 1.5 * iqr), axis=1)
                if keep.any():
                    arr = arr[keep]
            centroids[c] = np.median(arr, axis=0).tolist()
        self.centroids_lab = centroids
        self.calibrated = True
        self.needs_recalibration = False
        self.save_calibration()
        return dict(self.centroids_lab)

    def status(self) -> dict:
        return {
            "calibrated": self.calibrated,
            "needs_recalibration": self.needs_recalibration,
            "preprocess": {"gray_world": self.gray_world, "clahe": self.clahe},
        }


# ---------------------------------------------------------------------------
# Manual check from the command line
# ---------------------------------------------------------------------------

def _main() -> int:  # pragma: no cover - needs real photos
    import argparse

    from config import IMG1_PATH, IMG2_PATH, POLYGON_POSITIONS_PATH_1, POLYGON_POSITIONS_PATH_2
    from positions import positions_for_image

    parser = argparse.ArgumentParser(description="Detect sticker colours in the two saved photos")
    parser.add_argument("--img1", type=Path, default=IMG1_PATH)
    parser.add_argument("--img2", type=Path, default=IMG2_PATH)
    args = parser.parse_args()

    images = [cv2.imread(str(args.img1)), cv2.imread(str(args.img2))]
    for path, img in zip((args.img1, args.img2), images):
        if img is None:
            print(f"Cannot read {path}")
            return 1
    pos = [positions_for_image(POLYGON_POSITIONS_PATH_1, images[0].shape, 0),
           positions_for_image(POLYGON_POSITIONS_PATH_2, images[1].shape, 1)]
    det = ColorDetector()
    res = det.detect(images, pos)
    for face in FACE_ORDER:
        print(face, " ".join(res.colors[f"{face}{i}"] for i in range(1, 10)))
    if res.uncertain:
        print("Uncertain:", ", ".join(res.uncertain))
    for w in res.center_warnings:
        print("Warning:", w)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
