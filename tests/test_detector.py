"""Tests for src/detector.py.

Real photos of the robot are not available here, so the tests draw synthetic
photos (tests/synthetic.py) at the stickers' real positions, with the colour
casts, gradients, noise, reflections and JPEG artefacts seen on real
cameras.
"""

import itertools
import json
import random

import numpy as np
import pytest

import cube_model as cm
from config import FACE_TO_COLOR
from cube_solver import CubeSolver
from detector import (
    ColorDetector, DetectionError, assign_colors, bgr_to_lab, canonical_centroids, ciede2000,
    ciede2000_matrix, solve_assignment,
)
from synthetic import render, repo_positions


def colors_from_facelets(facelets):
    """Scanner label -> colour for a cube state, as seen by the camera."""
    from cube_solver import mapping_from_colorstr
    return mapping_from_colorstr("".join(FACE_TO_COLOR[f] for f in facelets))


def scrambled(seed):
    rng = random.Random(seed)
    return cm.apply_moves(cm.SOLVED, [rng.choice(cm.VALID_MOVES) for _ in range(30)])


SOLVED_COLORS = colors_from_facelets(cm.SOLVED)

# Reference pairs from Sharma, Wu & Dalal (2005), "The CIEDE2000 colour
# difference formula: implementation notes ...", table 1.
SHARMA = [
    ((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),
    ((50.0, 3.1571, -77.2803), (50.0, 0.0, -82.7485), 2.8615),
    ((50.0, 2.8361, -74.0200), (50.0, 0.0, -82.7485), 3.4412),
    ((50.0, 0.0, 0.0), (50.0, -1.0, 2.0), 2.3669),
    ((50.0, 2.4900, -0.0010), (50.0, -2.4900, 0.0009), 7.1792),
    ((50.0, 2.5, 0.0), (73.0, 25.0, -18.0), 27.1492),
    ((50.0, 2.5, 0.0), (50.0, 3.1736, 0.5854), 1.0000),
    ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
    ((90.9257, -0.5406, -0.9208), (88.6381, -0.8985, -0.7239), 1.5381),
]


@pytest.mark.parametrize("lab1, lab2, expected", SHARMA)
def test_ciede2000_reference_values(lab1, lab2, expected):
    assert ciede2000(lab1, lab2) == pytest.approx(expected, abs=1e-4)
    assert ciede2000(lab2, lab1) == pytest.approx(expected, abs=1e-4)


def test_ciede2000_matrix_shape_and_zero_diagonal():
    labs = np.array([[50, 10, 10], [70, -20, 30], [30, 0, -40]], float)
    d = ciede2000_matrix(labs, labs)
    assert d.shape == (3, 3)
    assert np.allclose(np.diag(d), 0)
    assert np.allclose(d, d.T, atol=1e-9)


def test_bgr_to_lab_ranges():
    lab = bgr_to_lab(np.array([[255, 255, 255], [0, 0, 0]], np.uint8))
    assert lab[0][0] == pytest.approx(100, abs=1)
    assert lab[1][0] == pytest.approx(0, abs=1)


def brute_force(cost):
    n = cost.shape[0]
    return min(cost[range(n), list(p)].sum() for p in itertools.permutations(range(n)))


@pytest.mark.parametrize("seed", range(40))
def test_solve_assignment_is_optimal(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 7))
    cost = rng.random((n, n)) * 100
    assign = solve_assignment(cost)
    assert sorted(assign.tolist()) == list(range(n))
    assert cost[range(n), assign].sum() == pytest.approx(brute_force(cost))


def test_solve_assignment_large_is_a_permutation():
    cost = np.random.default_rng(1).random((48, 48))
    assert sorted(solve_assignment(cost).tolist()) == list(range(48))


def test_assign_colors_gives_nine_of_each_and_fixed_centres():
    ref = canonical_centroids()
    labs = {lb: ref[c] for lb, c in SOLVED_COLORS.items()}
    res = assign_colors(labs, ref)
    assert res.colors == SOLVED_COLORS
    counts = {c: list(res.colors.values()).count(c) for c in ref}
    assert set(counts.values()) == {9}
    assert res.uncertain == [] and res.center_warnings == []


def test_assign_colors_resolves_an_ambiguous_sticker_by_counts():
    ref = canonical_centroids()
    labs = {lb: list(ref[c]) for lb, c in SOLVED_COLORS.items()}
    # Make one red sticker look exactly between red and orange.
    red = [lb for lb, c in SOLVED_COLORS.items() if c == "R" and not lb.endswith("5")][0]
    labs[red] = [(a + b) / 2 for a, b in zip(ref["R"], ref["O"])]
    res = assign_colors(labs, ref)
    assert res.colors[red] == "R"
    assert red in res.uncertain


def test_assign_colors_keeps_the_centres_fixed():
    # A centre that looks like another colour (bad light, or the cube not
    # placed as the guide shows) keeps its fixed colour, with one short note.
    ref = canonical_centroids()
    labs = {lb: ref[c] for lb, c in SOLVED_COLORS.items()}
    labs["F5"] = ref["W"]
    res = assign_colors(labs, ref)
    assert res.colors["F5"] == FACE_TO_COLOR["F"]
    assert res.colors == SOLVED_COLORS
    assert len(res.center_warnings) == 1
    assert "F5" in res.center_warnings[0] and len(res.center_warnings[0]) < 140


def test_assign_colors_one_short_note_for_several_centres():
    ref = canonical_centroids()
    labs = {lb: list(ref[c]) for lb, c in SOLVED_COLORS.items()}
    labs["F5"] = [50.0, 0.0, 0.0]
    labs["D5"] = ref["W"]
    res = assign_colors(labs, ref)
    assert len(res.center_warnings) == 1
    assert "D5" in res.center_warnings[0] and "F5" in res.center_warnings[0]
    assert [res.colors[f"{f}5"] for f in "URFDLB"] == [FACE_TO_COLOR[f] for f in "URFDLB"]


def test_assign_colors_missing_label():
    ref = canonical_centroids()
    labs = {lb: ref[c] for lb, c in SOLVED_COLORS.items()}
    del labs["B9"]
    with pytest.raises(DetectionError, match="B9"):
        assign_colors(labs, ref)


@pytest.fixture
def calibrated(tmp_path):
    pos = repo_positions()
    det = ColorDetector(calib_path=tmp_path / "cal.json")
    det.calibrate(render(SOLVED_COLORS, pos, seed=1), pos)
    return det, pos, tmp_path / "cal.json"


def test_calibration_file_v2(calibrated):
    det, _, path = calibrated
    data = json.loads(path.read_text())
    assert data["version"] == 2
    assert data["preprocess"] == {"gray_world": True, "clahe": True}
    assert set(data["centroids"]) == set("ROYGBW")
    again = ColorDetector(calib_path=path)
    assert again.calibrated and not again.needs_recalibration
    for c in "ROYGBW":
        assert again.centroids_lab[c] == pytest.approx(det.centroids_lab[c], abs=1e-2)


@pytest.mark.parametrize("seed", range(6))
def test_detects_scrambled_cubes_exactly_in_normal_light(calibrated, seed):
    det, pos, _ = calibrated
    truth = colors_from_facelets(scrambled(seed))
    res = det.detect(render(truth, pos, noise=2, seed=seed), pos)
    assert res.colors == truth
    assert CubeSolver().solve(res.colors)[0]


@pytest.mark.parametrize("seed", range(6))
def test_detection_under_harsh_light(calibrated, seed):
    det, pos, _ = calibrated
    truth = colors_from_facelets(scrambled(100 + seed))
    imgs = render(truth, pos, cast=(0.85, 1.0, 1.15), gradient=0.25, noise=8,
                  specular=1, jpeg=70, seed=seed)
    res = det.detect(imgs, pos)
    wrong = [lb for lb in truth if res.colors[lb] != truth[lb]]
    assert len(wrong) <= 4
    # most mistakes are pointed out to the user
    assert len(set(wrong) - set(res.uncertain)) <= 2


def test_detection_works_at_other_resolutions(tmp_path):
    for res in ((1280, 720), (960, 540)):
        pos = repo_positions(res)
        det = ColorDetector(calib_path=tmp_path / f"cal{res[0]}.json")
        det.calibrate(render(SOLVED_COLORS, pos, res, seed=2), pos)
        truth = colors_from_facelets(scrambled(7))
        assert det.detect(render(truth, pos, res, noise=2, seed=3), pos).colors == truth


def test_calibrate_with_user_validated_colours(tmp_path):
    pos = repo_positions()
    truth = colors_from_facelets(scrambled(11))
    det = ColorDetector(calib_path=tmp_path / "cal.json")
    det.calibrate(render(truth, pos, seed=4), pos, known_colors=truth)
    assert det.detect(render(truth, pos, seed=5), pos).colors == truth


def test_calibrate_rejects_unknown_colour_and_missing_colours(tmp_path):
    pos = repo_positions()
    imgs = render(SOLVED_COLORS, pos)
    det = ColorDetector(calib_path=tmp_path / "cal.json")
    with pytest.raises(DetectionError, match="unknown colour"):
        det.calibrate(imgs, pos, {"U1": "P"})
    with pytest.raises(DetectionError, match="at least one"):
        det.calibrate(imgs, pos, {"U1": "B"})
    assert not (tmp_path / "cal.json").exists()


def test_legacy_calibration_file(tmp_path):
    path = tmp_path / "cal.json"
    path.write_text(json.dumps({c: [50.0, 0.0, 0.0] for c in "ROYGBW"}))
    det = ColorDetector(calib_path=path)
    assert det.calibrated and det.needs_recalibration
    assert det.gray_world is True and det.clahe is False


@pytest.mark.parametrize("content", ["not json", "[]", json.dumps({"R": [1, 2]})])
def test_broken_calibration_file_is_ignored(tmp_path, content):
    path = tmp_path / "cal.json"
    path.write_text(content)
    det = ColorDetector(calib_path=path)
    assert not det.calibrated
    assert det.centroids_lab == canonical_centroids()


def test_measure_errors(tmp_path):
    pos = repo_positions()
    det = ColorDetector(calib_path=tmp_path / "c.json")
    imgs = render(SOLVED_COLORS, pos)
    with pytest.raises(DetectionError):
        det.detect([imgs[0]], pos)
    with pytest.raises(DetectionError, match="missing"):
        det.detect([imgs[0], None], pos)
    with pytest.raises(DetectionError, match="other faces"):
        det.detect(imgs, [pos[1], pos[0]])
    small = [im[:100, :100] for im in imgs]
    with pytest.raises(DetectionError):
        det.detect(small, pos)


def test_status(calibrated):
    det, _, _ = calibrated
    st = det.status()
    assert st["calibrated"] and not st["needs_recalibration"]
