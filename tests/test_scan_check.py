"""Tests for src/scan_check.py: from the scanner's colours to a cube."""

import json
import random
from pathlib import Path

import pytest

import cube_model as cm
import scan_check as sc
from config import FACE_ROTATIONS, FACE_TO_COLOR

DATA = Path(__file__).parent / "data"
SOLVED_COLORS = "".join(FACE_TO_COLOR[f] for f in cm.SOLVED)


def colors_of(facelets):
    return "".join(FACE_TO_COLOR[f] for f in facelets)


def scrambled(seed, n=25):
    rng = random.Random(seed)
    return cm.apply_moves(cm.SOLVED, [rng.choice(cm.VALID_MOVES) for _ in range(n)])


# The conversion of the original program (cube_solver.apply_face_rotations_to_colorstr
# on main), written out again here as the reference.
_ROT = {0: [0, 1, 2, 3, 4, 5, 6, 7, 8], 1: [6, 3, 0, 7, 4, 1, 8, 5, 2],
        2: [8, 7, 6, 5, 4, 3, 2, 1, 0], 3: [2, 5, 8, 1, 4, 7, 0, 3, 6]}


def original_conversion(mapping):
    out = []
    for face in "URFDLB":
        stickers = [mapping[f"{face}{i}"] for i in range(1, 10)]
        out.extend(stickers[j] for j in _ROT[FACE_ROTATIONS[face]])
    return "".join(out)


def test_rotations_are_the_ones_measured_on_the_robot():
    assert FACE_ROTATIONS == {"U": 0, "R": 2, "F": 0, "D": 3, "L": 0, "B": 2}


def test_every_point_shows_one_facelet_and_centres_stay_centres():
    assert sorted(sc.LABEL_OF) == sorted(sc.LABELS)
    for face_idx, face in enumerate("URFDLB"):
        assert sc.LABEL_OF[face_idx * 9 + 4] == f"{face}5"


def test_same_conversion_as_the_original_program():
    for seed in range(20):
        mapping = sc.mapping_from_colorstr(colors_of(scrambled(seed)))
        assert original_conversion(mapping) == sc.scan_to_cube(mapping).color_str


def test_real_scan_from_the_readme_is_a_cube():
    mapping = json.loads((DATA / "readme_scan.json").read_text())["mapping"]
    scan = sc.scan_to_cube(mapping)
    assert cm.verify(scan.facelets) == 0
    assert scan.color_str == original_conversion(mapping)


def test_solved_and_scrambled_cubes_round_trip():
    assert sc.scan_to_cube(sc.mapping_from_colorstr(SOLVED_COLORS)).facelets == cm.SOLVED
    for seed in range(50):
        facelets = scrambled(seed)
        assert sc.scan_to_cube(sc.mapping_from_colorstr(colors_of(facelets))).facelets == facelets


def test_a_misread_sticker_fixed_by_hand_is_accepted():
    facelets = scrambled(7)
    truth = sc.mapping_from_colorstr(colors_of(facelets))
    seen = dict(truth)
    seen["U1"], seen["F1"] = truth["F1"], truth["U1"]   # misread under a shadow
    if seen == truth:
        pytest.skip("same colours")
    with pytest.raises(sc.ScanError) as e:
        sc.scan_to_cube(seen)
    assert "U1" in e.value.labels and "F1" in e.value.labels
    seen["U1"], seen["F1"] = truth["U1"], truth["F1"]   # fixed by hand
    assert sc.scan_to_cube(seen).facelets == facelets


def test_centres_are_fixed():
    mapping = sc.mapping_from_colorstr(SOLVED_COLORS)
    # Photo 2 taken with the cube placed differently: green and orange swap places.
    for i in range(1, 10):
        mapping[f"D{i}"], mapping[f"R{i}"] = mapping[f"R{i}"], mapping[f"D{i}"]
    with pytest.raises(sc.ScanError) as e:
        sc.scan_to_cube(mapping)
    assert str(e.value) == ("The centres are fixed: R5 orange and D5 green. "
                            "Take the photos as the guide shows.")
    assert e.value.labels == ["R5", "D5"]


def test_colour_counts():
    mapping = sc.mapping_from_colorstr(SOLVED_COLORS)
    mapping["U1"] = "W"
    with pytest.raises(sc.ScanError) as e:
        sc.scan_to_cube(mapping)
    assert str(e.value) == ("Each colour must appear 9 times, but there are 10 white and 8 blue. "
                            "Find the stickers painted with the wrong colour.")


def test_missing_and_unknown():
    mapping = sc.mapping_from_colorstr(SOLVED_COLORS)
    del mapping["B9"]
    mapping["R2"] = None
    with pytest.raises(sc.ScanError) as e:
        sc.scan_to_cube(mapping)
    assert str(e.value) == "2 sticker(s) have no colour yet. Paint them first."
    assert sorted(e.value.labels) == ["B9", "R2"]
    mapping = sc.mapping_from_colorstr(SOLVED_COLORS)
    mapping["L3"] = "X"
    with pytest.raises(sc.ScanError) as e:
        sc.scan_to_cube(mapping)
    assert e.value.labels == ["L3"]


def test_wrong_edge_points_to_the_stickers_to_check():
    mapping = sc.mapping_from_colorstr(SOLVED_COLORS)
    mapping["U2"], mapping["B2"] = mapping["B2"], mapping["U2"]   # blue/white on two edges
    with pytest.raises(sc.ScanError) as e:
        sc.scan_to_cube(mapping)
    assert "not a real cube" in str(e.value)
    assert "U2" in e.value.labels and "B2" in e.value.labels


def test_flipped_edge_and_twisted_corner_messages():
    a, b = cm.EDGE_FACELETS[0]
    s = list(SOLVED_COLORS)
    s[a], s[b] = s[b], s[a]
    with pytest.raises(sc.ScanError) as e:
        sc.scan_to_cube(sc.mapping_from_colorstr("".join(s)))
    assert "One edge piece is flipped" in str(e.value)
    a, b, c = cm.CORNER_FACELETS[0]
    s = list(SOLVED_COLORS)
    s[a], s[b], s[c] = s[b], s[c], s[a]
    with pytest.raises(sc.ScanError) as e:
        sc.scan_to_cube(sc.mapping_from_colorstr("".join(s)))
    assert "One corner piece is twisted" in str(e.value)


def test_messages_are_short():
    for msg in sc._INVALID.values():
        assert len("These colours are not a real cube. " + msg) < 180
