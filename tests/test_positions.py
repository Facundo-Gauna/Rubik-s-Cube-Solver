"""Tests for src/positions.py (sticker position files)."""

import json

import pytest

from config import LEGACY_POSITIONS_RESOLUTION, POLYGON_POSITIONS_PATH_1, POLYGON_POSITIONS_PATH_2
from positions import (
    expected_labels, load_positions, make_positions_document, parse_positions_document,
    positions_for_image, save_positions, scale_positions, validate_positions,
)


def full(idx, x=10.0, y=20.0):
    return {lb: [x, y] for lb in expected_labels(idx)}


def test_expected_labels():
    assert expected_labels(0)[:3] == ["U1", "U2", "U3"]
    assert set(lb[0] for lb in expected_labels(0)) == {"U", "F", "L"}
    assert set(lb[0] for lb in expected_labels(1)) == {"D", "R", "B"}
    assert len(expected_labels(1)) == 27


def test_validate_ok():
    out = validate_positions(full(0), 0)
    assert len(out) == 27 and out["U1"] == (10.0, 20.0)


@pytest.mark.parametrize("bad", [
    {"X1": [1, 2]},
    {"U0": [1, 2]},
    {"U1": [1]},
    {"U1": "1,2"},
    {"U1": ["a", 2]},
    {"U1": [-1, 2]},
    {"U1": [float("nan"), 2]},
])
def test_validate_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        validate_positions(bad)


def test_validate_rejects_not_a_dict():
    with pytest.raises(ValueError):
        validate_positions([1, 2])


def test_validate_checks_labels_of_the_photo():
    p = full(0)
    del p["F3"]
    with pytest.raises(ValueError, match="missing F3"):
        validate_positions(p, 0)
    with pytest.raises(ValueError, match="unexpected"):
        validate_positions(full(0), 1)


def test_legacy_document_is_1080p():
    pos, res = parse_positions_document(full(1))
    assert res == tuple(LEGACY_POSITIONS_RESOLUTION) == (1920, 1080)
    assert len(pos) == 27


def test_v2_document_round_trip():
    doc = make_positions_document(full(0, 1.234, 5.678), (1280, 720))
    assert doc["version"] == 2 and doc["resolution"] == [1280, 720]
    pos, res = parse_positions_document(json.loads(json.dumps(doc)))
    assert res == (1280, 720)
    assert pos["L9"] == (1.23, 5.68)


@pytest.mark.parametrize("res", [[0, 10], [10], "x", [-5, 5]])
def test_bad_resolution(res):
    with pytest.raises(ValueError):
        parse_positions_document({"positions": full(0), "resolution": res})


def test_scale_positions():
    p = {"U1": (1920.0, 1080.0), "U2": (960.0, 540.0)}
    out = scale_positions(p, (1920, 1080), (1280, 720))
    assert out["U1"] == pytest.approx((1280.0, 720.0))
    assert out["U2"] == pytest.approx((640.0, 360.0))
    assert scale_positions(p, (1920, 1080), (1920, 1080)) == p


def test_save_and_load(tmp_path):
    path = tmp_path / "sub" / "p.json"
    save_positions(path, full(1, 100, 200), (960, 540))
    pos, res = load_positions(path)
    assert res == (960, 540) and pos["D1"] == (100.0, 200.0)
    assert not list(path.parent.glob("*.tmp"))
    scaled = positions_for_image(path, (1080, 1920, 3), 1)
    assert scaled["D1"] == pytest.approx((200.0, 400.0))
    with pytest.raises(ValueError):
        positions_for_image(path, (1080, 1920, 3), 0)


def test_save_rejects_invalid(tmp_path):
    with pytest.raises(ValueError):
        save_positions(tmp_path / "p.json", {"U1": [1, 2], "Z9": [1, 1]}, (10, 10))
    assert not (tmp_path / "p.json").exists()


def test_repository_position_files_are_valid():
    for idx, path in enumerate((POLYGON_POSITIONS_PATH_1, POLYGON_POSITIONS_PATH_2)):
        pos, res = load_positions(path)
        validate_positions({k: list(v) for k, v in pos.items()}, idx)
        w, h = res
        assert all(0 <= x <= w and 0 <= y <= h for x, y in pos.values())
