"""Tests for src/cube_solver.py (state, scan conversion, kociemba wrapper)."""

import random

import pytest

import cube_model as cm
from config import FACE_TO_COLOR
from cube_solver import CubeSolver, CubeState, mapping_from_colorstr


def colors_of(facelets):
    return "".join(FACE_TO_COLOR[f] for f in facelets)


def scan_of(facelets):
    """What the scanner would send for a cube in this state."""
    return mapping_from_colorstr(colors_of(facelets))


def scrambled(seed, n=25):
    rng = random.Random(seed)
    return cm.apply_moves(cm.SOLVED, [rng.choice(cm.VALID_MOVES) for _ in range(n)])


def test_mapping_from_colorstr_round_trip():
    solver = CubeSolver()
    for seed in range(20):
        facelets = scrambled(seed)
        color_str = colors_of(facelets)
        mapping = mapping_from_colorstr(color_str)
        assert len(mapping) == 54
        built_colors, built_facelets = solver._build_facelets_from_mapping(mapping)
        assert built_colors == color_str
        assert built_facelets == facelets


def test_cube_state_moves():
    st = CubeState()
    assert st.is_solved()
    st.move("R")
    assert not st.is_solved()
    st.apply_sequence("R'")
    assert st.is_solved()
    with pytest.raises(ValueError):
        st.move("X")
    with pytest.raises(ValueError):
        st.apply_sequence("R X")
    assert st.is_solved(), "a rejected sequence must not change the state"
    st.apply_sequence("F")
    st.reset_state()
    assert st.is_solved() and st.solution == ""


def test_cube_state_color_status():
    st = CubeState()
    assert st.color_status == "".join(FACE_TO_COLOR[f] * 9 for f in "URFDLB")
    with pytest.raises(ValueError):
        st.face_status_set("UUU")


def test_solve_solved_cube_returns_no_moves():
    s = CubeSolver()
    ok, msg = s.solve(scan_of(cm.SOLVED))
    assert ok and msg == "Already solved"
    assert s.cube_state.solution == ""


@pytest.mark.parametrize("seed", range(12))
def test_solve_scrambled_scan(seed):
    s = CubeSolver()
    facelets = scrambled(seed)
    ok, msg = s.solve(scan_of(facelets))
    assert ok, msg
    assert s.cube_state.face_status == facelets
    assert cm.apply_moves(facelets, s.cube_state.solution) == cm.SOLVED
    assert len(cm.parse_moves(s.cube_state.solution)) <= 25


def test_solve_current_state():
    s = CubeSolver()
    s.cube_state.apply_sequence("R U F' D2 L B")
    ok, _ = s.solve()
    assert ok
    assert cm.apply_moves(s.cube_state.face_status, s.cube_state.solution) == cm.SOLVED


def test_solve_facelets_argument():
    s = CubeSolver()
    f = scrambled(99)
    ok, _ = s.solve(facelets=f)
    assert ok and s.cube_state.face_status == f


def test_solve_missing_sticker():
    s = CubeSolver()
    m = scan_of(cm.SOLVED)
    del m["F5"]
    ok, msg = s.solve(m)
    assert not ok and msg == "1 sticker(s) have no colour yet. Paint them first."
    assert s.last_problem == ["F5"]


def test_solve_unknown_colour():
    s = CubeSolver()
    m = scan_of(cm.SOLVED)
    m["F1"] = "P"
    ok, msg = s.solve(m)
    assert not ok and "Unknown colour" in msg and s.last_problem == ["F1"]


def test_solve_wrong_colour_counts():
    s = CubeSolver()
    m = scan_of(cm.SOLVED)
    m["F1"] = m["U1"]
    ok, msg = s.solve(m)
    assert not ok
    assert msg == ("Each colour must appear 9 times, but there are 10 blue and 8 yellow. "
                   "Find the stickers painted with the wrong colour.")


def test_solve_impossible_cube_is_rejected_and_state_kept():
    s = CubeSolver()
    s.cube_state.apply_sequence("R")
    before = s.cube_state.face_status
    f = list(cm.SOLVED)
    a, b = cm._f("R1"), cm._f("F3")
    f[a], f[b] = f[b], f[a]  # mirrored corner: kociemba itself would accept it
    ok, msg = s.solve(facelets="".join(f))
    assert not ok and msg.startswith("Invalid cube")
    assert s.cube_state.face_status == before


def test_solve_rejects_duplicate_centre_colours():
    s = CubeSolver()
    m = scan_of(cm.SOLVED)
    m["F5"] = m["U5"]
    ok, msg = s.solve(m)
    assert not ok


def test_moves_to_pattern_from_solved_and_from_scramble():
    s = CubeSolver()
    pattern = "F2 B2 U2 D2 R2 L2"
    ok, moves = s.moves_to_pattern(pattern)
    assert ok
    target = cm.apply_moves(cm.SOLVED, pattern)
    assert cm.apply_moves(s.cube_state.face_status, moves) == target
    s.cube_state.apply_sequence("R U' F D2 B")
    ok, moves = s.moves_to_pattern(pattern)
    assert ok and cm.apply_moves(s.cube_state.face_status, moves) == target


def test_moves_to_pattern_trivial_and_solved_target():
    s = CubeSolver()
    assert s.moves_to_pattern("") == (True, "")
    s.cube_state.apply_sequence("R U")
    ok, moves = s.moves_to_pattern("")
    assert ok and cm.apply_moves(s.cube_state.face_status, moves) == cm.SOLVED


def test_moves_to_pattern_invalid_text():
    s = CubeSolver()
    ok, msg = s.moves_to_pattern("R Q")
    assert not ok and "Invalid move" in msg


def test_all_gallery_patterns_are_reachable():
    patterns = [
        "F2 B2 U2 D2 R2 L2",
        "R' L' U2 F2 D2 F2 R L B2 U2 B2 U2",
        "U B D' F2 D B' U' R2 D F2 D' R2 D F2 D' R2",
        "U D' R L' F B' U D'",
        "F B' U F U F U L B L2 B' U F' L U L' B",
    ]
    s = CubeSolver()
    for p in patterns:
        ok, moves = s.moves_to_pattern(p)
        assert ok
        s.cube_state.apply_sequence(moves)
        assert s.cube_state.face_status == cm.apply_moves(cm.SOLVED, p)
