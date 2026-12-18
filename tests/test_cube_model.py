"""Tests for src/cube_model.py (our own MIT cube model)."""

import random

import pytest

import cube_model as cm

FACES = "URFDLB"


def random_moves(rng, n):
    return [rng.choice(cm.VALID_MOVES) for _ in range(n)]


def test_solved_string_layout():
    assert cm.SOLVED == "U" * 9 + "R" * 9 + "F" * 9 + "D" * 9 + "L" * 9 + "B" * 9
    assert len(cm.VALID_MOVES) == 18


@pytest.mark.parametrize("move", cm.VALID_MOVES)
def test_every_move_is_a_permutation(move):
    perm = cm.MOVE_PERMUTATIONS[move]
    assert sorted(perm) == list(range(54))


@pytest.mark.parametrize("face", FACES)
def test_quarter_turn_has_order_four(face):
    state = cm.SOLVED
    for _ in range(4):
        state = cm.apply_move(state, face)
        if _ < 3:
            assert state != cm.SOLVED
    assert state == cm.SOLVED


@pytest.mark.parametrize("face", FACES)
def test_double_and_prime_are_consistent(face):
    s = cm.apply_moves(cm.SOLVED, [face, face])
    assert s == cm.apply_move(cm.SOLVED, face + "2")
    s = cm.apply_moves(cm.SOLVED, [face, face, face])
    assert s == cm.apply_move(cm.SOLVED, face + "'")


@pytest.mark.parametrize("face", FACES)
def test_centres_never_move(face):
    s = cm.apply_moves(cm.SOLVED, [face, face + "2"])
    for i, f in enumerate(FACES):
        assert s[i * 9 + 4] == f


def test_r_move_known_result():
    # After R, the U face's right column shows F colours (standard behaviour).
    s = cm.apply_move(cm.SOLVED, "R")
    assert s[0:9] == "UUFUUFUUF"
    assert s[18:27] == "FFDFFDFFD"
    assert s[9:18] == "R" * 9


def test_u_move_known_result():
    # After U (clockwise seen from above), F's top row shows R colours.
    s = cm.apply_move(cm.SOLVED, "U")
    assert s[18:21] == "RRR"
    assert s[9:12] == "BBB"
    assert s[36:39] == "FFF"
    assert s[45:48] == "LLL"


def test_sexy_move_has_order_six():
    s = cm.SOLVED
    for i in range(6):
        s = cm.apply_moves(s, "R U R' U'")
        assert (s == cm.SOLVED) == (i == 5)


def test_invert_moves_undoes_sequences():
    rng = random.Random(1)
    for _ in range(200):
        seq = random_moves(rng, rng.randint(0, 30))
        s = cm.apply_moves(cm.SOLVED, seq)
        assert cm.apply_moves(s, cm.invert_moves(seq)) == cm.SOLVED


def test_invert_moves_text():
    assert cm.invert_moves("R U2 F'") == ["F", "U2", "R'"]
    assert cm.invert_moves("") == []


def test_u_macro_used_by_the_robot_equals_u():
    """The robot has no U motor. It does X D X with X = L R B2 F2 L' R'."""
    x = "L R B2 F2 L' R'"
    for suffix in ("", "'", "2"):
        macro = f"{x} D{suffix} {x}"
        assert cm.apply_moves(cm.SOLVED, macro) == cm.apply_move(cm.SOLVED, "U" + suffix)
    rng = random.Random(3)
    for _ in range(50):
        start = cm.apply_moves(cm.SOLVED, random_moves(rng, 25))
        assert cm.apply_moves(start, f"{x} D {x}") == cm.apply_move(start, "U")


@pytest.mark.parametrize("text, expected", [
    ("", []),
    ("   ", []),
    ("R", ["R"]),
    ("R  U'\tF2\n", ["R", "U'", "F2"]),
])
def test_parse_moves_valid(text, expected):
    assert cm.parse_moves(text) == expected


@pytest.mark.parametrize("text", ["X", "r", "R3", "R'2", "M", "x", "Rw", "U2'", "R,U"])
def test_parse_moves_rejects_invalid(text):
    with pytest.raises(ValueError, match="Invalid move"):
        cm.parse_moves(text)


def test_parse_moves_none():
    assert cm.parse_moves(None) == []


def test_verify_accepts_reachable_states():
    rng = random.Random(7)
    for _ in range(300):
        s = cm.apply_moves(cm.SOLVED, random_moves(rng, rng.randint(1, 40)))
        assert cm.verify(s) == 0


def swap(s, i, j):
    lst = list(s)
    lst[i], lst[j] = lst[j], lst[i]
    return "".join(lst)


def test_verify_wrong_counts():
    assert cm.verify("U" * 54) == -1
    assert cm.verify("short") == -1
    assert cm.verify(None) == -1


def test_verify_centre_out_of_place():
    s = swap(cm.SOLVED, 4, 13)  # swap U and R centres
    assert cm.verify(s) in (-7,)


def test_verify_flipped_edge():
    # Flip the UF edge (U8 / F2).
    s = swap(cm.SOLVED, cm._f("U8"), cm._f("F2"))
    assert cm.verify(s) == -3


def test_verify_twisted_corner():
    # Twist URF corner: U9 -> R1 -> F3.
    s = list(cm.SOLVED)
    a, b, c = cm._f("U9"), cm._f("R1"), cm._f("F3")
    s[a], s[b], s[c] = s[c], s[a], s[b]
    assert cm.verify("".join(s)) == -5


def test_verify_two_swapped_edges_is_parity_error():
    # Swap the UF and UR edges (both stickers): permutation parity breaks.
    s = cm.SOLVED
    s = swap(s, cm._f("U8"), cm._f("U6"))
    s = swap(s, cm._f("F2"), cm._f("R2"))
    assert cm.verify(s) == -6


def test_verify_rejects_mirrored_corner_that_kociemba_accepts():
    # A corner whose side colours are swapped cannot exist on a real cube.
    s = cm.SOLVED
    s = swap(s, cm._f("R1"), cm._f("F3"))  # URF corner mirrored
    assert cm.verify(s) != 0


def test_verify_messages_are_text():
    ok, msg = cm.verify_message(cm.SOLVED)
    assert ok and msg
    ok, msg = cm.verify_message("U" * 54)
    assert not ok and isinstance(msg, str) and msg


def test_is_solved():
    assert cm.is_solved(cm.SOLVED)
    assert not cm.is_solved(cm.apply_move(cm.SOLVED, "F"))
