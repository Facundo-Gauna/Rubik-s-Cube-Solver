"""cube_model.py — small, dependency-free model of a 3x3x3 cube.

Written from scratch for this project (MIT). It replaces the old
``kociemba_module.py`` file, which was a copy of the GPL-licensed
``pykociemba`` code. The solver itself still comes from the ``kociemba``
package, installed from PyPI as an external dependency.

Facelet layout
--------------
A cube state is a 54-character string in the standard Kociemba order::

    U1..U9, R1..R9, F1..F9, D1..D9, L1..L9, B1..B9

Each face is read row by row as it appears in the usual unfolded net
(U on top of F, L-F-R-B in the middle row, D under F). Characters are the
face letters ``U R F D L B`` (which face's centre colour the sticker has).

What this module offers
-----------------------
* ``apply_moves(state, "R U R' U2")``: apply moves with exact permutations.
* ``verify(state)``: the same checks as Kociemba's ``CubieCube.verify``
  (every corner and edge exactly once, twist, flip and parity).
* ``parse_moves(text)``: strict parser for the move notation used by the app.

Moves are built from 3D geometry (each sticker has a position and a normal,
and a quarter turn is a 90 degree rotation of one layer), so there are no
hand-typed permutation tables that could contain typos.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

FACES: str = "URFDLB"
SOLVED: str = "".join(f * 9 for f in FACES)

# Outward normal of every face (x = right, y = up, z = front).
_NORMALS: Dict[str, Tuple[int, int, int]] = {
    "U": (0, 1, 0),
    "D": (0, -1, 0),
    "R": (1, 0, 0),
    "L": (-1, 0, 0),
    "F": (0, 0, 1),
    "B": (0, 0, -1),
}

VALID_MOVES: Tuple[str, ...] = tuple(f + s for f in FACES for s in ("", "'", "2"))


def _sticker_position(face: str, index: int) -> Tuple[int, int, int]:
    """Cubie coordinates of sticker ``index`` (0..8) of ``face``."""
    r, c = divmod(index, 3)
    if face == "U":
        return (c - 1, 1, r - 1)
    if face == "D":
        return (c - 1, -1, 1 - r)
    if face == "F":
        return (c - 1, 1 - r, 1)
    if face == "B":
        return (1 - c, 1 - r, -1)
    if face == "R":
        return (1, 1 - r, 1 - c)
    if face == "L":
        return (-1, 1 - r, c - 1)
    raise ValueError(face)


# (position, normal) for each of the 54 facelets, in Kociemba order.
_FACELETS: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = [
    (_sticker_position(f, i), _NORMALS[f]) for f in FACES for i in range(9)
]
_INDEX_OF = {fl: n for n, fl in enumerate(_FACELETS)}


def _rotate_clockwise(v: Tuple[int, int, int], axis: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """Rotate ``v`` by 90 degrees clockwise when looking at the face along -axis."""
    ax, ay, az = axis
    vx, vy, vz = v
    # Rodrigues with theta = -90 degrees: v' = -(a x v) + a (a . v)
    cross = (ay * vz - az * vy, az * vx - ax * vz, ax * vy - ay * vx)
    dot = ax * vx + ay * vy + az * vz
    return (-cross[0] + ax * dot, -cross[1] + ay * dot, -cross[2] + az * dot)


def _quarter_turn_permutation(face: str) -> List[int]:
    """perm[dest] = src for a clockwise quarter turn of ``face``."""
    axis = _NORMALS[face]
    perm = list(range(54))
    for src, (pos, normal) in enumerate(_FACELETS):
        if sum(p * a for p, a in zip(pos, axis)) != 1:
            continue  # sticker not in the turning layer
        dest = _INDEX_OF[(_rotate_clockwise(pos, axis), _rotate_clockwise(normal, axis))]
        perm[dest] = src
    return perm


def _compose(first: Sequence[int], second: Sequence[int]) -> List[int]:
    """Permutation that applies ``first`` and then ``second``."""
    return [first[second[i]] for i in range(54)]


MOVE_PERMUTATIONS: Dict[str, List[int]] = {}
for _face in FACES:
    _q = _quarter_turn_permutation(_face)
    _h = _compose(_q, _q)
    MOVE_PERMUTATIONS[_face] = _q
    MOVE_PERMUTATIONS[_face + "2"] = _h
    MOVE_PERMUTATIONS[_face + "'"] = _compose(_h, _q)


def parse_moves(text: str) -> List[str]:
    """Split a move string into tokens and reject anything that is not a valid move.

    Only the 18 standard tokens are accepted (``U R F D L B`` with an optional
    ``'`` or ``2``). Lower case, wide moves, slices and rotations are rejected
    on purpose, because the robot cannot do them.
    """
    if text is None:
        return []
    tokens = [t for t in str(text).split() if t]
    bad = [t for t in tokens if t not in MOVE_PERMUTATIONS]
    if bad:
        raise ValueError(f"Invalid move(s): {', '.join(bad)}. Valid: {' '.join(VALID_MOVES)}")
    return tokens


def apply_move(state: str, move: str) -> str:
    perm = MOVE_PERMUTATIONS.get(move)
    if perm is None:
        raise ValueError(f"Invalid move: {move!r}")
    return "".join(state[perm[i]] for i in range(54))


def apply_moves(state: str, moves: str | Sequence[str]) -> str:
    tokens = parse_moves(moves) if isinstance(moves, str) else list(moves)
    for mv in tokens:
        state = apply_move(state, mv)
    return state


def invert_moves(moves: str | Sequence[str]) -> List[str]:
    tokens = parse_moves(moves) if isinstance(moves, str) else list(moves)
    out = []
    for mv in reversed(tokens):
        if mv.endswith("2"):
            out.append(mv)
        elif mv.endswith("'"):
            out.append(mv[0])
        else:
            out.append(mv + "'")
    return out


# ---------------------------------------------------------------------------
# Verification (corner/edge level)
# ---------------------------------------------------------------------------

def _f(name: str) -> int:
    """Facelet index from a label such as 'U9'."""
    return FACES.index(name[0]) * 9 + int(name[1]) - 1


# Corner positions URF, UFL, ULB, UBR, DFR, DLF, DBL, DRB.
CORNER_FACELETS: Tuple[Tuple[int, int, int], ...] = tuple(
    tuple(_f(x) for x in c.split())  # type: ignore[misc]
    for c in (
        "U9 R1 F3", "U7 F1 L3", "U1 L1 B3", "U3 B1 R3",
        "D3 F9 R7", "D1 L9 F7", "D7 B9 L7", "D9 R9 B7",
    )
)
CORNER_COLORS: Tuple[str, ...] = ("URF", "UFL", "ULB", "UBR", "DFR", "DLF", "DBL", "DRB")

# Edge positions UR, UF, UL, UB, DR, DF, DL, DB, FR, FL, BL, BR.
EDGE_FACELETS: Tuple[Tuple[int, int], ...] = tuple(
    tuple(_f(x) for x in e.split())  # type: ignore[misc]
    for e in (
        "U6 R2", "U8 F2", "U4 L2", "U2 B2", "D6 R8", "D2 F8",
        "D4 L8", "D8 B8", "F6 R4", "F4 L6", "B6 L4", "B4 R6",
    )
)
EDGE_COLORS: Tuple[str, ...] = ("UR", "UF", "UL", "UB", "DR", "DF", "DL", "DB", "FR", "FL", "BL", "BR")

VERIFY_MESSAGES = {
    0: "Cube OK",
    -1: "Each face letter must appear exactly 9 times",
    -2: "Not all 12 edges exist exactly once",
    -3: "Flip error: one edge has to be flipped",
    -4: "Not all 8 corners exist exactly once",
    -5: "Twist error: one corner has to be twisted",
    -6: "Parity error: two corners or two edges have to be exchanged",
    -7: "Centres are not in the standard positions (U R F D L B)",
}


def _parity(perm: Sequence[int]) -> int:
    seen = [False] * len(perm)
    parity = 0
    for i in range(len(perm)):
        if seen[i]:
            continue
        j, length = i, 0
        while not seen[j]:
            seen[j] = True
            j = perm[j]
            length += 1
        parity ^= (length - 1) & 1
    return parity


def verify(state: str) -> int:
    """Return 0 if ``state`` is a solvable cube, or a negative error code.

    Codes match ``kociemba``'s ``verify`` (-2..-6), plus -1 for bad colour
    counts and -7 for centres out of place. See ``VERIFY_MESSAGES``.
    """
    if not isinstance(state, str) or len(state) != 54:
        return -1
    if any(state.count(f) != 9 for f in FACES):
        return -1
    if any(state[i * 9 + 4] != f for i, f in enumerate(FACES)):
        return -7

    corner_perm: List[int] = []
    twist = 0
    for facelets in CORNER_FACELETS:
        cols = [state[i] for i in facelets]
        ori = next((k for k in range(3) if cols[k] in "UD"), None)
        if ori is None:
            return -4
        c1, c2 = cols[(ori + 1) % 3], cols[(ori + 2) % 3]
        found = next((j for j, cc in enumerate(CORNER_COLORS) if cc[1] == c1 and cc[2] == c2), None)
        if found is None or cols[ori] != CORNER_COLORS[found][0]:
            return -4
        corner_perm.append(found)
        twist += ori
    if sorted(corner_perm) != list(range(8)):
        return -4

    edge_perm: List[int] = []
    flip = 0
    for a, b in EDGE_FACELETS:
        ca, cb = state[a], state[b]
        found = None
        for j, ec in enumerate(EDGE_COLORS):
            if (ca, cb) == (ec[0], ec[1]):
                found, o = j, 0
                break
            if (ca, cb) == (ec[1], ec[0]):
                found, o = j, 1
                break
        if found is None:
            return -2
        edge_perm.append(found)
        flip += o
    if sorted(edge_perm) != list(range(12)):
        return -2
    if flip % 2:
        return -3
    if twist % 3:
        return -5
    if _parity(corner_perm) != _parity(edge_perm):
        return -6
    return 0


def verify_message(state: str) -> Tuple[bool, str]:
    code = verify(state)
    return code == 0, VERIFY_MESSAGES.get(code, f"verify returned {code}")


def is_solved(state: str) -> bool:
    return state == SOLVED
