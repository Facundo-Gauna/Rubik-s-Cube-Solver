"""cube_solver.py — cube state and Kociemba solver wrapper.

Responsibilities
----------------
* ``CubeState`` keeps the state of the physical cube as a 54-character
  facelet string (Kociemba order, see ``cube_model``) and applies moves.
* ``CubeSolver`` turns a scanned sticker map (``{'U1': 'B', ...}``) into a
  facelet string, validates it and asks the ``kociemba`` package for a
  solution. It can also compute the moves needed to go from the current
  state to any pattern.

Design decisions
----------------
* Validation uses ``cube_model.verify``. It is stricter than the checks
  inside the ``kociemba`` package, which accept some impossible cubes (for
  example two stickers swapped between two corners) and then return a
  "solution" that does not solve anything.
* A scan is turned into a cube by ``scan_check`` with the fixed per-face
  rotations in ``config.FACE_ROTATIONS`` (photos taken as the guide shows,
  fixed centres). There is no "try all 4^6 face rotations" search any more: it
  could turn a badly scanned cube into a *different* valid cube, and the
  robot would then solve the wrong cube. When a scan is invalid a short
  message and the points to check are returned to the UI.
* A solved cube needs no moves: ``solve`` returns an empty solution instead
  of the 13 pointless moves that ``kociemba.solve`` produces for it.
* Solutions are cached with ``functools.lru_cache`` (bounded).

Copyright (c) 2025 Facundo Gauna & Ulises Carnevale. Licensed under MIT License.
"""

from __future__ import annotations

import functools
import logging
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import kociemba

import cube_model
import scan_check
from config import FACE_TO_COLOR, FACES_INIT_STATE

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

# Kept here for the tests and tools that build scans from a known cube.
mapping_from_colorstr = scan_check.mapping_from_colorstr


@functools.lru_cache(maxsize=256)
def _kociemba_solve(facelets: str, pattern: Optional[str] = None) -> str:
    """Cached call to the kociemba package. Raises ValueError on failure."""
    if pattern is None:
        return kociemba.solve(facelets)
    return kociemba.solve(facelets, pattern)


@dataclass
class CubeState:
    """State of the physical cube, as the app believes it to be."""

    face_status: str = FACES_INIT_STATE  # 54 face letters (U,R,F,D,L,B)
    solution: str = ""  # last computed solution

    @property
    def color_status(self) -> str:
        return "".join(FACE_TO_COLOR[f] for f in self.face_status)

    def face_status_set(self, face_status_new: str) -> None:
        if not isinstance(face_status_new, str) or len(face_status_new) != 54:
            raise ValueError("face_status must be a 54-character string (U,R,F,D,L,B each 9 stickers).")
        self.face_status = face_status_new

    def reset_state(self) -> None:
        self.face_status = FACES_INIT_STATE
        self.solution = ""

    def move(self, mv: str) -> None:
        """Apply one move (``R``, ``U'``, ``F2``...). Raises ValueError for anything else."""
        self.face_status = cube_model.apply_move(self.face_status, mv)

    def apply_sequence(self, seq: str) -> List[str]:
        tokens = cube_model.parse_moves(seq)
        self.face_status = cube_model.apply_moves(self.face_status, tokens)
        return tokens

    def is_solved(self) -> bool:
        return cube_model.is_solved(self.face_status)


class CubeSolver:
    def __init__(self) -> None:
        self.cube_state = CubeState()
        self._lock = threading.Lock()
        self.last_problem: List[str] = []       # scanner points to check after a failed scan

    # ----- building and validating -----

    def _build_facelets_from_mapping(self, mapping: Dict[str, str]) -> Tuple[str, str]:
        """Build (color_str, facelet_str) from ``{'U1': 'B', ...}``.

        Raises ``scan_check.ScanError`` (a ValueError) with a short message
        and the points to check when the colours are not a real cube.
        """
        scan = scan_check.scan_to_cube(mapping)
        return scan.color_str, scan.facelets

    @staticmethod
    def validate_facelet(facelets: str) -> Tuple[bool, str]:
        return cube_model.verify_message(facelets)

    # ----- solving -----

    def _store(self, facelets: str, solution: str) -> None:
        with self._lock:
            self.cube_state.face_status_set(facelets)
            self.cube_state.solution = solution

    def solve(self, mapping: Optional[Dict[str, str]] = None, facelets: Optional[str] = None) -> Tuple[bool, str]:
        """Solve a scanned mapping, a facelet string, or the current state.

        Returns ``(ok, message)``. On success ``cube_state`` holds the cube and
        ``cube_state.solution`` the moves (empty when the cube is already solved).
        """
        self.last_problem = []
        try:
            if mapping is not None:
                _, facelets = self._build_facelets_from_mapping(mapping)
            elif facelets is None:
                facelets = self.cube_state.face_status
            if not isinstance(facelets, str) or len(facelets) != 54:
                return False, "facelets must be a 54-character string"

            ok, msg = self.validate_facelet(facelets)
            if not ok:
                return False, f"Invalid cube: {msg}"

            if cube_model.is_solved(facelets):
                self._store(facelets, "")
                return True, "Already solved"

            solution = _kociemba_solve(facelets)
            if cube_model.apply_moves(facelets, solution) != cube_model.SOLVED:
                # Should never happen after verify(); guards against a bad solver result.
                return False, "Solver returned a sequence that does not solve the cube"
            self._store(facelets, solution)
            return True, "Solved"
        except scan_check.ScanError as e:
            self.last_problem = e.labels
            return False, str(e)
        except ValueError as e:
            return False, str(e)
        except Exception as e:  # pragma: no cover - unexpected
            logger.exception("Solver error: %s", e)
            return False, str(e)

    def moves_to_pattern(self, pattern_moves: str) -> Tuple[bool, str]:
        """Moves that take the *current* cube to the pattern ``solved + pattern_moves``.

        Works from any state, so patterns no longer depend on remembering
        which pattern was shown last.
        """
        try:
            target = cube_model.apply_moves(cube_model.SOLVED, pattern_moves)
            current = self.cube_state.face_status
            ok, msg = self.validate_facelet(current)
            if not ok:
                return False, f"Current state is invalid: {msg}"
            if current == target:
                return True, ""
            if target == cube_model.SOLVED:
                solution = _kociemba_solve(current)
            else:
                solution = _kociemba_solve(current, target)
            if cube_model.apply_moves(current, solution) != target:
                return False, "Solver returned a sequence that does not reach the pattern"
            return True, solution
        except ValueError as e:
            return False, str(e)


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(prog="cube_solver.py", description="Solve a 54-char facelet string.")
    parser.add_argument("facelets", nargs="?", help="54-char facelet string (URFDLB order)")
    args = parser.parse_args()
    solver = CubeSolver()
    if args.facelets:
        ok, msg = solver.solve(facelets=args.facelets.strip())
        print(ok, msg, solver.cube_state.solution if ok else "")
    else:
        parser.print_help()
