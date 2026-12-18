/*
moves.js: move notation helpers shared by the page and the tests
================================================================

Only the 18 standard moves are valid: U R F D L B, each optionally followed
by ' (counter-clockwise) or 2 (half turn). The Python side uses the same rule
(src/cube_model.py), so a sequence the page accepts is also accepted by the
backend and by the firmware.

The robot has no motor on U. It does U as
    X D X   with X = L R B2 F2 L' R'
(X undoes itself, so U' is X D' X and U2 is X D2 X). `expandU` writes that
out, so the 3D cube can show exactly what the robot does.

Exposed as `window.RubikMoves` in the browser and as a CommonJS module for
`node --test tests/js`.

Copyright (c) 2025 Facundo Gauna & Ulises Carnevale. MIT License.
*/

(function (root) {
  "use strict";

  const FACES = ["U", "R", "F", "D", "L", "B"];
  const VALID = FACES.flatMap(f => [f, f + "'", f + "2"]);
  const VALID_SET = new Set(VALID);
  const U_HELPER = ["L", "R", "B2", "F2", "L'", "R'"];

  // Split on spaces and check every token. Throws an Error naming the bad ones.
  function parse(text) {
    if (text === null || text === undefined) return [];
    const tokens = String(text).trim().split(/\s+/).filter(Boolean);
    const bad = tokens.filter(t => !VALID_SET.has(t));
    if (bad.length) {
      throw new Error(`Invalid move(s): ${bad.join(", ")}. Valid: U D L R F B, optionally followed by ' or 2`);
    }
    return tokens;
  }

  function invertMove(m) {
    if (m.endsWith("2")) return m;
    if (m.endsWith("'")) return m.slice(0, -1);
    return m + "'";
  }

  // Moves that undo a sequence (array or string).
  function invert(moves) {
    const list = Array.isArray(moves) ? moves.slice() : parse(moves);
    return list.reverse().map(invertMove);
  }

  // Replace each U move by the sequence the robot really performs.
  function expandU(moves) {
    const list = Array.isArray(moves) ? moves : parse(moves);
    const out = [];
    for (const m of list) {
      if (m[0] === "U") {
        out.push(...U_HELPER, "D" + m.slice(1), ...U_HELPER);
      } else {
        out.push(m);
      }
    }
    return out;
  }

  const api = { FACES, VALID, U_HELPER, parse, invert, invertMove, expandU };
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.RubikMoves = api;
})(typeof window !== "undefined" ? window : globalThis);
