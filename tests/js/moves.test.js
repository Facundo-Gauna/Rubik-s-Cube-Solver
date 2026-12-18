// Run with: node --test tests/js
"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");

const M = require(path.join(__dirname, "..", "..", "src", "templates", "js", "moves.js"));

// Tiny cube model (corners and edges as permutations of sticker positions)
// built from 3D rotations, independent from the code under test.
function buildModel() {
  const normals = { U: [0, 1, 0], D: [0, -1, 0], R: [1, 0, 0], L: [-1, 0, 0], F: [0, 0, 1], B: [0, 0, -1] };
  const stickers = [];
  for (const f of Object.keys(normals)) {
    const n = normals[f];
    for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) {
      const p = n.map(v => v * 1);
      // pick the two free axes
      const free = [0, 1, 2].filter(i => n[i] === 0);
      p[free[0]] = a; p[free[1]] = b;
      stickers.push({ f, p, n });
    }
  }
  const key = s => s.p.join(",") + "|" + s.n.join(",");
  const index = new Map(stickers.map((s, i) => [key(s), i]));
  function rot(v, axis) { // 90 deg clockwise looking at the face from outside
    const [x, y, z] = v;
    if (axis[0]) return axis[0] > 0 ? [x, z, -y] : [x, -z, y];
    if (axis[1]) return axis[1] > 0 ? [-z, y, x] : [z, y, -x];
    return axis[2] > 0 ? [y, -x, z] : [-y, x, z];
  }
  const perms = {};
  for (const f of Object.keys(normals)) {
    const ax = normals[f];
    const perm = stickers.map((_, i) => i);
    stickers.forEach((s, i) => {
      const inLayer = s.p[0] * ax[0] + s.p[1] * ax[1] + s.p[2] * ax[2] === 1;
      if (!inLayer) return;
      const t = { p: rot(s.p, ax), n: rot(s.n, ax) };
      perm[index.get(key(t))] = i;
    });
    perms[f] = perm;
  }
  function apply(state, moves) {
    for (const m of moves) {
      const times = m.endsWith("2") ? 2 : m.endsWith("'") ? 3 : 1;
      for (let k = 0; k < times; k++) state = perms[m[0]].map(src => state[src]);
    }
    return state;
  }
  const solved = stickers.map((_, i) => i);
  return { apply, solved };
}

const model = buildModel();

test("parse accepts the 18 moves and spacing", () => {
  assert.equal(M.VALID.length, 18);
  assert.deepEqual(M.parse("  R  U'\tF2 \n"), ["R", "U'", "F2"]);
  assert.deepEqual(M.parse(""), []);
  assert.deepEqual(M.parse(null), []);
});

test("parse rejects everything else", () => {
  for (const bad of ["X", "r", "R3", "R'2", "M", "Rw", "U2'"]) {
    assert.throws(() => M.parse(bad), /Invalid move/);
  }
  assert.throws(() => M.parse("R Q U"), /Q/);
});

test("invert undoes sequences", () => {
  assert.deepEqual(M.invert("R U2 F'"), ["F", "U2", "R'"]);
  assert.deepEqual(M.invert([]), []);
  for (let n = 0; n < 50; n++) {
    const seq = Array.from({ length: 20 }, () => M.VALID[Math.floor(Math.random() * 18)]);
    const s = model.apply(model.apply(model.solved, seq), M.invert(seq));
    assert.deepEqual(s, model.solved);
  }
});

test("expandU gives the robot's macro and has the effect of U", () => {
  assert.deepEqual(M.expandU("U"), ["L", "R", "B2", "F2", "L'", "R'", "D", "L", "R", "B2", "F2", "L'", "R'"]);
  assert.deepEqual(M.expandU("R F"), ["R", "F"]);
  for (const u of ["U", "U'", "U2"]) {
    assert.deepEqual(model.apply(model.solved, M.expandU(u)), model.apply(model.solved, [u]));
  }
  assert.equal(M.expandU("U' R U2").length, 13 + 1 + 13);
});

test("the test model is sane (R has order 4, sexy move order 6)", () => {
  let s = model.solved;
  for (let i = 0; i < 4; i++) s = model.apply(s, ["R"]);
  assert.deepEqual(s, model.solved);
  s = model.solved;
  for (let i = 0; i < 6; i++) s = model.apply(s, ["R", "U", "R'", "U'"]);
  assert.deepEqual(s, model.solved);
  assert.notDeepEqual(model.apply(model.solved, ["R", "U"]), model.solved);
});
