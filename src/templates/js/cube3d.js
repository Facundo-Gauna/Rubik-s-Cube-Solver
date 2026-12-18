/*
cube3d.js — 3D Rubik's cube renderer and UI controller
=================================================================

Purpose & responsibilities:
This module implements the 3D cube renderer and interactive cube controls used
in the project's frontend. It uses WebGL via the three.js library to draw a
rotatable, animatable Rubik's-cube, and exposes programmatic hooks that the
rest of the UI uses to apply moves, run animations, and synchronize the
visual state with the solver/model.

Major responsibilities:
- Build and render a 3D cube mesh composed of 27 cubies (3x3x3 logical grid).
- Translate high-level move tokens (e.g. "R", "U'", "F2") into visual
rotations of the corresponding slice of cubies, including smooth animations.
- Provide functions to run sequences, draw a given state, reset, and read
the colours shown (`colorString()`, used by the tests).
- Offer user interaction: mouse/touch drag to rotate the whole cube and UI
controls to rotate faces.
- Interoperate with the `rubik` object (global) to keep model and view
synchronized: when moves are applied via the UI, the view updates and viceversa.

Design notes:
- The module favors clarity over extreme optimization. Rotations are implemented
by grouping cubie meshes into temporary parent Objects to perform slice
rotations; after the rotation completes the meshes are reattached to the
main cube root and transforms are normalized.
- Animations use requestAnimationFrame loop integrated with three.js rendering.
Moves are animated by interpolating rotation angles over time according to
an easing function. Only one sequence runs at a time: `sequence()` returns
false at once when another one is running (`rubik.idle` tells whether the
cube is free).
- The rendering pipeline sets devicePixelRatio with a capped maximum to avoid
extremely large canvases on high-DPI displays.

Synchronization with the robot:
- Every move goes through `window.pywebview.api.send_sequence(move)`. The
animation runs while the robot turns; when the backend answers with an
error the animation is undone, so the screen never shows a move the robot
did not make. A sequence stops at the first error.
- When the "U" setting is OFF (the robot has no U motor) each U is shown as
the 13 moves the robot really makes (see moves.js).
- Move notation is checked by moves.js (`RubikMoves.parse`), with the same
rules as the backend and the firmware.

Accessibility & performance:
- Rendering uses WebGL. Ensure the target environment supports WebGL (modern
browsers / electron / pywebview).
- For slower machines consider lowering `MAX_PIXEL_RATIO` or reducing canvas
resolution to improve framerate.

Extensibility suggestions:
- Extract a small public event emitter for move start/finish so other modules
can react (play sound, update move history) instead of relying on globals.
- Add a configuration object to the public init function to avoid hardcoded
constants (colors, cubie size, padding) inside the module.
- Add optional VR/AR hooks to visualize the cube in immersive contexts.

------------------------------------------------------------------

Copyright (c) 2025 Facundo Gauna & Ulises Carnevale. MIT License.
*/

function initRubik3D(container) {
  // ---------- Scene ----------
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, container.clientWidth / container.clientHeight, 0.1, 1000);
  camera.position.set(5, 5, 5);

  const canvas = document.createElement('canvas');
  let context = canvas.getContext && canvas.getContext('webgl2', {
    antialias: false,           
    alpha: true,              
    powerPreference: 'high-performance',
    preserveDrawingBuffer: false
  });
  
  // webgl2 fallback a webgl
  if (!context) {
    context = canvas.getContext('webgl', {
      antialias: false,
      alpha: true,
      powerPreference: 'high-performance'
    });
  }

  const renderer = new THREE.WebGLRenderer({ canvas,context });
  renderer.setSize(container.clientWidth, container.clientHeight);
  
  const MAX_PIXEL_RATIO = 1.5; // 1.5-2
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, MAX_PIXEL_RATIO));
  renderer.setClearColor(0x0d1117, 0);
  renderer.autoClear = true;
  renderer.sortObjects = false;
  renderer.shadowMap.enabled = false;  


  container.appendChild(renderer.domElement);
  renderer.domElement.style.display = 'block';
  renderer.domElement.style.width = '100%';
  renderer.domElement.style.height = '100%';
  renderer.domElement.style.background = 'transparent';

  window.rubikRenderer = renderer;

  // ---------- Lights ----------
  scene.add(new THREE.AmbientLight(0xffffff, 0.35));
  const hemi = new THREE.HemisphereLight(0xe0f7ff, 0xffe8c0, 0.5);
  scene.add(hemi);

  const dir1 = new THREE.DirectionalLight(0xffffff, 0.8);
  dir1.position.set(5, 8, 5);

  const dir2 = new THREE.DirectionalLight(0xffe8c0, 0.4);
  dir2.position.set(-5, 8, -5);

  const dir3 = new THREE.DirectionalLight(0xc0d8ff, 0.4);
  dir3.position.set(5, -3, -5);

  scene.add(dir1, dir2, dir3);

  // ---------- Controls ----------
  const controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.enablePan = false;
  controls.enableZoom = false;
  controls.target.set(0, 0, 0);
  controls.update();

  const BASE_CUBE_GEOMETRY = new THREE.BoxGeometry(0.95, 0.95, 0.95, 1, 1, 1);
  const STICKER_GEOMETRY = new THREE.BoxGeometry(0.84, 0.84, 0.02, 1, 1, 1);

  // ---------- Materials ----------
  const PLASTIC_BASE  = (color) => new THREE.MeshStandardMaterial({
    color,
    roughness: 0.35,
    metalness: 0.05,
  });

  const BASE_COLOR_HEX = {
    W: 0xffffff,
    Y: 0xffff00,
    R: 0xff0000,
    O: 0xff6600,
    B: 0x0000ff,
    G: 0x00aa00,
  };

  const BASE_MATERIALS = {
    W: PLASTIC_BASE(BASE_COLOR_HEX.W),
    Y: PLASTIC_BASE(BASE_COLOR_HEX.Y),
    R: PLASTIC_BASE(BASE_COLOR_HEX.R),
    O: PLASTIC_BASE(BASE_COLOR_HEX.O),
    B: PLASTIC_BASE(BASE_COLOR_HEX.B),
    G: PLASTIC_BASE(BASE_COLOR_HEX.G),
  };

  const BLACK_PLASTIC = new THREE.MeshPhysicalMaterial({
    color: 0x000000,
    roughness: 0.4,
    metalness: 0.2,
    clearcoat: 1,
    clearcoatRoughness: 0.3,
  });

  // ---------- Create cubelets ----------
  const cubelets = [];
  const STEP = 0.95;

  function makeSticker(material, face) {
    const mesh = new THREE.Mesh(STICKER_GEOMETRY, material);
    mesh.userData.face = face;
    return mesh;
  }

  for (let x = -1; x <= 1; x++) {
    for (let y = -1; y <= 1; y++) {
      for (let z = -1; z <= 1; z++) {
        const base = new THREE.Mesh(BASE_CUBE_GEOMETRY, BLACK_PLASTIC );
        base.position.set(x * STEP, y * STEP, z * STEP);

        // store initial transforms for reset
        base.userData.initialPosition = base.position.clone();
        base.userData.initialRotation = base.rotation.clone();

        if (y === 1) {
          const s = makeSticker(BASE_MATERIALS.B, 'U');
          s.rotation.x = -Math.PI / 2;
          s.position.y = 0.485;
          base.add(s);
        }
        if (y === -1) {
          const s = makeSticker(BASE_MATERIALS.G, 'D');
          s.rotation.x = Math.PI / 2;
          s.position.y = -0.485;
          base.add(s);
        }
        if (z === 1) {
          const s = makeSticker(BASE_MATERIALS.Y, 'F');
          s.position.z = 0.485;
          base.add(s);
        }
        if (z === -1) {
          const s = makeSticker(BASE_MATERIALS.W, 'B');
          s.rotation.y = Math.PI;
          s.position.z = -0.485;
          base.add(s);
        }
        if (x === 1) {
          const s = makeSticker(BASE_MATERIALS.O, 'R');
          s.rotation.y = Math.PI / 2;
          s.position.x = 0.485;
          base.add(s);
        }
        if (x === -1) {
          const s = makeSticker(BASE_MATERIALS.R, 'L');
          s.rotation.y = -Math.PI / 2;
          s.position.x = -0.485;
          base.add(s);
        }

        scene.add(base);
        cubelets.push(base);
      }
    }
  }

  // Rotation of each move: layer (axis + index) and quarter turns (sign =
  // direction in three.js, 2 = half turn). Valid notation is checked by
  // RubikMoves.parse (moves.js) before anything reaches this table.
  const MOVES_MAP = {
    "D": { axis: "y", index: -1, dir: 1 },
    "D'": { axis: "y", index: -1, dir: -1 },
    "D2": { axis: "y", index: -1, dir: 2 },
    "F": { axis: "z", index: 1, dir: -1 },
    "F'": { axis: "z", index: 1, dir: 1 },
    "F2": { axis: "z", index: 1, dir: 2 },
    "B": { axis: "z", index: -1, dir: 1 },
    "B'": { axis: "z", index: -1, dir: -1 },
    "B2": { axis: "z", index: -1, dir: 2 },
    "R": { axis: "x", index: 1, dir: -1 },
    "R'": { axis: "x", index: 1, dir: 1 },
    "R2": { axis: "x", index: 1, dir: 2 },
    "L": { axis: "x", index: -1, dir: 1 },
    "L'": { axis: "x", index: -1, dir: -1 },
    "L2": { axis: "x", index: -1, dir: 2 },
    "U": { axis: "y", index: 1, dir: -1 },
    "U'": { axis: "y", index: 1, dir: 1 },
    "U2": { axis: "y", index: 1, dir: 2 },
  };

  // ---------- Rendering loop ----------
  function renderLoop() {
    requestAnimationFrame(renderLoop);
    controls.update();
    renderer.render(scene, camera);
  }
  renderLoop();

  // resize handling (debounced simple approach)
  let resizeTimer = null;
  window.addEventListener('resize', () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      camera.aspect = container.clientWidth / container.clientHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(container.clientWidth, container.clientHeight);
    }, 100);
  });

  // ---------- Move handling ----------
  // `busy` is true while one move animates, `sequenceRunning` while a whole
  // sequence runs. Other modules read them through the getters on `rubik`.
  let busy = false;
  let sequenceRunning = false;
  let DURATION = 400;
  let keysEnabled = true;
  const pi_div2 = Math.PI / 2;
  const sequencePanel = document.getElementById('sequence-summary');

  // Keyboard: U R F D L B turn a face, Shift for the counter-clockwise move.
  window.addEventListener('keydown', async (e) => {
    if (!keysEnabled || busy || sequenceRunning) return;
    if (window.canStartAction && !window.canStartAction()) return;
    if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
    const face = (e.key || "").toUpperCase();
    if (!RubikMoves.FACES.includes(face)) return;
    await sequence(face + (e.shiftKey ? "'" : ""));
  });

  function turnKeys(enable) {
    keysEnabled = !!enable;
  }

  function animateRotation(group, axis, start, target, duration) {
    return new Promise(resolve => {
      const t0 = performance.now();
      (function anim(now) {
        const t = Math.min(1, (now - t0) / duration);
        const eased = 1 - Math.pow(1 - t, 3);
        group.rotation[axis] = start + (target - start) * eased;
        if (t < 1) requestAnimationFrame(anim);
        else {
          group.rotation[axis] = target;
          resolve();
        }
      })(t0);
    });
  }

  // Put the cubies of a layer in a temporary group, rotate it (animated or
  // not) and put them back with their positions snapped to the grid.
  async function rotateLayer(notation, animated) {
    const { axis, index, dir } = MOVES_MAP[notation];
    const group = new THREE.Group();
    scene.add(group);
    cubelets.forEach(c => {
      if (Math.round(c.position[axis] / STEP) === index) group.attach(c);
    });
    const start = group.rotation[axis];
    const target = start + (dir === 2 ? Math.PI : dir * pi_div2);
    if (animated) await animateRotation(group, axis, start, target, DURATION);
    else group.rotation[axis] = target;

    [...group.children].forEach(ch => {
      ch.updateMatrixWorld(true);
      scene.attach(ch);
      ch.position.x = Math.round(ch.position.x / STEP) * STEP;
      ch.position.y = Math.round(ch.position.y / STEP) * STEP;
      ch.position.z = Math.round(ch.position.z / STEP) * STEP;
      ch.rotation.x = Math.round(ch.rotation.x / pi_div2) * pi_div2;
      ch.rotation.y = Math.round(ch.rotation.y / pi_div2) * pi_div2;
      ch.rotation.z = Math.round(ch.rotation.z / pi_div2) * pi_div2;
      ch.updateMatrixWorld(true);
    });
    scene.remove(group);
  }

  // One move on the robot and on screen at the same time. The backend only
  // updates its cube state when the robot confirms; if it refuses or fails,
  // the animation is undone so the screen keeps showing the real cube.
  async function move(notation) {
    let backend = Promise.resolve({ ok: true, simulated: true });
    if (window.pywebview && window.pywebview.api) {
      backend = window.pywebview.api.send_sequence(notation)
        .catch(e => ({ ok: false, error: String(e) }));
    }
    const [res] = await Promise.all([backend, rotateLayer(notation, true)]);
    if (!res || !res.ok) {
      await rotateLayer(RubikMoves.invertMove(notation), false);
      throw new Error((res && res.error) || "The robot did not confirm the move");
    }
    return res;
  }

  // Run a sequence move by move. Returns true when every move was done.
  // On an error it stops, shows it in the sequence bar and returns false
  // (it never throws, so callers can simply check the result).
  async function sequence(sequenceStr) {
    if (busy || sequenceRunning) return false;
    let moves;
    try {
      moves = RubikMoves.parse(sequenceStr);
    } catch (e) {
      sequencePanel.textContent = e.message;
      return false;
    }
    if (!window.UsageU) moves = RubikMoves.expandU(moves);
    sequencePanel.textContent = (sequenceStr || "").trim() || '—';
    if (!moves.length) return true;

    sequenceRunning = true;
    try {
      for (const mv of moves) {
        busy = true;
        try {
          await move(mv);
        } finally {
          busy = false;
        }
      }
      return true;
    } catch (e) {
      console.error("sequence stopped:", e);
      sequencePanel.textContent = "Stopped: " + e.message;
      return false;
    } finally {
      busy = false;
      sequenceRunning = false;
    }
  }

  // Show the state reached from the solved cube by `sequenceStr`, without
  // animation and without moving the robot (used after a scan).
  function drawCube(sequenceStr) {
    let moves;
    try {
      moves = RubikMoves.parse(sequenceStr);
    } catch (e) {
      console.warn("drawCube:", e.message);
      return false;
    }
    resetVisual();
    for (const notation of moves) rotateLayer(notation, false);
    renderer.render(scene, camera);
    return true;
  }

  function invert(seq) {
    return RubikMoves.invert(seq).join(" ");
  }

  // Moves typed by the user in the settings panel.
  async function customMoves(movesStr) {
    try {
      RubikMoves.parse(movesStr);
    } catch (e) {
      sequencePanel.textContent = e.message;
      return false;
    }
    return sequence(movesStr);
  }

  function resetVisual() {
    cubelets.forEach(c => {
      c.position.copy(c.userData.initialPosition);
      c.rotation.copy(c.userData.initialRotation);
      c.updateMatrixWorld(true);
    });
  }

  // Tell the program the physical cube is solved again (nothing moves).
  async function resetCube() {
    if (busy || sequenceRunning) return false;
    try {
      if (window.pywebview && window.pywebview.api) await window.pywebview.api.reset_cube_state();
    } catch (e) {
      console.warn("reset_cube_state:", e);
    }
    resetVisual();
    sequencePanel.textContent = '—';
    turnKeys(true);
    return true;
  }

  // Colours shown on screen as a 54-letter string in the backend's order
  // (faces U R F D L B, each read row by row as in Kociemba's layout). Used
  // by the tests to check that the 3D view shows the same cube as the backend.
  const MATERIAL_LETTER = new Map(Object.entries(BASE_MATERIALS).map(([k, m]) => [m, k]));
  const FACE_INDEX = {
    U: (x, y, z) => (z + 1) * 3 + (x + 1),
    R: (x, y, z) => (1 - y) * 3 + (1 - z),
    F: (x, y, z) => (1 - y) * 3 + (x + 1),
    D: (x, y, z) => (1 - z) * 3 + (x + 1),
    L: (x, y, z) => (1 - y) * 3 + (z + 1),
    B: (x, y, z) => (1 - y) * 3 + (1 - x),
  };
  function colorString() {
    const out = { U: [], R: [], F: [], D: [], L: [], B: [] };
    const normal = new THREE.Vector3();
    const quat = new THREE.Quaternion();
    scene.updateMatrixWorld(true);
    cubelets.forEach(c => {
      const x = Math.round(c.position.x / STEP);
      const y = Math.round(c.position.y / STEP);
      const z = Math.round(c.position.z / STEP);
      c.children.forEach(sticker => {
        sticker.getWorldQuaternion(quat);
        normal.set(0, 0, 1).applyQuaternion(quat);
        const ax = [Math.abs(normal.x), Math.abs(normal.y), Math.abs(normal.z)];
        const axis = ax.indexOf(Math.max(...ax));
        const face = [["L", "R"], ["D", "U"], ["B", "F"]][axis][[normal.x, normal.y, normal.z][axis] > 0 ? 1 : 0];
        out[face][FACE_INDEX[face](x, y, z)] = MATERIAL_LETTER.get(sticker.material) || "?";
      });
    });
    return ["U", "R", "F", "D", "L", "B"].map(f => out[f].join("")).join("");
  }

  const rubik = {
    get busy() { return busy; },
    get sequenceRunning() { return sequenceRunning; },
    get idle() { return !busy && !sequenceRunning; },

    setMoveDuration: (ms) => {
      DURATION = Math.max(10, Number(ms) || DURATION);
    },
    getMoveDuration: () => DURATION,

    sequence,
    resetCube,
    drawCube,
    customMoves,

    invert,
    turnKeys,
    colorString,
  };

  return rubik;
}
