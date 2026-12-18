# How the program works

This document describes the program as it is now: what each part does, how
the parts talk to each other and where the cube state lives.

```
┌──────────────── window (pywebview) ────────────────┐
│ index.html + js/*.js                                │
│  cube3d.js   3D cube (three.js), runs move sequences│
│  scaner.js   camera preview, scan steps, Solve,     │
│              Scramble                               │
│  patterns.js patterns and the slideshow             │
│  settings.js settings panel and status bar          │
│  moves.js    move notation (parse, invert, U macro) │
│  app-state.js what is running (idle/gallery/test)   │
└───────┬───────────────────────────────┬─────────────┘
        │ window.pywebview.api.*()       │ <img src="http://127.0.0.1:5001/stream">
┌───────▼───────────────────────────────▼─────────────┐
│ api.py  API (methods for the page)  PreviewServer   │
│   ├─ CameraController (OpenCV)      (Flask, MJPEG)  │
│   ├─ ColorDetector   detector.py + positions.py     │
│   ├─ CubeSolver      cube_solver.py + cube_model.py │
│   │                  └─ kociemba (PyPI, GPL-2.0)    │
│   └─ MotorController control.py ── serial ──┐       │
└─────────────────────────────────────────────┼───────┘
                                              ▼
                     Arduino Mega + RAMPS 1.4 (controller.ino)
```

## Python (`src/`)

| File | What it does |
| --- | --- |
| `main.py` | Starts the window. Flags: `--debug`, `--no-fullscreen`, `--no-resize`, `--html`, `--gui`. On Linux it picks Qt (PySide6) and checks it is installed before opening the camera and the robot; Windows and macOS use the system web view. Calls `API.shutdown()` on exit. |
| `config.py` | Constants only: face and colour convention, the fixed rotation of each face in the photos (`FACE_ROTATIONS`), paths (relative to `src/`, so the app can be started from any folder), camera and preview settings, move duration limits. Nothing changes it at run time. |
| `cube_model.py` | The cube as a 54-letter facelet string in Kociemba order (U R F D L B). Moves, inverse sequences, and `verify()`, which tells why a cube is impossible. Written for this project (MIT). |
| `cube_solver.py` | `CubeState` (the cube as the program believes it is) and `CubeSolver` (validates a scan and solves it with the `kociemba` package; a solved cube gives zero moves). |
| `positions.py` | The 27 sticker positions of each photo, stored in `src/positions/positions1.json` and `positions2.json` **together with the resolution they were measured at**, and scaled to any other resolution. |
| `scan_check.py` | Turns the 54 scanner points into a cube with the fixed per-face rotations in `config.FACE_ROTATIONS`, and explains a refused scan in one short message with the points to check (see below). Written for this project (MIT). |
| `detector.py` | Colour detection and calibration (see below). |
| `control.py` | Serial link to the robot (see `docs/serial-protocol.md`). |
| `api.py` | Everything the page calls, the camera, the preview server and the threads. |

### The page API

pywebview makes every public method of `API` callable from JavaScript as
`await window.pywebview.api.name(...)`. Every method returns a dictionary with
`ok`; on failure it has `error` with a message the page can show. Everything
that is not for the page is stored in attributes starting with `_`, because
pywebview publishes every other attribute too (before, it published the
camera, motor and solver objects). `tests/test_api.py` checks this.

Main methods:

| Method | Returns |
| --- | --- |
| `get_status()` | robot (`connected`, `simulated`, `firmware`, speed), camera, calibration, photos taken |
| `save_frame(idx)` | keeps the current camera frame as photo `idx`; `data_url` preview and `resolution` |
| `load_points(idx, w, h)` / `save_points(idx, positions, w, h)` | sticker positions scaled to / measured at `w × h` |
| `color_detector()` | `colors` (`{"U1": "B", ...}`), `uncertain` stickers, `center_warnings` (one short note when a centre doesn't look like its colour) |
| `calibrate_colors(mapping)` | learns the colours of the two photos (`mapping` = colours confirmed by the user, or none for a solved cube) |
| `solve(mapping=None)` | with a scan: validates it, makes it the cube state and solves it. Without: solves the current state. `solution` is `""` when solved. A refused scan gives a short `error` and `labels` (the points to ring). |
| `send_sequence(moves)` | runs moves on the robot and updates the cube state after the robot confirms |
| `scramble(n=20)`, `pattern_moves(pattern)` | move sequences (they do not move anything by themselves) |
| `set_camera_resolution`, `switch_camera`, `set_stream_params`, `connect_arduino`, `set_move_duration`, `test_motors`, `reset_cube_state`, `shutdown` | settings |

### Threads

- **Capture**: reads frames at the camera's own rate and keeps the newest.
- **Encoder**: makes small JPEGs of the newest frame for the preview (12 fps
  at most, set by the page).
- **Preview server**: Flask on `127.0.0.1:5001` with `/stream` (MJPEG, at
  most 2 viewers), `/snapshot` and `/health`. It sends no CORS header, so
  other web pages open in a browser cannot read the camera.
- **Robot connection**: the first connection runs in the background, so the
  window opens at once.
- A lock lets only one move sequence or motor test run at a time; a second
  one is refused with "The robot is busy".

## Where the cube state lives

The backend's `CubeState` is the one source of truth. It changes only when:

- the robot confirms moves (`send_sequence`), or in simulated mode at once;
- a valid scan is accepted (`solve(mapping)`);
- the user presses **Reset cube** (tells the program the cube is solved).

The 3D cube follows it: `cube3d.js` animates each move while the robot does
it, and if the robot does not confirm, the animation is undone and the
sequence stops with the error in the sequence bar. After a scan the 3D cube
is drawn from the scanned state. Patterns ask the backend for the moves from
the **current** state to the pattern (`pattern_moves`), so they work from any
state, not only from a solved cube. The page tests check that the 3D colours
and the backend state are equal after every action.

`window.canStartAction()` (in `app-state.js`) is false while a sequence, the
slideshow or the motor test runs; Solve, Scramble, patterns and the keyboard
do nothing until it is true again.

## The U face

The robot has no U motor. There are two ways to do a U move, both checked by
the tests to have exactly the effect of U:

- **"U: OFF"** (default, Settings): the page replaces each U by
  `L R B2 F2 L' R' D L R B2 F2 L' R'` (`RubikMoves.expandU` in `moves.js`) and
  sends those 13 moves one by one, so the 3D cube shows every step.
- **"U: ON"**: the page sends `U` and the firmware runs the same 13 turns by
  itself (faster, the 3D cube shows a single U turn).

With a robot that has a real U motor, change `move_motor_u` in the firmware
and use "U: ON".

## Scanning and colour detection

The camera looks at one corner of the cube. Photo 1 shows U, F and L; the
cube is turned over and photo 2 shows D, R and B, always as the guide
shows. **The centres are fixed**: photo 1 has blue (U) on top, yellow (F)
bottom right and red (L) bottom left; photo 2 has green (D) on top, orange
(R) bottom right and white (B) bottom left. Each face appears turned by a
fixed amount in the photos, measured on the robot and kept in
`config.FACE_ROTATIONS` (U0 R2 F0 D3 L0 B2, in 90-degree clockwise turns).
`src/scan_check.py` uses it to know which facelet each point shows. This is
the same conversion as the original program, checked in
`tests/test_scan_check.py` against that code and against a real scan from
the README.

1. **Positions.** The user drags 27 points per photo onto the stickers. They
   are saved with the photo's resolution (version 2 file format; the old
   format without resolution is read as 1920×1080).
2. **Pre-processing.** Gray-world white balance and CLAHE on the lightness,
   then CIE-L\*a\*b\*. Calibration and detection always use the same steps,
   and the calibration file records them.
3. **Measuring.** Around each point, a disc whose size follows the distance
   between points; reflections and outliers are dropped; the median colour is
   kept.
4. **Assigning.** The six centres always get their fixed colour. If what
   the camera measured on a centre is closer to another colour, or far from
   every colour, the page shows one short note (the cube may be placed
   differently from the guide, or the light changed: calibrate again). The
   other 48 stickers are assigned all together so that every colour gets
   exactly 8, with the smallest total CIEDE2000 distance to the calibrated
   colours (Hungarian algorithm). Stickers close to a second colour are
   marked *uncertain* and shown with a red ring. On the page, the centres
   can't be painted another colour.
5. **Validation** (`scan_check.scan_to_cube`). In this order: every point
   has a colour; every colour is known; each centre has its fixed colour;
   each colour appears 9 times; the pieces form a possible cube
   (`cube_model.verify`). If not, the page shows one short message that says
   what to do (for example "One edge piece is flipped...") in a box that
   reads well in both themes, rings the points to check, and nothing
   changes. A sticker fixed by hand is accepted on the next **Next**.
   The program never "fixes" a scan by guessing, because a guess can give a
   different valid cube and the robot would then solve the wrong cube.

On the page (`scaner.js`), each scanner step has a body that scrolls (the
camera, the photos) and a footer that never scrolls away (the colour
buttons, the message box, *Use to calibrate* and **Next**). So a long
message scrolls inside its own box and can't push **Next** out of the panel.
Settings scrolls too when the window is small. `tests/test_layout.py`
checks this in the real window.

Calibration (`calibrate_colors`) stores the median colour of each sticker
group in `src/positions/calibrations.json` (not in git). Without calibration
the detector uses typical sticker colours.

## Firmware

`src/arduino/controller/controller.ino` with the protocol logic in
`protocol.h`, which has no Arduino code so it can be compiled and tested on a
PC. See `docs/serial-protocol.md` for the protocol and
`docs/hardware-testing.md` for the checks on the real robot.

## Tests

| Where | What |
| --- | --- |
| `tests/test_cube_model.py` | moves, inverses, U macro, impossible cubes, random cubes |
| `tests/test_cube_solver.py` | scans, solutions reach the solved cube, already solved gives no moves, patterns |
| `tests/test_positions.py` | file formats and scaling |
| `tests/test_scan_check.py` | the rotations measured on the robot, the same conversion as the original program, a real scan from the README, solved and scrambled round trips, a sticker fixed by hand, fixed centres, and each refusal message |
| `tests/test_detector.py` | CIEDE2000 reference values, assignment (nine of each colour, fixed centres, one short note for centres that look wrong), synthetic photos under good and bad light, other resolutions, calibration files |
| `tests/test_firmware.py` | the firmware compiled with g++ and run in an emulator that records every pin change: protocol, timing, U macro, invalid lines, same motor signals as the original firmware |
| `tests/test_control.py` | serial link against the emulator and fake ports: identification, timeouts, errors, splitting long sequences |
| `tests/test_api.py` | page API with a fake camera and the emulator, preview server |
| `tests/test_main.py` | command-line flags and the choice of window toolkit |
| `tests/js/moves.test.js` | move notation in JavaScript against an independent cube model |
| `tests/js/ui.test.js` | the whole page in jsdom with the real Python API: scans, a wrong sticker ringed and fixed by hand, centres that can't be painted, Solve, Scramble, patterns, slideshow, settings, the message shown when WebGL is missing |
| `tests/test_layout.py` + `tests/layout_check.py` | the real page in the Qt window at 1024×700, 1280×800, 1366×768 and full screen, light and dark: every button of the main screen, Settings, Patterns and the three scanner steps (also with an error shown) is visible, not cut and not covered; the bottom bar and the scanner's footer are visible without scrolling. Linux only, runs with `RUBIK_LAYOUT_TESTS=1`. |

Run them as described in the README.
