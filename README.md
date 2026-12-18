# Rubik’s Cube Solver – School Project

## Creation

The idea of this project was born at **San José School** (Argentina, Córdoba, Justiniano Posse).
Every year, each student must develop a project using **Arduino**, and we decided to take on a big challenge: building a **Rubik’s Cube Solver**.

At first, it sounded like a great idea… but we didn’t realize how much effort it would require. We faced all kinds of problems: motors that wouldn’t start, hardware issues, lots of bugs in the code, failed detections, synchronization problems, and many moments where nothing worked as expected. After a long process of trial and error, learning, breaking things, and fixing them again, we finally managed to make it work.

This is a **school project**, and we are fully aware that many parts of the code and the system could be improved. Even so, we are very proud of the result. We learned a lot during this process, and this project motivated us to keep learning and improving in the future.

Thanks to the final result, the project was even shown on **local television**, which was an amazing experience for us.

![School presentation](md_content/school_presentation.png)

🎥 [Project clip](https://youtu.be/74o5sZHzbvE?si=WdKIK2v5d-zpKDED) (at 7:57)

---

## Hardware

The physical system was built using:

* **Arduino Mega 2560**
* **5 NEMA 17 stepper motors**
* **5 A4988 stepper motor drivers**
* **RAMPS 1.4** (RepRap Arduino Mega Pololu Shield), used mainly for safer and easier motor connections
* A USB camera
* Multiple **3D-printed parts**, including:

  * Grips to rotate cube faces
  * Motor support structure
  * Camera box (to hold the camera and hide the electronics)
  * Cube support to provide the correct angle to see 3 faces at once

Some 3D parts were designed and printed by us at school, while others were taken and adapted from this repository:
[https://github.com/wangyuyyt/rubik_cube_solver/tree/main](https://github.com/wangyuyyt/rubik_cube_solver/tree/main)

---

## Software

The software side is just as important as the hardware.

This project uses multiple languages and technologies:

* **Python** (backend, camera, colour detection, solver, serial link)
* **JavaScript, HTML & CSS** (the user interface)
* **C++ (Arduino)** (the motor firmware)

Main libraries and tools used:

* **kociemba** – cube solving algorithm (installed from PyPI as a separate package, GPL-2.0, see [Licenses](#licenses))
* **Flask** – MJPEG camera preview
* **PyWebView** – desktop window and communication between Python and JavaScript
* **OpenCV** and **NumPy** – camera control and image processing
* **pyserial** – communication with the Arduino
* **Three.js** – 3D cube visualization (stored in the repository, works offline)

How the parts fit together is explained in [docs/architecture.md](docs/architecture.md).

---

## Motors and the “U” Movement

The robot has **5 motors instead of 6**: there is no motor on the **U (Up)** face.

A U move is done with an equivalent sequence of the other faces:

```
U = L R B2 F2 L' R'  D  L R B2 F2 L' R'
```

The tests check that this sequence (and the same for U' and U2) has exactly the effect of U.
The **U: ON / OFF** button in Settings chooses who expands it:

* **U: OFF** (default) – the app sends the 13 moves one by one, and the 3D cube shows each of them.
* **U: ON** – the app sends `U` and the Arduino runs the 13 moves by itself (faster; the 3D cube shows one U turn).

If your robot has a real U motor, change `move_motor_u` in the Arduino code and use **U: ON**.

---

## Color and Face Standard

To keep consistency between the physical cube and the software, the project uses a **fixed color–face convention**:

* **Up (U)** → Blue
* **Front (F)** → Yellow
* **Right (R)** → Orange
* **Left (L)** → Red
* **Down (D)** → Green
* **Back (B)** → White

This standard is required for correct detection, visualization, and motor synchronization.

---

## How to Use the App

After flashing the Arduino code (see [Installation](#installation-and-requirements)), the software provides several features.

### Main Buttons

* **Solve** – Solves the cube from its current state using the Kociemba algorithm. If the cube is already solved, nothing moves.
* **Scramble** – Performs 20 random moves
* **Patterns** – Opens the patterns panel
* **Scaner** – Opens the color detection panel
* **Settings** – Opens the settings panel
* **Theme icon** – Switch between light and dark mode
* **Status** (top right):

  * Colors not calibrated / calibrated / calibrate again
  * Arduino connected / connected with old firmware / not connected (simulation)

While the robot is moving (a sequence, the slideshow or the motor test), the other buttons and the keyboard do nothing until it finishes.
The keys **U R F D L B** turn a face (with **Shift** for the counter-clockwise move).

![Main Panel](md_content/panel.png)

---

## Patterns Panel

This panel contains predefined patterns.
When you press one, both the **UI cube** and the **physical cube** go to that pattern. Patterns work from any state of the cube, not only from a solved cube.

There is also a **gallery / “vidriera” mode** (the last image of the panel):

* It plays all patterns in a loop
* Press the image again or `ESC` to stop; the current pattern finishes and the cube is left solved
* The rest time between patterns is configurable in Settings

![Patterns Panel](md_content/patterns.png)

---

## Settings Panel

Available options:

* **Reset Cube** – Tells the program that the physical cube is solved (resets the 3D cube and the solver state; the motors do not move)
* **Connect Arduino** – Looks for the Arduino again
* **Switch Camera** – Changes to the next camera
* **Resolution selector**:

  * 1920×1080
  * 1280×720
  * 960×540

  The app uses the resolution the camera really gives. Sticker positions are saved with their resolution and scaled when it changes.
* **Rotation velocity slider** – Time of a quarter turn, used both by the 3D cube and by the motors (100 to 2000 ms; the motors cannot go faster than about 224 ms)
* **Gallery time slider** – Rest time between patterns in gallery mode
* **Sequence input** – Enter custom move sequences (for example `R U R' U'`). Invalid moves are rejected before anything moves.
* **Test Motors** – Each motor turns 360° and back (does not change the cube state)
* **U: ON / OFF** – See [Motors and the “U” Movement](#motors-and-the-u-movement)
* **San José** – School image
* **Info / GitHub** – Opens this repository
* **Exit** – Closes the app, the camera and the serial port

Settings are saved and applied again when the app starts.

![Settings Panel](md_content/settings.png)

---

## Color Detection

The camera sees three faces at once. The scan takes two photos: photo 1 shows **U, F and L**, then the cube is turned over and photo 2 shows **D, R and B**.

The guide dots show which colour each centre has (photo 1: blue on top, yellow bottom right, red bottom left; photo 2: green on top, orange bottom right, white bottom left). **The centres are fixed**: always take the photos as the guide shows. The app reads every sticker by its place next to these centres, so a centre can't be painted another colour. If a centre doesn't look like its colour, the app says so: check how the cube is placed, or calibrate again.

1. **Capture** – Select a photo box and press *Capture image*. The coloured dots on the preview show where the stickers are expected.
2. **Adjust points** – Drag each point onto the middle of its sticker. *Restore default points* puts back the built-in layout. Points are saved and reused.
3. **Paint points** – The app detects the colours. Stickers with a **red dashed ring** may be wrong: check them. Pick a colour and click a point to fix it (the ring goes away). Turn on **Use to calibrate** to teach the detector these colours (best done once with a solved cube under the light you will use).
4. **Next** – If the colours form a possible cube, the 3D cube shows it and the app knows the robot's cube. If not, a short message says what is wrong and what to do, the stickers to check get a red ring, and nothing changes. Fix them and press **Next** again. The colour buttons, the message and **Next** stay at the bottom of the panel, so the message never covers a button; the photos scroll above them on small windows.

Then press **Solve**.

![Step 1](md_content/step1.png)
![Step 2](md_content/step2.png)
![Step 3](md_content/step3.png)
![Complete](md_content/complete.png)

Color detection is the **most fragile part** of the system. ⚠️ Good, uniform lighting is very important; calibrate again when the lighting changes.

---

## Installation and Requirements

### Minimum Requirements

* **[uv](https://docs.astral.sh/uv/getting-started/installation/)**, which installs the right Python (3.10 to 3.13) and the dependencies by itself
* A C compiler for the `kociemba` package if there is no ready-made wheel for your system (on Windows: "Microsoft C++ Build Tools")
* **Arduino IDE** (or `arduino-cli`) to upload the firmware
* The robot: Arduino Mega 2560, RAMPS 1.4, A4988 drivers and NEMA 17 motors (see [Hardware](#hardware))
* A **USB camera** (or built-in camera)

### What each system needs for the window

The app window is a web view shown by pywebview. `uv sync` installs everything it needs from Python; what the system has to provide depends on it:

| System | Window toolkit | Extra steps |
| --- | --- | --- |
| **Linux** | Qt (PySide6), installed by `uv sync` | Usually none on a desktop. Needs glibc 2.34 or newer (Ubuntu 22.04, Debian 12, Fedora 35, Arch). If Qt fails with `cannot open shared object file`, install the missing system library: on Arch `sudo pacman -S --needed libglvnd libxkbcommon-x11 xcb-util-cursor nss`, on Debian/Ubuntu `sudo apt install libegl1 libxkbcommon-x11-0 libxcb-cursor0 libnss3`. |
| **Windows 10/11** | Edge WebView2 | None: WebView2 comes with Windows. On an old Windows 10 without it, install the "Evergreen" runtime from Microsoft. |
| **macOS** | WebKit | None. Allow camera access the first time macOS asks. |

The 3D cube needs WebGL, so the graphics driver must support OpenGL. If it does not, the app says so on screen and only Settings works.

On Linux the app uses Qt by default. If you prefer GTK and have PyGObject installed in the environment, start it with `--gui gtk`.

### Installation Steps

1. Clone the repository:

   ```bash
   git clone https://github.com/Facundo-Gauna/Rubik-s-Cube-Solver.git
   cd Rubik-s-Cube-Solver
   ```

2. Install uv if you don't have it:

   ```bash
   # Linux / macOS
   curl -LsSf https://astral.sh/uv/install.sh | sh
   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

3. Create the virtual environment and install the dependencies:

   ```bash
   uv sync
   ```

   This creates `.venv` in the project folder with Python 3.12 (set in `.python-version`) and the exact versions in `uv.lock`. Use `uv sync --no-dev` to leave out the test tools. You don't need to activate the environment: `uv run` uses it.

4. Arduino setup:

   * Open `src/arduino/controller/controller.ino` in the Arduino IDE (the folder also contains `protocol.h`).
   * Select the board **Arduino Mega or Mega 2560** and upload.
   * If your wiring differs, change the pins at the top of `controller.ino`.
   * After uploading, follow [docs/hardware-testing.md](docs/hardware-testing.md) once.

5. Connect the camera and the Arduino.

6. Run the app:

   ```bash
   uv run python src/main.py
   ```

   Options: `--no-fullscreen`, `--no-resize`, `--debug`, `--gui qt|gtk` (Linux).

Without an Arduino the app runs in **simulation**: everything works on screen and the status bar says that the Arduino is not connected.

---

## Tests

All tests run on a normal computer, without the robot or a camera:

* the Arduino firmware is compiled with `g++` and run in an emulator that records every motor signal,
* the serial link is tested against that emulator,
* the camera is replaced by synthetic photos,
* the user interface is loaded in [jsdom](https://github.com/jsdom/jsdom) and driven together with the real Python backend.

```bash
uv sync                       # once: app and test tools in .venv
uv run pytest                 # Python and firmware tests (needs g++ for the firmware ones)
uv run ruff check src tests   # linter

npm install                   # only for the page tests
npm test                      # JavaScript and page tests (they use the Python in .venv)
```

On Linux, one more test opens the real window at several sizes (the smallest window, `--no-fullscreen`, a laptop screen and full screen, in both themes) and checks that every button of the main screen, Settings, Patterns and the scanner can be seen and pressed, also while an error message is shown. It opens windows, so it only runs when asked:

```bash
RUBIK_LAYOUT_TESTS=1 xvfb-run -a -s "-screen 0 1920x1080x24" uv run pytest tests/test_layout.py
uv run python tests/layout_check.py --width 1024 --height 700 --shots /tmp/shots   # one size, with screenshots (needs ImageMagick)
```

To add or update a dependency use `uv add <package>` (or `uv add --dev <package>` for a test tool) and commit the updated `uv.lock`.

GitHub Actions runs all of them, and also compiles the firmware for the Arduino Mega, on every pull request.
What can only be checked on the real robot is listed in [docs/hardware-testing.md](docs/hardware-testing.md).

---

## Technical Overview

More detail in [docs/architecture.md](docs/architecture.md) and [docs/serial-protocol.md](docs/serial-protocol.md).

### Kociemba Solver

* The project uses the **kociemba** package, a **two-phase algorithm** that finds short solutions (usually around 20 moves) for any valid cube state.
* The cube state is a **54-character facelet string** in the order U, R, F, D, L, B.
* Before solving, the app checks that the scanned cube is possible (each edge and corner exactly once, no flipped edge, no twisted corner, no parity error) and says what is wrong otherwise.

### Color Detection System

1. **Pre-processing**: Gray World white balance and **CLAHE** on the lightness, then **LAB** color space. Detection and calibration always use the same steps.
2. **Measuring**: around each sticker position, reflections and outliers are removed and the median color is kept.
3. **Assigning**: the centers have fixed colors. The other 48 stickers are assigned together so that each color gets exactly 8, with the smallest total **CIEDE2000** color difference (Hungarian algorithm). Doubtful stickers are marked for the user.
4. **Validation**: the result must be a possible cube; the app never guesses a fix.

### Calibration

* Calibration stores the median LAB color of each sticker color from two photos whose colors the user confirmed.
* It is saved in `src/positions/calibrations.json` and reused between runs.

### 3D Visualization

* Built with **Three.js**.
* Each move is animated while the robot does it. If the robot does not confirm the move, the animation is undone and the sequence stops with an error, so the 3D cube always shows the cube the program believes is in the robot.

### Backend and UI

* **pywebview** shows the page and lets JavaScript call the Python methods in `src/api.py`.
* **Flask** serves the camera preview on `127.0.0.1:5001`, only to this computer.
* The serial protocol: every command gets exactly one answer (`OK` or `ERR ...`), and invalid commands are rejected before any motor moves.

---

## Strengths and Limitations

### Strengths

* Fully integrated **hardware + software** system.
* Robust color detection using perceptual color metrics and the "9 stickers of each color" rule.
* The program's cube state only changes when the robot confirms a move.
* Real-time 3D visualization synchronized with the motors.
* Automated tests for every part, including the firmware.

### Limitations

* Color detection is sensitive to lighting conditions.
* Reflective stickers can cause misdetections.
* Using **5 motors instead of 6** makes each U move cost 13 face turns.
* The motors have no acceleration ramp and are only powered while they turn (see [docs/hardware-testing.md](docs/hardware-testing.md)).

---

## Future Improvements (Suggestions)

* Controlled lighting enclosure (diffuse LED lighting).
* Sticker detection via contour detection and homography, instead of manual points.
* Acceleration ramps in the firmware and turning L and R at the same time in the U macro.
* Real photos of the robot's camera as test fixtures.

---

## Licenses

* The code of this project is under the **MIT License** (see [LICENSE](LICENSE)).
* The **kociemba** solver is a separate package installed from PyPI (by `uv sync`), under **GPL-2.0**. No kociemba code is copied in this repository. If you distribute the app bundled together with kociemba (for example as a single executable), that bundle has to follow the GPL-2.0.
* Three.js and Font Awesome are stored in `src/templates/vendor/` with their licenses.

Details in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

---

## Final Notes

This project is not perfect, but it represents a huge learning experience in:

* Embedded systems
* Computer vision
* Software–hardware synchronization
* UI design
* Performance optimization
* Problem solving

We are proud of what we achieved and hope this project can be useful, educational, or inspiring to others.

---
