# Third-party software

The code written for this project is under the MIT License (see `LICENSE`).
It uses the following software written by others.

## Copied into this repository

These files are stored in `src/templates/vendor/` so the app works without
internet. They are unchanged copies of the published packages.

| Software | Version | Files | License |
| --- | --- | --- | --- |
| [three.js](https://threejs.org/) | r128 (npm `three@0.128.0`) | `vendor/three/three.min.js`, `vendor/three/OrbitControls.js` | MIT, see `vendor/three/LICENSE` |
| [Font Awesome Free](https://fontawesome.com/) | 6.6.0 | `vendor/fontawesome/css/*.min.css`, `vendor/fontawesome/webfonts/fa-solid-900.*` | Icons: CC BY 4.0. Fonts: SIL OFL 1.1. Code: MIT. See `vendor/fontawesome/LICENSE.txt` |

Only the "solid" icon style of Font Awesome is included.

## Python packages installed from PyPI (not copied here)

| Package | Used for | License |
| --- | --- | --- |
| [kociemba](https://pypi.org/project/kociemba/) | Two-phase solving algorithm | **GPL-2.0** |
| [NumPy](https://numpy.org/) | Image and colour maths | BSD-3-Clause |
| [OpenCV](https://opencv.org/) (`opencv-python`) | Camera and image processing | Apache-2.0 (OpenCV 4.5+) / MIT (the wheel packaging) |
| [Flask](https://flask.palletsprojects.com/) and Werkzeug | Camera preview server | BSD-3-Clause |
| [pyserial](https://github.com/pyserial/pyserial) | Serial link to the Arduino | BSD-3-Clause |
| [pywebview](https://pywebview.flowrl.com/) | Desktop window | BSD-3-Clause |
| [PySide6](https://doc.qt.io/qtforpython-6/) (Qt for Python, with Qt WebEngine), Linux only | Window toolkit for pywebview on Linux | **LGPL-3.0** (Qt WebEngine also contains Chromium code under BSD-style licenses) |
| [QtPy](https://github.com/spyder-ide/qtpy), Linux only | Lets pywebview use PySide6 | MIT |
| [PyTurboJPEG](https://github.com/lilohuang/PyTurboJPEG) (optional) | Faster JPEG encoding | MIT |

### About kociemba (GPL-2.0)

Earlier versions of this repository contained a copy of the kociemba
solver's code (`src/kociemba_module.py`) inside an MIT-licensed project. That
copy was removed: the solver is now only installed as the `kociemba` package
from PyPI and called through its public function `kociemba.solve`. The cube
model, move tables and validation in `src/cube_model.py` were written for this
project.

The project's own code stays under MIT. If you **distribute the app bundled
together with kociemba** (for example as one executable made with
PyInstaller), that bundle as a whole has to follow the GPL-2.0, which among
other things means offering the source code of the bundle. Running the app
from source with `uv sync` does not raise this issue.

### About Qt (LGPL-3.0)

On Linux the window uses Qt through PySide6, which is under the LGPL-3.0.
PySide6 was chosen over PyQt6 because PyQt6 is GPL-3.0, which would add
another copyleft license next to kociemba's GPL-2.0. The app only imports
PySide6 as an installed package, so using it this way keeps the project's own
code under MIT. A bundled executable has to let users replace the Qt libraries
and include the LGPL text.

## Arduino

The firmware uses the Arduino core for AVR (LGPL-2.1), which is linked when
the sketch is compiled with the Arduino IDE or `arduino-cli`.

## Other material

- 3D-printed parts were partly adapted from
  [wangyuyyt/rubik_cube_solver](https://github.com/wangyuyyt/rubik_cube_solver);
  they are not stored in this repository.
- `src/templates/patterns/sanjo.png` is the logo of San José School.
