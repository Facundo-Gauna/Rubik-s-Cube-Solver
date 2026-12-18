# Checks to run on the real robot

Everything in this repository is tested without hardware: the firmware runs in
an emulator on the PC (`tests/firmware/`), the serial link is tested against
that emulator, and the camera is replaced by synthetic photos. Those tests
show that the logic is right, but they cannot show how the motors, drivers,
camera and lighting behave. Do these checks once after flashing the new
firmware, with the cube **out of the robot** for the first ones.

## What changed for the hardware

- **Pins, steps per turn (800), directions and the enable logic are
  unchanged.** The emulator tests record every step and direction signal of
  the old and the new firmware for the same moves and they are identical.
- The driver is still enabled only while its motor turns (no holding torque
  between moves), and there is still no acceleration ramp. These were kept on
  purpose: changing them without the robot could make the motors run hot or
  skip steps. See "Possible improvements" below.
- **Speed.** The old speed formula did not work (see
  `docs/serial-protocol.md`). The app now sends the duration you set in
  Settings when it starts. With the default of 400 ms the step delay is
  175 µs, which is **slower** than the 65 µs the old firmware used when no
  speed had been sent. Slower pulses give more torque, so this is the safe
  side; move the slider down if you want the old speed back (100 ms gives
  65 µs, the old default and the fastest allowed).
- Invalid commands are now rejected before anything moves, and every command
  has exactly one reply.

## 1. Flash the firmware

1. Open `src/arduino/controller/controller.ino` in the Arduino IDE (the
   folder also contains `protocol.h`, which the IDE opens as a second tab).
2. Board: **Arduino Mega or Mega 2560**. Upload.
3. Open the Serial Monitor at **115200 baud**, line ending **Newline**.

## 2. Protocol, with the cube out of the robot

| Send | Expected reply | Check |
| --- | --- | --- |
| `S?` | `OK RUBIK v2 65` | The firmware is the new one. |
| `R X` | `ERR invalid command at column 2` | **No motor moves.** |
| `S400` | `OK S400 175` | |
| `R` | `OK` after about 0.4 s | Only the R motor turns 90°. |
| `R'` | `OK` | R turns back. |
| `F2` | `OK` | F turns 180°. |
| `S100` then `R` | `OK S100 65`, `OK` | The old speed. Check that no steps are skipped. |
| `T` | `OK` | Each motor turns 360° and back, one after the other. |

Then for each face `R L F B D`: send the move and check by eye that the face
turns **clockwise when you look straight at that face**. If one motor turns
the wrong way, the wiring of that motor differs from the original robot;
that was the same before this change.

## 3. The U macro

With a solved cube in the robot, send `U`. The robot makes 13 turns and the
cube must end up exactly as after a U turn (top layer turned clockwise seen
from above). Then send `U'` and the cube must be solved again. Do the same
with `U2` twice.

## 4. With the app

1. Start the app (`uv run python src/main.py`). The status at the top should say
   "Arduino connected". "Arduino connected (old firmware: update it)" means
   the board still has the original sketch; "Arduino not connected
   (simulation)" means no board was found.
2. Settings → **Test motors**.
3. Move the speed slider and check that the 3D cube and the robot take about
   the same time per move.
4. Solved cube in the robot, then **Scramble**, then **Solve**. The cube must
   end solved, and the 3D cube must match it at every step.
5. Unplug the USB cable while a sequence runs. The app must stop with an
   error and say how many moves were confirmed. The 3D cube shows the
   confirmed moves; the moves of the last line may or may not have been done,
   so scan or reset the cube before going on.

## 5. Camera and colours

1. Scan a solved cube with **Use to calibrate** on. The status should change
   to "Colors calibrated".
2. Scramble, scan again. Stickers with a red dashed ring are the ones the
   detector was unsure about; check them.
3. Try the lighting you will use at an exhibition. If red and orange get
   mixed up, calibrate again under that light.
4. Change the resolution in Settings (1280×720, 960×540) and scan again. The
   points are stored with their resolution and scaled, so they should still
   fall on the stickers.

## Possible improvements that need the robot

These were left out because they can only be checked on the real hardware:

- An acceleration ramp (for example with AccelStepper), to turn faster
  without skipping steps.
- Keeping the drivers enabled during a whole sequence, so faces cannot be
  moved by the neighbouring turns. Watch the temperature of the motors and
  drivers if you try it.
- Turning L and R at the same time inside the U macro (they are opposite
  faces), which would make U noticeably faster.
- Raising the speed limit below 65 µs per half pulse, after checking that the
  motors still do not skip steps with a stiff cube.
