# Serial protocol between the app and the Arduino

Firmware: `src/arduino/controller/controller.ino` (protocol logic in
`protocol.h`). Python side: `src/control.py`.

## Link

- 115200 baud, 8N1, ASCII.
- One command per line, ended with `\n`. A `\r` before it is ignored, so
  `\r\n` also works.
- Every command gets **exactly one** reply line. Blank lines get no reply.
- Lines longer than 255 characters are rejected with `ERR line too long`
  (nothing moves). The app never sends more than 20 moves in one line.

## Commands

| Command | Example | Reply | Meaning |
| --- | --- | --- | --- |
| Moves | `R U' F2 D` | `OK` | All moves are done. |
| Test | `T` | `OK` | Each motor turned 360° one way and back. |
| Speed | `S400` | `OK S400 175` | A quarter turn now takes about 400 ms; the step delay is 175 µs. |
| Identify | `S?` | `OK RUBIK v2 175` | Firmware v2, current step delay 175 µs. |
| Anything else | `R X` | `ERR invalid command at column 2` | Nothing moved. |

### Moves

- Faces `U R F D L B`, optionally followed by `'` (counter-clockwise) or `2`
  (half turn), separated by spaces. Lower case, wide moves (`r`, `Rw`),
  slices (`M`) and rotations (`x`) are not accepted.
- **The whole line is checked before any motor moves.** One wrong token
  rejects the line, so the cube is never left half way through a sequence
  because of a typo.
- The robot has no motor on U. The firmware does U with the equivalent
  sequence `L R B2 F2 L' R'  D  L R B2 F2 L' R'` (13 face turns; the D turn
  carries the direction and the half turn). `tests/test_cube_model.py` and
  `tests/test_firmware.py` check that this has exactly the effect of U, U' and
  U2.
- Direction: `dir = HIGH` is the move as written (clockwise looking at the
  face), `LOW` is the prime move. This is the same as in the original
  firmware; the tests compare the step and direction signals of both
  firmwares and they are identical.

### Speed

`S<ms>` sets the time of one quarter turn. Each turn is 800 pulses
(200 steps × 4 microsteps), each pulse HIGH for `d` µs and LOW for `d` µs,
followed by fixed pauses of 100 ms (settle) + 20 ms (driver off):

```
quarter turn ≈ 2 × 800 × d + 120 ms
d = (ms − 120) × 1000 / 1600, limited to 65 … 2000 µs
```

| Requested | Step delay | Real quarter turn |
| --- | --- | --- |
| 100–224 ms | 65 µs (fastest) | 224 ms |
| 400 ms (app default) | 175 µs | 400 ms |
| 1000 ms | 550 µs | 1000 ms |
| 3320 ms or more | 2000 µs (slowest) | 3320 ms |

65 µs is the delay the robot always used by default, so it is also the
fastest allowed: faster pulses were never tried on the real motors.

## How the app uses it

1. **Connecting** (`MotorController.connect`, in the background when the app
   starts). Every port that looks like an Arduino is opened, the app waits
   2 s for the board to reboot and sends `S?`:
   - `OK RUBIK v2 …` → this firmware.
   - `SERR` → the original firmware ("legacy", see below).
   - no answer: if it is the only candidate port it is used anyway as
     "unknown firmware", with a warning in the log.
   - no port at all → **simulated mode**: the app works without robot and the
     status bar says so. Nothing pretends that the robot moved.
2. **Moves** (`send_sequence`). Moves are sent 20 per line and the app waits
   for `OK` after each line. The wait time is computed from the moves and the
   speed (`reply_timeout_s(sequence_time_s(...))`), so long U macros do not
   time out. Only after `OK` does the app update its cube state.
3. **Errors.** If a line gets `ERR` or no reply in time, the app stops,
   applies to its cube state only the moves of the lines already confirmed,
   and shows the error. Moves in the failing line may or may not have been
   done: check the cube by eye (or scan it) before going on.
4. **Speed.** The slider in Settings sends `S<ms>` (only to firmware v2).
5. One lock covers every write and its reply, and the input buffer is emptied
   before each command, so a late line from an earlier command can never be
   taken as the answer to a new one.

## The original firmware ("legacy")

The firmware in the repository before this change is still recognised so the
app keeps working until the board is flashed again:

- `S?` → `SERR` (it does not know the command): this is how it is detected.
- Moves and `T` → `OK`. An unknown letter made it read a null pointer.
- `S<ms>` → two lines (`SOK …` and a debug line). Its formula used
  `1 << 800`, which is undefined in C++. Most likely the AVR ends up with the
  slowest delay (2000 µs), so after any `S` command each quarter turn would
  take about 3.3 s. This could not be checked on the real board.

Because of that bug the app **does not send** the speed to the legacy
firmware and logs a warning asking to flash the new one.
