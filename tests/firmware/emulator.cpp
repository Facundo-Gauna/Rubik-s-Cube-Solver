// Runs the robot firmware on a PC with the pins emulated (see arduino_stub).
//
// Build:  g++ -std=c++17 -I tests/firmware/arduino_stub -I <sketch dir>
//             -DSKETCH='"<sketch dir>/controller.ino"' tests/firmware/emulator.cpp
// Bytes read from stdin are the serial input; replies go to stdout and
// motor events to stderr.

#include <Arduino.h>

#include SKETCH

int main() {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  setup();
  int c;
  while ((c = getchar()) != EOF) {
    stub::input().push_back((char)c);
    if (c == '\n') loop();
  }
  loop();
  fprintf(stderr, "END overlap_errors=%ld\n", stub::overlap_errors());
  return 0;
}
