// Host unit tests for src/arduino/controller/protocol.h.
// Built and run by tests/test_firmware.py; prints "ALL OK" on success.

#include <stdio.h>
#include <string.h>

#include "protocol.h"

using namespace rubik;

static int failures = 0;

#define CHECK(cond)                                                    \
  do {                                                                 \
    if (!(cond)) {                                                     \
      fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
              #cond);                                                  \
      ++failures;                                                      \
    }                                                                  \
  } while (0)

static Command parse(const char* text) {
  static char buf[512];
  strncpy(buf, text, sizeof(buf) - 1);
  buf[sizeof(buf) - 1] = '\0';
  const uint16_t len = trim_right(buf);
  return parse_command(buf, len);
}

int main() {
  // speed formula
  CHECK(step_delay_for_duration(0) == MIN_STEP_DELAY_US);
  CHECK(step_delay_for_duration(120) == MIN_STEP_DELAY_US);
  CHECK(step_delay_for_duration(200) == 65);    // 80 ms of pulses -> 50 us, clamped to 65
  CHECK(step_delay_for_duration(400) == 175);   // (400-120)*1000/1600
  CHECK(step_delay_for_duration(1000) == 550);
  CHECK(step_delay_for_duration(60000) == MAX_STEP_DELAY_US);
  CHECK(quarter_turn_time_us(65) == 2u * 800u * 65u + 120000u);
  // the duration we ask for is what we get (within one microsecond per pulse)
  for (uint32_t ms = 300; ms <= 3000; ms += 50) {
    const uint16_t sd = step_delay_for_duration(ms);
    const uint32_t real = quarter_turn_time_us(sd);
    CHECK(real <= ms * 1000u);
    CHECK(ms * 1000u - real < 2u * STEP_90);
  }

  // simple commands
  CHECK(parse("").kind == CMD_EMPTY);
  CHECK(parse("   \r").kind == CMD_EMPTY);
  CHECK(parse("T").kind == CMD_TEST);
  CHECK(parse("T\r").kind == CMD_TEST);
  CHECK(parse("S?").kind == CMD_IDENTIFY);
  Command s = parse("S400");
  CHECK(s.kind == CMD_SPEED && s.value == 400);
  CHECK(parse("S60000").kind == CMD_SPEED);
  CHECK(parse("S60001").kind == CMD_INVALID);
  CHECK(parse("S99999999999").kind == CMD_INVALID);
  CHECK(parse("S0").kind == CMD_INVALID);
  CHECK(parse("S").kind == CMD_INVALID);
  CHECK(parse("S4x").kind == CMD_INVALID);
  CHECK(parse("TT").kind == CMD_INVALID);

  // moves
  Command m = parse("R U' F2 D L B");
  CHECK(m.kind == CMD_MOVES && m.value == 6);
  m = parse("  R   U  ");
  CHECK(m.kind == CMD_MOVES && m.value == 2);
  m = parse("R X");
  CHECK(m.kind == CMD_INVALID && m.error_at == 2);
  m = parse("R2'");
  CHECK(m.kind == CMD_INVALID && m.error_at == 0);
  CHECK(parse("r").kind == CMD_INVALID);
  CHECK(parse("R3").kind == CMD_INVALID);
  CHECK(parse("RU").kind == CMD_INVALID);

  // next_move details
  const char* line = "U' D2 F";
  uint16_t i = 0;
  Move mv;
  CHECK(next_move(line, (uint16_t)strlen(line), i, mv));
  CHECK(mv.face == 'U' && !mv.clockwise && mv.turns == 1);
  CHECK(next_move(line, (uint16_t)strlen(line), i, mv));
  CHECK(mv.face == 'D' && mv.clockwise && mv.turns == 2);
  CHECK(next_move(line, (uint16_t)strlen(line), i, mv));
  CHECK(mv.face == 'F' && mv.clockwise && mv.turns == 1);
  CHECK(!next_move(line, (uint16_t)strlen(line), i, mv));

  if (failures == 0) printf("ALL OK\n");
  return failures == 0 ? 0 : 1;
}
