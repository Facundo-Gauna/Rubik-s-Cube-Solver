// controller.ino
// Firmware for the Rubik's cube robot: Arduino Mega 2560 + RAMPS 1.4 with five
// A4988 drivers and NEMA 17 motors on faces R, L, F, B and D. There is no
// motor on U; U moves are done with an equivalent sequence of the other faces.
//
// Serial protocol (115200 baud, one command per line, "\n" ends a line and a
// "\r" before it is ignored). Every command gets exactly one reply line:
//
//   "R U' F2 ..."  moves separated by spaces       -> "OK" when all are done
//   "T"            test: each motor turns 360 deg and back -> "OK"
//   "S<ms>"        set the time of a quarter turn  -> "OK S<ms> <step_delay_us>"
//   "S?"           identify the firmware           -> "OK RUBIK v2 <step_delay_us>"
//   anything else                                  -> "ERR <reason>"
//
// A move line is checked completely before any motor moves, so a typo never
// leaves the cube half-turned. See docs/serial-protocol.md for details and
// docs/hardware-testing.md for the checks to run on the real robot.
//
// Copyright (c) 2025 Facundo Gauna & Ulises Carnevale. Licensed under MIT License.

#include <Arduino.h>

#include "protocol.h"

using rubik::Move;

// The drivers sit on a RAMPS 1.4, which uses these pins.
constexpr uint8_t MOTOR_PIN_F_DIR = 55;
constexpr uint8_t MOTOR_PIN_F_STEP = 54;
constexpr uint8_t MOTOR_PIN_F_ENABLE = 38;

constexpr uint8_t MOTOR_PIN_D_DIR = 61;
constexpr uint8_t MOTOR_PIN_D_STEP = 60;
constexpr uint8_t MOTOR_PIN_D_ENABLE = 56;

constexpr uint8_t MOTOR_PIN_R_DIR = 48;
constexpr uint8_t MOTOR_PIN_R_STEP = 46;
constexpr uint8_t MOTOR_PIN_R_ENABLE = 62;

constexpr uint8_t MOTOR_PIN_B_DIR = 34;
constexpr uint8_t MOTOR_PIN_B_STEP = 36;
constexpr uint8_t MOTOR_PIN_B_ENABLE = 30;

constexpr uint8_t MOTOR_PIN_L_DIR = 28;
constexpr uint8_t MOTOR_PIN_L_STEP = 26;
constexpr uint8_t MOTOR_PIN_L_ENABLE = 24;

enum GradeMove : uint8_t { G1 = 1u, G2 = 2u, G3 = 3u, G4 = 4u };

uint16_t step_delay_us = rubik::DEFAULT_STEP_DELAY_US;  // half-pulse delay (smaller = faster)
uint16_t settle_ms = rubik::SETTLE_MS;                  // pause after the pulses
uint16_t wait_time_ms = rubik::WAIT_TIME_MS;            // pause after disabling the driver

constexpr uint16_t LINE_BUF = 256;  // longest accepted line, '\0' included
char lineBuffer[LINE_BUF];
uint16_t lineIndex = 0;
bool lineOverflow = false;

struct Motor {
  uint8_t dirPin;
  uint8_t stepPin;
  uint8_t enablePin;

  void begin() const {
    pinMode(dirPin, OUTPUT);
    pinMode(stepPin, OUTPUT);
    pinMode(enablePin, OUTPUT);
    digitalWrite(enablePin, HIGH);  // disabled (A4988 enable is active LOW)
    digitalWrite(stepPin, LOW);
    digitalWrite(dirPin, LOW);
  }

  // Turns the motor grade x 90 degrees. The driver is enabled only while the
  // motor moves (as it always was), so the motors stay cool between moves.
  void move(bool dir, GradeMove grade) const {
    digitalWrite(dirPin, dir ? HIGH : LOW);
    digitalWrite(enablePin, LOW);

    const uint16_t pulses = (uint16_t)grade * rubik::STEP_90;
    for (uint16_t i = 0u; i < pulses; ++i) {
      digitalWrite(stepPin, HIGH);
      delayMicroseconds(step_delay_us);
      digitalWrite(stepPin, LOW);
      delayMicroseconds(step_delay_us);
    }

    delay(settle_ms);
    digitalWrite(enablePin, HIGH);
    delay(wait_time_ms);
  }
};

Motor M_F = {MOTOR_PIN_F_DIR, MOTOR_PIN_F_STEP, MOTOR_PIN_F_ENABLE};
Motor M_D = {MOTOR_PIN_D_DIR, MOTOR_PIN_D_STEP, MOTOR_PIN_D_ENABLE};
Motor M_R = {MOTOR_PIN_R_DIR, MOTOR_PIN_R_STEP, MOTOR_PIN_R_ENABLE};
Motor M_B = {MOTOR_PIN_B_DIR, MOTOR_PIN_B_STEP, MOTOR_PIN_B_ENABLE};
Motor M_L = {MOTOR_PIN_L_DIR, MOTOR_PIN_L_STEP, MOTOR_PIN_L_ENABLE};

// Only faces with a motor. U never reaches here (see move_motor_u) and
// unknown letters are rejected by rubik::validate_sequence before moving.
const Motor* faceToMotor(char face) {
  switch (face) {
    case 'D': return &M_D;
    case 'F': return &M_F;
    case 'B': return &M_B;
    case 'L': return &M_L;
    case 'R': return &M_R;
    default: return nullptr;
  }
}

// U has no motor. This sequence of the other faces has exactly the effect of
// U (dir = true), U' (dir = false) or U2 (grade = G2):
//   L R B2 F2 L' R' D L R B2 F2 L' R'   (13 moves, the D turn carries dir/grade)
// It is verified in tests/test_cube_model.py.
void move_motor_u(bool dir, GradeMove grade) {
  M_L.move(dir, G1);
  M_R.move(dir, G1);
  M_B.move(dir, G2);
  M_F.move(dir, G2);
  M_L.move(!dir, G1);
  M_R.move(!dir, G1);

  M_D.move(dir, grade);

  M_L.move(dir, G1);
  M_R.move(dir, G1);
  M_B.move(dir, G2);
  M_F.move(dir, G2);
  M_L.move(!dir, G1);
  M_R.move(!dir, G1);
}

void run_move(const Move& m) {
  const GradeMove g = (m.turns == 2) ? G2 : G1;
  if (m.face == 'U') {
    move_motor_u(m.clockwise, g);
    return;
  }
  const Motor* motor = faceToMotor(m.face);
  if (motor != nullptr) motor->move(m.clockwise, g);
}

void reply_ok_with_delay(const char* prefix, uint32_t value, bool with_value) {
  Serial.print(prefix);
  if (with_value) {
    Serial.print(value);
    Serial.print(' ');
  }
  Serial.println(step_delay_us);
}

void process_line(char* line) {
  const uint16_t len = rubik::trim_right(line);
  const rubik::Command cmd = rubik::parse_command(line, len);

  switch (cmd.kind) {
    case rubik::CMD_EMPTY:
      return;  // blank lines are ignored, no reply

    case rubik::CMD_TEST: {
      const Motor* motors[5] = {&M_D, &M_F, &M_B, &M_L, &M_R};
      for (const Motor* m : motors) {
        m->move(true, G4);
        m->move(false, G4);
      }
      Serial.println("OK");
      return;
    }

    case rubik::CMD_IDENTIFY:
      reply_ok_with_delay("OK RUBIK v" RUBIK_FIRMWARE_VERSION " ", 0, false);
      return;

    case rubik::CMD_SPEED:
      step_delay_us = rubik::step_delay_for_duration(cmd.value, settle_ms, wait_time_ms);
      reply_ok_with_delay("OK S", cmd.value, true);
      return;

    case rubik::CMD_MOVES: {
      uint16_t i = 0;
      Move m;
      while (rubik::next_move(line, len, i, m)) {
        run_move(m);
        while (i < len && line[i] == ' ') ++i;
        if (i >= len) break;
      }
      Serial.println("OK");
      return;
    }

    case rubik::CMD_INVALID:
    default:
      Serial.print("ERR invalid command at column ");
      Serial.println(cmd.error_at);
      return;
  }
}

void setup() {
  Serial.begin(115200);
  M_F.begin();
  M_D.begin();
  M_R.begin();
  M_B.begin();
  M_L.begin();
  delay(50);
}

void loop() {
  while (Serial.available() > 0) {
    const char c = (char)Serial.read();
    if (c == '\n') {
      if (lineOverflow) {
        Serial.println("ERR line too long");
      } else {
        lineBuffer[lineIndex] = '\0';
        process_line(lineBuffer);
      }
      lineIndex = 0;
      lineOverflow = false;
    } else if (c == '\r') {
      // Windows-style line ending: ignore.
    } else if (lineOverflow) {
      // Keep discarding until the end of the line.
    } else if (lineIndex < LINE_BUF - 1) {
      lineBuffer[lineIndex++] = c;
    } else {
      lineOverflow = true;
    }
  }
}
