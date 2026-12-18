// protocol.h
// Pure logic of the serial protocol, without any Arduino dependency, so it can
// be compiled and tested on a normal computer (see tests/firmware).
//
// Copyright (c) 2025 Facundo Gauna & Ulises Carnevale. Licensed under MIT License.

#ifndef RUBIK_PROTOCOL_H
#define RUBIK_PROTOCOL_H

#include <stdint.h>
#include <string.h>

#define RUBIK_FIRMWARE_VERSION "2"

namespace rubik {

// 800 pulses = 90 degrees (200 full steps x 4 micro-steps on the A4988).
constexpr uint16_t STEP_90 = 800u;

// Delay of each half pulse (HIGH and LOW) in microseconds. 65 us is the value
// the robot has always used by default, so it is also the fastest allowed:
// shorter pulses were never tested on the real motors and could skip steps.
constexpr uint16_t DEFAULT_STEP_DELAY_US = 65u;
constexpr uint16_t MIN_STEP_DELAY_US = 65u;
constexpr uint16_t MAX_STEP_DELAY_US = 2000u;

// Pause after the pulses (lets the face stop) and after disabling the driver.
constexpr uint16_t SETTLE_MS = 100u;
constexpr uint16_t WAIT_TIME_MS = 20u;

// Longest accepted duration for "S<ms>".
constexpr uint32_t MAX_DURATION_MS = 60000u;

// step_delay_us so that a quarter turn (STEP_90 pulses, each HIGH + LOW)
// plus the fixed pauses lasts about duration_ms.
inline uint16_t step_delay_for_duration(uint32_t duration_ms,
                                        uint16_t settle_ms = SETTLE_MS,
                                        uint16_t wait_ms = WAIT_TIME_MS) {
  const uint32_t overhead_ms = (uint32_t)settle_ms + (uint32_t)wait_ms;
  if (duration_ms <= overhead_ms) return MIN_STEP_DELAY_US;
  const uint32_t pulses_time_us = (duration_ms - overhead_ms) * 1000UL;
  uint32_t sd = pulses_time_us / (2UL * STEP_90);
  if (sd < MIN_STEP_DELAY_US) sd = MIN_STEP_DELAY_US;
  if (sd > MAX_STEP_DELAY_US) sd = MAX_STEP_DELAY_US;
  return (uint16_t)sd;
}

// Real time of one quarter turn for a given step delay, in microseconds.
inline uint32_t quarter_turn_time_us(uint16_t step_delay_us,
                                     uint16_t settle_ms = SETTLE_MS,
                                     uint16_t wait_ms = WAIT_TIME_MS) {
  return 2UL * STEP_90 * step_delay_us + 1000UL * ((uint32_t)settle_ms + wait_ms);
}

struct Move {
  char face;      // U R F D L B
  uint8_t turns;  // 1 = 90 deg, 2 = 180 deg
  bool clockwise; // false for X'
};

inline bool is_face(char c) {
  return c == 'U' || c == 'R' || c == 'F' || c == 'D' || c == 'L' || c == 'B';
}

// Reads the move that starts at line[i] (after spaces). On success stores it
// in out, advances i past it and returns true. A move is a face letter
// optionally followed by ' or 2, and must end at a space or the end of line.
inline bool next_move(const char* line, uint16_t len, uint16_t& i, Move& out) {
  while (i < len && line[i] == ' ') ++i;
  if (i >= len || !is_face(line[i])) return false;
  out.face = line[i++];
  out.turns = 1;
  out.clockwise = true;
  if (i < len && line[i] == '\'') {
    out.clockwise = false;
    ++i;
  } else if (i < len && line[i] == '2') {
    out.turns = 2;
    ++i;
  }
  return i >= len || line[i] == ' ';
}

// Checks a whole move line before anything moves. Returns -1 when every
// token is valid, otherwise the 0-based column of the first invalid token.
// moves_out receives the number of moves.
inline int16_t validate_sequence(const char* line, uint16_t len, uint16_t& moves_out) {
  uint16_t i = 0;
  moves_out = 0;
  while (true) {
    while (i < len && line[i] == ' ') ++i;
    if (i >= len) break;
    const uint16_t start = i;
    Move m;
    if (!next_move(line, len, i, m)) return (int16_t)start;
    ++moves_out;
  }
  return -1;
}

enum CommandKind : uint8_t {
  CMD_EMPTY,
  CMD_TEST,      // "T"
  CMD_IDENTIFY,  // "S?"
  CMD_SPEED,     // "S<ms>"
  CMD_MOVES,     // "R U' F2 ..."
  CMD_INVALID
};

struct Command {
  CommandKind kind;
  uint32_t value;   // ms for CMD_SPEED, move count for CMD_MOVES
  int16_t error_at; // column of the bad token for CMD_INVALID (-1 if n/a)
};

// Removes trailing spaces / carriage returns in place and returns the length.
inline uint16_t trim_right(char* line) {
  uint16_t len = (uint16_t)strlen(line);
  while (len > 0 && (line[len - 1] == ' ' || line[len - 1] == '\r' || line[len - 1] == '\t')) {
    line[--len] = '\0';
  }
  return len;
}

inline Command parse_command(const char* line, uint16_t len) {
  Command c = {CMD_EMPTY, 0, -1};
  uint16_t start = 0;
  while (start < len && line[start] == ' ') ++start;
  if (start >= len) return c;
  const char* p = line + start;
  const uint16_t n = len - start;

  if (n == 1 && p[0] == 'T') {
    c.kind = CMD_TEST;
    return c;
  }
  if (p[0] == 'S') {
    if (n == 2 && p[1] == '?') {
      c.kind = CMD_IDENTIFY;
      return c;
    }
    uint32_t ms = 0;
    uint16_t i = 1;
    if (i >= n) { c.kind = CMD_INVALID; c.error_at = (int16_t)start; return c; }
    while (i < n && p[i] >= '0' && p[i] <= '9') {
      ms = ms * 10u + (uint32_t)(p[i] - '0');
      if (ms > MAX_DURATION_MS) break;
      ++i;
    }
    if (i != n || ms == 0 || ms > MAX_DURATION_MS) {
      c.kind = CMD_INVALID;
      c.error_at = (int16_t)start;
      return c;
    }
    c.kind = CMD_SPEED;
    c.value = ms;
    return c;
  }
  uint16_t moves = 0;
  const int16_t bad = validate_sequence(line, len, moves);
  if (bad >= 0) {
    c.kind = CMD_INVALID;
    c.error_at = bad;
    return c;
  }
  c.kind = CMD_MOVES;
  c.value = moves;
  return c;
}

}  // namespace rubik

#endif  // RUBIK_PROTOCOL_H
