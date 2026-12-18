// Minimal stand-in for <Arduino.h> so the robot firmware can run on a PC.
//
// It records what the firmware does with the pins instead of moving motors:
// every time a driver is disabled again (enable pin back to HIGH) one event is
// written to stderr:
//
//   EV <face> <dir 0|1> <pulses> <time_us>
//
// where <time_us> is the virtual time (sum of all delays) at the end of the
// move. Serial output goes to stdout. Used by tests/firmware/emulator.cpp.

#ifndef ARDUINO_STUB_H
#define ARDUINO_STUB_H

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <deque>
#include <map>
#include <string>

#define HIGH 1
#define LOW 0
#define OUTPUT 1
#define INPUT 0

namespace stub {
struct PinState {
  int value = LOW;
  int mode = INPUT;
};
struct MotorTrack {
  char face;
  int dir_pin, step_pin, enable_pin;
  long pulses = 0;
  bool enabled = false;
  int dir_at_enable = 0;
};
inline std::map<int, PinState>& pins() { static std::map<int, PinState> p; return p; }
inline std::deque<char>& input() { static std::deque<char> q; return q; }
inline uint64_t& now_us() { static uint64_t t = 0; return t; }
inline std::map<char, MotorTrack>& motors() {
  static std::map<char, MotorTrack> m = {
      {'F', {'F', 55, 54, 38}}, {'D', {'D', 61, 60, 56}}, {'R', {'R', 48, 46, 62}},
      {'B', {'B', 34, 36, 30}}, {'L', {'L', 28, 26, 24}}};
  return m;
}
inline long& overlap_errors() { static long n = 0; return n; }
}  // namespace stub

inline void pinMode(uint8_t pin, uint8_t mode) { stub::pins()[pin].mode = mode; }

inline void digitalWrite(uint8_t pin, uint8_t value) {
  auto& p = stub::pins()[pin];
  const int old = p.value;
  p.value = value;
  for (auto& kv : stub::motors()) {
    auto& m = kv.second;
    if (pin == m.step_pin && old == LOW && value == HIGH) {
      if (!m.enabled) ++stub::overlap_errors();  // pulse with driver disabled
      ++m.pulses;
    }
    if (pin == m.enable_pin) {
      if (old == HIGH && value == LOW) {
        // Driver enabled: count from here. Another enabled motor would mean
        // two faces turning at the same time.
        for (auto& o : stub::motors())
          if (o.second.enabled && o.first != m.face) ++stub::overlap_errors();
        m.enabled = true;
        m.pulses = 0;
        m.dir_at_enable = stub::pins()[m.dir_pin].value;
      } else if (old == LOW && value == HIGH && m.enabled) {
        m.enabled = false;
        if (stub::pins()[m.dir_pin].value != m.dir_at_enable) ++stub::overlap_errors();
        fprintf(stderr, "EV %c %d %ld %llu\n", m.face, m.dir_at_enable, m.pulses,
                (unsigned long long)stub::now_us());
        fflush(stderr);
      }
    }
  }
}

inline void delayMicroseconds(unsigned int us) { stub::now_us() += us; }
inline void delay(unsigned long ms) { stub::now_us() += (uint64_t)ms * 1000ULL; }

class StubSerial {
 public:
  void begin(unsigned long) {}
  int available() { return (int)stub::input().size(); }
  int read() {
    if (stub::input().empty()) return -1;
    char c = stub::input().front();
    stub::input().pop_front();
    return (unsigned char)c;
  }
  void print(const char* s) { fputs(s, stdout); }
  void print(char c) { fputc(c, stdout); }
  void print(int v) { printf("%d", v); }
  void print(unsigned int v) { printf("%u", v); }
  void print(long v) { printf("%ld", v); }
  void print(unsigned long v) { printf("%lu", v); }
  void println() { fputs("\n", stdout); fflush(stdout); }
  template <typename T>
  void println(T v) { print(v); println(); }
};

inline StubSerial Serial;

#endif
