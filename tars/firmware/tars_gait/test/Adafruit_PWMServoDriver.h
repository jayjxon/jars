// Minimal PCA9685 stub: records the off count written to each channel so the
// test can assert whether servos are driven or released (off == 0 = full off).
#pragma once

#include <cstdint>

struct Adafruit_PWMServoDriver {
  int off[16];
  float freq = 0;

  explicit Adafruit_PWMServoDriver(uint8_t addr = 0x40) {
    (void)addr;
    for (int i = 0; i < 16; i++) off[i] = -1;
  }
  void begin() {}
  void setOscillatorFrequency(uint32_t) {}
  void setPWMFreq(float f) { freq = f; }
  void setPWM(uint8_t ch, uint16_t on, uint16_t o) {
    (void)on;
    if (ch < 16) off[ch] = o;
  }
};
