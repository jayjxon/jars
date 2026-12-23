// Minimal I2C stub. The MPU6050 is modelled as a register file the test can
// fill with synthetic accel/gyro words; reads can be made to fail on demand.
#pragma once

#include <cstdint>
#include <vector>

struct WireClass {
  uint8_t addr = 0;
  std::vector<uint8_t> tx;
  std::vector<uint8_t> rx;
  size_t rxPos = 0;
  uint8_t regPtr = 0;

  bool mpuPresent = true;   // clear to simulate a missing IMU
  bool mpuReadFails = false;  // set to simulate a dead bus mid-run
  uint8_t mpuRegs[128] = {};

  WireClass() { mpuRegs[0x75] = 0x68; }  // WHO_AM_I

  void begin(int sda = -1, int scl = -1) { (void)sda; (void)scl; }
  void setClock(uint32_t) {}

  void beginTransmission(uint8_t a) {
    addr = a;
    tx.clear();
  }
  size_t write(uint8_t v) {
    tx.push_back(v);
    return 1;
  }
  uint8_t endTransmission(bool sendStop = true) {
    (void)sendStop;
    if (addr == 0x68 && !mpuPresent) return 2;  // NACK
    if (!tx.empty() && addr == 0x68) regPtr = tx[0];
    return 0;
  }
  uint8_t requestFrom(uint8_t a, uint8_t n) {
    rx.clear();
    rxPos = 0;
    if (a == 0x68) {
      if (!mpuPresent || mpuReadFails) return 0;
      for (uint8_t i = 0; i < n; i++) rx.push_back(mpuRegs[(regPtr + i) & 0x7F]);
      return n;
    }
    return 0;  // no other device is modelled
  }
  int read() {
    if (rxPos >= rx.size()) return -1;
    return rx[rxPos++];
  }
};

inline WireClass Wire;
