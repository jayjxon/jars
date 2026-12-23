// Host test for the FALL STOP safety path.
//
// The real sketch is compiled against the minimal Arduino/Wire/PCA9685 stubs
// in this directory, so the test exercises the actual firmware code, not a
// copy of it. Synthetic IMU samples are injected through the Wire register
// file; the fake clock is advanced one 50 Hz control tick at a time.
//
//   make -C tars/firmware/tars_gait/test run
#include "../tars_gait.ino"

#include <cstdio>
#include <string>

static int failures = 0;
#define CHECK(cond, what)                                        \
  do {                                                           \
    if (cond) {                                                  \
      printf("PASS  %s\n", what);                                 \
    } else {                                                     \
      printf("FAIL  %s  (%s:%d)\n", what, __FILE__, __LINE__);    \
      failures++;                                                \
    }                                                            \
  } while (0)

constexpr int TICK_MS = 20;  // 50 Hz control tick

void advance(int ms) {
  g_millis += ms;
  g_micros += (unsigned long)ms * 1000;
}

// One control tick: IMU sample, safety check, gait/policy update.
void tick(int n = 1) {
  for (int i = 0; i < n; i++) {
    advance(TICK_MS);
    imuTick();
    fallCheck();
    gaitTick();
  }
}

// Time passes without an IMU sample (used to hold a hand-set tilt value).
void tickNoImu(int n = 1) {
  for (int i = 0; i < n; i++) {
    advance(TICK_MS);
    fallCheck();
    gaitTick();
  }
}

void cmd(const char *s) {
  Serial.feed(std::string(s) + "\n");
  pollSerial();
}

void setImuRaw(int16_t ax, int16_t ay, int16_t az, int16_t gx, int16_t gy, int16_t gz) {
  auto put = [](uint8_t reg, int16_t v) {
    Wire.mpuRegs[reg] = (uint8_t)((uint16_t)v >> 8);
    Wire.mpuRegs[reg + 1] = (uint8_t)((uint16_t)v & 0xFF);
  };
  put(0x3B, ax); put(0x3D, ay); put(0x3F, az);
  put(0x41, 0);  // temperature
  put(0x43, gx); put(0x45, gy); put(0x47, gz);
}

// Accelerometer values that make the firmware's tilt estimate read `deg`
// (ACC_PITCH_SIGN is -1, so a positive tilt needs a negative ax).
void setPitch(float deg) {
  float rad = deg * DEG_TO_RAD;
  setImuRaw((int16_t)(-sinf(rad) * 16384.0f), 0, (int16_t)(cosf(rad) * 16384.0f),
            0, 0, 0);
}

bool servosOff() {
  for (int ch = 0; ch < 6; ch++) {
    if (pwm.off[ch] != 0) return false;
  }
  return true;
}

bool printed(const char *what) { return Serial.out.find(what) != std::string::npos; }

int main() {
  setup();
  setImuRaw(0, 0, 16384, 0, 0, 0);
  tick(5);

  // 1. Normal posture: the gait keeps running.
  cmd("WALK");
  tick(25);
  CHECK(walking, "normal: walk keeps running");
  CHECK(!fallLatched, "normal: not latched");
  CHECK(!servosOff(), "normal: servos driven");
  CHECK(!printed("FALL STOP"), "normal: no FALL STOP");

  // 2. Tilt past the threshold: FALL STOP, latched, servos limp.
  Serial.out.clear();
  setPitch(45);
  tick(100);  // complementary filter converges (0.02 gain) and debounce passes
  CHECK(fallLatched, "tilt: latched");
  CHECK(!walking && !policyActive, "tilt: gait and policy stopped");
  CHECK(servosOff(), "tilt: all six servos released (no stall torque)");
  CHECK(printed("FALL STOP TILT"), "tilt: 'FALL STOP TILT' printed");

  // 3. A latched robot refuses to restart.
  cmd("WALK");
  CHECK(!walking, "latch: WALK refused while latched");
  CHECK(printed("FALL LATCHED"), "latch: 'FALL LATCHED' answered");

  // 4. No self-clear inside the hysteresis band; CLEAR is refused.
  setPitch(20);
  tick(150);
  CHECK(fallLatched, "hysteresis: still latched at 20 deg (< trip, > clear)");
  cmd("CLEAR");
  CHECK(fallLatched, "hysteresis: CLEAR refused at 20 deg");
  CHECK(printed("CLEAR REFUSED TILT"), "hysteresis: refusal printed");

  // 5. Recovery below the clear threshold: only CLEAR releases it.
  setPitch(5);
  tick(200);
  CHECK(fallLatched, "recovery: still latched until CLEAR");
  cmd("CLEAR");
  CHECK(!fallLatched, "recovery: CLEAR clears below 15 deg");
  CHECK(!servosLimp, "recovery: servos re-engaged");

  // 6. A short spike must not trip (100 ms debounce).
  tiltPitch = 35;
  tickNoImu(2);  // 40 ms
  tiltPitch = 0;
  tickNoImu(1);
  CHECK(!fallLatched, "debounce: 40 ms spike ignored");

  // 7. FALL STOP also applies in POLICY mode.
  policyActive = true;
  walking = false;
  setPitch(45);
  tick(100);
  CHECK(fallLatched && !policyActive, "policy: tilt stops the policy");
  setPitch(5);
  tick(200);
  cmd("CLEAR");
  CHECK(!fallLatched, "policy: CLEAR after recovery");

  // 8. IMU dies mid-run: the robot is blind, so it stops.
  Serial.out.clear();
  cmd("WALK");
  tick(10);
  Wire.mpuReadFails = true;
  tick(15);  // 300 ms > IMU_STALE_MS
  CHECK(fallLatched, "IMU failure: latched");
  CHECK(printed("FALL STOP IMU"), "IMU failure: 'FALL STOP IMU' printed");
  Wire.mpuReadFails = false;
  setPitch(0);
  tick(20);
  cmd("CLEAR");
  CHECK(!fallLatched, "IMU failure: CLEAR after the bus recovers");

  // 9. Low servo-rail voltage cuts drive.
  Serial.out.clear();
  cmd("WALK");
  tick(5);
  batteryVolts = 5.5f;
  tick(30);  // 600 ms > BATT_TRIP_MS
  CHECK(fallLatched, "battery: latched below 6 V");
  CHECK(printed("FALL STOP BATTERY"), "battery: 'FALL STOP BATTERY' printed");
  cmd("TILT");
  CHECK(fallLatched, "battery: TILT query does not clear the latch");
  batteryVolts = 7.4f;
  cmd("CLEAR");
  CHECK(!fallLatched, "battery: CLEAR after the rail recovers");

  printf("\n%s: %d failure(s)\n", failures ? "FAILED" : "OK", failures);
  return failures ? 1 : 0;
}
