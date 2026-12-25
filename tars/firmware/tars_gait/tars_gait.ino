/*
 * TARS-mini gait controller (ESP32-S3 + PCA9685)
 *
 * The SBC (Pi 5 / Rubik Pi) is the brain: it decides WHERE to go and what to
 * say. This MCU owns the WHEN: a deterministic 50 Hz gait loop, servo ramps
 * and safety limits, so Wi-Fi or an LLM hiccup can never make TARS fall over.
 *
 * Wiring
 *   ESP32-S3  GPIO8  -> PCA9685 SDA       PCA9685 V+  <- 6 V servo buck
 *   ESP32-S3  GPIO9  -> PCA9685 SCL       PCA9685 GND <- common ground
 *   ESP32-S3  GPIO43/44 <- UART0 to the SBC
 *
 * Serial protocol (115200 baud, newline terminated)
 *   WALK F / WALK B      start the gait forward / backward
 *   STOP                 stop and return to the neutral pose
 *   CLEAR                clear a latched FALL STOP (only once upright)
 *   POSE <sl> <sr>       swing angles in degrees, +/-166, takes over from gait
 *   LIFT <mm>            swing-leg lift in mm, +/-25, takes over from gait
 *   ROLL <rl> <rr>       hip roll in degrees: left -8..28.6, right -28.6..8
 *   FREQ <hz>            gait frequency, 0.3..2.0
 *   FLOURISH <name>      idle gesture: shimmy|wave|tap|salute|lean|stretch|off
 *   POLICY [START|STOP]  run the compiled policy (policy.h), or stop it
 *   OBS                  dump the policy observation vector
 *   ENC                  dump encoder angles, backlash and stuck flags
 *   TILT                 print IMU pitch/roll
 *
 * Optional hardware
 *   AS5600 joint encoders behind a TCA9548A mux (channels 0-5), enabled with
 *   TARS_ENCODERS=1. A policy in policy.h is generated from a trained JSON by
 *   tars/firmware/tools/gen_policy_header.py.
 *
 * Libraries: Adafruit PWM Servo Driver Library
 */

#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>
#include <math.h>

// Policy: policy.h is generated per trained policy and gitignored, so the
// firmware must also build without it (POLICY then answers NONE).
#if __has_include("policy.h")
#include "policy.h"
#include "policy_runtime.h"
#define TARS_HAS_POLICY 1
#else
#define TARS_HAS_POLICY 0
#endif

// AS5600 joint encoders through a TCA9548A mux: 1 when fitted.
#ifndef TARS_ENCODERS
#define TARS_ENCODERS 0
#endif

// Optional downward torso-height sensor (analog Sharp GP2Y0A41SK0F class or
// equivalent calibrated rangefinder) for getup policies: 1 when fitted.
// Height error = measured torso height - HEIGHT_STANDING_M (in metres).
#ifndef TARS_HEIGHT_SENSOR
#define TARS_HEIGHT_SENSOR 0
#endif
#ifndef TARS_HEIGHT_PIN
#define TARS_HEIGHT_PIN 4
#endif
constexpr float HEIGHT_ADC_FULL_V = 3.3f;
constexpr float HEIGHT_STANDING_M = 0.212f;
constexpr float HEIGHT_SENSOR_SLOPE = 0.0f;   // m/V from calibration (set)
constexpr float HEIGHT_SENSOR_OFFSET = 0.0f;  // m at 0 V (set)

float heightErrorM = 0.0f;
int policySettleLeft = 0;

void heightSensorTick() {
#if TARS_HEIGHT_SENSOR
  float volts = analogRead(TARS_HEIGHT_PIN) * HEIGHT_ADC_FULL_V / 4095.0f;
  float metres = HEIGHT_SENSOR_OFFSET + HEIGHT_SENSOR_SLOPE * volts;
  heightErrorM = metres - HEIGHT_STANDING_M;
#else
  heightErrorM = 0.0f;
#endif
}

Adafruit_PWMServoDriver pwm = Adafruit_PWMServoDriver(0x40);

// PCA9685 channels
constexpr uint8_t CH_LIFT_L = 0;
constexpr uint8_t CH_LIFT_R = 1;
constexpr uint8_t CH_SWING_L = 2;
constexpr uint8_t CH_SWING_R = 3;
constexpr uint8_t CH_ROLL_L = 4;
constexpr uint8_t CH_ROLL_R = 5;

// Servo calibration: pulse counts for the mechanical limits.
// Tune with `POSE` until the legs are vertical and the lift is centered.
constexpr int LIFT_MIN = 220, LIFT_NEUTRAL = 310, LIFT_MAX = 400;
constexpr int SWING_MIN = 180, SWING_NEUTRAL = 310, SWING_MAX = 440;
constexpr int ROLL_MIN = 220, ROLL_NEUTRAL = 310, ROLL_MAX = 400;

constexpr float CTRL_HZ = 50.0;
constexpr float DT = 1.0 / CTRL_HZ;
constexpr unsigned long PERIOD_MS = (unsigned long)(DT * 1000);

// Mechanical envelope - must match tars/brain/tars_tools.py
constexpr float SWING_LIMIT_DEG = 166.0;
constexpr float LIFT_LIMIT_MM = 25.0;
// Hip roll is asymmetric: inward is torso-limited, outward is free.
constexpr float ROLL_LIMIT_IN_DEG = 8.0;
constexpr float ROLL_LIMIT_OUT_DEG = 28.6;

bool walking = false;
bool policyActive = false;
bool reverseDir = false;
float freq = 1.1;
float ampDeg = 17.0;
float liftMm = 20.0;
float phase = 0.0;

// Idle gestures: short expressive flourishes with the leg panels.
struct GestureSpec {
  const char *name;
  float swingAmpL, swingAmpR;  // degrees
  float swingHz;
  float liftAmpL, liftAmpR;    // mm
  float liftHz;
  float seconds;              // <= 0 loops until replaced
};

const GestureSpec GESTURES[] = {
  {"shimmy",   6,  -6, 3.0,  0,  0, 0.0, 1.8},
  {"wave",    16,   0, 1.2,  0,  0, 0.0, 2.4},
  {"tap",      0,   0, 0.0,  6,  6, 2.0, 2.0},
  {"salute",   0,   0, 0.0, 18,  0, 0.5, 1.8},
  {"lean",     5,   5, 0.3,  0,  0, 0.0, 2.2},
  {"stretch",  0,   0, 0.0, 12, 12, 0.5, 1.4},
};
constexpr int GESTURE_COUNT = sizeof(GESTURES) / sizeof(GESTURES[0]);
int gesture = -1;
float gestT = 0;

// Manual targets, applied when the gait is not running.
float manSwingL = 0, manSwingR = 0, manLift = 0, manRollL = 0, manRollR = 0;

// Smoothed servo targets so we never command a step change.
float curLiftL = 0, curLiftR = 0, curSwingL = 0, curSwingR = 0;
float curRollL = 0, curRollR = 0;

bool servosReleased = false;
unsigned long lastMotion = 0;
unsigned long lastTick = 0;
String rxLine;

// ---------------------------------------------------------------- IMU
// MPU6050 on the same I2C bus as the PCA9685 (address 0x68).
constexpr uint8_t MPU_ADDR = 0x68;
bool imuOk = false;
float tiltPitch = 0, tiltRoll = 0;
float gyroPitchDps = 0, gyroRollDps = 0;  // last gyro rates, deg/s
float gyroYawDps = 0;                     // yaw gyro rate, deg/s
float policyYawRad = 0;                   // integrated yaw since policy start
unsigned long lastImuUs = 0;
unsigned long lastImuOkMs = 0;           // last successful IMU read

// Fall-stop safety state. A trip latches: it clears only with an explicit
// CLEAR command, and only once the robot is back inside the hysteresis band.
constexpr float FALL_TRIP_DEG = 30.0f;   // trip above this tilt
constexpr float FALL_CLEAR_DEG = 15.0f;   // ...clear only below this (hysteresis)
constexpr unsigned long FALL_TRIP_MS = 100;   // must stay over this long (debounce)
constexpr unsigned long IMU_STALE_MS = 200;   // IMU silent while moving -> stop

bool fallLatched = false;
bool servosLimp = false;                 // all servo outputs off after a trip
unsigned long tiltOverSince = 0, battLowSince = 0;
float batteryVolts = -1.0f;              // < 0: not measured (INA226 optional)

void mpuWrite(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(value);
  Wire.endTransmission();
}

bool mpuInit() {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x75);  // WHO_AM_I
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((uint8_t)MPU_ADDR, (uint8_t)1) != 1) return false;
  uint8_t who = Wire.read();
  if (who != 0x68 && who != 0x70 && who != 0x98) return false;
  mpuWrite(0x6B, 0x00);  // wake
  mpuWrite(0x1B, 0x00);  // gyro +/-250 dps
  mpuWrite(0x1C, 0x00);  // accel +/-2 g
  return true;
}

// IMU mounting/axis calibration - every sign below is a placeholder until it
// is checked on the real robot (bench procedure in tars/firmware/README.md):
//   1. Which MPU axis is pitch. Here ax feeds pitch and ay/az feed roll; if the
//      board is mounted rotated, change atan2(ax, ...) and the gx/gy mapping
//      in imuTick().
//   2. ACC_PITCH_SIGN: tilt the robot nose-down and confirm TILT pitch has the
//      same sign the simulator uses for a forward lean.
//   3. ACC_ROLL_SIGN: same for leaning right, and confirm level ground reads
//      ~0/0 (MPU6050 has fixed offsets, no auto-zero).
//   4. GYRO_PITCH_SIGN / GYRO_ROLL_SIGN: rotate by hand; with the wrong sign
//      the complementary filter diverges instead of tracking the accel angle.
//   5. Gyro bias: stationary gyro must read ~0 dps or the tilt estimate drifts.
//   6. The 30 deg trip angle, measured against a phone inclinometer in the
//      final mounted geometry (the threshold is in tilt degrees, not radians).
constexpr float ACC_PITCH_SIGN = -1.0f;  // standard MPU axes read -pitch
constexpr float GYRO_PITCH_SIGN = 1.0f;
constexpr float ACC_ROLL_SIGN = 1.0f;
constexpr float GYRO_ROLL_SIGN = 1.0f;
constexpr float GYRO_YAW_SIGN = 1.0f;   // bench-check yaw axis sign like roll/pitch

int16_t readWord() {
  uint8_t hi = Wire.read();
  uint8_t lo = Wire.read();
  return (int16_t)((hi << 8) | lo);
}

void imuTick() {
  if (!imuOk) {
    // Retry a missing IMU about once a second (hot-plug / loose connector).
    static unsigned long lastTry = 0;
    if (millis() - lastTry < 1000) return;
    lastTry = millis();
    imuOk = mpuInit();
    if (!imuOk) return;
    lastImuUs = micros();
  }
  unsigned long now = micros();
  float dt = (now - lastImuUs) / 1e6f;
  if (dt < 0.005f) return;  // cap at 200 Hz
  if (dt > 0.05f) dt = 0.05f;  // first sample / after a stall
  lastImuUs = now;

  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);  // ACCEL_XOUT_H, 14 bytes
  Wire.endTransmission(false);
  if (Wire.requestFrom((uint8_t)MPU_ADDR, (uint8_t)14) != 14) return;
  lastImuOkMs = millis();

  int16_t ax = readWord();
  int16_t ay = readWord();
  int16_t az = readWord();
  readWord();                                     // temperature
  int16_t gx = readWord();
  int16_t gy = readWord();
  int16_t gz = readWord();

  float axg = ax / 16384.0f, ayg = ay / 16384.0f, azg = az / 16384.0f;
  float accPitch = ACC_PITCH_SIGN * atan2(axg, sqrt(ayg * ayg + azg * azg)) * RAD_TO_DEG;
  float accRoll = ACC_ROLL_SIGN * atan2(ayg, azg) * RAD_TO_DEG;
  // Axis mapping depends on how the IMU is mounted - swap gx/gy here if needed.
  float pitchRate = GYRO_PITCH_SIGN * gy / 131.0f;   // deg/s
  float rollRate = GYRO_ROLL_SIGN * gx / 131.0f;
  float yawRate = GYRO_YAW_SIGN * gz / 131.0f;
  gyroPitchDps = pitchRate;
  gyroRollDps = rollRate;
  gyroYawDps = yawRate;

  tiltPitch = 0.98f * (tiltPitch + pitchRate * dt) + 0.02f * accPitch;
  tiltRoll = 0.98f * (tiltRoll + rollRate * dt) + 0.02f * accRoll;
  policyYawRad += yawRate * DEG_TO_RAD * dt;
  if (policyYawRad > PI) policyYawRad -= 2.0f * PI;
  else if (policyYawRad < -PI) policyYawRad += 2.0f * PI;
}

// ------------------------------------------------------- servo-rail power
// Optional INA226 on the 6 V servo rail. Its default address 0x40 is the
// PCA9685, so strap A0 high to move it to 0x41. Set TARS_INA226=1 to read it.
#ifndef TARS_INA226
#define TARS_INA226 0
#endif
constexpr uint8_t INA226_ADDR = 0x41;
constexpr float LOW_BATT_V = 6.0f;  // cut drive below this (0 disables)
constexpr unsigned long BATT_TRIP_MS = 500;

void batteryTick() {
#if TARS_INA226
  static unsigned long last = 0;
  if (millis() - last < 100) return;
  last = millis();
  Wire.beginTransmission(INA226_ADDR);
  Wire.write((uint8_t)0x02);  // bus voltage, 1.25 mV LSB
  if (Wire.endTransmission(false) != 0) return;
  if (Wire.requestFrom((uint8_t)INA226_ADDR, (uint8_t)2) != 2) return;
  uint16_t raw = ((uint16_t)Wire.read() << 8) | Wire.read();
  batteryVolts = raw * 1.25e-3f;
#endif
}

// FALL STOP is armed whenever the firmware moves the robot on its own.
bool motionActive() {
  return walking || policyActive || gesture >= 0;
}

void tripFall(const char *reason) {
  walking = false;
  policyActive = false;
  gesture = -1;
  manSwingL = manSwingR = 0;
  manLift = 0;
  manRollL = manRollR = 0;
  servosLimp = true;  // drop drive: a stalled servo can strip gears
  if (!fallLatched) {
    fallLatched = true;
    Serial.print("FALL STOP ");
    Serial.println(reason);
  }
}

void fallCheck() {
  unsigned long now = millis();

  // IMU missing or silent while moving: the robot is blind, so stop.
  bool imuFresh = imuOk && (now - lastImuOkMs) <= IMU_STALE_MS;
  if (motionActive() && !imuFresh) {
    tripFall("IMU");
    return;
  }
  if (!imuFresh) return;

  // Tilt: trip only after FALL_TRIP_MS above the threshold (one noisy sample
  // must not stop the gait), and clear only below FALL_CLEAR_DEG on CLEAR.
  bool over = fabs(tiltPitch) > FALL_TRIP_DEG || fabs(tiltRoll) > FALL_TRIP_DEG;
  if (over) {
    if (tiltOverSince == 0) tiltOverSince = now;
  } else {
    tiltOverSince = 0;
  }
  if (!fallLatched && over && now - tiltOverSince >= FALL_TRIP_MS) {
    tripFall("TILT");
  }

  // Servo rail sagging: cut drive before the servos brown out and stall.
  bool low = batteryVolts >= 0.0f && batteryVolts < LOW_BATT_V;
  if (low) {
    if (battLowSince == 0) battLowSince = now;
  } else {
    battLowSince = 0;
  }
  if (!fallLatched && low && now - battLowSince >= BATT_TRIP_MS) {
    tripFall("BATTERY");
  }
}

// ------------------------------------------------------------- encoders
// Optional AS5600 magnetic encoders behind a TCA9548A I2C mux. Every AS5600
// answers at 0x36, so mux channel i selects joint i (0-5 = lift L/R, swing
// L/R, roll L/R - the simulator's joint order). The mux is transparent for
// the PCA9685 and MPU6050, which sit on the root bus.

// Encoder state; stays empty when the hardware is not compiled in.
bool encOk[6] = {false, false, false, false, false, false};
float encAngle[6] = {0, 0, 0, 0, 0, 0};  // calibrated, firmware units

// Joint order everywhere: lift L/R (mm), swing L/R (deg), roll L/R (deg).
void commandedJoints(float out[6]) {
  out[0] = curLiftL;
  out[1] = curLiftR;
  out[2] = curSwingL;
  out[3] = curSwingR;
  out[4] = curRollL;
  out[5] = curRollR;
}

// Best estimate of the real joint angles: encoders when fitted, else command.
void measuredJoints(float out[6]) {
  commandedJoints(out);
#if TARS_ENCODERS
  for (int i = 0; i < 6; i++) {
    if (encOk[i]) out[i] = encAngle[i];
  }
#endif
}

#if TARS_ENCODERS
constexpr uint8_t MUX_ADDR = 0x70;
constexpr uint8_t AS5600_ADDR = 0x36;
constexpr uint8_t AS5600_STATUS = 0x0B;  // bit 5 (MD) = magnet detected
constexpr uint8_t ENC_MUX_CH[6] = {0, 1, 2, 3, 4, 5};

// Bench calibration per joint: encoder angle at neutral, direction, and
// firmware units (mm for lift, degrees for swing/roll) per encoder degree.
constexpr float ENC_ZERO_DEG[6] = {0, 0, 0, 0, 0, 0};
constexpr float ENC_SIGN[6] = {1, 1, 1, 1, 1, 1};
constexpr float ENC_SCALE[6] = {1, 1, 1, 1, 1, 1};

bool muxSelect(uint8_t ch) {
  Wire.beginTransmission(MUX_ADDR);
  Wire.write((uint8_t)(1 << ch));
  return Wire.endTransmission() == 0;
}

// 12-bit angle, or -1 when the mux or the magnet is missing.
int as5600Raw(uint8_t ch) {
  if (!muxSelect(ch)) return -1;
  Wire.beginTransmission(AS5600_ADDR);
  Wire.write(AS5600_STATUS);
  if (Wire.endTransmission(false) != 0) return -1;
  if (Wire.requestFrom((uint8_t)AS5600_ADDR, (uint8_t)5) != 5) return -1;
  uint8_t status = Wire.read();
  Wire.read();  // raw angle H
  Wire.read();  // raw angle L
  uint8_t hi = Wire.read();
  uint8_t lo = Wire.read();
  if (!(status & 0x20)) return -1;
  return ((int)(hi & 0x0F) << 8) | lo;
}

void encoderInit() {
  int found = 0;
  for (int i = 0; i < 6; i++) {
    encOk[i] = as5600Raw(ENC_MUX_CH[i]) >= 0;
    if (encOk[i]) found++;
  }
  Serial.print("encoders ");
  Serial.print(found);
  Serial.println("/6");
}

void encoderTick() {
  for (int i = 0; i < 6; i++) {
    int raw = as5600Raw(ENC_MUX_CH[i]);
    if (raw < 0) {
      encOk[i] = false;
      continue;
    }
    encOk[i] = true;
    float deg = raw * 360.0f / 4096.0f;
    encAngle[i] = (deg - ENC_ZERO_DEG[i]) * ENC_SIGN[i] * ENC_SCALE[i];
  }
}

// Stiction / backlash tracking against the commanded angle.
struct JointCheck {
  float cmdPrev, measPrev;
  float cmdDir;
  float measAtReversal, travel;
  float backlash, maxBacklash;
  unsigned int stuckTicks;
  bool waiting, stuck;
};
JointCheck checks[6];

constexpr float CHECK_CMD_EPS = 0.01f;          // command movement per tick
constexpr float CHECK_MOVE_EPS = 0.05f;         // measured movement
constexpr unsigned int CHECK_STUCK_TICKS = 25;  // 0.5 s at 50 Hz

void jointCheckTick() {
  float cmd[6], meas[6];
  commandedJoints(cmd);
  measuredJoints(meas);
  for (int i = 0; i < 6; i++) {
    JointCheck &c = checks[i];
    float d = cmd[i] - c.cmdPrev;
    c.cmdPrev = cmd[i];
    float ad = fabs(d);
    if (!encOk[i]) {
      c.waiting = false;
      c.stuck = false;
      c.stuckTicks = 0;
      c.measPrev = meas[i];
      continue;
    }
    if (ad > CHECK_CMD_EPS) {
      float dir = d > 0 ? 1.0f : -1.0f;
      if (dir != c.cmdDir) {  // reversal: start measuring lost motion
        c.cmdDir = dir;
        c.measAtReversal = meas[i];
        c.travel = 0;
        c.waiting = true;
      }
      if (c.waiting) {
        c.travel += ad;
        if (fabs(meas[i] - c.measAtReversal) > CHECK_MOVE_EPS) {
          if (c.travel > c.maxBacklash) c.maxBacklash = c.travel;
          c.waiting = false;
          c.backlash = 0;
        } else {
          c.backlash = c.travel;  // still taking up slack
        }
      }
    }
    bool measMoving = fabs(meas[i] - c.measPrev) > CHECK_MOVE_EPS * 0.5f;
    c.measPrev = meas[i];
    if (ad > CHECK_CMD_EPS && !measMoving) c.stuckTicks++;
    else c.stuckTicks = 0;
    c.stuck = c.stuckTicks > CHECK_STUCK_TICKS;
  }
}

void reportEncoders() {
  float cmd[6], meas[6];
  commandedJoints(cmd);
  measuredJoints(meas);
  Serial.println("ENC i ok cmd meas err maxBacklash stuck");
  for (int i = 0; i < 6; i++) {
    Serial.print("ENC ");
    Serial.print(i);
    Serial.print(encOk[i] ? " 1 " : " 0 ");
    Serial.print(cmd[i], 1);
    Serial.print(" ");
    Serial.print(meas[i], 1);
    Serial.print(" ");
    Serial.print(cmd[i] - meas[i], 1);
    Serial.print(" ");
    Serial.print(checks[i].maxBacklash, 1);
    Serial.print(" ");
    Serial.println(checks[i].stuck ? 1 : 0);
  }
}
#endif  // TARS_ENCODERS

void writeServos() {
  // After a fall, drop drive to every servo instead of holding a pose: a
  // servo stalled against the ground can strip its gears. CLEAR re-engages.
  if (servosLimp) {
    for (uint8_t ch = CH_LIFT_L; ch <= CH_ROLL_R; ch++) pwm.setPWM(ch, 0, 0);
    return;
  }

  int liftL = LIFT_NEUTRAL + (int)(curLiftL / LIFT_LIMIT_MM * (LIFT_MAX - LIFT_NEUTRAL));
  int liftR = LIFT_NEUTRAL + (int)(curLiftR / LIFT_LIMIT_MM * (LIFT_MAX - LIFT_NEUTRAL));

  pwm.setPWM(CH_LIFT_L, 0, constrain(liftL, LIFT_MIN, LIFT_MAX));
  pwm.setPWM(CH_LIFT_R, 0, constrain(liftR, LIFT_MIN, LIFT_MAX));

  int rollL = ROLL_NEUTRAL + (int)(curRollL / ROLL_LIMIT_OUT_DEG * (ROLL_MAX - ROLL_NEUTRAL));
  int rollR = ROLL_NEUTRAL + (int)(curRollR / ROLL_LIMIT_OUT_DEG * (ROLL_MAX - ROLL_NEUTRAL));
  pwm.setPWM(CH_ROLL_L, 0, constrain(rollL, ROLL_MIN, ROLL_MAX));
  pwm.setPWM(CH_ROLL_R, 0, constrain(rollR, ROLL_MIN, ROLL_MAX));

  // Swing servos are released when idle; re-engaged on the next command.
  if (!servosReleased) {
    int swingL = SWING_NEUTRAL + (int)(curSwingL / SWING_LIMIT_DEG * (SWING_MAX - SWING_NEUTRAL));
    int swingR = SWING_NEUTRAL + (int)(curSwingR / SWING_LIMIT_DEG * (SWING_MAX - SWING_NEUTRAL));
    pwm.setPWM(CH_SWING_L, 0, constrain(swingL, SWING_MIN, SWING_MAX));
    pwm.setPWM(CH_SWING_R, 0, constrain(swingR, SWING_MIN, SWING_MAX));
  }
}

float approach(float current, float target, float maxStep) {
  if (target > current) return min(target, current + maxStep);
  return max(target, current - maxStep);
}

// --------------------------------------------------------------- policy
#if TARS_HAS_POLICY
float policyObs[POLICY_OBS];
float policyAction[POLICY_ACT];
float policyClock = 0;  // 1 Hz gait clock, radians, like the simulator
float policyJointVel[6] = {0, 0, 0, 0, 0, 0};  // sim units (m/s, rad/s)
float policyPrevMeas[6] = {0, 0, 0, 0, 0, 0};
bool policyVelHave = false;

// ------------------------------------------------------- observation
// One vector per 20 ms tick, same layout as TarsEnv.obs() in tars/sim.
//
// Channels the hardware CAN measure:
//   pitch / pitch rate / roll / roll rate - MPU6050 + complementary filter
//   six joint positions                  - AS5600 encoders when TARS_ENCODERS,
//                                          otherwise the commanded angles
//   six joint velocities                 - encoder finite difference per tick
//                                          (zero without encoders/fitted sensor)
//   torso height error                   - analog height sensor when fitted
//                                          (TARS_HEIGHT_SENSOR=1), else 0
//   yaw error / yaw rate (heading-obs)   - MPU6050 gyro Z integrated since start
//   gait clock (sin, cos)                - tick counter, 1 Hz like the sim
//
// Zero-filled because nothing on the robot measures them:
//   root linear velocity, foot contacts (no switches).
void build_observation(float *obs) {
  PolicyInputs in;
  in.pitchRad = tiltPitch * DEG_TO_RAD;
  in.pitchRateRad = gyroPitchDps * DEG_TO_RAD;
  in.rollRad = tiltRoll * DEG_TO_RAD;
  in.rollRateRad = gyroRollDps * DEG_TO_RAD;
  float meas[6];
  measuredJoints(meas);
  for (int i = 0; i < 6; i++) {
    // simulator units: lift metres, swing/roll radians
    in.joint[i] = (i < 2) ? meas[i] * 0.001f : meas[i] * DEG_TO_RAD;
  }
  for (int i = 0; i < 6; i++) in.jointVel[i] = policyJointVel[i];
  in.heightError = heightErrorM;
  in.yawRad = policyYawRad;
  in.yawRateRad = gyroYawDps * DEG_TO_RAD;
  in.clockPhase = policyClock;
  layout_observation(in, obs);
}

void updatePolicyJointVel() {
  float meas[6];
  measuredJoints(meas);
  if (!policyVelHave) {
    for (int i = 0; i < 6; i++) {
      policyPrevMeas[i] = meas[i];
      policyJointVel[i] = 0.0f;
    }
    policyVelHave = true;
    return;
  }
  for (int i = 0; i < 6; i++) {
    bool measured = false;
#if TARS_ENCODERS
    measured = encOk[i];
#endif
    if (measured) {
      float raw = (meas[i] - policyPrevMeas[i]) / DT;
      policyJointVel[i] = (i < 2) ? raw * 0.001f : raw * DEG_TO_RAD;
    } else {
      policyJointVel[i] = 0.0f;
    }
    policyPrevMeas[i] = meas[i];
  }
}

void policyTick() {
  updatePolicyJointVel();
  heightSensorTick();
  build_observation(policyObs);
  policy_forward(policyObs, policyAction);
#if defined(POLICY_HAS_SETTLE_RULE) && POLICY_HAS_SETTLE_RULE
  // Upright settle/retry gate: once the torso is nearly vertical, command
  // neutral targets for POLICY_SETTLE_HOLD ticks so legs splayed under the
  // COM pull the torso up to standing. Repeated every upright crossing.
  float upEst = cosf(tiltPitch * DEG_TO_RAD) * cosf(tiltRoll * DEG_TO_RAD);
  if (policySettleLeft > 0) {
    policySettleLeft--;
    for (int k = 0; k < POLICY_ACT; k++) policyAction[k] = 0.0f;
  } else if (upEst > POLICY_SETTLE_UP) {
    policySettleLeft = POLICY_SETTLE_HOLD - 1;
    for (int k = 0; k < POLICY_ACT; k++) policyAction[k] = 0.0f;
  }
#endif

  // Same action -> joint mapping as TarsEnv.step(): lift +/-20 mm, swing
  // +/-0.6 rad, hip roll asymmetric (inward 0.14 rad, outward 0.5 rad).
  float liftL = policyAction[0] * 20.0f;
  float liftR = policyAction[1] * 20.0f;
  float swingL = policyAction[2] * 0.6f * RAD_TO_DEG;
  float swingR = policyAction[3] * 0.6f * RAD_TO_DEG;
  float rollL = policyAction[4] * (policyAction[4] < 0 ? 0.14f : 0.5f) * RAD_TO_DEG;
  float rollR = policyAction[5] * (policyAction[5] > 0 ? 0.14f : 0.5f) * RAD_TO_DEG;

  // Same slew limits as the scripted gait. Roll is policy-driven here, not
  // forced back to zero.
  curSwingL = approach(curSwingL, constrain(swingL, -SWING_LIMIT_DEG, SWING_LIMIT_DEG), 240.0 * DT);
  curSwingR = approach(curSwingR, constrain(swingR, -SWING_LIMIT_DEG, SWING_LIMIT_DEG), 240.0 * DT);
  curLiftL = approach(curLiftL, constrain(liftL, -LIFT_LIMIT_MM, LIFT_LIMIT_MM), 40.0 * DT);
  curLiftR = approach(curLiftR, constrain(liftR, -LIFT_LIMIT_MM, LIFT_LIMIT_MM), 40.0 * DT);
  curRollL = approach(curRollL, constrain(rollL, -ROLL_LIMIT_IN_DEG, ROLL_LIMIT_OUT_DEG), 60.0 * DT);
  curRollR = approach(curRollR, constrain(rollR, -ROLL_LIMIT_OUT_DEG, ROLL_LIMIT_IN_DEG), 60.0 * DT);

  policyClock += 2.0 * PI * DT;
  if (policyClock > 2.0 * PI) policyClock -= 2.0 * PI;
}
#endif  // TARS_HAS_POLICY

void setGesture(const String &name) {
  if (name.equalsIgnoreCase("OFF") || name.equalsIgnoreCase("NONE")) {
    gesture = -1;
    return;
  }
  for (int i = 0; i < GESTURE_COUNT; i++) {
    if (name.equalsIgnoreCase(GESTURES[i].name)) {
      gesture = i;
      gestT = 0;
      return;
    }
  }
}

float clampf(float v, float lo, float hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

float gestureEnvelope(const GestureSpec &g) {
  if (g.seconds <= 0) return 1.0;
  constexpr float fade = 0.2;
  return clampf(min(gestT / fade, (g.seconds - gestT) / fade), 0.0, 1.0);
}

void gaitTick() {
#if TARS_ENCODERS
  encoderTick();
#endif

  if (policyActive) {
#if TARS_HAS_POLICY
    policyTick();
#endif
  } else if (!walking) {
    // Gesture offsets on top of the manual pose.
    float gsL = 0, gsR = 0, glL = 0, glR = 0;
    if (gesture >= 0) {
      const GestureSpec &g = GESTURES[gesture];
      float e = gestureEnvelope(g);
      float sw = sin(2.0 * PI * g.swingHz * gestT);
      float lf = sin(2.0 * PI * g.liftHz * gestT);
      gsL = g.swingAmpL * e * sw;
      gsR = g.swingAmpR * e * sw;
      glL = g.liftAmpL * e * lf;
      glR = g.liftAmpR * e * lf;
      gestT += DT;
      if (g.seconds > 0 && gestT > g.seconds) gesture = -1;
    }

    // Ramp to the manual pose instead of snapping.
    curSwingL = approach(curSwingL, manSwingL + gsL, 240.0 * DT);
    curSwingR = approach(curSwingR, manSwingR + gsR, 240.0 * DT);
    curLiftL = approach(curLiftL, manLift + glL, 60.0 * DT);
    curLiftR = approach(curLiftR, manLift + glR, 60.0 * DT);
    curRollL = approach(curRollL, manRollL, 60.0 * DT);
    curRollR = approach(curRollR, manRollR, 60.0 * DT);
  } else {
    phase += 2.0 * PI * freq * DT;
    if (phase > 2.0 * PI) phase -= 2.0 * PI;

    float dir = reverseDir ? -1.0 : 1.0;
    float swingL = dir * ampDeg * sin(phase);
    float swingR = dir * ampDeg * sin(phase + PI);
    float liftL = liftMm * max(0.0f, cos(phase));
    float liftR = liftMm * max(0.0f, -cos(phase));

    // rate limit: 240 deg/s swing, 40 mm/s lift
    curSwingL = approach(curSwingL, swingL, 240.0 * DT);
    curSwingR = approach(curSwingR, swingR, 240.0 * DT);
    curLiftL = approach(curLiftL, liftL, 40.0 * DT);
    curLiftR = approach(curLiftR, liftR, 40.0 * DT);
    curRollL = approach(curRollL, 0.0, 60.0 * DT);
    curRollR = approach(curRollR, 0.0, 60.0 * DT);
  }

#if TARS_ENCODERS
  jointCheckTick();
#endif

  writeServos();

  // Release the swing servos after 5 s of stillness to save power.
  bool settled = !policyActive &&
                 fabs(curSwingL - manSwingL) < 0.5 &&
                 fabs(curSwingR - manSwingR) < 0.5 && !walking;
  if (settled && !servosReleased && millis() - lastMotion > 5000) {
    pwm.setPWM(CH_SWING_L, 0, 0);
    pwm.setPWM(CH_SWING_R, 0, 0);
    servosReleased = true;
  }
}

void handleLine(String line) {
  line.trim();
  if (line.length() == 0) return;

  // Queries must not re-engage released servos or count as motion.
  bool query = line == "TILT" || line == "OBS" || line == "ENC";
  if (!query) {
    lastMotion = millis();
    servosReleased = false;
  }

  if (line == "POLICY" || line == "POLICY START") {
#if TARS_HAS_POLICY
    if (fallLatched) {
      Serial.println("FALL LATCHED");
      return;
    }
    policyActive = true;
    walking = false;
    gesture = -1;
    policyClock = 0;
    policyYawRad = 0;
    policySettleLeft = 0;
    heightSensorTick();
    policyVelHave = false;
    for (int i = 0; i < 6; i++) policyJointVel[i] = 0.0f;
#else
    Serial.println("POLICY NONE");
#endif
  } else if (line == "POLICY STOP" || line == "POLICY OFF") {
    policyActive = false;
    manSwingL = manSwingR = 0;
    manLift = 0;
    manRollL = manRollR = 0;
  } else if (line == "CLEAR") {
    // The only way out of a fall latch: explicit, and only when the robot is
    // back inside the hysteresis band with a healthy servo rail.
    if (!fallLatched) {
      Serial.println("CLEAR OK");
    } else if (fabs(tiltPitch) > FALL_CLEAR_DEG || fabs(tiltRoll) > FALL_CLEAR_DEG) {
      Serial.println("CLEAR REFUSED TILT");
    } else if (batteryVolts >= 0.0f && batteryVolts < LOW_BATT_V) {
      Serial.println("CLEAR REFUSED BATTERY");
    } else {
      fallLatched = false;
      servosLimp = false;
      tiltOverSince = 0;
      battLowSince = 0;
      Serial.println("CLEAR OK");
    }
  } else if (line == "OBS") {
#if TARS_HAS_POLICY
    float obs[POLICY_OBS];
    build_observation(obs);
    Serial.print("OBS");
    for (int i = 0; i < POLICY_OBS; i++) {
      Serial.print(" ");
      Serial.print(obs[i], 4);
    }
    Serial.println();
#else
    Serial.println("OBS NONE");
#endif
  } else if (line == "ENC") {
#if TARS_ENCODERS
    reportEncoders();
#else
    Serial.println("ENC OFF");
#endif
  } else if (line == "WALK" || line == "WALK F") {
    if (fallLatched) {
      Serial.println("FALL LATCHED");
      return;
    }
    policyActive = false;
    walking = true;
    reverseDir = false;
    phase = 0;
    gesture = -1;
  } else if (line == "WALK B") {
    if (fallLatched) {
      Serial.println("FALL LATCHED");
      return;
    }
    policyActive = false;
    walking = true;
    reverseDir = true;
    phase = 0;
    gesture = -1;
  } else if (line == "STOP") {
    walking = false;
    policyActive = false;
    manSwingL = manSwingR = 0;
    manLift = 0;
    manRollL = manRollR = 0;
    gesture = -1;
  } else if (line.startsWith("ROLL ")) {
    float rl, rr;
    if (sscanf(line.c_str(), "ROLL %f %f", &rl, &rr) == 2) {
      walking = false;
      policyActive = false;
      manRollL = constrain(rl, -ROLL_LIMIT_IN_DEG, ROLL_LIMIT_OUT_DEG);
      manRollR = constrain(rr, -ROLL_LIMIT_OUT_DEG, ROLL_LIMIT_IN_DEG);
    }
  } else if (line.startsWith("FLOURISH ")) {
    walking = false;
    policyActive = false;
    setGesture(line.substring(9));
  } else if (line.startsWith("POSE ")) {
    float sl, sr;
    if (sscanf(line.c_str(), "POSE %f %f", &sl, &sr) == 2) {
      walking = false;
      policyActive = false;
      manSwingL = constrain(sl, -SWING_LIMIT_DEG, SWING_LIMIT_DEG);
      manSwingR = constrain(sr, -SWING_LIMIT_DEG, SWING_LIMIT_DEG);
    }
  } else if (line.startsWith("LIFT ")) {
    walking = false;
    policyActive = false;
    manLift = constrain(line.substring(5).toFloat(), -LIFT_LIMIT_MM, LIFT_LIMIT_MM);
  } else if (line.startsWith("FREQ ")) {
    freq = constrain(line.substring(5).toFloat(), 0.3, 2.0);
  } else if (line == "TILT") {
    Serial.print("TILT ");
    Serial.print(tiltPitch, 1);
    Serial.print(" ");
    Serial.println(tiltRoll, 1);
  }
}

void pollSerial() {
  // Non-blocking: only ever consume bytes that are already there.
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\n') {
      handleLine(rxLine);
      rxLine = "";
    } else if (c != '\r' && rxLine.length() < 64) {
      rxLine += c;
    }
  }
}

void setup() {
  Serial.begin(115200);
  Wire.begin(8, 9);  // SDA, SCL
  Wire.setClock(400000);
  pwm.begin();
  pwm.setOscillatorFrequency(27000000);
  pwm.setPWMFreq(50);
  imuOk = mpuInit();
  lastImuOkMs = millis();
#if TARS_ENCODERS
  encoderInit();
#endif
  writeServos();
  lastMotion = millis();
  lastTick = millis();
  lastImuUs = micros();
  Serial.println(imuOk ? "TARS gait controller ready (IMU ok)"
                       : "TARS gait controller ready (no IMU)");
#if TARS_HAS_POLICY
  Serial.println("policy loaded");
#endif
}

void loop() {
  pollSerial();
  imuTick();
  batteryTick();
  fallCheck();

  unsigned long now = millis();
  if (now - lastTick > 5 * PERIOD_MS) lastTick = now;  // don't burst after a stall
  while (now - lastTick >= PERIOD_MS) {
    lastTick += PERIOD_MS;
    gaitTick();
  }
}
