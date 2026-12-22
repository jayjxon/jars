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
 *   POSE <sl> <sr>       swing angles in degrees, +/-166, takes over from gait
 *   LIFT <mm>            swing-leg lift in mm, +/-25, takes over from gait
 *   ROLL <rl> <rr>       hip roll in degrees: left -8..28.6, right -28.6..8
 *   FREQ <hz>            gait frequency, 0.3..2.0
 *   FLOURISH <name>      idle gesture: shimmy|wave|tap|salute|lean|stretch|off
 *
 * Libraries: Adafruit PWM Servo Driver Library
 */

#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>
#include <math.h>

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
unsigned long lastImuUs = 0;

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

// Bench-calibrate: tilt the robot forward and check the TILT output.
constexpr float ACC_PITCH_SIGN = -1.0f;  // standard MPU axes read -pitch
constexpr float GYRO_PITCH_SIGN = 1.0f;
constexpr float ACC_ROLL_SIGN = 1.0f;
constexpr float GYRO_ROLL_SIGN = 1.0f;

int16_t readWord() {
  uint8_t hi = Wire.read();
  uint8_t lo = Wire.read();
  return (int16_t)((hi << 8) | lo);
}

void imuTick() {
  if (!imuOk) return;
  unsigned long now = micros();
  float dt = (now - lastImuUs) / 1e6f;
  if (dt < 0.005f) return;  // cap at 200 Hz
  if (dt > 0.05f) dt = 0.05f;  // first sample / after a stall
  lastImuUs = now;

  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);  // ACCEL_XOUT_H, 14 bytes
  Wire.endTransmission(false);
  if (Wire.requestFrom((uint8_t)MPU_ADDR, (uint8_t)14) != 14) return;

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

  tiltPitch = 0.98f * (tiltPitch + pitchRate * dt) + 0.02f * accPitch;
  tiltRoll = 0.98f * (tiltRoll + rollRate * dt) + 0.02f * accRoll;
}

void fallCheck() {
  if (!imuOk || !walking) return;
  if (fabs(tiltPitch) > 30.0f || fabs(tiltRoll) > 30.0f) {
    walking = false;
    gesture = -1;
    manSwingL = manSwingR = 0;
    manLift = 0;
    manRollL = manRollR = 0;
    Serial.println("FALL STOP");
  }
}

void writeServos() {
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
  if (!walking) {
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
  writeServos();

  // Release the swing servos after 5 s of stillness to save power.
  bool settled = fabs(curSwingL - manSwingL) < 0.5 &&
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

  lastMotion = millis();
  servosReleased = false;

  if (line == "WALK" || line == "WALK F") {
    walking = true;
    reverseDir = false;
    phase = 0;
    gesture = -1;
  } else if (line == "WALK B") {
    walking = true;
    reverseDir = true;
    phase = 0;
    gesture = -1;
  } else if (line == "STOP") {
    walking = false;
    manSwingL = manSwingR = 0;
    manLift = 0;
    manRollL = manRollR = 0;
    gesture = -1;
  } else if (line.startsWith("ROLL ")) {
    float rl, rr;
    if (sscanf(line.c_str(), "ROLL %f %f", &rl, &rr) == 2) {
      walking = false;
      manRollL = constrain(rl, -ROLL_LIMIT_IN_DEG, ROLL_LIMIT_OUT_DEG);
      manRollR = constrain(rr, -ROLL_LIMIT_OUT_DEG, ROLL_LIMIT_IN_DEG);
    }
  } else if (line.startsWith("FLOURISH ")) {
    walking = false;
    setGesture(line.substring(9));
  } else if (line.startsWith("POSE ")) {
    float sl, sr;
    if (sscanf(line.c_str(), "POSE %f %f", &sl, &sr) == 2) {
      walking = false;
      manSwingL = constrain(sl, -SWING_LIMIT_DEG, SWING_LIMIT_DEG);
      manSwingR = constrain(sr, -SWING_LIMIT_DEG, SWING_LIMIT_DEG);
    }
  } else if (line.startsWith("LIFT ")) {
    walking = false;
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
  writeServos();
  lastMotion = millis();
  lastTick = millis();
  lastImuUs = micros();
  Serial.println(imuOk ? "TARS gait controller ready (IMU ok)"
                       : "TARS gait controller ready (no IMU)");
}

void loop() {
  pollSerial();
  imuTick();
  fallCheck();

  unsigned long now = millis();
  if (now - lastTick > 5 * PERIOD_MS) lastTick = now;  // don't burst after a stall
  while (now - lastTick >= PERIOD_MS) {
    lastTick += PERIOD_MS;
    gaitTick();
  }
}
