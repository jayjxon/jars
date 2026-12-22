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
 *   WALK                 start the alternating-step gait
 *   STOP                 freeze in the neutral pose
 *   POSE <sl> <sr>       swing angles in degrees, -45..45
 *   LIFT <mm>            swing-leg lift, 0..25
 *   FREQ <hz>            gait frequency, 0.3..2.0
 *
 * Libraries: Adafruit PWM Servo Driver Library
 */

#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>

Adafruit_PWMServoDriver pwm = Adafruit_PWMServoDriver(0x40);

// PCA9685 channels
constexpr uint8_t CH_LIFT_L = 0;
constexpr uint8_t CH_LIFT_R = 1;
constexpr uint8_t CH_SWING_L = 2;
constexpr uint8_t CH_SWING_R = 3;

// Servo calibration: pulse counts for the mechanical limits.
// Tune with `POSE` until the legs are vertical and the lift is centered.
constexpr int LIFT_MIN = 220, LIFT_NEUTRAL = 310, LIFT_MAX = 400;
constexpr int SWING_MIN = 180, SWING_NEUTRAL = 310, SWING_MAX = 440;

constexpr float CTRL_HZ = 50.0;
constexpr float DT = 1.0 / CTRL_HZ;

bool walking = false;
float freq = 1.1;
float ampDeg = 17.0;
float liftMm = 20.0;
float phase = 0.0;

// Smooth servo targets so we never command a step change.
float curLiftL = 0, curLiftR = 0, curSwingL = 0, curSwingR = 0;

void writeServos() {
  int liftL = LIFT_NEUTRAL + (int)(curLiftL / 25.0 * (LIFT_MAX - LIFT_NEUTRAL));
  int liftR = LIFT_NEUTRAL + (int)(curLiftR / 25.0 * (LIFT_MAX - LIFT_NEUTRAL));
  int swingL = SWING_NEUTRAL + (int)(curSwingL / 45.0 * (SWING_MAX - SWING_NEUTRAL));
  int swingR = SWING_NEUTRAL + (int)(curSwingR / 45.0 * (SWING_MAX - SWING_NEUTRAL));

  pwm.setPWM(CH_LIFT_L, 0, constrain(liftL, LIFT_MIN, LIFT_MAX));
  pwm.setPWM(CH_LIFT_R, 0, constrain(liftR, LIFT_MIN, LIFT_MAX));
  pwm.setPWM(CH_SWING_L, 0, constrain(swingL, SWING_MIN, SWING_MAX));
  pwm.setPWM(CH_SWING_R, 0, constrain(swingR, SWING_MIN, SWING_MAX));
}

float approach(float current, float target, float maxStep) {
  if (target > current) return min(target, current + maxStep);
  return max(target, current - maxStep);
}

void neutral() {
  curLiftL = curLiftR = 0;
  curSwingL = curSwingR = 0;
}

void gaitTick() {
  if (!walking) {
    neutral();
  } else {
    phase += 2.0 * PI * freq * DT;
    if (phase > 2.0 * PI) phase -= 2.0 * PI;

    float swingL = ampDeg * sin(phase);
    float swingR = ampDeg * sin(phase + PI);
    float liftL = liftMm * max(0.0f, cos(phase));
    float liftR = liftMm * max(0.0f, -cos(phase));

    // rate limit: 240 deg/s swing, 40 mm/s lift
    curSwingL = approach(curSwingL, swingL, 240.0 * DT);
    curSwingR = approach(curSwingR, swingR, 240.0 * DT);
    curLiftL = approach(curLiftL, liftL, 40.0 * DT);
    curLiftR = approach(curLiftR, liftR, 40.0 * DT);
  }
  writeServos();
}

void handleLine(String line) {
  line.trim();
  if (line == "WALK") {
    walking = true;
    phase = 0;
  } else if (line == "STOP") {
    walking = false;
  } else if (line.startsWith("POSE ")) {
    sscanf(line.c_str(), "POSE %f %f", &curSwingL, &curSwingR);
  } else if (line.startsWith("LIFT ")) {
    liftMm = constrain(line.substring(5).toFloat(), 0.0, 25.0);
  } else if (line.startsWith("FREQ ")) {
    freq = constrain(line.substring(5).toFloat(), 0.3, 2.0);
  }
}

unsigned long lastTick = 0;

void setup() {
  Serial.begin(115200);
  Wire.begin(8, 9);  // SDA, SCL
  pwm.begin();
  pwm.setOscillatorFrequency(27000000);
  pwm.setPWMFreq(50);
  neutral();
  writeServos();
  Serial.println("TARS gait controller ready");
}

void loop() {
  while (Serial.available()) {
    handleLine(Serial.readStringUntil('\n'));
  }
  unsigned long now = millis();
  if (now - lastTick >= (unsigned long)(DT * 1000)) {
    lastTick = now;
    gaitTick();
  }
}
