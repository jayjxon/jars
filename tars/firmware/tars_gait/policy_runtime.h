/*
 * Policy inference for tars_gait.ino.
 *
 * Pure C++ (no Arduino calls) so the same code can be compiled and checked on
 * a host. Include policy.h first - it is generated from a trained policy JSON
 * by tars/firmware/tools/gen_policy_header.py.
 *
 * The observation layout mirrors TarsEnv.obs() in tars/sim/tars_sim.py:
 *
 *   [torso_dz, pitch, pitch_rate, (roll, roll_rate),
 *    6 joint pos, 6 joint vel, (3 root vel), (2 foot contacts),
 *    (yaw_err, yaw_rate), clock sin, clock cos]
 *
 * where roll exists for obs_features roll/full, foot contacts exist only for
 * full on non-getup tasks, heading channels exist when POLICY_HAS_HEADING is
 * true (yaw error relative to policy start + yaw rate, measurable from the
 * yaw gyro), and getup policies omit the root-velocity pair entirely
 * (TarsEnv deletes it). Clock is always last. Joint order is lift_l, lift_r,
 * swing_l, swing_r, roll_l, roll_r in simulator units (metres for lift,
 * radians for swing/roll).
 */
#pragma once

#include <math.h>

#include "policy.h"

struct PolicyInputs {
  float heightError;  // torso height above ground minus standing height (m);
                      // from fitted height sensor, 0 when unavailable
  float pitchRad;
  float pitchRateRad;
  float rollRad;
  float rollRateRad;
  float joint[6];     // lift m, swing/roll rad - measured or commanded
  float jointVel[6];  // lift m/s, swing/roll rad/s - encoder derivative
  float yawRad;       // integrated yaw relative to policy start (heading error)
  float yawRateRad;   // yaw gyro rate, rad/s
  float clockPhase;   // radians, 1 Hz gait clock like the simulator
};

// Fill one observation vector. Channels the robot cannot measure are zero.
inline void layout_observation(const PolicyInputs &in, float *obs) {
  static_assert(POLICY_OBS == 17 + 2 * (POLICY_HAS_ROLL ? 1 : 0)
                              + 3 * (POLICY_HAS_ROOT_VEL ? 1 : 0)
                              + 2 * (POLICY_HAS_CONTACT ? 1 : 0)
                              + 2 * (POLICY_HAS_HEADING ? 1 : 0),
                "policy.h observation size does not match its feature flags");
  int i = 0;
  obs[i++] = in.heightError;  // from height sensor, else 0
  obs[i++] = in.pitchRad;
  obs[i++] = in.pitchRateRad;
  if (POLICY_HAS_ROLL) {
    obs[i++] = in.rollRad;
    obs[i++] = in.rollRateRad;
  }
  for (int j = 0; j < 6; j++) obs[i++] = in.joint[j];
  for (int j = 0; j < 6; j++) obs[i++] = in.jointVel[j];  // encoder derivative (0 without encoders)
  if (POLICY_HAS_ROOT_VEL) {
    for (int j = 0; j < 3; j++) obs[i++] = 0.0f;  // root linear velocity: not measured
  }
  if (POLICY_HAS_CONTACT) {                     // no foot switches fitted
    obs[i++] = 0.0f;
    obs[i++] = 0.0f;
  }
  if (POLICY_HAS_HEADING) {
    obs[i++] = in.yawRad;                       // relative yaw since start
    obs[i++] = in.yawRateRad;                   // yaw gyro rate
  }
  obs[i++] = sinf(in.clockPhase);
  obs[i++] = cosf(in.clockPhase);
}

// One forward pass: observation -> six actions in [-1, 1].
inline void policy_forward(const float *obs, float *action) {
#if POLICY_IS_MLP
  static_assert(POLICY_MLP_SIZES[0] == POLICY_OBS,
                "MLP input does not match POLICY_OBS");
  static float bufA[POLICY_MAX_NODES];
  static float bufB[POLICY_MAX_NODES];
  float *cur = bufA;
  float *next = bufB;
  for (int j = 0; j < POLICY_MLP_SIZES[0]; j++) {
    float v = obs[j];
    if (POLICY_MLP_USE_NORM) {
      // Same VecNormalize transform and clip as TarsEnv evaluation.
      v = (v - POLICY_MLP_MEAN[j]) / (POLICY_MLP_STD[j] + 1e-8f);
      if (v < -10.0f) v = -10.0f;
      else if (v > 10.0f) v = 10.0f;
    }
    cur[j] = v;
  }

  int wOff = 0;
  int bOff = 0;
  for (int layer = 0; layer < POLICY_MLP_LAYERS; layer++) {
    int inN = POLICY_MLP_SIZES[layer];
    int outN = POLICY_MLP_SIZES[layer + 1];
    for (int o = 0; o < outN; o++) {
      float sum = POLICY_MLP_B[bOff + o];
      const float *row = &POLICY_MLP_W[wOff + o * inN];
      for (int j = 0; j < inN; j++) sum += row[j] * cur[j];
      if (layer < POLICY_MLP_LAYERS - 1) sum = tanhf(sum);
      next[o] = sum;
    }
    wOff += inN * outN;
    bOff += outN;
    float *tmp = cur;
    cur = next;
    next = tmp;
  }
  for (int k = 0; k < POLICY_ACT; k++) {
    float v = cur[k];
    action[k] = v < -1.0f ? -1.0f : (v > 1.0f ? 1.0f : v);
  }
#else
  constexpr float PI_F = 3.14159265358979f;
  float x[POLICY_OBS];
  for (int j = 0; j < POLICY_OBS; j++) {
    x[j] = (obs[j] - POLICY_MEAN[j]) / (POLICY_STD[j] + 1e-8f);
  }
  int bin = 0;
  if (POLICY_BINS > 1) {
    // The simulator bins on the normalised clock: atan2(sin, cos).
    float ang = atan2f(x[POLICY_OBS - 2], x[POLICY_OBS - 1]);
    if (ang < 0.0f) ang += 2.0f * PI_F;
    bin = (int)(ang / (2.0f * PI_F / POLICY_BINS));
    if (bin >= POLICY_BINS) bin = POLICY_BINS - 1;
  }
  for (int k = 0; k < POLICY_ACT; k++) {
    const float *row = &POLICY_A[(bin * POLICY_ACT + k) * POLICY_OBS];
    float sum = 0.0f;
    for (int j = 0; j < POLICY_OBS; j++) sum += row[j] * x[j];
    action[k] = sum < -1.0f ? -1.0f : (sum > 1.0f ? 1.0f : sum);
  }
#endif
}
