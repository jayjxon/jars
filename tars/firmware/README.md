# TARS-mini firmware

`tars_gait/` is the ESP32-S3 sketch that owns the 50 Hz control loop: PCA9685
servo PWM, MPU6050 tilt estimate with FALL STOP, and a non-blocking serial
command parser. `tools/` holds host-side helpers.

## POLICY mode

The firmware can replay a policy trained in the simulator. `policy.h` is
generated from the policy JSON and is gitignored (it is a build artefact of a
particular trained policy):

```bash
# the obs set comes from the JSON when it records one; --obs overrides it
python tars/firmware/tools/gen_policy_header.py \
    tars/sim/policies/forward_ars16_basic.json
python tars/firmware/tools/gen_policy_header.py \
    tars/sim/policies/ppo_t108.mlp.json --obs full
```

Then flash and use the serial commands:

| Command | Effect |
|---|---|
| `POLICY` / `POLICY START` | run the compiled policy |
| `POLICY STOP` / `POLICY OFF` | stop and return to neutral |
| `OBS` | print the observation vector (`OBS NONE` without a policy) |

- One forward pass runs per 20 ms tick. The six actions map to joint targets
  exactly like `TarsEnv.step()` in the simulator (lift ±20 mm, swing ±0.6 rad,
  hip roll asymmetric: inward 0.14 rad, outward 0.5 rad), then go through the
  same slew limits as the scripted gait: 240 deg/s swing, 40 mm/s lift,
  60 deg/s roll. Roll is driven by the policy, not forced to zero.
- Supported formats: the linear ARS policy (including phase-binned ones) and
  tanh MLPs from PPO. MLP inference applies the exported VecNormalize
  `obs_mean`/`obs_std` with `clip((x - mean) / (std + 1e-8), -10, 10)` exactly
  like simulator playback. Anything else is rejected by the generator.
- Observation layout is task-aware: walk/turn `full` = 24 channels (`roll` 22,
  `basic` 20); getup omits root linear velocity and foot contacts (`roll`/
  `full` = 19, `basic` = 17). `gen_policy_header.py` derives this from the JSON
  (`--obs` overrides) and warns if `hardware_obs` is not recorded true.
- Train deployment policies with `--hardware-obs`: the firmware zeros root
  linear velocity and foot contacts (and height error unless a height sensor
  is fitted). Joint velocities are kept and measured by differentiating AS5600
  encoder angles per 20 ms tick (zero if no encoder is valid); heading channels
  are measured by integrating the IMU yaw gyro (`--heading-obs`). Add
  `--height-sensor` (JSON `height_sensor`) for the getup policy; with
  `TARS_HEIGHT_SENSOR=1` the sketch reads the calibrated downward rangefinder
  in `heightSensorTick()` (pin 4 default, calibrate `HEIGHT_SENSOR_SLOPE` /
  `HEIGHT_SENSOR_OFFSET` against `HEIGHT_STANDING_M`). Host parity (Python vs
  C++ MLP/linear forward + simulator `hardware_obs` layout with/without heading
  and height sensor) is checked by
  `python tars/firmware/tools/check_policy_runtime.py`.
- Getup policies carry optional JSON `settle_rule` (`up_threshold`,
  `hold_steps`): `gen_policy_header.py` emits `POLICY_HAS_SETTLE_RULE`,
  `POLICY_SETTLE_UP`, `POLICY_SETTLE_HOLD`; `policyTick()` then forces neutral
  actions for the hold window whenever IMU-derived up-axis exceeds the
  threshold, letting loaded splayed legs pull the torso into true standing.
  This is a hybrid controller (PPO reorientation + deterministic settle/retry),
  not a pure network; it is applied by `benchmark_policy.make_act_fn` so
  benchmarks and firmware match.
- `FALL STOP` still applies while a policy runs: tilt over 30° stops the
  policy and the gait.
- A policy trained with commanded feedback (`--obs-feedback commanded` in
  PPO, or ARS `--no-feedback`) expects commanded joint angles. With encoders
  fitted the policy sees measured angles instead, so run that kind of policy
  with `TARS_ENCODERS=0`.
- Without `policy.h` the sketch still builds; `POLICY` answers `POLICY NONE`.

## Encoder wiring (optional)

Six AS5600 magnetic encoders through a TCA9548A I2C mux, for joint feedback and
a stiction/backlash check. All AS5600s share address 0x36, so the mux (0x70)
selects one at a time.

| Mux channel | Joint | Joint order in code |
|---|---|---|
| 0 | lift L | 0 |
| 1 | lift R | 1 |
| 2 | swing L | 2 |
| 3 | swing R | 3 |
| 4 | hip roll L | 4 |
| 5 | hip roll R | 5 |

- SDA/SCL are shared with the PCA9685 and MPU6050 (GPIO8/9), 3.3 V and common
  ground. The mux is transparent to the other devices on the root bus.
- Enable with `TARS_ENCODERS=1` (build flag, or change the default at the top
  of `tars_gait.ino`). With `TARS_ENCODERS=0` the code compiles out and the
  firmware behaves as before.
- Calibrate `ENC_ZERO_DEG` (encoder reading at the neutral pose),
  `ENC_SIGN` and `ENC_SCALE` (firmware units per encoder degree: mm/deg for
  lift, 1 for swing and roll) in the encoder section of the sketch.
- `ENC` prints the table `ENC i ok cmd meas err maxBacklash stuck`.
  - *backlash*: commanded travel after a direction reversal before the
    measured angle moves; `maxBacklash` keeps the worst value seen.
  - *stuck*: the joint was commanded to move but the measurement did not for
    0.5 s (stiction, bind or a dead servo).
- Missing mux or magnet is detected per channel (`ok 0`) and that joint falls
  back to the commanded angle. Encoders are not used for FALL STOP.

## Observation channels

`build_observation()` in the sketch produces the same layout as `TarsEnv.obs()`
in `tars/sim/tars_sim.py`:

```
[torso_dz, pitch, pitch_rate, (roll, roll_rate),
 6 joint positions, 6 joint velocities, 3 root linear velocities,
 (2 foot contacts), (yaw_error, yaw_rate), clock sin, clock cos]
```

`roll/roll_rate` only exist for `obs_features=roll|full`, foot contacts only
for `full` on non-getup tasks, getup policies omit the root-velocity block
entirely, `(yaw_error, yaw_rate)` only exist when the policy was trained with
`--heading-obs` (`POLICY_HAS_HEADING`), and the clock is always last (1 Hz,
from the tick counter).

| Channel | On the robot |
|---|---|
| pitch, pitch rate, roll, roll rate | measured: MPU6050 + complementary filter (converted to rad, rad/s) |
| yaw error, yaw rate (heading-obs policies) | yaw rate from MPU6050 gyro Z, yaw error integrated since `POLICY` start (reset per policy run; check `GYRO_YAW_SIGN`) |
| 6 joint positions | measured with AS5600 encoders, otherwise the commanded angles (lift m, swing/roll rad) |
| torso height error | downward height sensor when fitted (`TARS_HEIGHT_SENSOR=1`, `POLICY_HAS_HEIGHT_SENSOR`); otherwise 0. Getup uses this channel |
| 6 joint velocities | encoder finite difference per tick when encoders are valid; 0 otherwise |
| 3 root linear velocities | not measured: 0 |
| foot contacts | not measured (no switches fitted): 0 |
| clock sin/cos | measured: firmware tick counter |

## FALL STOP

The safety path latches. Tilt above 30 deg for 100 ms (debounce), an IMU that
goes silent for 200 ms while moving, or a servo-rail voltage below 6 V for
500 ms trips `FALL STOP <reason>`, stops the gait and any policy, and releases
all six servo outputs (no holding torque, so a fallen robot cannot stall a
servo and strip its gears). It stays latched until an explicit `CLEAR`, and
`CLEAR` is refused until tilt is back under 15 deg (hysteresis) and the rail
is healthy. `WALK`/`POLICY` answer `FALL LATCHED` meanwhile. After a trip the
robot goes limp and drops - do not test it at the edge of a table.

Optional servo-rail monitor: an INA226 (default address 0x40 collides with the
PCA9685, strap A0 high for 0x41), enabled with `TARS_INA226=1`. `LOW_BATT_V`
in the sketch sets the cutoff.

Host test (no ESP32 toolchain, real sketch against Arduino/Wire/PCA9685 stubs):
`make -C tars/firmware/tars_gait/test run`.

## FALL STOP bench procedure (real hardware)

1. **Axes first.** Robot level on a stand, `TILT` should read about `0.0 0.0`.
   Tilt it nose-down: pitch must move in the direction the simulator calls
   forward lean. Roll right: roll must follow. If not, fix `ACC_*_SIGN` / the
   axis mapping (the calibration list is next to the constants in the sketch).
2. **Gyro sign.** Rotate by hand and watch `TILT`: the filtered angle must
   track the real angle and settle when you stop. A sign error makes it run
   away; a drifting value at rest means gyro bias.
3. **Latch.** `WALK`, then tilt the robot by hand past ~30 deg (measure with a
   phone inclinometer). Expect `FALL STOP TILT` within ~0.1 s, the gait to
   stop, and no further motion. `WALK` now answers `FALL LATCHED`.
4. **Hysteresis.** Hold it at ~20 deg and send `CLEAR`: `CLEAR REFUSED TILT`.
   Set it upright (<15 deg), `CLEAR`: `CLEAR OK` and the servos re-engage.
5. **Servo power (multimeter).** Put the meter in series with the 6 V servo
   rail (or a clamp meter around it). While walking, current pulses with the
   gait. After `FALL STOP`, current must fall to the PCA9685/servo idle draw
   (a few mA) and every leg must be back-drivable by hand. If current stays
   high or a leg resists, a channel is still driven - that is the gear-strip
   failure this path exists to prevent.
6. **IMU failure.** While walking, unplug the MPU6050: after ~200 ms expect
   `FALL STOP IMU` and released servos.
7. **Low battery (INA226 fitted).** `TARS_INA226=1`, bench supply on the servo
   rail. Walk, then lower the supply under `LOW_BATT_V`: expect `FALL STOP
   BATTERY` after ~0.5 s. `CLEAR` stays refused until the voltage is back.
