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
  tanh MLPs from PPO. Anything else is rejected by the generator.
- `FALL STOP` still applies while a policy runs: tilt over 30° stops the
  policy and the gait.
- A policy trained with `--no-feedback` expects commanded joint angles. With
  encoders fitted the policy sees measured angles instead, so run that kind of
  policy with `TARS_ENCODERS=0`.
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
 (2 foot contacts), clock sin, clock cos]
```

`roll/roll_rate` only exist for `obs_features=roll|full`, foot contacts only
for `full`, and the clock is always last (1 Hz, from the tick counter).

| Channel | On the robot |
|---|---|
| pitch, pitch rate, roll, roll rate | measured: MPU6050 + complementary filter (converted to rad, rad/s) |
| 6 joint positions | measured with AS5600 encoders, otherwise the commanded angles (lift m, swing/roll rad) |
| torso height error | not measured: 0 |
| 6 joint velocities | not measured: 0 |
| 3 root linear velocities | not measured: 0 |
| foot contacts | not measured (no switches fitted): 0 |
| clock sin/cos | measured: firmware tick counter |
