# TARS-mini status

Audit 2026-12-23 (after getup wide v2 2M and turn v4 t20 2M benchmarks).
Hardware is not built. All policy numbers below are full-realism
(`--torque 2.0 --speed-torque --deadband 1.5 --backlash 1.5 --armature 0.02
--latency-range 1 3`) unless stated.

## 1. Component state

| Component | Verified | Unverified / missing / stale |
|---|---|---|
| Sim `sim/tars.xml`, `tars_sim.py` | `validate_physics.py` 11/11 (mass 1.64 kg, energy 0.22%, convergence 0.2 mm, determinism, CoM, penetration 0.24 mm). Surface DR (`--friction-range`, `--softness-range`) added and smoke-tested. | Box inertia; friction approximates backlash; sim swing range ±57° vs firmware ±166°. |
| Walking policy | `ppo_real_ft2` (2 Nm, gSDE 128x2, speed-torque + deadband/backlash): 90% survive, +3.184 m, 0.411 m/s **only in its training config**. | +armature 0.02 -> 0% survive; +latency 1-3 steps -> 30%; +both -> 0%. Retraining `ppo_walk_robust_t20` with full realism + surface DR + noise (running on bastion). |
| Turn policy | Turn reward v4 implemented. `ppo_turn_v4_t20` (2M): ideal-servo 72.8 ± 6.4°, 96% survive, 68% success, 100% consistency — **artifact**. | Under full realism: -6.8 ± 35.9°, 20% survive, 0% success. Trained without realism flags. Retraining under full realism now. |
| Getup / self-right | `ppo_getup_wide_t20` (2M, full realism, wide ±166° joints): stage 0.5 reoriented 100%, 0.7 over_feet 82%, **0.9 standing 60%** (30/50, max up 0.94, 2.89 s). | 60% not yet sufficient; failures at 0.7/0.9 and the failed single-episode inline eval (up 0.622) need a longer run / closer analysis. |
| Trainers `train_policy.py`, `ppo_train.py` | Checkpoint/resume, gSDE, arch flags, getup curriculum, surface DR; `evaluate()` forwards every env option. | PPO is seed-sensitive; hyperparameter sweep partial. |
| Benchmark `benchmark_policy.py`, `eval_report.py`, `turn_benchmark.py`, `getup_benchmark.py` | All three standalone benchmarks now forward full servo realism. `eval_report.py` has bootstrap/Wilson CIs + Welch/Fisher. | 20-episode default is still noisy (use >=50-100); no regression test pins results. |
| Servo realism | Speed-torque net-force clamp matches MG996R datasheet; deadband/backlash/armature/latency flags all validated. | Values (deadband 1.5°, backlash 1.5°, armature 0.02 kg·m², 20-60 ms) are estimates pending bench measurement. |
| Firmware POLICY `firmware/tars_gait/` | Compiles clean for ESP32-S3 (arduino-cli, esp32 core 4.0.0, 3 FQBNs, 11% flash / 7% RAM). Fall-stop hardened, 26/26 host checks. | `policy.h` absent; **MLP path ignores `obs_mean`/`obs_std`** — fix before deploying any PPO policy. Contact/root-velocity/height obs are zeros. Flashing + all calibration need hardware. |
| Encoders | AS5600-over-TCA9548A code, backlash/stuck reporting, per-joint fallback. | Never run on hardware; `ENC_ZERO_DEG`/`ENC_SIGN`/`ENC_SCALE` unset; WIRING.md has no mux section. |
| IMU / fall stop | MPU6050 init, complementary filter, 30° FALL STOP, low-voltage/IMU-failure latch, INA226 monitor. | Never run on hardware; axis signs are placeholders; accepts WHO_AM_I 0x68/0x70/0x98 (MPU6500 yes, ICM-20948 no). |
| Brain `gemini_live.py` | REST text, Live file-stream and mock modes; 77/77 tests pass. | Verified only in mock; no real-key run. `--live` takes a 16 kHz wav, not a mic; no AEC, wake word or VAD. `requests`/`websockets`/`pyserial` absent from `.venv`. |
| Persona/dials | 11/11 dial tests pass. | Voice untuned (Live default Zephyr; Charon recommended, not applied). |
| Tools/display `tars_tools.py` | Registry, mock robot, envelope checks; covered by tests. | Real serial untested; `get_status` returns placeholders; face is console-only (no SSD1306). |
| MCP `mcp/tars_mcp.py` | Smoke-tested: initialize, tools/list, tools/call OK. | No automated tests; never used with a real robot. |
| CAD `tars/cad/tars_mini.scad` | First parametric frame committed: hip/leg/foot/torso, derived from `tars.xml` (140 mm hip spacing, 228 mm hip height, 90x50x12 foot); parts watertight (`check_stl.py`). | **Not validated for assembly**: hip servo bays are all the same envelope (roll/swing/lift orientation unclear; swing bay needs ~43 mm Y), no hip roll/lift linkages, no mounts for PCA9685/ESP32/Pi/IMU/encoders/INA226, no wire routing beyond one cable notch, battery bay nominal only, fan/vent silhouettes only, mass/balance not closed. Printing now would waste filament. |
| Docs | PLAN, STATUS, BOM, README, CAD README, TESTING, memory updated. | WIRING stale (4-servo diagram, no hip roll/encoders/MPU/mux/INA226, "Pi 5" UART table, 10 A UBEC); no assembly or flashing guide. |

## 2. Order-and-build readiness

**Missing:** main switch, 10 A fuse + holder, 100 uF MCU cap, micro-USB
power/OTG cables, servo horns/extensions, LiPo low-voltage alarm, validated
walking-frame CAD with electronics/servo mounts.

**Conflicting / uncertain:**
- **Servo choice open.** MG996R qty 6 + DS3218 qty 2 = 8 servos for a 6-DoF
  robot; MG996R is per 4-pack. Best policies train at 2.0 Nm on swing+roll;
  BOM upgrades only hip roll to DS3218 (2.1 Nm), leaving swing at MG996R
  (1.08 Nm). Feasibility diagnosis: single-support hip roll needs ~1.13 Nm,
  MG996R is marginal.
- **6 A UBEC vs WIRING:** BOM says 6 A continuous / 10 A peak; WIRING requires
  "10 A minimum". Six MG996R stall at 8.4-15 A.
- **MPU6050** is EOL and commonly cloned; use MPU6500 or ICM-20948.
- **Encoder stack marked optional**, but the policies were trained with
  measured joints; real joint feedback is needed.
- **Pi Zero 2 W** is $67.99 on Amazon (4.5x MSRP); WIRING says USB-C power but
  the Zero 2 W is micro-USB.
- **U-bracket hole spacing** unverified against MG996R or DS3218.
- **Verified ASINs:** Pi Zero 2 W, ESP32-S3, MG996R, PCA9685, bearings/M3/
  F608ZZ/U-bracket, LiPo/safe bag, Mini560/UBEC/XT60/caps, mics/amp/speaker/
  MPU6050/OLED, PETG/TPU, Pinecil, multimeter.
- **Search links only (unverified):** DS3218, AS5600, TCA9548A, INA226, FSR,
  Pi 5, microSD, LiPo charger (no ASIN), silicone wire, heat-shrink.

**Verdict: not ready to build.** Order only the decision-independent core:
ESP32-S3 N16R8 `B0FPLVCTQD`, PCA9685 `B07RMTN4NZ`, 608ZZ `B07CVBSC9Y` (prefer
2RS), M3 + heat-set `B0G8JLX1HR` (+ ruthex `B08BCRZZS3`), F608ZZ `B0CZNCYRZP`,
3S 5200 LiPo `B0972RKJDS`, safe bag `B07KZQZBN2`, Mini560 `B0CWL8YMRZ`, XT60
`B0DPBP1N59`, 1000 uF `B0B63CCQ2N`, INMP441 `B0H1D77BN8`, MAX98357A
`B0DPJRLMDJ`, speaker `B01LN8ONG4`, OLED `B0D2RMQQHR`, PETG `B0HMRN8NV1`, TPU
`B0FMRJN1MN`, Pinecil `B096X6SG13`, multimeter `B0B57L9FNL`.
**Wait:** servos and U-brackets, MPU6050 vs MPU6500, AS5600 stack, FSR,
INA226, Pi 5, and don't order prints until the CAD is validated.

## 3. Assembly prerequisites (in order)

1. [PARTIAL] Parametric CAD exists (`tars/cad/tars_mini.scad`); **blocked on
   servo orientation/linkages, electronics mounts, wire routing, battery fit,
   mass/balance**. Render STLs with `render.sh` after changes.
2. [MISSING] Assembly guide: print orientation, inserts, axle/bearing stack,
   servo mounts, encoder magnets, wiring runs.
3. [PARTIAL] Servo bench calibration (WIRING covers swing/lift neutral only;
   roll and a calibration record missing).
4. [DONE - compile only] ESP32 toolchain; flashing procedure still missing.
5. [PARTIAL] Policy generation (`gen_policy_header.py` works; fix MLP
   normalization first).
6. [PARTIAL] Power tree (fuse/switch parts and bench-PSU steps missing).
7. [MISSING] First-boot bring-up: Pi image, UART, `TILT`, `ENC`, `STOP`,
   `POLICY` on blocks.

## 4. Ranked before first power-on

1. **Get realism-trained policies.** Walk robust + turn are training now;
   getup at 60% needs more steps/analysis. Gate each on a >=100-episode
   full-realism benchmark.
2. **Fix MLP normalization in `policy_runtime.h`/`gen_policy_header.py`** or
   deploy only linear policies; otherwise POLICY is not the sim policy.
3. Settle servo/bracket choice against 2 Nm swing+roll (MG996R 1.08 Nm is
   short; DS3218 or equivalent).
4. Complete the power tree: fuse, switch, 100 uF, servo rail meeting WIRING's
   10 A.
5. Validate CAD (servo mounts/linkages, electronics, routing, weight) before
   printing; then assembly guide and `tars_tools.layout_collisions()`.
6. Calibrate servo neutrals/limits and encoder zeros (`ENC_*` unset) before
   attaching legs.
7. Verify IMU axis signs and FALL STOP on the bench.
8. Gate on sim2real: benchmark with unmeasurable obs zeroed and full servo
   realism on.
9. Decide getup and the encoder stack.
