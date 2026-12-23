# TARS-mini status

Audit at HEAD `66afb0d` (2026-12-23). No training was run; two PPO trainings
were active on the machines. Hardware is not built.

## 1. Component state

| Component | Verified | Unverified / missing / stale |
|---|---|---|
| Sim `sim/tars.xml`, `tars_sim.py` | `validate_physics.py` 11/11 today (mass 1.64 kg, energy 0.22%, convergence 0.2 mm, 1.08 Nm torque, determinism, CoM, penetration 0.24 mm). | Box inertia; friction approximates backlash; sim swing range ±57° vs firmware ±166°. |
| Trainers `train_policy.py`, `ppo_train.py` | Checkpoint/resume round-trip verified (`c4a992a`); committed best walker `ppo_v2_t20`: 60% survive, 2.233 m, 0.329 m/s. | Untracked `ppo_gsde128_t20` (3.788 m eval) is undocumented; PPO is seed-sensitive; sweep partial. |
| Benchmark `benchmark_policy.py`, `eval_report.py` | Replayed `ppo_v2_t20` today: 3.122 m survived; 10-ep benchmark 60%, 2.395 m (matches docs); bootstrap/Wilson CIs. | 20-episode default is still noisy; no regression test pins results. |
| Servo realism + DR | speed-torque/deadband/backlash/armature and latency/noise/torque/jitter flags exist; physics checks cover the servo models. | Shipped policies trained with them **off**: `ppo_v2_t20` scored 0/10 surviving with realism on (`--speed-torque --deadband 2 --backlash 2 --armature 0.02`) vs 6/10 off; values are untuned guesses. |
| Getup / self-right | `getup` task, `getup_benchmark.py`, `self_right.py` implemented. | Never trained: no getup policy, the robot cannot get up. |
| Firmware POLICY `firmware/tars_gait/` | Policy runtime host-compiled with a generated `ppo_v2_t20` header (g++ OK); linear/binned/MLP runner; FALL STOP. **Compiles clean for ESP32-S3** with arduino-cli + esp32 core 4.0.0 (3 FQBNs incl. N16R8 and the encoder/INA226 paths; 11% flash, 7% RAM). | `policy.h` absent; **MLP path ignores `obs_mean`/`obs_std`** (linear normalizes), so PPO runs differently than in sim; contact/root-velocity/height channels are zeros. Flashing and all servo/IMU calibration need hardware. |
| Encoders | AS5600-over-TCA9548A code, backlash/stuck reporting, per-joint fallback. | Never run on hardware; `ENC_ZERO_DEG`/`ENC_SIGN`/`ENC_SCALE` are 0/1; WIRING.md has no mux section. |
| IMU / fall stop | MPU6050 init, complementary filter, 30° FALL STOP. | Never run on hardware; axis signs are placeholders; accepts WHO_AM_I 0x68/0x70/0x98 (MPU6500 yes, ICM-20948 no). |
| Brain `gemini_live.py` | REST text, Live file-stream and mock modes implemented. | Verified only in mock; no real-key run recorded. `--live` takes a 16 kHz wav, not a mic; no AEC, wake word or VAD. `requests`/`websockets`/`pyserial` absent from `.venv`. |
| Persona/dials | 11/11 brain unit tests pass today. | Voice untuned (Live default Zephyr; Charon recommended, not applied). |
| Tools/display `tars_tools.py` | Registry, mock robot, envelope checks; covered by tests. | Real serial untested; `get_status` returns placeholders; face is console-only (no SSD1306). |
| MCP `mcp/tars_mcp.py` | Smoke-tested today: initialize, tools/list, tools/call OK. | No automated tests; never used with a real robot. |
| Docs | PLAN, README, BOM, WIRING exist. | WIRING stale (4-servo diagram, no hip roll/encoders/MPU/mux/INA226, "Pi 5" UART table, 10 A UBEC); no assembly or flashing guide; **no CAD/STLs for the walking frame (0 files)**, PLAN's CAD freeze unchecked. |

## 2. Order-and-build readiness

**Missing:** main switch, 10 A fuse + holder, 100 uF MCU cap, micro-USB
power/OTG cables, servo horns/extensions, LiPo low-voltage alarm, walking-frame
CAD (the linked Printables TARS is a static model).

**Conflicting / uncertain:**
- **Servo choice open.** MG996R qty 6 + DS3218 qty 2 = 8 servos for a 6-DoF
  robot; MG996R is per 4-pack, so 6 needs two packs. `ppo_v2_t20` was trained at
  **2.0 Nm on swing and roll**, but the BOM upgrades only hip roll to DS3218
  (2.1 Nm), leaving swing at MG996R (1.08 Nm).
- **6 A UBEC vs WIRING:** BOM says 6 A continuous / 10 A peak; WIRING requires
  "10 A minimum". Six MG996R stall at 8.4-15 A.
- **MPU6050** is EOL and commonly cloned; no replacement chosen.
- **Encoder stack marked optional**, but sim finds no ARS survivor without joint
  feedback and the best policies were trained with measured joints.
- **Pi Zero 2 W** is $67.99 on Amazon (4.5x MSRP); WIRING says USB-C power but
  the Zero 2 W is micro-USB.
- **U-bracket hole spacing** unverified against MG996R or DS3218.
- **Verified ASINs:** Pi Zero 2 W, ESP32-S3, MG996R, PCA9685, bearings/M3/
  F608ZZ/U-bracket, LiPo/safe bag, Mini560/UBEC/XT60/caps, mics/amp/speaker/
  MPU6050/OLED, PETG/TPU, Pinecil, multimeter.
- **Search links only (unverified):** DS3218, AS5600, TCA9548A, INA226, FSR,
  Pi 5, microSD, LiPo charger (no ASIN), silicone wire, heat-shrink.

**Verdict: partially ready.** Order the decision-independent core today:
ESP32-S3 N16R8 `B0FPLVCTQD`, PCA9685 `B07RMTN4NZ`, 608ZZ `B07CVBSC9Y` (prefer
2RS), M3 + heat-set `B0G8JLX1HR` (+ ruthex `B08BCRZZS3`), F608ZZ `B0CZNCYRZP`,
3S 5200 LiPo `B0972RKJDS`, safe bag `B07KZQZBN2`, Mini560 `B0CWL8YMRZ`, XT60
`B0DPBP1N59`, 1000 uF `B0B63CCQ2N`, INMP441 `B0H1D77BN8`, MAX98357A
`B0DPJRLMDJ`, speaker `B01LN8ONG4`, OLED `B0D2RMQQHR`, PETG `B0HMRN8NV1`, TPU
`B0FMRJN1MN`, Pinecil `B096X6SG13`, multimeter `B0B57L9FNL`. Pi Zero 2 W only
at MSRP (the charger and fuse/switch need a listing first).
**Wait:** servos and U-brackets (torque decision), MPU6050 vs MPU6500, AS5600
stack, FSR/INA226, Pi 5.

## 3. Assembly prerequisites (in order)

1. [MISSING] Walking-frame CAD/STLs; freeze dimensions from `tars.xml`.
2. [MISSING] Assembly guide: print orientation, inserts, axle/bearing stack, servo mounts, encoder magnets.
3. [PARTIAL] Servo bench calibration (WIRING covers swing/lift neutral only; roll and a calibration record missing).
4. [DONE - compile only] ESP32 toolchain: arduino-cli (nix) + esp32 core 4.0.0 + Adafruit PWM library, project-local `.arduino/`; sketch compiles. Flashing procedure still missing.
5. [PARTIAL] Policy generation (`gen_policy_header.py` works; fix MLP normalization first).
6. [PARTIAL] Power tree (diagram exists; fuse/switch parts and bench-PSU steps missing).
7. [MISSING] First-boot bring-up: Pi image, UART (shared with USB), `TILT`, `ENC`, `STOP`, `POLICY` on blocks.

## 4. Ranked before first power-on

1. Fix MLP normalization in `policy_runtime.h`/`gen_policy_header.py` or deploy only linear policies; otherwise POLICY is not the sim policy.
2. Settle servo/bracket choice against the policy's torque assumption (2 Nm swing+roll for `ppo_v2_t20`).
3. Complete the power tree: fuse, switch, 100 uF, servo rail meeting WIRING's 10 A.
4. Compile and flash the firmware once with the real ESP32 toolchain.
5. Freeze CAD, write assembly instructions, re-check `tars_tools.layout_collisions()`.
6. Calibrate servo neutrals/limits and encoder zeros (`ENC_*` unset) before attaching legs.
7. Verify IMU axis signs and FALL STOP.
8. Gate on sim2real: benchmark with unmeasurable obs zeroed and servo realism on (today: 0/10 survival).
9. Decide getup (no policy; pick it up by hand) and the encoder stack.