# TARS-mini status

Audit 2026-12-23 late evening (after CAD replay review). Hardware is not built.
All policy numbers below are full servo/world realism (`--torque 2.0
--speed-torque --deadband 1.5 --backlash 1.5 --armature 0.02 --latency-range
1 3`) and standard benchmark sensor noise unless stated. They were also trained
before `--hardware-obs` existed, so the policies still consume privileged
height/joint-velocity/root-velocity/contact channels that the firmware zeros;
`full_realism_gaps()` now flags that as a deployment gap until retrained with `--hardware-obs`.

**Correction to the earlier 16M getup result:** the "90% standing" number used
a test that accepted any pose with up > 0.9 and one foot touching. It counted
a robot propped upright on its torso bottom at z ~0.10 m (standing height is
0.209 m) as standing. Under a true-standing test (below) the 16M policy is
**0%**, and its 8 s replay ends propped at z ~0.10 m. That number is retracted
pending the true-standing retrain. The walk 10M policy is also not realistic:
it leans ~15 deg mean / 33 deg max and saturates 2 Nm swing/roll servos
60-70% of the time while planted feet slip at ~0.17 m/s. Walk v5 reward and
getup true-standing reward/criterion are implemented; retraining was started
on jj-desktop but interrupted when the host went down.

## 1. Component state

| Component | Verified | Unverified / missing / stale |
|---|---|---|
| Sim `sim/tars.xml`, `tars_sim.py` | `validate_physics.py` 11/11 (mass 1.64 kg, energy 0.22%, convergence 0.2 mm, determinism, CoM, penetration 0.24 mm). Surface DR (`--friction-range`, `--softness-range`) added and smoke-tested. | Box inertia; friction approximates backlash; sim swing range ±57° vs firmware ±166°. |
| Walking policy | **NEW BEST `ppo_walk_v11_fresh_t20` (2M, fresh from scratch, no gSDE, reward v11, `--hardware-obs --heading-obs`, full realism + surface DR + noise, 100 ep): 93% survive, +1.788 ± 0.420 m, speed 0.225 m/s, |pitch| 4.2°, |roll| 4.6°, |yaw| 12.1°, |lat| 0.218 m, straightness 0.763, over70 44%, slip 0.117 m/s, torque² 0.85; realism=full, surface_dr=yes.** This replaced the leaning/skating v5 lineage (`ppo_walk_robust_t20` 10M 26%; v5 14M 33%/+1.066 m/|pitch| 16°/slip 0.160; v6-v10 iterations either stood still, fell at ~1 s, or kept ~20-24° lean). The winning recipe was starting fresh (warm starts from the v5/v9 gaits stayed trapped in the leaning local optimum) with non-negative positive-floor gated clean-gait reward v11 and joint velocities retained in hardware obs. Remaining realism gap: contact slip 0.117 m/s (64% >5 cm/s) and 44% over-70% load; v12 fine-tune with stronger slip/torque costs reduced survival to 81% and did not fix slip (0.113). | Still slower/less efficient than ideal and feet skate too much; next tune slip/stance and servo margin without losing the 93% upright gait. Policy is deployment-observation compliant (`hardware_obs=True`, encoders for joint velocities, gyro heading). |
| Turn policy | `ppo_turn_real_t20` (full realism + noise): 2M 41.5 ± 11.8 deg / 98% survive; 4M 40.7 ± 12.9 deg / 92% survive, 100% direction consistency. | Plateau at ~41 deg of 90 deg target, **0% success** under full realism; more steps/reward v4 at 2 Nm stock range do not help. `ppo_turn_v4_t20` ideal-servo 72.8 deg is an artifact. Needs reward/strategy rework or chaining two ~41 deg pivots. |
| Getup / self-right | **Selected hybrid: `ppo_getup_fix24_t20.mlp.json`** = 24M fixed-reward PPO + deterministic `settle_rule` (when IMU up-estimate > 0.99, hold neutral actions 50 ticks so loaded splayed legs pull torso upright; repeated/retried), `hardware_obs=True height_sensor=True` (downward rangefinder; sim adds 2 mm height noise). 100-ep full realism + noise, **24 s**: **92% true standing** (final standing 89%, mean success 9.90 s, final z 0.201 m, reoriented/over-feet 100%, per quadrant 18/21, 29/31, 21/21, 24/27); **8 s**: **47% true standing** (final standing 50%, over-feet 92%). Old 16M/20M "90%" retracted: strict true-standing 0%. Empirical diagnosis: from an upright legs-splayed double-support state zero action raises to z=0.195 m/loads 8.4+8.3 N and latches true standing; the PPO base reaches up>.99 too late/high roll-rate in some episodes. Hybrid threshold/latch/rate/contact/feedback and stronger RL settle rewards could not push 8 s above ~50%; retries reach 92% by 24 s. True-standing criterion unchanged (up>0.95, |z-standing|<=0.03, both feet loaded total>=0.8 weight each>=0.1, low speed, hold 0.5 s). | **Strict 8 s requirement not met** (47% <85%); real-life consistent recovery needs ~10 s mean / up to ~24 s with retries. **Without height sensor even 60 s fails:** selected hybrid 0% true standing / 20% reoriented / max up 0.46 (20 ep, 60 s, `--no-height-sensor`); hardware-obs-trained alternative `ppo_getup_wide_t20` (height masked during training) 15% true standing / 40% over-feet / max up 0.78 after 60 s. Time cannot substitute for the missing height state. Requires height sensor, encoder joint velocities, hybrid FSM in firmware; 2 Nm swing+roll. |
| Trainers `train_policy.py`, `ppo_train.py` | PPO: checkpoint/resume with `.config.json` config guard, gSDE, arch flags, getup curriculum, surface DR; `evaluate()` forwards every env option, multi-episode eval, `--hardware-obs`, `--obs-features`, `--obs-feedback`, refusal outside full realism (`--allow-unrealistic` only for ablation). Legacy ARS warns that it has no realism/hardware-obs flags. | PPO is seed-sensitive; hyperparameter sweep partial. Walk v5/getup true-stand retrains still pending. |
| Benchmark `benchmark_policy.py`, `eval_report.py`, `turn_benchmark.py`, `getup_benchmark.py` | All standalone benchmarks reconstruct policy `env_options` (stored values authoritative, explicit CLI overrides win, legacy top-level fields merged, missing sensor noise defaults on), report realism gaps + surface DR, and forward full servo realism. Walk benchmark reports pitch/roll, height error, torque², slip and over-70% load. Getup benchmark reports true standing/final standing/z/height error over the full duration. `eval_report.py` replays the same env options and has bootstrap/Wilson CIs + Welch/Fisher. | Current stored policies honestly report a `hardware_obs=False` gap until retrained with `--hardware-obs`; 20-episode default still noisy (>=100 for decisions). |
| Servo realism | Speed-torque net-force clamp matches MG996R datasheet; deadband/backlash/armature/latency flags all validated. | Values (deadband 1.5°, backlash 1.5°, armature 0.02 kg·m², 20-60 ms) are estimates pending bench measurement. |
| Firmware POLICY `firmware/tars_gait/` | Compiles clean for ESP32-S3 (arduino-cli, esp32 core 4.0.0, 3 FQBNs, 11% flash / 7% RAM). Fall-stop hardened, 26/26 host checks. MLP runtime applies VecNormalize mean/std + clip; obs layout is task-aware (getup drops root velocity and contacts; walk full=24/roll=22/basic=20, getup roll/full=19/basic=17, optional `--heading-obs` adds yaw error + yaw rate = +2 channels; firmware integrates gyro Z since POLICY start and differentiates encoders for joint velocities); `check_policy_runtime.py` passes 14 Python/C++ forward/layout cases plus 10 exact hardware-obs layout cases (incl. height sensor); `gen_policy_header.py` warns if the policy was not trained with `--hardware-obs`. | `policy.h` absent (generated per policy); firmware zeros unmeasured channels (height, joint/root velocities, contacts), so old privileged policies still have a deployment observation gap. Flashing + all calibration need hardware. |
| Encoders | AS5600-over-TCA9548A code, backlash/stuck reporting, per-joint fallback. | Never run on hardware; `ENC_ZERO_DEG`/`ENC_SIGN`/`ENC_SCALE` unset; WIRING.md has no mux section. |
| IMU / fall stop | MPU6050 init, complementary filter, 30° FALL STOP, low-voltage/IMU-failure latch, INA226 monitor. | Never run on hardware; axis signs are placeholders; accepts WHO_AM_I 0x68/0x70/0x98 (MPU6500 yes, ICM-20948 no). |
| Brain `gemini_live.py` | REST text, Live file-stream and mock modes; 77/77 tests pass. | Verified only in mock; no real-key run. `--live` takes a 16 kHz wav, not a mic; no AEC, wake word or VAD. `requests`/`websockets`/`pyserial` absent from `.venv`. |
| Persona/dials | 11/11 dial tests pass. | Voice untuned (Live default Zephyr; Charon recommended, not applied). |
| Tools/display `tars_tools.py` | Registry, mock robot, envelope checks; covered by tests. | Real serial untested; `get_status` returns placeholders; face is console-only (no SSD1306). |
| MCP `mcp/tars_mcp.py` | Smoke-tested: initialize, tools/list, tools/call OK. | No automated tests; never used with a real robot. |
| CAD `tars/cad/tars_mini.scad` | First parametric frame committed: hip/leg/foot/torso, derived from `tars.xml` (140 mm hip spacing, 228 mm hip height, 90x50x12 foot); parts watertight (`check_stl.py`). **`sim/visualize_cad.py` replays trained policies on the CAD meshes** (MuJoCo EGL -> mp4); `--geometry sim` renders exact `tars.xml` box proportions, and getup replays now render the full episode duration instead of stopping at transient success. | **Not validated for assembly**: hip servo bays are all the same envelope (roll/swing/lift orientation unclear; swing bay needs ~43 mm Y), no hip roll/lift linkages, no mounts for PCA9685/ESP32/Pi/IMU/encoders/INA226, no wire routing beyond one cable notch, battery bay nominal only, fan/vent silhouettes only, mass/balance not closed. Printing now would waste filament. Also CAD/sim geometry differs (torso 140 mm wide vs 60 mm sim; flat 5 mm leg panel vs 60x50 box), so CAD replay is exact trained joint motion on approximate CAD geometry; use `--geometry sim` to see what physics actually runs. |
| Docs | PLAN, STATUS, BOM, README, CAD README, TESTING, memory updated. | WIRING stale (4-servo diagram, no hip roll/encoders/MPU/mux/INA226, "Pi 5" UART table, 10 A UBEC); no assembly or flashing guide. |

## 1b. Realism safeguards (2026-12-23 hardening)

- **Stored policy conditions are reproduced.** `policy_env_options()` reads
  `env_options` as source of truth, falls back to legacy top-level fields
  (e.g. old PPO `torque_nm=1.08`), preserves explicit stored nulls, converts
  tuple options, applies explicit non-None CLI overrides, and keeps the legacy
  `getup -> roll` / `walk|turn -> full` observation fallback. Used by
  `benchmark_policy.py`, `getup_benchmark.py`, `turn_benchmark.py`,
  `eval_report.py`, `self_right.py`, `visualize_cad.py`, `web_view.py` and
  `tars_sim.run_policy()`.
- **No silent easier-world eval.** Benchmarks/eval/replay do not default to
  ideal servos/no latency/no noise. Unrecorded sensor noise defaults **on** in
  benchmarks/eval/replay; every path exposes `realism_gaps` (servo envelope +
  hardware-obs privilege) and `surface_dr` (when trained with it). Explicit
  override omissions are reported as gaps, not hidden.
- **Training gate.** `ppo_train.py` refuses to start when
  `full_realism_gaps()` is nonempty unless `--allow-unrealistic` is passed.
  Full realism now includes `--torque 2.0 --speed-torque --deadband 1.5
  --backlash 1.5 --armature 0.02 --latency-range 1 3 --sensor-noise
  --hardware-obs`. Checkpoints record task/seconds/env_options; `--resume`
  refuses config changes unless `--allow-config-change`. Surface DR flags are
  preserved in exports; post-training eval uses the same env options.
- **Regression checks.** `tars/sim/validate_eval.py` 24/24 pins legacy merge,
  override precedence/null isolation, stored-vs-override gap reporting,
  benchmark/eval episode parity, deterministic replay, true-standing latching,
  heading observation layout and v6 reward. `validate_physics.py` 11/11;
  `check_policy_runtime.py` passes 14 Python/C++ policy cases (with/without
  heading) + 10 simulator hardware-obs layout cases (incl. height sensor);
  fall-stop host test 26/26.
- **Known gap:** all policies in `policies/` predate `--hardware-obs` and are
  flagged for privileged observations; retrain/evaluate deployment policies
  with `--hardware-obs` (or record the gap explicitly when doing ablations).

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
5. [PARTIAL] Policy generation (`gen_policy_header.py` works; MLP
   normalization and heading layout fixed and host-verified; still needs
   target ESP32 verification).
6. [PARTIAL] Power tree (fuse/switch parts and bench-PSU steps missing).
7. [MISSING] First-boot bring-up: Pi image, UART, `TILT`, `ENC`, `STOP`,
   `POLICY` on blocks.

## 4. Ranked before first power-on

1. **Walking is deployment-compliant at 93% survival** (`ppo_walk_v11_fresh_t20`,
   full realism/DR/noise, hardware+heading obs) with upright 4.2° pitch;
   remaining work is slip (0.117 m/s) and 44% over-70% load, plus validate on
   target hardware. **Getup hybrid** (`ppo_getup_fix24_t20`) reaches 92% true
   standing within 24 s (mean 9.9 s) / 47% within 8 s using a neutral-settle
   FSM and a downward height sensor; strict 8 s target remains unmet. Add the
   rangefinder + `TARS_HEIGHT_SENSOR` calibration and validate the settle FSM
   on hardware; if 8 s is mandatory, the base PPO must be improved to reach
   calm upright earlier (not achievable with the current checkpoint/rule).
2. **MLP normalization + obs layout are fixed and host-verified** in
   `policy_runtime.h`/`gen_policy_header.py` (`check_policy_runtime.py`:
   VecNormalize mean/std clip parity, 10 policy cases + hardware-obs layout).
   Remaining: verify on the target ESP32 after flashing.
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
