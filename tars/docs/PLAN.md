# TARS-mini project plan

A walking, talking mini TARS: 3D-printed monolith on two servo-driven leg
panels, a deterministic gait MCU, and a Gemini brain with ambient listening.

## Goals

1. A robot that walks across a desk without falling (the hard part).
2. A voice that talks in TARS's dry register, keeping a robotic edge.
3. Ambient listening: wake word plus "eavesdrop and decide to chime in",
   without keeping a paid Live session open.
4. Reproducible build: `nix develop` gives you everything.

## Architecture

| Layer | Runs on | Responsibility |
|---|---|---|
| Gait | ESP32-S3 | 50 Hz servo loop, safety limits, IMU |
| Brain | Pi 5 / Rubik Pi 3 | ASR, relevance gate, Gemini, face, TTS |
| Cloud | Gemini API | Live voice, interjection judgement |
| Simulation | laptop / dev shell | MuJoCo gait tuning + RL training |

Split rule: **everything time-critical stays on the MCU**; everything that
can tolerate 300 ms of latency goes on the SBC.

## Phases

### Phase 0 - Sim and paper design (1 week, $0)
- [x] MuJoCo model of the 4-joint TARS mechanism (`tars/sim/tars.xml`)
- [x] Scripted gait baseline + RL env skeleton (`tars/sim/tars_sim.py`)
- [ ] Tune gait parameters in sim until it walks 10 steps without falling
- [ ] Freeze the frame CAD dimensions from the sim

Exit check: `python tars/sim/tars_sim.py --duration 10` survives.

### Phase 1 - One leg on the bench (1-2 weeks, ~$60)
- [ ] Print the frame, buy the buy-first list (see BOM)
- [ ] ESP32 + PCA9685 + 2 servos, run `POSE`/`LIFT` commands
- [ ] Calibrate servo neutral and limits
- [ ] Measure real torque vs the sim's assumptions

Exit check: a single leg lifts, swings and holds under its own weight.

### Phase 2 - Walk (2-4 weeks, ~$120)
- [ ] Both legs mounted, IMU feedback
- [ ] Port the scripted gait from Python to the `.ino`
- [ ] Fall-safe: STOP on tilt > 30 degrees
- [x] Train an ARS policy in sim (`train_policy.py`)
  - Standard evaluation is `benchmark_policy.py` (20 episodes, randomized
    initial states + sensor noise, 8 s); single-episode evals are misleading
    (seed 1 below). Baseline `forward_ars16_basic`: 45% survive, +0.609
    (+-0.147) m, 0.099 m/s.
  - Optimistic model + hip roll: 7.6 m in 8 s (0.95 m/s), 100% survival
    under initial-state randomization.
  - Realistic model (1.64 kg, 1.08 Nm, 50 Hz, slew + latency): 0.79 m at
    0.10 m/s in the clean environment.
  - Variations with no surviving gait in a single ARS run: rocker feet
    (r=0.08, r=0.03), roll observations, and contact observations +
    double-support reward. ARS is noisy, so treat single runs as weak
    evidence.
  - Retests after the trainer fixes, scored with the benchmark (all were
    previously concluded negative):
    - **2.0 Nm torque helps** - the old "more torque doesn't help" is
      overturned: eval 1.46 m / 0.18 m/s survived; benchmark 25% survive,
      +0.619 (+-0.495) m, 0.131 m/s; deterministic replay 0.887 m / 0.179 m/s
      (falls at 4.96 s). But the policy is tuned to the model it trained on:
      on the stock 1.08 Nm model it walks only 0.141 m.
    - 1.25 kg mass: eval 0.88 m / 0.11 m/s; benchmark 25%, +0.240 (+-0.251)
      m. No speed gain, but steps above 70% servo load fall 82% -> 61%.
    - 4-bin phase-indexed policy (`--policy-bins 4`): no survivor - the
      earlier negative stands.
    - Reward v2 with warm start: eval 0.94 m / 0.12 m/s; benchmark 10%,
      +0.230 (+-0.236) m - on par on eval, worse on the benchmark.
    - Basic obs, seed 1: best-looking eval (1.71 m / 0.21 m/s), but benchmark
      only 25%, +0.462 (+-0.254) m - worse than the original survivor; a
      lucky eval episode, not a better policy.
    - 2.0 Nm with no joint feedback: no survivor - encoders are still needed
      even with stronger servos.
    - Roll-only 2 Nm (two runs): no survivor - the torque gain comes from the
      swing actuators, not hip roll.
  - Self-righting: new `getup` task (random fallen poses in all four
    attitudes, potential-based upright + height reward with power/jerk
    penalties, success = up-axis > 0.9 for 5 steps, hardware-realistic IMU +
    joint observations with no contacts or root velocity). Tools:
    `getup_benchmark.py` (success rate, median time, per-quadrant) and
    `self_right.py` (getup -> walk handover). Implemented, NOT yet trained.
  - Getup feasibility re-diagnosis (2026-12-23): up > 0.9 was unreachable in
    the old setup (max observed ~0.5), and a do-nothing policy already scored
    1/50 - the reported "2% success" was the do-nothing baseline, not
    self-righting. At 1.08 Nm one leg makes 10.5 N vertical vs 16.1 N weight
    (2 Nm: 19.4 N, 1.2x). The old reward's 25/episode alive bonus plus 20-30
    of action penalties dwarfed the ~2.5 reachable up-potential, so lying
    still was optimal; the up term also has zero first-order gradient for
    the swing servo's rotation in back/front poses. Side->back tipping needs
    0.71 Nm of the 2.16 available. Rework: staged 0.5/0.7/0.9 success metric,
    potential-based reward (up + COM height + foot load, alive 1e-3/step),
    and the wide +/-166 deg joint for getup.
  - Diagnosed cause of fragility: the surviving gait runs above 70% servo
    load 72% of the time and peaks at 100% - no torque margin.
  - Sensor noise (IMU bias drift + white noise): the clean policy is fragile
    under it (baseline survives 45% of benchmark episodes), and noise-trained
    ARS converges to standing still. No robustness margin to trade.
  - PPO (stable-baselines3) with the fixed setup (per-env seeds,
    VecNormalize, 1M steps, 4 envs): ppo_v2 (seed 0) survives training eval
    at 2.575 m, 92% of steps above 70% servo load; benchmark 30% survive,
    +1.800 (+-0.710) m, 0.314 m/s - ~3x the best ARS distance (+2.502
    (+-0.434) m without sensor noise). Survival is the weak point.
  - PPO seed variance is heavy at 1.08 Nm: seed 1 gives only 25% survive,
    +1.180 (+-0.570) m, 0.264 m/s (deterministic eval fell after 0.654 m).
    Seed 0's ppo_v2 was an outlier-good draw - do not trust a single seed
    with these hyperparameters.
  - **PPO at 2.0 Nm (`ppo_v2_t20`) is the best walker so far:** eval 3.137 m
    survived; benchmark 60% survive, +2.233 (+-0.659) m, 0.329 m/s, and only
    28% of steps above 70% servo load (vs 82-92% at 1.08 Nm). Carry it
    forward; encoders are still required (2 Nm with no joint feedback found
    no ARS survivor).
  - Checkpoint/resume: PPO `--checkpoint-every`/`--resume` (model +
    VecNormalize; obs_rms verified to survive resume) and ARS
    `--ckpt-every`/`--resume` (A, mean/std, best policy, RNG state).
    Defaults keep the old behavior.
  - PPO export bug, fixed: the MLP export dropped the VecNormalize
    observation statistics, so replayed policies behaved nothing like
    training (0.094 m before the fix). The export now embeds obs mean/std
    and playback applies them, verified against stable-baselines3's own
    predict to 1e-6. **PPO policies must be replayed/benchmarked with
    normalization.**
  - Joint feedback matters: with measured joint states, basic-obs ARS finds a
    survivor (ars16: 0.84 m, 0.10 m/s, 100%); pretending there are no encoders
    (commanded-only observations) finds none (ars17). Supports the ~$20-25
    AS5600 + INA226 feedback option in the BOM.
  - Documented state of the art for this morphology is ~0.1 m/s; PPO now
    reaches ~0.33 m/s, but survival is still the weak point (60% at best).

Exit check: 10 consecutive steps on carpet without falling.

### Phase 2b - Hip roll (A, adopted)
- [x] Second hinge per leg (abduction, axis x) + 2 servos on PCA9685 ch 4/5
- [x] Sim model with roll joints; retrain the policy
- [ ] Re-tune the walking gait with the wider stance
- [ ] Assemble and calibrate the hip servos on the bench

Why: the 4-DoF mechanism is underactuated for balance - the learned policy can
lunge but not stay up. Abduction adds the lateral DoF that side-stepping,
stance control and self-righting all need. Weight and power numbers are in
`BOM.md`; it is the enabling upgrade, not a luxury.

### Phase 3 - Brain (2-3 weeks, ~$150)
- [ ] Pi Zero 2 W (default; Pi 5 only for local AI) + mic + amp + speaker
- [ ] Gemini text mode, then Live mode
- [ ] Tool layer: `walk`, `stop`, `set_pose`, `set_lift`, `set_face`, `get_status`
- [ ] MCP server so other clients can drive the robot
- [x] TARS persona + humor/honesty/discretion dials (`brain/personality.py`)
  - Dials (0-100, defaults 75/100/50) render into the Gemini system prompt;
    `set_personality` tool + CLI. Prompt rewritten to ban AI-assistant
    boilerplate and keep the deadpan TARS voice. 11 unit tests pass.
  - Voice: no `speech_config` is set, so the Live API default (Zephyr,
    bright) is used. From the verified 30-voice catalog, Charon (lowest, most
    even) is the recommended TARS-like voice - not yet applied.
- [ ] Face display (text/braille, eye slots)
- [ ] Voice DSP chain (see PLAN notes below)

Exit check: "hey TARS, what do you think of this plan?" gets a spoken reply
in under 2 s.

### Phase 4 - Ambient listening (2 weeks, $0 extra)
- [ ] Wake word (openWakeWord / esp-sr)
- [ ] VAD-gated local transcript, rolling 3 minutes
- [ ] Relevance gate (`ambient_gate.py`) with cooldown
- [ ] Auto-close Live session after 20 s of silence

Exit check: it chimes in once during a 10-minute conversation and stays
quiet otherwise.

### Phase 5 - Polish
- [ ] TPU feet, panel paint and braille decals
- [ ] Arms/gripper (optional deluxe)
- [x] Battery runtime measurement and power tuning (sim)
  - Battery-only mass override: ppo_v2 at 343 g = 0.261 m/s / 45% survive;
    250 g = 0.241 / 45%; 185 g = 0.179 / 35% (out of distribution - trained
    at 1.64 kg). Lighter is not faster with the current policy.
  - Runtime (sim power telemetry, 21-35 W total): 5200 mAh ~1.6 h; 3300
    ~1.0 h; 2200 ~0.7 h. Charge: 5200 ~1.4 h on the 50 W charger; smaller
    packs ~1.1 h at 1C. The 5200 keeps the policy in its trained regime for
    +$15.

## Cost and time

| Item | Estimate |
|---|---|
| Hardware (Tier 2 BOM) | $350-500 |
| Tools | +$80 |
| Total time | 8-12 weeks at hobby pace |

## Risks

| Risk | Mitigation |
|---|---|
| Gait tuning eats weeks | RL in sim + domain randomization; keep the scripted gait as fallback |
| Servos strip under load | MG996R minimum; forcerange limits in sim; buy spares |
| Battery brownouts | Separate servo rail, bulk caps, fuse |
| Gemini API changes | Isolate in `gemini_live.py`, keep a mock mode |
| It looks right but can't walk | The hidden lift DoF is mandatory; validate joints before aesthetics |
| Microphone hears TARS itself | AEC before streaming; mic and speaker on different panels |

## Design decisions (and why)

- **MCU owns the gait.** Linux jitter + Wi-Fi + LLM spikes = falls.
- **Duty-cycle the brain.** A Pi 5 has no phone-like sleep and idles at
  ~2.7 W; power-gate it behind a MOSFET and keep the wake word on the ESP32
  for ~100 h standby instead of ~9 h. Detach idle servos (done in firmware).
- **Ankles: passive first.** A rubber-hemisphere / TPU-flexure ankle costs ~$1-30 and 12-30 g and adds passive roll compliance; a powered pitch ankle needs MG996R-class torque (a micro servo cannot carry the body moment) and 60 g at the foot adds ~45% swing inertia. Adopt a powered ankle only if sim shows it beats the passive one across terrain seeds.
- **Cloud AI first.** Gemini beats a local 1.5B model on quality, so all
  heavy inference stays off the robot.
- **Pi Zero 2 W is the default brain.** It streams Gemini, runs wake
  word/VAD and drives the display at ~0.5-1.5 W. A Pi 5 is only worth it for
  local ASR/gate models or a heavy UI.
- **Train on the realistic model.** 1.64 kg total mass (BOM-derived), MG996R
  torque (1.08 Nm at the hip), 50 Hz control matching the firmware, servo
  slew limits (240 deg/s swing, 40 mm/s lift) and 20 ms control latency,
  stiffer rack-and-pinion lift, joint friction and torsional foot contacts.
  Remaining approximations: box-lumped inertia, friction instead of true
  backlash, no actuator deadband.
- **Print structural parts in PETG, feet in TPU.** PLA joints creep and snap.
- **Search links in the BOM, not ASINs.** Product IDs rot; searches survive.
- **Mock modes everywhere.** You can develop the whole stack with no API key.

## 2026-12-23 - audit round (results critically re-checked)

**The 0.458 m/s walker was an actuator artifact.** The 95%-survival gSDE policy
peaks at 4-5 rad/s joint speed against the MG996R's 5.9 rad/s no-load speed,
and the default model has no speed-torque envelope. With `speed_torque=True`
it falls immediately and settles at ~0.12 m/s - the same ~0.10 m/s documented
for comparable TARS builds. It is genuine alternating walking (stance foot
moves 13% of the torso speed, no belly contact, strict fall test identical),
but a 10%-flight-phase hop, and it needs friction >= nominal.

**Servo realism, replayed** - RETRACTED. The first speed-torque implementation
double-counted the `kv` damping (effective no-load speed ~0.49 rad/s instead
of 5.9, braking torque where there should be drive), so those numbers were
invalid. The model is fixed (`b9ed919`) and now matches the MG996R datasheet
exactly. Corrected re-measurements (20 episodes, 2 Nm, deadband/backlash 1.5
deg + speed-torque): `ppo_v2_t20` 0% / 0.502 m; `ppo_gsde128_t20` 45% / 1.755
m / 0.31 m/s. The realistic-servo task is hard, not impossible.

**Surfaces** (TPU 95A; stock effective mu = 1.2 is optimistic vs every real
surface): ppo_v2_t20 survives 60% on hardwood, 50% carpet, 40% concrete, 25%
plastic/tile, 5% glass; the ARS survivor stays upright on low mu but barely
moves. It genuinely walks only on high-friction, fairly hard surfaces.
Training should randomize mu ~0.3-1.0, contact compliance, noise, and torque
0.8-2.0.

**Foot material**: composite foot (PETG core + 2-3 mm pad) - anti-slip rubber
pad (85% avg survival) or TPU 85A (75%, best on glass) beat TPU 95A (60%,
best on carpet). EVA/felt/bare PETG are out.

**Thermal**: ~4.5 W inside the torso at walking load (~10.5 W worst). The 6 V
UBEC hotspot runs 60-100 K above ambient sealed; the LiPo must stay <45 C.
Must: chimney vents + UBEC heatsink. Should: 30-40 mm 5 V fan, Pi heatsink,
servo/torso TPU isolation.

**Fragility of the best 2 Nm policy**: +20 ms latency -> 10% survival (+40 ms
-> 0%); 2x sensor noise -> 10%; 1.5 Nm torque -> 15%; 2x start jitter -> 15%;
friction 0.6x -> distance -43%. Randomize latency (20-60 ms), noise (2-4x) and
torque (1.5-2.0) first - they are guaranteed on hardware.

**Evaluation protocol**: 20 episodes cannot resolve survival (16% power).
Use >=100 episodes for distance, ~173/arm for 45% vs 60% survival, >=3 training
seeds for ranking, and `eval_report.py` (bootstrap CI + Welch/Fisher).

**Architecture research**: run gSDE, 128x128 MLP, phase harmonics first; skip
LSTM. **DR research**: warm-started linear curriculum (0->full over ~40%),
first run randomizes latency+noise+torque only.

**Battery**: 5200 mAh ~1.6 h walking / ~1.4 h charge; 2200 mAh ~0.7 h. A lighter
pack does NOT speed up the trained policy (185 g battery: 0.179 vs 0.261 m/s).

**Evaluation battery** (100 episodes, nominal servo): `ppo_dr_t20` is the best
walker - 63% survive, +2.502 ± 0.702 m, 0.368 m/s (vs 48% / 1.961 m baseline,
Welch p=2e-6). Getup PPO: 2% success (no self-righting). Turn policy: +82.6 deg
yaw then falls (0% survive in 10 episodes). The realism-on rows of that battery
were measured on the buggy speed-torque model and are superseded by the fixed
re-measurements above.

**Features**: getup ARS failed (2% success, 1/50); PPO getup retrained. Turn
task trains a differential gait (no yaw DoF exists). Fall stop: 6 real bugs
fixed (no latch, no hysteresis, servos stayed powered, dead-IMU blind walk, no
low-voltage cutoff, queries re-engaging servos) - 26/26 host checks pass, IMU
signs still need bench calibration. No push recovery: a 3 N s shove -> 0%
survival, and after a fall the robot just lies there (getup is the multiplier).

**Retract**: ppo_real_t20's "0.21 m" eval ran on the wrong model (fixed in
bc9d1a3); it fails on both models (0% survive, 0.21-0.24 m), so it is simply
not a walker. The eval path now forwards every env option, seeded and
randomized like training.

## 2026-12-23 - full-realism benchmark fix, getup breakthrough, turn artifact

- **Benchmarks dropped realism flags.** `turn_benchmark.py`,
  `getup_benchmark.py` and `benchmark_policy.py` did not forward all
  `TarsEnv` options, so evaluations silently ran on the ideal servo model.
  All three now forward `--speed-torque --deadband --backlash --armature
  --latency-range` (and the ppo_train eval path forwards `--friction-range
  --softness-range` too).
- **Surface DR implemented** in `tars_sim.py`/`ppo_train.py`
  (`--friction-range 0.4 1.0 --softness-range 0.02 0.05`); resamples geom
  friction/solref on floor+feet at reset. Smoke-tested (mu 0.78, tau 0.028).
- **Getup v2 wide-joint (2M, full realism) works**: 50-episode benchmark:
  stage 0.5 reoriented 100%, stage 0.7 over_feet 82%, stage 0.9 standing
  60% (30/50; max up 0.94, 2.89 s mean). First successful self-righting in
  sim, only after wide +/-166 deg joints made standing reachable. The
  0.622 inline single-episode eval understated it.
- **Turn v4 t20 2M is an ideal-servo artifact**: no-realism benchmark gave
  72.8 +/- 6.4 deg, 96% survive, 68% <90 deg success, 100% consistency;
  under full realism (`--speed-torque --deadband 1.5 --backlash 1.5
  --armature 0.02 --latency-range 1 3`) it collapses to -6.8 +/- 35.9 deg,
  20% survive, 0% success. The continuation resume command omitted the
  realism flags. Retraining turn under realism now.
- **`ppo_real_ft2` walker has unmodeled latency/armature fragility.** Its
  stored training config is speed-torque + deadband 1.5 + backlash 1.5 only
  (no armature, no latency). 20-episode replay: trained config 90% survive,
  +3.184 m, 0.411 m/s; +armature 0.02 -> 0% survive; +latency 1-3 steps ->
  30%; +both -> 0%. A robust walker needs both in training. Training
  `ppo_walk_robust_t20` (full realism + friction 0.4-1.0 + softness
  0.02-0.05 + sensor noise, gSDE 128x2, 2.5M steps) now.
- **CAD frame** first pass committed (`tars/cad/tars_mini.scad` + STL
  generator): hip/leg/foot/torso, parameterized from `tars.xml`; big open
  items are servo orientation, hip roll/lift linkages, real battery fit,
  mass/balance closure. STLs are gitignored (`tars/cad/stl/`).

## 2026-12-23 - full-realism retrains: current results and getup mechanism

- **Walk `ppo_walk_robust_t20`** (gSDE 128x2, 2 Nm, full realism + friction
  0.4-1.0 + softness 0.02-0.05 + sensor noise):
  - 2.5M: 38% survive / +1.135 m (100 ep, full DR+noise); 36% / +1.320 m
    nominal (50 ep).
  - 5M: 39% survive / +1.146 m (100 ep, full DR+noise); 48% / +1.427 m
    nominal (50 ep). Still far from 85%; training continued to 10M.
- **Getup `ppo_getup_wide_t20`** (2 Nm, wide ±166 deg swing, full realism,
  trained with sensor noise from 2M on):
  - 4M: 56% standing (50 ep, noise, 8 s).
  - 6M: 80% on 50 ep but **67% on 100 ep**; 8M: 72% on 100 ep (92% over
    feet, 100% reoriented). 50-ep numbers overstate: use >=100 eps.
  - Benchmark default duration is 5 s while training episodes are 8 s;
    pass `--duration 8` or 20% of recoveries are cut off (6M: 60% at 5 s vs
    80% at 8 s).
  - At stock 1.08 Nm torque, 20-ep standing falls to 35%, uneven across
    quadrants (P+R- 0/8) - 2 Nm swing+roll is needed.
  - **Mechanism**: not a squat. It drives opposite large swing angles (one
    leg ~+60..+110 deg, the other ~-35..-150 deg) with hip roll pinned at
    the outward stops (~±25 deg), uses the legs as floor-lever outriggers
    and the torso as pivot to roll upright from any attitude, then plants
    the feet and swings the legs back under. Lift joints barely move (a few
    mm of ±25 mm). Needs the wide swing range and a torso narrower than the
    legs (sim torso 60 mm wide, hips ±70 mm) or the swing path is blocked.
- **Turn `ppo_turn_real_t20`** (2M + 2M continuation, full realism + noise):
  2M 41.5 ± 11.8 deg / 98% survive; 4M 40.7 ± 12.9 deg / 92% survive, 100%
  direction consistency, 0% within ±15 deg of 90 deg. Plateau at ~41 deg:
  more steps at v4/2 Nm/stock range won't reach 90 deg.
- Continuing: walk -> 10M (bastion), getup -> 12M (jj-desktop).

## 2026-12-23 evening - getup 16M crosses 85%, walk regression, CAD replay

- **Getup `ppo_getup_wide_t20` 16M = 90% standing** (100 episodes, 8 s,
  full realism + noise): reoriented 100%, over feet 98%, standing 90%,
  mean time 3.55 s. Trajectory 6M 67% -> 8M 72% -> 12M 86% -> 16M 90%.
  This clears the >85% getup target; keep 12M copy as fallback.
- **Walk `ppo_walk_robust_t20` 10M regressed**: 100 ep full DR + realism +
  noise = 26% survive / +1.035 m vs 5M 39% / +1.146 m. Drift: |lat|
  0.237 m, |yaw| 28.8 deg, straightness 0.719, speed 0.226 m/s. Longer
  continuation is not monotonically improving robustness.
- **Straightness continuation** seeded from walk 10M with
  `--straight-weight 1.0` to 14M (quadratic lateral/yaw penalty added in
  `c59a5ee`); benchmark queued at completion.
- **CAD animation (`tars/sim/visualize_cad.py`)**: replay any exported
  policy JSON in the exact training dynamics (`TarsEnv`), copy qpos into a
  visual-only MuJoCo model with the OpenSCAD STLs (binary STL cached),
  render headless with EGL and encode mp4 via ffmpeg. Env options are read
  from the policy's `env_options`, so DR/latency/torque match training.
  Usage:
  `nix develop .#sim -c python tars/sim/visualize_cad.py tars/sim/policies/ppo_walk_robust_t20.mlp.json -o /tmp/walk.mp4 --seed 1000`
  `... ppo_getup_wide_t20.mlp.json -o /tmp/getup.mp4 --seed 0`
  Caveat: CAD and sim proportions differ (torso 140 mm wide in CAD vs
  60 mm in sim, leg is a 5 mm panel in CAD vs 60x50 box in sim, mesh
  offsets approximate), so motion is the real trained sim motion but
  geometry is illustrative (wide getup swings can visually clip the wide
  CAD torso). Next CAD pass should reconcile dimensions with `tars.xml`
  and collisions before using it for mechanical validation.

## 2026-12-23 late evening - CAD replay audit: getup 90% retracted, realism reward v5

- **The getup "90% standing" result was a metric bug, now retracted.** The
  success test only asked for up-axis > 0.9 with one foot contact for 5 steps.
  It latched a pose propped upright on the torso bottom at z ~0.10 m (standing
  height is 0.209 m). The 8 s CAD replay showed the policy never actually
  stands, and the replay stopped at 6.04 s only because `done=success` latched
  at step 300. Strict audit of `ppo_getup_wide_t20` 16M (100 episodes, 8 s,
  full realism + noise) under a true-standing test (up > 0.95, |z - 0.209| <=
  0.03 m, both feet loaded >= 0.8 of weight, low root speed, held 0.5 s):
  **0%**; final z mean 0.100 m, final both-foot contact 26%.
- **True-standing criterion and reward wired in.** `GETUP` now has explicit
  stand thresholds; `_getup_step` only latches stage 3 after the 25-step hold,
  and adds a dense stand attractor (`stand_w` 0.03/step) toward standing
  height + upright attitude + foot load. `getup_benchmark.py` steps the full
  duration even after success and reports `final_standing_pct`, final/max z
  and height error; `visualize_cad.py` renders the full 8 s for getup.
  Validated locally: a settled standing pose latches true standing in 30
  steps, while the old 16M policy's final propped pose (z 0.103, up 0.51)
  does not.
- **Walk 10M motion is physically implausible.** Dynamics audit: peak torque
  2.0 Nm saturated 60-70% of the time, mean power 7.2 W, torso pitch mean
  15.5 deg / max 32.8 deg, foot contact slip mean 0.17 m/s (76% of contacts
  > 0.05 m/s), friction ratio mean 0.38 / max 0.82 near the mu limit. The CAD
  replay was exact trained sim motion, but on approximate geometry and the
  gait itself is a leaning, saturated shuffling skate.
- **Walk v5 realism reward added** (`WALK_V5`, `--reward v5`): keeps
  forward progress (2000/m) but charges pitch/roll, height error, torque^2,
  contact slip, action chatter, power, with alive/support terms. Walk
  benchmark now prints pitch/roll mean, height error, slip, torque^2 and
  over-70%-load percentage. Retrain seeded from 10M->14M.
- **CAD replay improvements:** `visualize_cad.py --geometry sim` renders the
  exact `tars.xml` collision-box proportions (100x60x200 mm torso, 60x50x200
  mm leg boxes, 90x50x12 mm feet) instead of the approximate OpenSCAD shell;
  `--geometry cad` remains the default illustrative CAD mesh view. Old getup
  replay verified full 8 s (201 frames @ 25 fps) ending propped with both feet
  not loaded.
- **Interrupted:** the walk v5 and getup true-standing retrains were started
  on jj-desktop, which went down shortly afterwards. Resume from the newest
  checkpoints there when it is reachable; update numbers after >=100-episode
  full-realism benchmarks.


## 2026-12-23 late — realism safeguards hardening

- **Evaluation honesty:** `policy_env_options()` is now shared by walk/getup/
  turn benchmarks, `eval_report.py`, `self_right.py`, `visualize_cad.py`,
  `web_view.py` and `tars_sim.run_policy()`. It merges legacy top-level fields
  under `env_options` (so old `torque_nm=1.08` policies are not replayed at
  2 Nm), preserves explicit stored nulls, applies CLI overrides, converts
  tuple options, and keeps getup roll-layout fallback. Unrecorded sensor noise
  defaults on; all paths report `realism_gaps` + `surface_dr`. `web_view.py`
  now also supports MLP policies with normalization.
- **Training safeguards:** `ppo_train.py` refuses to train outside full
  realism unless `--allow-unrealistic`; full realism now includes
  `--hardware-obs` (privileged height/velocity/contact observations are
  flagged as deployment gaps). Checkpoint `.config.json` records
  task/seconds/env_options; resume refuses config drift unless
  `--allow-config-change`. Legacy ARS prints a clear warning that it lacks
  realism/hardware-obs options.
- **Firmware:** MLP inference applies VecNormalize mean/std + clip; generated
  headers encode task-aware observation layouts (getup drops root velocity,
  contacts only on non-getup full; walk full 24/roll 22/basic 20, getup
  roll/full 19/basic 17); `check_policy_runtime.py` passes all 10 Python/C++
  forward/layout cases plus simulator `hardware_obs=True` layout parity.
- **Regression coverage:** `validate_eval.py` 16/16 (env metadata merge,
  override precedence, gap reporting, benchmark/eval parity, deterministic
  replay, true-standing latch). Existing old policies are flagged
  `hardware_obs=False` until retrained with `--hardware-obs`.


## 2026-12-24 — walk v5 result, heading observation, v6 reward, hardware obs

- **Walk v5 14M** (100 ep, full realism + surface DR + noise): survived
  **33%**, +1.066 +/- 0.771 m, speed 0.243 m/s, |pitch| 16.0 deg, over70 load
  60%, slip 0.160 m/s, torque^2 1.19 -> still not physically realistic. v5
  continuation from the v1 skating policy had not escaped that local optimum.
  It also shows the straightness problem: mean final yaw -1.7 deg but |yaw|
  29.4 deg, |lateral| 0.26 m, straightness 0.723.
- **Heading observation (`--heading-obs`)**: appends `[yaw_error, yaw_rate]`
  before the clock (walk full 24 -> 26 channels; getup roll 19 -> 21); yaw
  error is relative yaw since reset, yaw rate is root yaw rate. Firmware
  integrates gyro Z into `policyYawRad` (reset on POLICY start) and emits
  `POLICY_HAS_HEADING`; `hardware_obs` does not mask heading because the IMU
  can measure it. Checked by `check_policy_runtime.py` and `validate_eval.py`.
- **Walk reward v6 (`--reward v6`)**: caps forward reward at 0.16 m/s, adds
  torque overload above 0.65 limit, slip/friction-cone saturation, stronger
  pitch/roll/height/action/power costs, and a default straight-line cost with
  lateral/yaw error. Intended to be trained fresh with `--hardware-obs
  --heading-obs`, not continued from the old privileged v1 policy.
- **BOM consistency**: current 2 Nm policies need 4x DS3218 on swing + hip
  roll (MG996R's 1.08 Nm is insufficient); BOM updated with the requirement.
- **Validation**: `validate_eval.py` 20/20; `check_policy_runtime.py` 14
  policy cases + 8 hardware-obs layout cases; fall-stop 26/26; local smoke
  train of v6/hardware/heading passed and exports `heading_obs=True`.


## 2026-12-24 — getup 20M true-standing audit, reward kernel fix, walk v6 launch

- **Getup `ppo_getup_wide_t20` 16M -> 20M true-standing retrain** (100 ep,
  8 s, full realism + noise): over feet 91%, max up 0.972, but **0% true
  standing**; max z mean 0.169 m (standing 0.209 m), final z 0.101 m. The new
  dense stand attractor used `height_score = 1 - |z-stand|/0.04`, which is
  exactly zero below `z=0.169 m`, so it gave no gradient from the propped
  z~0.10 pose and only paid at the transient edge. Fixed `GETUP`:
  `stand_height_scale=0.12` (gradient over the full lift), `stand_w=0.12`,
  `bearing_w=0.005`, `both_w=0.01` (reward both feet contact), `height_w=12`,
  final stage bonus 8.0. True-standing test itself is unchanged.
- **Walk v6 hardware-realistic training launched** on jj-desktop after the
  getup benchmark: fresh `ppo_walk_v6_hw_t20`, `--reward v6 --hardware-obs
  --heading-obs --gSDE --net-arch 128 2 --n-envs 8 --timesteps 10000000`,
  full realism + friction 0.4-1.0 + softness 0.02-0.05 + noise.
- Walk v5 14M benchmark (100 ep full realism+DR+noise): 33% survive,
  +1.066 ± 0.771 m, speed 0.243 m/s, |pitch| 16.0°, over70 60%, slip 0.160
  m/s, |yaw| 29.4°, lateral 0.26 m, straightness 0.723.


## 2026-12-24 — hardware-obs joint velocities, reward curriculum, upright walk

- **Why hardware-obs walking failed:** zeroing joint velocities destroyed
  every walker. On the v5 14M policy with full realism 50 ep: full 16/50
  (1.09 m); height-only masked 14/50 (1.05 m); height+root-velocity masked
  14/50 (0.67 m); masking joint velocities too -> 0/50 (0.32 m). AS5600
  encoders are already in the BOM, so firmware now differentiates encoder
  angles per 50 Hz tick and `hardware_obs` only masks height, root linear
  velocity and foot contacts. `check_policy_runtime.py` and the 8-case
  simulator hardware-obs layout check pass.
- **Warm-start support:** `--init-from` loads matching PPO weights and
  VecNormalize obs stats into a fresh run, expanding columns by +2 for added
  heading channels (clock columns moved to the end, heading stats mean 0/std 1;
  distribution log_std skipped when switching gSDE -> diagonal Gaussian).
  Policy kwargs now always init `log_std_init=-2`.
- **Reward iterations:** v5/v6/v7/v8/v9/v10 all either kept a 20-24° lean,
  collapsed to standing, or lunged/fallen at ~1 s; warm starts from v5
  anchored the leaning gait. v11 = gated forward reward (0.10 m/s target) plus
  a positive-floor clean-gait bonus with rescaled costs made upright fresh
  learning work. v12 (stronger slip/torque costs) reduced 100-ep survival to
  81% and did not reduce slip, so v11 remains best.
- **NEW BEST WALK `ppo_walk_v11_fresh_t20`** (fresh 2M, no gSDE, reward v11,
  `--hardware-obs --heading-obs`, full realism + friction 0.4-1.0 + softness
  0.02-0.05 + noise; 100 ep): **93% survival**, +1.788 ± 0.420 m, speed
  0.225 m/s, |pitch| 4.2°, |roll| 4.6°, |yaw| 12.1°, |lat| 0.218 m,
  straightness 0.763, over70 44%, slip 0.117 m/s, torque² 0.85, friction
  ratio mean 0.33/max 1.0, `realism=full` (hardware+heading obs), DR=yes.
  Still too much foot slip/load; next reduce slip and servo margin while
  preserving upright gait.
- **Getup 20M true-standing retrain failed** (0/100 true standing, max z
  0.169 m) for the window reason above; fixed reward and hardware-obs retrain
  from 20M->24M launched.


## 2026-12-24 later — best upright walk and getup height-observation failure

- **Selected walk policy:** `ppo_walk_v11_fresh_t20.mlp.json` (2M, fresh from
  scratch, no gSDE, reward v11, hardware+heading obs, full realism + surface
  DR + noise): 100 ep **93% survive**, +1.788 ± 0.420 m, 0.225 m/s, |pitch|
  4.2°, |roll| 4.6°, |yaw| 12.1°, straightness 0.763, |lat| 0.218 m,
  over70 44%, slip 0.117 m/s, torque² 0.85, `realism=full`, `dr=yes`.
  v12 stronger slip/torque fine-tune: 100 ep 81% survive, slip 0.113, over70
  57% — rejected.
- **Getup hardware-obs retrain 20M->24M with fixed reward:** 100 ep still
  **0% true standing**, and regressed badly (over feet 25% vs 91%, max up
  0.74 vs 0.97, max z 0.153 vs 0.169, final z 0.087). Zeroing the height-error
  observation removes the main signal for transitioning from propped to
  standing. A comparison retrain from the 20M checkpoint with the fixed reward
  and height unmasked (`ppo_getup_fix_t20`, target 24M) was launched, but
  `jj-desktop` went offline mid-run. Next: resume/check it when the host
  returns; for real deployment implement a height estimate (downward ToF or
  kinematic estimate from leg geometry/IMU) or explicitly record the
  privileged-observation gap.
- Local validation still green: `validate_eval.py` 20/20, `validate_physics.py`
  11/11, `check_policy_runtime.py` 14 policy cases + 8 hardware-obs layouts,
  fall-stop 26/26.


## 2026-12-24 final iteration — getup transition diagnosis / hybrid gate

- Fixed-reward getup `ppo_getup_fix_t20` 24M (height unmasked, 100 ep, 8 s,
  full realism+noise): 99% reoriented, 93% over-feet, max up 0.988, max z mean
  0.174 m; **0% true standing**. From the observed upright legs-splayed state
  (both feet loaded at z~0.11 m), zero action raises the torso to z=0.195 m
  with both loads ~8.3 N and latches true standing in 200 steps -> mechanics
  are feasible; the learned policy just fails to settle its legs under the
  torso.
- Hybrid rule: when noisy `up_est > 0.985`, override actions to neutral for
  50 ticks. This gives **21-26/50 true standing (~50%)** vs 0 raw; thresholds
  0.93-0.985, latch durations 0-50, contact/rate/velocity gates, and small
  pitch/roll feedback did not exceed ~50%. The 20M/16M policies under the same
  hybrid give ~33-45%. Failures come from triggering too late, mid-air flips,
  or asymmetric tips; RL settle-action penalties (no-gSDE fine-tunes from 24M)
  still produce 0% raw / max z 0.15-0.16.
- Deployment caveats for getup: policy obs still includes height error
  (`hardware_obs=False`); `--hardware-obs` 24M dropped to 0% / over-feet 25%,
  so a height sensor/estimator is required. Hybrid gate not yet implemented in
  firmware or policy JSON; ~50% is below the 85% target.


## 2026-12-24 — getup empirical resolution (hybrid + height sensor)

- Diagnosed the 24M getup checkpoint: over-feet 93%, max up 0.988, max z
  mean 0.174 m, 0% true standing in 8 s. From the observed upright
  legs-splayed double-support state (z~0.11, geometry splayed ±1.3 rad, loads
  ~8.5 N each), simply commanding neutral targets raises the torso to
  z=0.195 m and latches true standing in 200 steps -> mechanics are feasible;
  failures come from triggering while rolling fast or late in the episode.
- Tested settle controllers empirically: instant neutral vs ramp/hold/partial
  masks, roll/pitch feedback, action scaling/low-pass, delays, contact/rate/
  velocity gates, policy ensembles/rotation, long latches, RL settle-action
  penalties/no-gSDE fine-tunes; none exceeded ~50% at 8 s. Zero/neutral action
  at first upright crossing was best. With retries, 40/40 eventually stood
  (mean 9.96 s; TarsEnv episode cap extended).
- Implemented hybrid controller in policy JSON/firmware/simulator:
  `settle_rule {up_threshold: 0.99, hold_steps: 50}` in
  `ppo_getup_fix24_t20.mlp.json`; `make_act_fn()` applies the gate (episode
  counter resets on env.n_steps reset); `gen_policy_header.py` emits
  `POLICY_HAS_SETTLE_RULE`/`POLICY_SETTLE_UP`/`POLICY_SETTLE_HOLD`; firmware
  `policyTick()` forces neutral actions on upright threshold (IMU up estimate).
- Added downward height-sensor support: `--height-sensor`/`height_sensor` in
  `TarsEnv` keeps height error under `hardware_obs` (sim adds 2 mm noise);
  firmware `TARS_HEIGHT_SENSOR=1` reads calibrated analog rangefinder in
  `heightSensorTick()`; policy observation layout now carries `heightError`
  instead of hardcoded 0, checked by `check_policy_runtime.py`.
- Official `getup_benchmark.py` (100 ep, 8 s, full realism + noise, no surface
  DR because trained without): **47% true standing** (final 50%, max z 0.211,
  per quadrant 9/21, 15/31, 10/21, 13/27); at **24 s**: **92% true standing**
  (final 89%, mean time 9.90 s, final z 0.201, over-feet 100%). Strict 8 s
  >85% target is not met; real-life consistent recovery requires ~10 s mean /
  up to 24 s retry window plus height sensor. Documented limitation honestly.


## 2026-12-24 — no-height-sensor 60 s check

- Without a height sensor the getup cannot be made reliable by simply allowing
  unlimited retries: selected `ppo_getup_fix24_t20` with `--no-height-sensor`
  (20 ep, 60 s, full realism + noise): **0% true standing**, 20% reoriented,
  0% over-feet, max up 0.46 — the policy is out of distribution with height
  channel zeroed. The alternative hardware-obs-trained `ppo_getup_wide_t20`
  policy (with settle rule): **15% true standing**, 40% over-feet, 100%
  reoriented, max up 0.78 after 60 s. So a height source (downward rangefinder
  or validated estimator) is required; time alone does not fix it.
