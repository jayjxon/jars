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
  - Optimistic model + hip roll: 7.6 m in 8 s (0.95 m/s), 100% survival
    under initial-state randomization.
  - Realistic model (1.64 kg, 1.08 Nm, 50 Hz, slew + latency): 0.79 m at
    0.10 m/s in the clean environment.
  - Variations that did NOT help: 1.25 kg (-24% mass), 2.0 Nm (+85%
    torque), rocker feet (r=0.08, r=0.03), roll observations, contact
    observations + double-support reward, and a 4-bin phase-indexed policy -
    each found no surviving gait in a single ARS run. Mass, torque, feet,
    sensing and policy structure alone are not the bottleneck; ARS is
    noisy, so treat single runs as weak evidence.
  - Diagnosed cause of fragility: the surviving gait runs above 70% servo
    load 72% of the time and peaks at 100% - no torque margin.
  - Sensor noise (IMU bias drift + white noise): the clean policy falls
    (-0.12 m) and noise-trained ARS converges to standing still. No
    robustness margin to trade.
  - PPO (stable-baselines3, 200k steps, 8 envs): 0.143 m at 1.08 Nm and
    0.172 m at 2.0 Nm, both fell. At 2 Nm servo saturation drops from 74%
    to 18% of steps yet it still falls - control/mechanism, not torque, is
    the bottleneck.
  - Joint feedback matters: with measured joint states, basic-obs ARS finds a
    survivor (ars16: 0.84 m, 0.10 m/s, 100%); pretending there are no encoders
    (commanded-only observations) finds none (ars17). Supports the ~$20-25
    AS5600 + INA226 feedback option in the BOM.
  - Documented state of the art for this morphology is ~0.1 m/s; rolling is
    the proven speed mode.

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
- [ ] TARS persona + humor setting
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
- [ ] Battery runtime measurement and power tuning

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
