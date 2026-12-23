# TARS-mini

A walking, talking mini TARS (the monolith robot from *Interstellar*), built
around an ESP32-S3 gait controller and a Gemini brain with ambient listening.

**Status:** scaffold + simulator + tool layer. Hardware not built yet.

## Repo layout

```
tars/
├── sim/
│   ├── tars.xml          MuJoCo model (torso + 2 legs, swing + hidden lift DoF)
│   ├── tars_sim.py       scripted gait baseline, RL env, capability battery, playback
│   ├── train_policy.py   ARS training -> policy JSON + C header for the firmware
│   ├── visualize.py      render a run to mp4 (2D side view from joint states)
│   └── policies/         trained policies
├── brain/
│   ├── tars_persona.py   TARS voice + prompt composition
│   ├── personality.py    humor/honesty/discretion dials (0-100)
│   ├── tars_tools.py     tool registry: walk/stop/pose/lift/face/status/personality
│   ├── gemini_live.py    Gemini text + Live audio bridge, with mock mode
│   └── ambient_gate.py   eavesdrop-and-decide gate (cooldown, rules or Gemini)
├── mcp/
│   ├── tars_mcp.py       dependency-free MCP stdio server
│   └── mcp.json          example client config
├── firmware/
│   └── tars_gait/        ESP32-S3 + PCA9685 gait controller (.ino)
└── docs/
    ├── PLAN.md           phases, milestones, risks
    ├── BOM.md            Amazon search links + cost tiers
    └── WIRING.md         block diagram, pinout, power tree
```

## Quickstart

Everything runs from the flake:

```bash
nix develop

# simulator
python tars/sim/tars_sim.py --duration 8 --plot /tmp/gait.png
python tars/sim/tars_sim.py --duration 8 --video /tmp/gait.mp4
python tars/sim/tars_sim.py --rl-check

# train a walking policy (ARS) and replay it
python tars/sim/train_policy.py --iterations 60
python tars/sim/tars_sim.py --policy tars/sim/policies/forward_ars5_hiproll.json

# tools, no AI needed
python tars/brain/tars_tools.py walk forward --duration 1
python tars/brain/tars_tools.py face "HELLO, CREW." --mood humorous

# Gemini bridge (mock = no key)
python tars/brain/gemini_live.py --text "walk forward" --mock
GEMINI_API_KEY=... python tars/brain/gemini_live.py --text "how are we doing?"

# ambient gate
python tars/brain/ambient_gate.py --transcript /dev/stdin --mock
```

## Gemini can drive the robot

`tars_tools.py` is the single source of truth for what the AI can do:

| Tool | Effect |
|---|---|
| `walk` | start the gait, optional duration |
| `stop` | freeze in neutral pose |
| `set_pose` | leg swing + optional hip-roll angles |
| `set_lift` | swing-leg clearance in mm |
| `set_face` | text + mood on the screen |
| `flourish` | idle gestures: shimmy, wave, tap, salute, lean, stretch |
| `get_status` | battery/tilt/walking state |
| `set_personality` | change humor/honesty/discretion at runtime |

The same registry is converted to Gemini `functionDeclarations` (for the
REST and Live APIs) and to MCP tools. So you can point any MCP client at the
robot:

```json
{
  "mcp": {
    "tars": {
      "type": "local",
      "command": ["python", "/home/jj/projects/jars/tars/mcp/tars_mcp.py"],
      "enabled": true
    }
  }
}
```

(drop that in an `opencode.json`; `mcp/mcp.json` has the generic
Claude-Desktop-style form)

## Personality dials

TARS has three dials, each 0-100, defaulting to the movie setting:

| Dial | Default | Low | High |
|---|---|---|---|
| `humor` | 75 | straight, no asides | deadpan asides, absurd understatement |
| `honesty` | 100 | diplomatic, softened | blunt - names the bad idea and the odds |
| `discretion` | 50 | volunteers context freely | guarded, answers only what was asked |

They are rendered into the system prompt on every turn, so changing one takes
effect on the next reply:

```bash
python tars/brain/personality.py                       # humor 75% | honesty 100% | discretion 50%
python tars/brain/personality.py humor=40 --prompt     # show the composed prompt
python tars/brain/tars_tools.py set-personality humor=40 discretion=80
python tars/brain/tars_tools.py personality
```

Gemini can also change them itself through the `set_personality` tool when the
crew asks. Tests: `python -m unittest discover -s tars/brain -p 'test_*.py'`.

## Design in one paragraph

TARS looks simple - four slabs - but the walk needs a hidden translational
joint so the legs clear the torso as they swing. The gait is time-critical,
so it lives on an MCU; the AI is latency-tolerant, so it lives on the SBC and
in the cloud (the SBC is a Pi Zero 2 W by default; a Pi 5 is only for local
AI). The expensive Live session is only opened when the wake word or
the ambient relevance gate decides the conversation actually involves TARS.

Read `docs/PLAN.md` for phases, `docs/BOM.md` for the shopping list, and
`docs/WIRING.md` before plugging anything in.

## Known limits

- **Forward/backward only.** No yaw or strafe degree of freedom exists in the
  mechanism, so TARS cannot turn or walk sideways. Target-seeking is available
  in the simulator (`--target`) where position is known, not on the real robot.
- **Learned gait degrades with realism.** Optimistic model: 7.6 m in 8 s
  (0.95 m/s). Realistic model (1.64 kg, 1.08 Nm servos, 50 Hz control, slew
  limits, latency): **0.79 m at 0.10 m/s**, survived. Evaluate with
  `sim/benchmark_policy.py` (20 episodes, randomized starts + sensor noise,
  8 s): the basic-obs survivor scores 45% survive, +0.609 m, 0.099 m/s -
  single-episode evals are misleading (seed 1 looked best at 1.71 m but
  benchmarked at 25%, +0.462 m). With IMU noise and drift it is fragile, and
  training under noise converges to standing still. The surviving gait runs
  at >70% servo load 72% of the time (peaking at 100%), so it has no torque
  margin - which is why any disturbance ends it. Documented state of the art
  for this morphology is ~0.1 m/s; ppo_v2 reaches 0.314 m/s but survives
  only 30% of episodes.
- **Torque helps, but the policy is tuned to its model.** Retested after
  trainer fixes, 2.0 Nm servos give the best ARS result (eval 1.46 m /
  0.18 m/s; benchmark 25%, +0.619 m, 0.131 m/s), overturning the earlier
  "more torque doesn't help". On the stock 1.08 Nm model the same policy
  walks only 0.141 m, and hip-roll-only 2 Nm finds no survivor - the gain is
  from the swing actuators. 1.25 kg mass adds no speed (saturation 82% ->
  61%), and without joint feedback no survivor exists at 2 Nm, so the
  encoders remain necessary.
- **PPO is now the best walker, but falls easily.** Fixed setup (per-env
  seeds, VecNormalize, 1M steps, 4 envs): ppo_v2 survives training eval at
  2.575 m (92% of steps above 70% servo load) and benchmarks at 30% survive,
  +1.800 (+-0.710) m, 0.314 m/s - ~3x the best ARS distance (+2.502
  (+-0.434) m without sensor noise). PPO policies must be replayed and
  benchmarked with observation normalization: a bug had dropped the
  VecNormalize stats from the MLP export (0.094 m replayed before the fix);
  the export now embeds obs mean/std and playback applies them, verified
  against stable-baselines3's predict to 1e-6.
- **Scripted gait is a baseline only.** It survives the optimistic model at
  ~2 cm/s and falls quickly under realistic physics; it exists to compare
  against the learned policies.
- **No self-righting.** The 2-hinge + 2-lift + 2-roll mechanism cannot get up
  once it lies flat; tested in sim with push-up, reaction-swing, pumping,
  reach-down and PD strategies. The movie TARS has four independently
  articulating segments; ours doesn't. Practical answer: pick it up (what
  every published replica does), or train an RL get-up policy.
