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
│   ├── tars_persona.py   prompt + humor setting
│   ├── tars_tools.py     tool registry: walk/stop/pose/lift/face/status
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
  limits, latency): **0.79 m at 0.10 m/s**, survived. Variations that did
  not beat it in single ARS runs: 1.25 kg mass, 2 Nm torque, rocker feet
  (r = 0.08 and 0.03), roll observations, foot-contact observations with a
  double-support reward, and a 4-bin phase-indexed policy. With IMU noise
  and drift the same policy falls (-0.12 m), and training under noise
  converges to standing still. The surviving gait runs at >70% servo load
  72% of the time (peaking at 100%), so it has no torque margin - which is
  why any disturbance ends it. The documented state of the art for this
  morphology is ~0.1 m/s; speed comes from rolling, not walking.
- **PPO didn't beat ARS.** stable-baselines3 at 200k steps: 0.14 m (1.08 Nm)
  and 0.17 m (2.0 Nm), both falling. At 2 Nm saturation fell to 18% of
  steps, so torque is not the remaining bottleneck - the mechanism and
  controller are.
- **Scripted gait is a baseline only.** It survives the optimistic model at
  ~2 cm/s and falls quickly under realistic physics; it exists to compare
  against the learned policies.
- **No self-righting.** The 2-hinge + 2-lift + 2-roll mechanism cannot get up
  once it lies flat; tested in sim with push-up, reaction-swing, pumping,
  reach-down and PD strategies. The movie TARS has four independently
  articulating segments; ours doesn't. Practical answer: pick it up (what
  every published replica does), or train an RL get-up policy.
