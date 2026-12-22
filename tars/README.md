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
- **Learned gait is nominal-only.** ARS (`train_policy.py`) reaches
  0.3-0.45 m/s in the unperturbed sim, but the policy is chaotic: a 1e-12
  weight change flips it between walking and falling. With domain
  randomization (joint/pose/velocity noise on every episode) no linear
  policy survives - the best is the one that stands still. The 4-DoF
  mechanism is underactuated for balance; hip roll (option A) is the
  enabling change.
- **Slow scripted gait.** The collision-free biped layout walks ~2 cm/s with
  the hand-tuned controller (it survives indefinitely but inches along).
  A learned gait is the path to real speed.
- **No self-righting.** The 2-hinge + 2-lift mechanism cannot get up once it
  lies flat; tested in sim with push-up, reaction-swing, pumping, reach-down
  and PD strategies. With the hinge range widened to ±166° it has full
  rotation authority (the pump strategy even lands at -19° pitch, nearly
  upright) but no scripted controller gets the torso off the floor. The movie
  TARS has four independently articulating segments; ours doesn't. Practical
  answer: pick it up (what every published replica does), or train an RL
  get-up policy against a v2 with wider joints.
