#!/usr/bin/env python3
"""TARS tool layer: the functions Gemini (or any MCP client) can call.

One registry, two consumers:

    gemini_live.py   -> converts TOOLS to Gemini functionDeclarations
    mcp/tars_mcp.py  -> converts TOOLS to MCP tools

Backends:
    RobotLink  serial -> ESP32 gait controller (mock prints the command)
    Display    text face (mock logs it; the SSD1306 backend is the next step)

Try it without any AI in the loop:

    python tars/brain/tars_tools.py walk forward --duration 2
    python tars/brain/tars_tools.py face "HELLO, CREW." --mood humorous
    python tars/brain/tars_tools.py personality
    python tars/brain/tars_tools.py set-personality humor=40 discretion=80
    python tars/brain/tars_tools.py status
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
from dataclasses import dataclass, field

from personality import DIAL_NAMES, get_personality, set_dials


# ------------------------------------------------------------------ limits
# Mechanical envelope (v2 with hip roll). Geometry mirrors tars/sim/tars.xml.
SWING_LIMIT_DEG = 166.0
LIFT_LIMIT_MM = 25.0
LEG_HINGE_Y = 0.07       # legs sit outboard on the axle
LEG_HALF_Y = 0.025
TORSO_HALF_Y = 0.03
TORSO_HALF_Z = 0.10
# Hip roll is asymmetric: rolling a leg inward swings it under the torso.
ROLL_LIMIT_IN_DEG = 8.0      # torso-limited
ROLL_LIMIT_OUT_DEG = 28.6    # servo-limited

FLOURISHES = ("shimmy", "wave", "tap", "salute", "lean", "stretch", "off")


def layout_collisions() -> list[str]:
    """Static checks: panels must live in disjoint y planes, and the inward
    hip-roll limit must actually clear the torso."""
    problems = []
    if LEG_HINGE_Y - LEG_HALF_Y <= TORSO_HALF_Y + 0.002:
        problems.append("leg inner face overlaps the torso plane")
    if 2 * (LEG_HINGE_Y - LEG_HALF_Y) <= 0.002:
        problems.append("legs share the same plane")
    max_in = math.degrees(math.asin(
        (LEG_HINGE_Y - TORSO_HALF_Y - LEG_HALF_Y) / TORSO_HALF_Z))
    if ROLL_LIMIT_IN_DEG > max_in:
        problems.append(f"inward roll limit {ROLL_LIMIT_IN_DEG} deg exceeds "
                        f"torso clearance {max_in:.1f} deg")
    return problems


def validate_motion(swing_left_deg: float, swing_right_deg: float,
                    lift_mm: float | None = None,
                    roll_left_deg: float = 0.0,
                    roll_right_deg: float = 0.0) -> list[str]:
    errors = []
    for name, value in (("swing_left_deg", swing_left_deg),
                        ("swing_right_deg", swing_right_deg)):
        if not -SWING_LIMIT_DEG <= value <= SWING_LIMIT_DEG:
            errors.append(f"{name}={value} outside +/-{SWING_LIMIT_DEG} deg")
    if lift_mm is not None and not -LIFT_LIMIT_MM <= lift_mm <= LIFT_LIMIT_MM:
        errors.append(f"lift_mm={lift_mm} outside +/-{LIFT_LIMIT_MM} mm")
    if not -ROLL_LIMIT_IN_DEG <= roll_left_deg <= ROLL_LIMIT_OUT_DEG:
        errors.append(f"roll_left_deg={roll_left_deg} outside "
                      f"-{ROLL_LIMIT_IN_DEG}..{ROLL_LIMIT_OUT_DEG} deg")
    if not -ROLL_LIMIT_OUT_DEG <= roll_right_deg <= ROLL_LIMIT_IN_DEG:
        errors.append(f"roll_right_deg={roll_right_deg} outside "
                      f"-{ROLL_LIMIT_OUT_DEG}..{ROLL_LIMIT_IN_DEG} deg")
    errors.extend(layout_collisions())
    return errors


# ------------------------------------------------------------------ registry
TOOLS = [
    {
        "name": "walk",
        "description": "Start walking in a direction. If duration_s is omitted, walk until stop is called.",
        "parameters": {
            "type": "object",
            "properties": {
                "direction": {"type": "string", "enum": ["forward", "backward"],
                              "description": "Which way to move."},
                "duration_s": {"type": "number", "minimum": 0.5, "maximum": 60,
                               "description": "How long to walk, in seconds."},
            },
            "required": ["direction"],
        },
    },
    {
        "name": "stop",
        "description": "Stop moving immediately and hold the neutral pose.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "set_pose",
        "description": "Set the leg swing angles in degrees, and optionally the hip-roll angles (which tilt the legs sideways for stance and balance). Limited to the mechanical envelope.",
        "parameters": {
            "type": "object",
            "properties": {
                "swing_left_deg": {"type": "number", "minimum": -SWING_LIMIT_DEG,
                                   "maximum": SWING_LIMIT_DEG},
                "swing_right_deg": {"type": "number", "minimum": -SWING_LIMIT_DEG,
                                    "maximum": SWING_LIMIT_DEG},
                "roll_left_deg": {"type": "number", "minimum": -ROLL_LIMIT_IN_DEG,
                                  "maximum": ROLL_LIMIT_OUT_DEG,
                                  "description": "Hip roll of the left leg (optional)."},
                "roll_right_deg": {"type": "number", "minimum": -ROLL_LIMIT_OUT_DEG,
                                   "maximum": ROLL_LIMIT_IN_DEG,
                                   "description": "Hip roll of the right leg (optional)."},
            },
            "required": ["swing_left_deg", "swing_right_deg"],
        },
    },
    {
        "name": "set_lift",
        "description": "Set the swing-leg lift height in millimetres (negative extends the leg downward).",
        "parameters": {
            "type": "object",
            "properties": {
                "lift_mm": {"type": "number", "minimum": -LIFT_LIMIT_MM,
                            "maximum": LIFT_LIMIT_MM},
            },
            "required": ["lift_mm"],
        },
    },
    {
        "name": "set_face",
        "description": "Show text on TARS's screen and set the mood.",
        "parameters": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Up to 40 characters, uppercase looks best."},
                "mood": {"type": "string", "enum": ["neutral", "humorous", "alert"],
                         "description": "Controls the eye-slot animation."},
            },
            "required": ["text"],
        },
    },
    {
        "name": "flourish",
        "description": "Play a short expressive gesture with the leg panels: a shimmy, a wave, a foot tap, a salute, a lean, a stretch - or off to stop. Use it to add life while idle or to punctuate a reply.",
        "parameters": {
            "type": "object",
            "properties": {
                "gesture": {"type": "string",
                            "enum": ["shimmy", "wave", "tap", "salute", "lean", "stretch", "off"],
                            "description": "Which flourish to play."},
            },
            "required": ["gesture"],
        },
    },
    {
        "name": "get_status",
        "description": "Read battery, tilt, walking state and last command.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "set_personality",
        "description": "Change the humor, honesty or discretion dials (each 0-100) and return the new values. Use only when the crew asks to adjust TARS's settings.",
        "parameters": {
            "type": "object",
            "properties": {
                "humor": {"type": "integer", "minimum": 0, "maximum": 100,
                          "description": "0 is dead serious, 100 is maximum deadpan."},
                "honesty": {"type": "integer", "minimum": 0, "maximum": 100,
                            "description": "0 is diplomatic, 100 is blunt."},
                "discretion": {"type": "integer", "minimum": 0, "maximum": 100,
                               "description": "0 volunteers everything, 100 is guarded."},
            },
        },
    },
]


# ------------------------------------------------------------------ backends
@dataclass
class RobotLink:
    """Serial link to the ESP32 gait controller. Mock by default."""

    port: str | None = None
    baud: int = 115200
    mock: bool = True
    ser: object | None = None
    last_command: str = ""
    walking: bool = False
    log: list = field(default_factory=list)
    _lock: object = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self):
        if self.port and not self.mock:
            import serial  # pyserial
            self.ser = serial.Serial(self.port, self.baud, timeout=1)

    def send(self, line: str) -> dict:
        with self._lock:
            self.last_command = line
            self.log.append(line)
            if line.startswith("WALK"):
                self.walking = True
            elif line == "STOP":
                self.walking = False
            if self.ser:
                self.ser.write((line + "\n").encode())
            else:
                print(f"[mcu] {line}", file=sys.stderr)
        return {"ok": True, "sent": line}

    def walk(self, direction: str = "forward", duration_s: float | None = None) -> dict:
        cmd = "WALK B" if direction == "backward" else "WALK F"
        out = self.send(cmd)
        if duration_s:
            # Never block the caller: a timer thread sends STOP.
            if self.ser:
                timer = threading.Timer(duration_s, self.stop)
                timer.daemon = True
                timer.start()
                out["stop_scheduled_s"] = duration_s
            else:
                out["stopped"] = self.stop()   # mock: no real time passes
        return out

    def stop(self) -> dict:
        return self.send("STOP")

    def pose(self, left: float, right: float) -> dict:
        errors = validate_motion(left, right)
        if errors:
            return {"ok": False, "error": "; ".join(errors)}
        return self.send(f"POSE {left:.1f} {right:.1f}")

    def lift(self, mm: float) -> dict:
        errors = validate_motion(0.0, 0.0, mm)
        if errors:
            return {"ok": False, "error": "; ".join(errors)}
        return self.send(f"LIFT {mm:.1f}")

    def roll(self, left: float, right: float) -> dict:
        errors = validate_motion(0.0, 0.0, None, left, right)
        if errors:
            return {"ok": False, "error": "; ".join(errors)}
        return self.send(f"ROLL {left:.1f} {right:.1f}")

    def flourish(self, name: str) -> dict:
        if name not in FLOURISHES:
            return {"ok": False, "error": f"unknown flourish {name}; "
                                         f"pick one of {', '.join(FLOURISHES)}"}
        return self.send(f"FLOURISH {name}")

    def status(self) -> dict:
        # The MCU protocol has no telemetry yet; these are placeholders.
        return {
            "battery_v": None,
            "tilt_deg": None,
            "walking": self.walking,
            "last_command": self.last_command,
            "mock": self.ser is None,
        }


@dataclass
class Display:
    """TARS face. Console backend for now; SSD1306 backend slots in here."""

    backend: str = "console"
    mood: str = "neutral"
    text: str = ""

    def show(self, text: str, mood: str = "neutral") -> dict:
        self.text, self.mood = text[:40], mood
        eyes = {"neutral": "[ -- -- ]", "humorous": "[ ^^ ^^ ]", "alert": "[ !! !! ]"}
        if self.backend == "console":
            print(f"{eyes.get(mood, eyes['neutral'])}  {self.text}")
        return {"ok": True, "text": self.text, "mood": self.mood}


# ------------------------------------------------------------------ dispatch
def make_robot(port: str | None = None) -> tuple[RobotLink, Display]:
    return RobotLink(port=port, mock=port is None), Display()


def dispatch(name: str, args: dict, robot: RobotLink, display: Display) -> dict:
    args = args or {}
    if name == "walk":
        return robot.walk(args.get("direction", "forward"), args.get("duration_s"))
    if name == "stop":
        return robot.stop()
    if name == "set_pose":
        out = robot.pose(float(args["swing_left_deg"]), float(args["swing_right_deg"]))
        if "roll_left_deg" in args or "roll_right_deg" in args:
            roll = robot.roll(float(args.get("roll_left_deg", 0.0)),
                              float(args.get("roll_right_deg", 0.0)))
            out = {"ok": out["ok"] and roll["ok"], "pose": out, "roll": roll}
        return out
    if name == "set_lift":
        return robot.lift(float(args["lift_mm"]))
    if name == "set_face":
        return display.show(args["text"], args.get("mood", "neutral"))
    if name == "flourish":
        return robot.flourish(args["gesture"])
    if name == "get_status":
        return robot.status()
    if name == "set_personality":
        unknown = set(args) - set(DIAL_NAMES)
        if unknown:
            return {"ok": False,
                    "error": f"unknown dial(s): {', '.join(sorted(unknown))}"}
        try:
            p = set_dials(**{k: v for k, v in args.items() if k in DIAL_NAMES})
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        return {"ok": True, "personality": p.as_dict(), "summary": p.describe()}
    return {"ok": False, "error": f"unknown tool {name}"}


# ------------------------------------------------------------------ gemini
def gemini_tools() -> list:
    """Registry -> Gemini `tools` field (OpenAPI-subset schema)."""

    def convert(schema: dict) -> dict:
        out = {"type": schema["type"].upper()}
        for key in ("enum", "minimum", "maximum", "description"):
            if key in schema:
                out[key] = schema[key]
        if "properties" in schema:
            out["properties"] = {k: convert(v) for k, v in schema["properties"].items()}
            if "required" in schema:
                out["required"] = schema["required"]
        return out

    return [{
        "functionDeclarations": [
            {"name": t["name"], "description": t["description"],
             "parameters": convert(t["parameters"])}
            for t in TOOLS
        ]
    }]


# ------------------------------------------------------------------ mcp
def mcp_tools() -> list:
    return [{"name": t["name"], "description": t["description"],
             "inputSchema": t["parameters"]} for t in TOOLS]


# ------------------------------------------------------------------ cli
def main():
    ap = argparse.ArgumentParser(description="Try TARS tools without an AI")
    ap.add_argument("command",
                    choices=["walk", "stop", "pose", "lift", "roll", "face", "flourish",
                             "status", "personality", "set-personality"])
    ap.add_argument("values", nargs="*")
    ap.add_argument("--duration", type=float)
    ap.add_argument("--mood", default="neutral")
    ap.add_argument("--serial", help="real port, e.g. /dev/ttyUSB0")
    args = ap.parse_args()

    robot, display = make_robot(args.serial)
    if args.command == "walk":
        out = robot.walk(args.values[0] if args.values else "forward", args.duration)
    elif args.command == "stop":
        out = robot.stop()
    elif args.command == "pose":
        out = robot.pose(float(args.values[0]), float(args.values[1]))
    elif args.command == "lift":
        out = robot.lift(float(args.values[0]))
    elif args.command == "roll":
        out = robot.roll(float(args.values[0]), float(args.values[1]))
    elif args.command == "face":
        out = display.show(" ".join(args.values), args.mood)
    elif args.command == "flourish":
        out = robot.flourish(args.values[0] if args.values else "shimmy")
    elif args.command == "personality":
        p = get_personality()
        out = {"ok": True, "personality": p.as_dict(), "summary": p.describe()}
    elif args.command == "set-personality":
        changes = {}
        for item in args.values:
            if "=" not in item:
                raise SystemExit(f"expected NAME=VALUE, got {item!r}")
            name, value = item.split("=", 1)
            changes[name] = value
        out = dispatch("set_personality", changes, robot, display)
    else:
        out = robot.status()
    print(json.dumps(out))


if __name__ == "__main__":
    main()
