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
    python tars/brain/tars_tools.py status
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field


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
        "description": "Set the two leg swing angles directly, in degrees (-45 to 45).",
        "parameters": {
            "type": "object",
            "properties": {
                "swing_left_deg": {"type": "number", "minimum": -45, "maximum": 45},
                "swing_right_deg": {"type": "number", "minimum": -45, "maximum": 45},
            },
            "required": ["swing_left_deg", "swing_right_deg"],
        },
    },
    {
        "name": "set_lift",
        "description": "Set the swing-leg lift height in millimetres (0 to 25).",
        "parameters": {
            "type": "object",
            "properties": {
                "lift_mm": {"type": "number", "minimum": 0, "maximum": 25},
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
        "name": "get_status",
        "description": "Read battery, tilt, walking state and last command.",
        "parameters": {"type": "object", "properties": {}},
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

    def __post_init__(self):
        if self.port and not self.mock:
            import serial  # pyserial
            self.ser = serial.Serial(self.port, self.baud, timeout=1)

    def send(self, line: str) -> dict:
        self.last_command = line
        self.log.append(line)
        self.walking = line.startswith("WALK")
        if line == "STOP":
            self.walking = False
        if self.ser:
            self.ser.write((line + "\n").encode())
        else:
            print(f"[mcu] {line}")
        return {"ok": True, "sent": line}

    def walk(self, direction: str = "forward", duration_s: float | None = None) -> dict:
        out = self.send("WALK")
        if duration_s:
            time.sleep(duration_s)          # mock pacing; real pacing belongs on the MCU
            out["stopped"] = self.send("STOP")
        return out

    def stop(self) -> dict:
        return self.send("STOP")

    def pose(self, left: float, right: float) -> dict:
        return self.send(f"POSE {left:.1f} {right:.1f}")

    def lift(self, mm: float) -> dict:
        return self.send(f"LIFT {mm:.1f}")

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
        return robot.pose(float(args["swing_left_deg"]), float(args["swing_right_deg"]))
    if name == "set_lift":
        return robot.lift(float(args["lift_mm"]))
    if name == "set_face":
        return display.show(args["text"], args.get("mood", "neutral"))
    if name == "get_status":
        return robot.status()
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
    ap.add_argument("command", choices=["walk", "stop", "pose", "lift", "face", "status"])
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
    elif args.command == "face":
        out = display.show(" ".join(args.values), args.mood)
    else:
        out = robot.status()
    print(json.dumps(out))


if __name__ == "__main__":
    main()
