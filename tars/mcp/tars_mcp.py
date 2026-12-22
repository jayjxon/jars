#!/usr/bin/env python3
"""TARS MCP server (stdio, no SDK dependency).

Exposes the same tools as the Gemini bridge - walk, stop, set_pose, set_lift,
set_face, get_status - over the Model Context Protocol, so any MCP client
(OpenCode, Claude Desktop, ...) can drive the robot.

    python tars/mcp/tars_mcp.py            # mock robot
    TARS_SERIAL=/dev/ttyUSB0 python tars/mcp/tars_mcp.py

Protocol: newline-delimited JSON-RPC 2.0 on stdin/stdout.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "brain"))
from tars_tools import dispatch, make_robot, mcp_tools  # noqa: E402

PROTOCOL_VERSION = "2025-06-18"

robot, display = make_robot(os.environ.get("TARS_SERIAL"))


def handle(msg: dict) -> dict | None:
    method = msg.get("method", "")
    mid = msg.get("id")
    params = msg.get("params", {}) or {}

    if method == "initialize":
        return ok(mid, {
            "protocolVersion": params.get("protocolVersion", PROTOCOL_VERSION),
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "tars", "version": "0.1.0"},
        })
    if method.startswith("notifications/"):
        return None
    if method == "ping":
        return ok(mid, {})
    if method == "tools/list":
        return ok(mid, {"tools": mcp_tools()})
    if method == "tools/call":
        result = dispatch(params.get("name", ""), params.get("arguments", {}),
                          robot, display)
        return ok(mid, {
            "content": [{"type": "text", "text": json.dumps(result)}],
            "isError": not result.get("ok", True),
        })
    return {"jsonrpc": "2.0", "id": mid,
            "error": {"code": -32601, "message": f"method not found: {method}"}}


def ok(mid, result):
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        response = handle(msg)
        if response is not None:
            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
