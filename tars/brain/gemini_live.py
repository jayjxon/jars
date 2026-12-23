#!/usr/bin/env python3
"""Gemini bridge for TARS-mini.

Three modes, one file:

    # one-shot text conversation (REST)
    GEMINI_API_KEY=... python tars/brain/gemini_live.py --text "how are we doing?"

    # stream a wav through the Live API and save the spoken reply
    GEMINI_API_KEY=... python tars/brain/gemini_live.py --live in.wav --out reply.wav

    # no key, no network: canned TARS lines + a beep wav
    python tars/brain/gemini_live.py --text "hello" --mock
    python tars/brain/gemini_live.py --live in.wav --mock --out reply.wav

Model names move fast; override with GEMINI_MODEL / GEMINI_LIVE_MODEL.
The Live protocol also evolves - see ai.google.dev/gemini-api/docs/live.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import os
import random
import struct
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "brain"))
from personality import get_personality  # noqa: E402
from tars_persona import build_system_prompt  # noqa: E402
from tars_tools import dispatch, gemini_tools, make_robot  # noqa: E402

API_KEY = os.environ.get("GEMINI_API_KEY", "")
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
LIVE_MODEL = os.environ.get("GEMINI_LIVE_MODEL", "gemini-3.8-live")

REST_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
LIVE_WS = ("wss://generativelanguage.googleapis.com/ws/"
           "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent")

MOCK_LINES = [
    "Understood. I'll keep the sarcasm to a minimum. Mostly.",
    "That plan has a 40% chance of working. I rounded up.",
    "I've run the numbers. The numbers are rude.",
    "Doing it now. Try to look impressed.",
]

# Lazily built singletons: one TLS connection, one tool declaration set.
_HTTP = None
_GEMINI_TOOLS = None


def _http():
    global _HTTP
    if _HTTP is None:
        import requests
        _HTTP = requests.Session()
    return _HTTP


def _tools():
    global _GEMINI_TOOLS
    if _GEMINI_TOOLS is None:
        _GEMINI_TOOLS = gemini_tools()
    return _GEMINI_TOOLS


# ------------------------------------------------------------------ wav helpers
def read_wav(path: Path) -> tuple[int, bytes]:
    with wave.open(str(path), "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise SystemExit("expected mono 16-bit PCM wav")
        return w.getframerate(), w.readframes(w.getnframes())


def write_wav(path: Path, rate: int, pcm: bytes):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)


def beep(rate: int = 24000, seconds: float = 0.6) -> bytes:
    """A small TARS-ish chirp for mock mode.

    Kept dependency-free on purpose: this is mock-only output, and the brain
    shell shouldn't pull numpy in just to synthesize 14k samples.
    """
    out = bytearray()
    n = int(rate * seconds)
    for i in range(n):
        t = i / rate
        freq = 220 if t < seconds / 2 else 330
        env = math.sin(math.pi * (t / seconds))  # fade in/out
        out += struct.pack("<h", int(6000 * env * math.sin(2 * math.pi * freq * t)))
    return bytes(out)


# ------------------------------------------------------------------ text mode
def text_chat(prompt: str, model: str = MODEL, history: list | None = None,
              robot=None, display=None, tools: bool = True) -> str:
    """One text turn, with a tool loop: Gemini may call walk/stop/set_face..."""
    if not API_KEY:
        raise SystemExit("set GEMINI_API_KEY (or use --mock)")

    if robot is None or display is None:
        r, d = make_robot()
        robot = robot or r
        display = display or d

    contents = []
    for role, text in (history or [])[-10:]:   # cap context growth
        contents.append({"role": role, "parts": [{"text": text}]})
    contents.append({"role": "user", "parts": [{"text": prompt}]})

    text = ""
    for _ in range(5):
        body = {
            "systemInstruction": {"parts": [{"text": build_system_prompt()}]},
            "contents": contents,
            "generationConfig": {"temperature": 0.9, "maxOutputTokens": 200},
        }
        if tools:
            body["tools"] = _tools()
        r = _http().post(REST_URL.format(model=model), params={"key": API_KEY},
                         json=body, timeout=60)
        r.raise_for_status()
        candidates = r.json().get("candidates") or []
        parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
        text = "".join(p.get("text", "") for p in parts).strip()
        calls = [p["functionCall"] for p in parts if "functionCall" in p]
        if not calls:
            return text

        contents.append({"role": "model", "parts": parts})
        responses = []
        for call in calls:
            result = dispatch(call["name"], call.get("args", {}), robot, display)
            responses.append({"functionResponse": {"name": call["name"],
                                                   "response": result}})
        contents.append({"role": "user", "parts": responses})
    return text or "(no reply)"


# ------------------------------------------------------------------ live mode
async def live_stream(in_wav: Path, out_wav: Path, model: str = LIVE_MODEL,
                      max_idle: float = 8.0, max_session: float = 90.0,
                      robot=None, display=None) -> dict:
    if not API_KEY:
        raise SystemExit("set GEMINI_API_KEY (or use --mock)")

    import websockets

    if robot is None or display is None:
        r, d = make_robot()
        robot = robot or r
        display = display or d

    rate, pcm = read_wav(in_wav)
    if rate != 16000:
        raise SystemExit("Live API input must be 16 kHz mono PCM; resample with ffmpeg")

    uri = f"{LIVE_WS}?key={API_KEY}"
    out_pcm = bytearray()
    out_rate = 24000
    text_parts: list[str] = []

    async with websockets.connect(uri, max_size=None) as ws:
        await ws.send(json.dumps({
            "setup": {
                "model": f"models/{model}",
                "generationConfig": {"responseModalities": ["AUDIO"]},
                "systemInstruction": {"parts": [{"text": build_system_prompt()}]},
                "tools": _tools(),
            }
        }))
        setup = json.loads(await asyncio.wait_for(ws.recv(), 15))
        if "error" in setup:
            raise SystemExit(f"setup failed: {setup['error']}")

        # stream 20 ms chunks, paced against a monotonic deadline
        chunk = int(16000 * 0.02) * 2   # samples * 2 bytes = 640 B
        loop = asyncio.get_running_loop()
        next_t = loop.time()
        for i in range(0, len(pcm), chunk):
            await ws.send(json.dumps({
                "realtimeInput": {
                    "audio": {
                        "mimeType": "audio/pcm;rate=16000",
                        "data": base64.b64encode(pcm[i:i + chunk]).decode(),
                    }
                }
            }))
            next_t += 0.02
            delay = next_t - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)

        started = asyncio.get_running_loop().time()
        while True:
            if loop.time() - started > max_session:   # hard cap on paid minutes
                break
            try:
                raw = await asyncio.wait_for(ws.recv(), max_idle)
            except asyncio.TimeoutError:
                break
            msg = json.loads(raw)
            if "error" in msg:
                raise SystemExit(f"live error: {msg['error']}")

            tool_call = msg.get("toolCall")
            if tool_call:
                responses = []
                for call in tool_call.get("functionCalls", []):
                    # blocking tool work must not stall the websocket loop
                    result = await asyncio.to_thread(dispatch, call["name"],
                                                    call.get("args", {}),
                                                    robot, display)
                    responses.append({"id": call.get("id"), "name": call["name"],
                                      "response": {"result": result}})
                await ws.send(json.dumps({"toolResponse": {"functionResponses": responses}}))
                continue

            sc = msg.get("serverContent")
            if not sc:
                continue
            if sc.get("interrupted"):
                out_pcm.clear()
                continue
            for part in sc.get("modelTurn", {}).get("parts", []):
                inline = part.get("inlineData")
                if inline:
                    out_pcm += base64.b64decode(inline["data"])
                    mime = inline.get("mimeType", "")
                    if "rate=" in mime:
                        out_rate = int(mime.split("rate=")[1].split(";")[0])
                elif part.get("text"):
                    text_parts.append(part["text"])
            if sc.get("turnComplete"):
                break

    if out_pcm:
        write_wav(out_wav, out_rate, bytes(out_pcm))
    return {"reply_audio_s": round(len(out_pcm) / 2 / out_rate, 2),
            "reply_text": " ".join(text_parts).strip(),
            "out": str(out_wav) if out_pcm else None}


# ------------------------------------------------------------------ mock
def mock_reply(prompt: str, robot=None, display=None) -> str:
    """Canned replies that still exercise the tool layer end to end."""
    import re

    if robot is None or display is None:
        r, d = make_robot()
        robot = robot or r
        display = display or d

    lower = prompt.lower()
    if "walk" in lower or "forward" in lower:
        dispatch("walk", {"direction": "forward", "duration_s": 0.2}, robot, display)
        display.show("ON MY WAY.", "neutral")
        return "Walking. Try to keep up."
    if any(w in lower for w in ("wave", "shimmy", "dance", "flourish", "gesture")):
        gesture = "wave" if "wave" in lower else "shimmy"
        dispatch("flourish", {"gesture": gesture}, robot, display)
        return "How's this?"
    if "stop" in lower:
        dispatch("stop", {}, robot, display)
        return "Stopped."
    if "face" in lower or "screen" in lower:
        display.show("HELLO, CREW.", "humorous")
        return "It's on the screen."
    if re.search(r"\b(hi|hello)\b", lower):
        display.show("HELLO.", "neutral")
        return f"Hello. TARS online. Humor {get_personality().humor} percent."
    return random.choice(MOCK_LINES + [
        f"Humor setting is at {get_personality().humor} percent. You've been warned."])


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", help="one-shot text prompt")
    ap.add_argument("--live", type=Path, metavar="IN_WAV",
                    help="stream this 16 kHz wav through the Live API")
    ap.add_argument("--out", type=Path, default=Path("tars_reply.wav"))
    ap.add_argument("--mock", action="store_true", help="no network, canned replies")
    ap.add_argument("--model", default=None, help="override text/live model")
    ap.add_argument("--serial", default=None,
                    help="ESP32 port (e.g. /dev/ttyUSB0); omit to mock the robot")
    args = ap.parse_args()

    robot, display = make_robot(args.serial)

    if args.text:
        if args.mock:
            print(mock_reply(args.text, robot, display))
        else:
            print(text_chat(args.text, args.model or MODEL, robot=robot, display=display))
    elif args.live:
        if args.mock:
            write_wav(args.out, 24000, beep())
            display.show("MOCK REPLY", "neutral")
            print(f"[mock] streamed {args.live} -> wrote {args.out}")
        else:
            result = asyncio.run(live_stream(args.live, args.out,
                                            args.model or LIVE_MODEL,
                                            robot=robot, display=display))
            print(json.dumps(result, indent=2))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
