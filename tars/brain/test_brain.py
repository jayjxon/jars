#!/usr/bin/env python3
"""Brain unit tests: Gemini bridge, tool layer, MCP server and persona.

Everything here runs offline with the standard library only: the REST
session, the Live websocket and the ESP32 serial port are faked, so no API
key, network, hardware or third-party package is needed.

    python3 -m unittest discover -s tars/brain -p 'test_*.py'
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import sys
import tempfile
import types
import unittest
import wave
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "mcp"))

import gemini_live  # noqa: E402
import tars_mcp  # noqa: E402
import tars_tools  # noqa: E402
from personality import (Personality, dial_guidance, get_personality,  # noqa: E402
                         reset_personality, set_dials)
from tars_persona import (INTERJECT_PROMPT, WAKE_WORD,  # noqa: E402
                          build_system_prompt)
from tars_tools import (FLOURISHES, TOOLS, RobotLink, dispatch,  # noqa: E402
                        gemini_tools, layout_collisions, make_robot, mcp_tools,
                        validate_motion)


# ------------------------------------------------------------------ helpers
def _wav_data(rate=16000, seconds=0.04, channels=1, sampwidth=2):
    frames = int(rate * seconds)
    return b"\x00" * (frames * channels * sampwidth)


def _write_wav(path, rate=16000, seconds=0.04, channels=1, sampwidth=2):
    data = _wav_data(rate, seconds, channels, sampwidth)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(sampwidth)
        w.setframerate(rate)
        w.writeframes(data)
    return data


class _FakeResponse:
    def __init__(self, payload, status=200):
        self.payload, self.status = payload, status

    def raise_for_status(self):
        if self.status >= 400:
            raise RuntimeError(f"HTTP {self.status}")

    def json(self):
        return self.payload


class _FakeSession:
    """Records POSTs and replays canned REST responses in order."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, params=None, json=None, timeout=None):
        self.calls.append({"url": url, "params": params, "json": json,
                           "timeout": timeout})
        item = self.responses.pop(0)
        return item if isinstance(item, _FakeResponse) else _FakeResponse(item)


def _reply_text(text):
    return {"candidates": [{"content": {"parts": [{"text": text}]}}]}


def _reply_call(name, args):
    return {"candidates": [{"content": {"parts": [
        {"functionCall": {"name": name, "args": args}}]}}]}


class _FakeWS:
    def __init__(self, incoming):
        self.incoming = list(incoming)
        self.sent = []

    async def send(self, data):
        self.sent.append(json.loads(data))

    async def recv(self):
        if not self.incoming:
            raise asyncio.TimeoutError   # idle: live_stream stops cleanly
        item = self.incoming.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item if isinstance(item, str) else json.dumps(item)


class _FakeConnect:
    def __init__(self, ws, uri):
        self.ws, self.uri = ws, uri

    async def __aenter__(self):
        return self.ws

    async def __aexit__(self, *exc):
        return False


class _FakeWebsockets(types.ModuleType):
    def __init__(self, ws):
        super().__init__("websockets")
        self.ws, self.uri = ws, None

    def connect(self, uri, max_size=None):
        self.uri = uri
        return _FakeConnect(self.ws, uri)


class FakeSerialTimeout(Exception):
    pass


class FakeSerial:
    def __init__(self, port, baud, timeout=None):
        self.port, self.baud, self.timeout = port, baud, timeout
        self.writes = []
        self.fail_writes = False

    def write(self, data):
        if self.fail_writes:
            raise FakeSerialTimeout("write timed out")
        self.writes.append(data)


def _install_serial():
    mod = types.ModuleType("serial")
    mod.Serial = FakeSerial
    mod.SerialTimeoutException = FakeSerialTimeout
    sys.modules["serial"] = mod


def _restore_module(name, saved):
    if saved is None:
        sys.modules.pop(name, None)
    else:
        sys.modules[name] = saved


class _Quiet(unittest.TestCase):
    """Silence the console face and the mock MCU chatter during a test."""

    def setUp(self):
        super().setUp()
        self._out, self._err = io.StringIO(), io.StringIO()
        self._stdout_cm = redirect_stdout(self._out)
        self._stderr_cm = redirect_stderr(self._err)
        self._stdout_cm.__enter__()
        self._stderr_cm.__enter__()

    def tearDown(self):
        self._stderr_cm.__exit__(None, None, None)
        self._stdout_cm.__exit__(None, None, None)
        super().tearDown()


# ------------------------------------------------------------------ REST
class TextChatTests(_Quiet):
    def setUp(self):
        super().setUp()
        self._saved_key = gemini_live.API_KEY
        self._saved_http = gemini_live._HTTP
        gemini_live.API_KEY = "test-key"
        self.robot, self.display = make_robot()
        reset_personality()
        self.addCleanup(self._restore)

    def _restore(self):
        gemini_live.API_KEY = self._saved_key
        gemini_live._HTTP = self._saved_http
        reset_personality()

    def test_requires_a_key(self):
        gemini_live.API_KEY = ""
        with self.assertRaises(SystemExit):
            gemini_live.text_chat("hello", robot=self.robot, display=self.display)

    def test_text_turn_sends_persona_tools_and_config(self):
        session = _FakeSession([_reply_text("All systems nominal.")])
        gemini_live._HTTP = session
        reply = gemini_live.text_chat("status?", robot=self.robot,
                                     display=self.display)
        self.assertEqual(reply, "All systems nominal.")
        call = session.calls[0]
        self.assertIn("gemini-3.8-flash:generateContent", call["url"])
        self.assertEqual(call["params"], {"key": "test-key"})
        self.assertEqual(call["timeout"], 60)
        body = call["json"]
        self.assertIn("TARS", body["systemInstruction"]["parts"][0]["text"])
        self.assertEqual(body["contents"],
                         [{"role": "user", "parts": [{"text": "status?"}]}])
        self.assertEqual(body["generationConfig"],
                         {"temperature": 0.9, "maxOutputTokens": 200})
        self.assertIn("functionDeclarations", body["tools"][0])

    def test_model_override_reaches_the_url(self):
        session = _FakeSession([_reply_text("ok")])
        gemini_live._HTTP = session
        gemini_live.text_chat("hi", model="custom-model", robot=self.robot,
                              display=self.display)
        self.assertIn("custom-model:generateContent", session.calls[0]["url"])

    def test_history_is_capped_to_the_last_ten_turns(self):
        history = [("user" if i % 2 == 0 else "model", f"m{i}") for i in range(15)]
        session = _FakeSession([_reply_text("ok")])
        gemini_live._HTTP = session
        gemini_live.text_chat("now", history=history, robot=self.robot,
                              display=self.display)
        contents = session.calls[0]["json"]["contents"]
        self.assertEqual(len(contents), 11)          # 10 history + the prompt
        self.assertEqual(contents[0]["parts"][0]["text"], "m5")
        self.assertEqual(contents[-1], {"role": "user", "parts": [{"text": "now"}]})

    def test_tools_can_be_disabled(self):
        session = _FakeSession([_reply_text("ok")])
        gemini_live._HTTP = session
        gemini_live.text_chat("hi", robot=self.robot, display=self.display,
                              tools=False)
        self.assertNotIn("tools", session.calls[0]["json"])

    def test_tool_loop_dispatches_and_feeds_the_result_back(self):
        session = _FakeSession([
            _reply_call("walk", {"direction": "forward", "duration_s": 0.5}),
            _reply_text("Moving."),
        ])
        gemini_live._HTTP = session
        reply = gemini_live.text_chat("walk", robot=self.robot,
                                      display=self.display)
        self.assertEqual(reply, "Moving.")
        self.assertIn("WALK F", self.robot.log)
        self.assertIn("STOP", self.robot.log)        # mock duration stops at once
        self.assertEqual(len(session.calls), 2)
        contents = session.calls[1]["json"]["contents"]
        self.assertEqual(contents[1]["role"], "model")
        self.assertEqual(contents[2]["role"], "user")
        response = contents[2]["parts"][0]["functionResponse"]
        self.assertEqual(response["name"], "walk")
        self.assertTrue(response["response"]["ok"])

    def test_tool_loop_is_bounded(self):
        session = _FakeSession([_reply_call("get_status", {})] * 5)
        gemini_live._HTTP = session
        reply = gemini_live.text_chat("loop", robot=self.robot,
                                      display=self.display)
        self.assertEqual(reply, "(no reply)")
        self.assertEqual(len(session.calls), 5)

    def test_empty_candidates_return_empty_text(self):
        session = _FakeSession([{"candidates": []}])
        gemini_live._HTTP = session
        self.assertEqual(gemini_live.text_chat("hi", robot=self.robot,
                                              display=self.display), "")

    def test_http_error_propagates(self):
        gemini_live._HTTP = _FakeSession([_FakeResponse({}, status=500)])
        with self.assertRaises(RuntimeError):
            gemini_live.text_chat("hi", robot=self.robot, display=self.display)


# ------------------------------------------------------------------ Live
class LiveStreamTests(_Quiet):
    def setUp(self):
        super().setUp()
        self._saved_key = gemini_live.API_KEY
        gemini_live.API_KEY = "test-key"
        self.addCleanup(setattr, gemini_live, "API_KEY", self._saved_key)
        self.robot, self.display = make_robot()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.in_wav = self.dir / "in.wav"
        self.out_wav = self.dir / "out.wav"
        _write_wav(self.in_wav)

    def _install_ws(self, incoming):
        ws = _FakeWS(incoming)
        mod = _FakeWebsockets(ws)
        saved = sys.modules.get("websockets")
        sys.modules["websockets"] = mod
        self.addCleanup(_restore_module, "websockets", saved)
        return ws, mod

    def _run(self, incoming):
        ws, mod = self._install_ws(incoming)
        result = asyncio.run(gemini_live.live_stream(
            self.in_wav, self.out_wav, robot=self.robot, display=self.display))
        return result, ws, mod

    def test_audio_roundtrip_writes_the_reply_wav(self):
        pcm = b"\x01\x00" * 2400              # 4800 B = 0.1 s at 24 kHz
        incoming = [
            {"setupComplete": {}},
            {"serverContent": {"modelTurn": {"parts": [
                {"inlineData": {"mimeType": "audio/pcm;rate=24000",
                                "data": base64.b64encode(pcm).decode()}}]}}},
            {"serverContent": {"turnComplete": True}},
        ]
        result, ws, mod = self._run(incoming)
        self.assertEqual(result["reply_audio_s"], 0.1)
        self.assertEqual(result["out"], str(self.out_wav))
        with wave.open(str(self.out_wav), "rb") as w:
            self.assertEqual(w.getframerate(), 24000)
            self.assertEqual(w.readframes(w.getnframes()), pcm)
        setup = ws.sent[0]["setup"]
        self.assertEqual(setup["model"], f"models/{gemini_live.LIVE_MODEL}")
        self.assertEqual(setup["generationConfig"]["responseModalities"],
                         ["AUDIO"])
        self.assertIn("TARS", setup["systemInstruction"]["parts"][0]["text"])
        self.assertIn("functionDeclarations", setup["tools"][0])
        self.assertIn("key=test-key", mod.uri)
        chunks = [m for m in ws.sent if "realtimeInput" in m]
        self.assertEqual(len(chunks), 2)     # 1280 B of input / 640 B chunks
        self.assertEqual(base64.b64decode(
            chunks[0]["realtimeInput"]["audio"]["data"]), b"\x00" * 640)

    def test_tool_call_runs_and_answers_on_the_socket(self):
        incoming = [
            {"setupComplete": {}},
            {"toolCall": {"functionCalls": [
                {"id": "c1", "name": "set_face",
                 "args": {"text": "HI", "mood": "humorous"}}]}},
            {"serverContent": {"turnComplete": True}},
        ]
        result, ws, _ = self._run(incoming)
        responses = [m for m in ws.sent if "toolResponse" in m]
        self.assertEqual(len(responses), 1)
        answer = responses[0]["toolResponse"]["functionResponses"][0]
        self.assertEqual(answer["id"], "c1")
        self.assertEqual(answer["name"], "set_face")
        self.assertTrue(answer["response"]["result"]["ok"])
        self.assertEqual(self.display.text, "HI")
        self.assertEqual(self.display.mood, "humorous")
        self.assertIsNone(result["out"])
        self.assertEqual(result["reply_text"], "")

    def test_text_parts_are_collected(self):
        incoming = [
            {"setupComplete": {}},
            {"serverContent": {"modelTurn": {"parts": [
                {"text": "Hello"}, {"text": "crew."}]},
                "turnComplete": True}},
        ]
        result, _, _ = self._run(incoming)
        self.assertEqual(result["reply_text"], "Hello crew.")
        self.assertIsNone(result["out"])

    def test_interruption_discards_the_buffered_audio(self):
        first = b"\x01\x00" * 100
        second = b"\x02\x00" * 50
        incoming = [
            {"setupComplete": {}},
            {"serverContent": {"modelTurn": {"parts": [
                {"inlineData": {"mimeType": "audio/pcm;rate=24000",
                                "data": base64.b64encode(first).decode()}}]}}},
            {"serverContent": {"interrupted": True}},
            {"serverContent": {"modelTurn": {"parts": [
                {"inlineData": {"mimeType": "audio/pcm;rate=24000",
                                "data": base64.b64encode(second).decode()}}]}}},
            {"serverContent": {"turnComplete": True}},
        ]
        self._run(incoming)
        with wave.open(str(self.out_wav), "rb") as w:
            self.assertEqual(w.readframes(w.getnframes()), second)

    def test_setup_error_exits(self):
        with self.assertRaises(SystemExit):
            self._run([{"error": {"code": 400, "message": "bad key"}}])

    def test_live_error_exits(self):
        with self.assertRaises(SystemExit):
            self._run([{"setupComplete": {}},
                       {"error": {"code": 500, "message": "boom"}}])

    def test_rejects_non_16khz_input(self):
        _write_wav(self.in_wav, rate=8000)
        self._install_ws([])
        with self.assertRaises(SystemExit):
            asyncio.run(gemini_live.live_stream(
                self.in_wav, self.out_wav, robot=self.robot, display=self.display))

    def test_requires_a_key(self):
        gemini_live.API_KEY = ""
        with self.assertRaises(SystemExit):
            asyncio.run(gemini_live.live_stream(
                self.in_wav, self.out_wav, robot=self.robot, display=self.display))


# ------------------------------------------------------------------ wav
class WavTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_beep_roundtrips_through_wav(self):
        pcm = gemini_live.beep(rate=8000, seconds=0.01)
        self.assertEqual(len(pcm), 160)      # 80 samples * 2 bytes
        path = self.dir / "beep.wav"
        gemini_live.write_wav(path, 8000, pcm)
        self.assertEqual(gemini_live.read_wav(path), (8000, pcm))

    def test_read_wav_rejects_stereo(self):
        path = self.dir / "stereo.wav"
        _write_wav(path, channels=2)
        with self.assertRaises(SystemExit):
            gemini_live.read_wav(path)

    def test_read_wav_rejects_8bit(self):
        path = self.dir / "8bit.wav"
        _write_wav(path, sampwidth=1)
        with self.assertRaises(SystemExit):
            gemini_live.read_wav(path)

    def test_read_wav_rejects_odd_rate_at_the_bridge(self):
        path = self.dir / "22k.wav"
        _write_wav(path, rate=22050)
        self.assertEqual(gemini_live.read_wav(path)[0], 22050)


# ------------------------------------------------------------------ serial
class SerialLinkTests(_Quiet):
    def setUp(self):
        super().setUp()
        saved = sys.modules.get("serial")
        _install_serial()
        self.addCleanup(_restore_module, "serial", saved)
        self.robot = RobotLink(port="/dev/ttyFAKE", mock=False)

    def test_opens_the_port_and_writes_lines(self):
        self.assertEqual(self.robot.ser.port, "/dev/ttyFAKE")
        self.assertEqual(self.robot.ser.baud, 115200)
        self.assertEqual(self.robot.ser.timeout, 1)
        self.assertEqual(self.robot.send("STOP"), {"ok": True, "sent": "STOP"})
        self.assertEqual(self.robot.ser.writes, [b"STOP\n"])
        self.assertEqual(self.robot.last_command, "STOP")

    def test_walk_with_duration_schedules_a_stop(self):
        class FakeTimer:
            instances = []

            def __init__(self, interval, function, args=None, kwargs=None):
                self.interval, self.function = interval, function
                self.daemon = False
                FakeTimer.instances.append(self)

            def start(self):
                pass

            def fire(self):
                self.function()

        FakeTimer.instances.clear()
        with mock.patch.object(tars_tools.threading, "Timer", FakeTimer):
            out = self.robot.walk("forward", 2.5)
        self.assertEqual(out["stop_scheduled_s"], 2.5)
        self.assertTrue(self.robot.walking)
        self.assertEqual(FakeTimer.instances[-1].interval, 2.5)
        FakeTimer.instances[-1].fire()       # what the timer thread would do
        self.assertFalse(self.robot.walking)
        self.assertEqual(self.robot.ser.writes, [b"WALK F\n", b"STOP\n"])

    def test_walk_without_duration_keeps_walking(self):
        out = self.robot.walk("backward")
        self.assertNotIn("stopped", out)
        self.assertTrue(self.robot.walking)
        self.assertEqual(self.robot.ser.writes, [b"WALK B\n"])

    def test_write_timeout_propagates(self):
        self.robot.ser.fail_writes = True
        with self.assertRaises(FakeSerialTimeout):
            self.robot.send("STOP")

    def test_mock_robot_never_opens_a_port(self):
        robot, _ = make_robot()
        self.assertTrue(robot.mock)
        self.assertIsNone(robot.ser)
        self.assertTrue(robot.status()["mock"])


# ------------------------------------------------------------------ MCP
class McpServerTests(_Quiet):
    def setUp(self):
        super().setUp()
        reset_personality()
        self.addCleanup(reset_personality)
        self._robot = tars_mcp.robot
        self.addCleanup(setattr, tars_mcp, "robot", self._robot)

    def _request(self, method, params=None, mid=7):
        return {"jsonrpc": "2.0", "id": mid, "method": method,
                "params": params or {}}

    def _call(self, name, arguments):
        return tars_mcp.handle(self._request(
            "tools/call", {"name": name, "arguments": arguments}))

    def test_initialize_negotiates_the_protocol_version(self):
        out = tars_mcp.handle(self._request(
            "initialize", {"protocolVersion": "2024-11-05"}))
        self.assertEqual(out["result"]["protocolVersion"], "2024-11-05")
        self.assertEqual(out["result"]["serverInfo"]["name"], "tars")
        out = tars_mcp.handle(self._request(
            "initialize", {"protocolVersion": "bogus"}))
        self.assertEqual(out["result"]["protocolVersion"],
                         tars_mcp.PROTOCOL_VERSION)

    def test_ping_and_notifications(self):
        self.assertEqual(tars_mcp.handle(self._request("ping"))["result"], {})
        self.assertIsNone(tars_mcp.handle(
            self._request("notifications/initialized")))

    def test_tools_list_matches_the_registry(self):
        out = tars_mcp.handle(self._request("tools/list"))
        tools = {t["name"]: t for t in out["result"]["tools"]}
        self.assertEqual(set(tools), {t["name"] for t in TOOLS})
        self.assertIn("inputSchema", tools["walk"])

    def test_tools_call_roundtrip(self):
        out = self._call("set_face", {"text": "HELLO", "mood": "alert"})
        self.assertFalse(out["result"]["isError"])
        payload = json.loads(out["result"]["content"][0]["text"])
        self.assertEqual(payload, {"ok": True, "text": "HELLO", "mood": "alert"})

    def test_tools_call_reports_a_bad_pose(self):
        out = self._call("set_pose", {"swing_left_deg": 999,
                                     "swing_right_deg": 0})
        self.assertTrue(out["result"]["isError"])
        self.assertIn("outside", out["result"]["content"][0]["text"])

    def test_tools_call_reports_an_unknown_tool(self):
        out = self._call("moonwalk", {})
        self.assertTrue(out["result"]["isError"])
        self.assertIn("unknown tool", out["result"]["content"][0]["text"])

    def test_tools_call_wraps_a_missing_argument(self):
        out = self._call("set_lift", {})
        self.assertTrue(out["result"]["isError"])
        self.assertIn("KeyError", out["result"]["content"][0]["text"])

    def test_tools_call_wraps_a_serial_timeout(self):
        saved = sys.modules.get("serial")
        _install_serial()
        self.addCleanup(_restore_module, "serial", saved)
        robot = RobotLink(port="/dev/ttyFAKE", mock=False)
        robot.ser.fail_writes = True
        tars_mcp.robot = robot
        out = self._call("stop", {})
        self.assertTrue(out["result"]["isError"])
        self.assertIn("FakeSerialTimeout",
                      out["result"]["content"][0]["text"])

    def test_unknown_method_is_a_jsonrpc_error(self):
        out = tars_mcp.handle(self._request("tools/nope"))
        self.assertEqual(out["error"]["code"], -32601)

    def test_main_loop_roundtrip_and_parse_error(self):
        stdin = io.StringIO(
            '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}\n'
            "not json\n"
            '{"jsonrpc":"2.0","id":2,"method":"ping"}\n'
            '{"jsonrpc":"2.0","id":3,"method":"notifications/initialized"}\n')
        stdout = io.StringIO()
        with mock.patch("sys.stdin", stdin), redirect_stdout(stdout):
            tars_mcp.main()
        replies = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertEqual(len(replies), 3)    # the notification gets no reply
        self.assertEqual(replies[0]["id"], 1)
        self.assertEqual(replies[1]["error"]["code"], -32700)
        self.assertIsNone(replies[1]["id"])
        self.assertEqual(replies[2], {"jsonrpc": "2.0", "id": 2, "result": {}})


# ------------------------------------------------------------------ persona
class PersonaSnapshotTests(unittest.TestCase):
    def setUp(self):
        reset_personality()
        self.addCleanup(reset_personality)

    def test_default_dial_block_is_snapshotted(self):
        prompt = build_system_prompt(Personality())
        self.assertIn("Personality dials (humor 75% | honesty 100% | "
                      "discretion 50%)", prompt)
        self.assertIn("- Humor 75%: Dry one-liners are welcome. Deliver them "
                      "flat; never explain the joke.", prompt)
        self.assertIn("- Honesty 100%: Blunt. Name the bad idea, the weak "
                      "assumption and the odds, even when nobody asked. One "
                      "sentence of truth beats a paragraph of agreement.", prompt)
        self.assertIn("- Discretion 50%: Answer what was asked. Add detail "
                      "only when it changes the decision.", prompt)

    def test_extreme_dial_block_is_snapshotted(self):
        prompt = build_system_prompt(Personality(humor=0, honesty=0,
                                                discretion=100))
        self.assertIn("- Humor 0%: Play it straight. No jokes, no asides; "
                      "answer like a mission log.", prompt)
        self.assertIn("- Honesty 0%: Diplomatic. Soften the wording and lead "
                      "with what works, but never call a bad plan good and "
                      "never invent facts.", prompt)
        self.assertIn("- Discretion 100%: Guarded. Give the minimum that "
                      "actually answers the question; do not volunteer names, "
                      "numbers, speculation or private context.", prompt)

    def test_only_the_dial_lines_change_with_the_dials(self):
        quiet = build_system_prompt(Personality(humor=0, honesty=0,
                                               discretion=0))
        loud = build_system_prompt(Personality(humor=100, honesty=100,
                                              discretion=100))
        dial_prefixes = ("Personality dials (", "- Humor", "- Honesty",
                         "- Discretion")

        def body(text):
            return [line for line in text.splitlines()
                    if not line.startswith(dial_prefixes)]

        def dials(text):
            return [line for line in text.splitlines()
                    if line.startswith(dial_prefixes)]

        self.assertEqual(body(quiet), body(loud))
        self.assertNotEqual(dials(quiet), dials(loud))
        self.assertEqual(len(dials(quiet)), 4)

    def test_band_boundaries(self):
        cases = {
            "humor": [(0, "Play it straight"), (20, "Play it straight"),
                      (21, "Mostly straight"), (45, "Mostly straight"),
                      (46, "Dry one-liners"), (75, "Dry one-liners"),
                      (76, "Lean into deadpan"), (100, "Lean into deadpan")],
            "honesty": [(0, "Diplomatic"), (20, "Diplomatic"),
                        (21, "Polite and indirect"), (45, "Polite and indirect"),
                        (46, "Say it plainly"), (75, "Say it plainly"),
                        (76, "Blunt"), (100, "Blunt")],
            "discretion": [(0, "Open book"), (20, "Open book"),
                           (21, "Helpful, but let the crew lead"),
                           (45, "Helpful, but let the crew lead"),
                           (46, "Answer what was asked"),
                           (75, "Answer what was asked"),
                           (76, "Guarded"), (100, "Guarded")],
        }
        for name, pairs in cases.items():
            for value, needle in pairs:
                self.assertIn(needle, dial_guidance(name, value),
                              f"{name}={value}")

    def test_guidance_uses_four_distinct_bands(self):
        for name in ("humor", "honesty", "discretion"):
            texts = {dial_guidance(name, v) for v in (0, 25, 50, 80, 100)}
            self.assertEqual(len(texts), 4, name)

    def test_unknown_dial_raises(self):
        with self.assertRaises(ValueError):
            dial_guidance("ego", 50)

    def test_prompt_is_recomposed_from_the_singleton(self):
        set_dials(humor=0)
        self.assertIn("Play it straight", build_system_prompt())
        set_dials(humor=100)
        self.assertIn("Lean into deadpan", build_system_prompt())

    def test_explicit_personality_does_not_mutate_the_singleton(self):
        build_system_prompt(Personality(humor=0, honesty=0, discretion=0))
        self.assertEqual(get_personality().as_dict(),
                         {"humor": 75, "honesty": 100, "discretion": 50})

    def test_interject_prompt_and_wake_word(self):
        self.assertEqual(WAKE_WORD, "hey tars")
        rendered = INTERJECT_PROMPT.format(transcript="A: hi\nB: hello")
        self.assertIn("A: hi\nB: hello", rendered)
        self.assertIn("YES or NO", rendered)
        self.assertLess(len(build_system_prompt()), 6000)


# ------------------------------------------------------------------ registry
class ToolRegistryTests(unittest.TestCase):
    def test_names_are_unique_and_complete(self):
        expected = {"walk", "stop", "set_pose", "set_lift", "set_face",
                    "flourish", "get_status", "set_personality"}
        names = [t["name"] for t in TOOLS]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(set(names), expected)

    def test_every_tool_is_well_formed(self):
        for tool in TOOLS:
            self.assertTrue(tool["description"])
            params = tool["parameters"]
            self.assertEqual(params["type"], "object")
            for required in params.get("required", []):
                self.assertIn(required, params.get("properties", {}))

    def test_gemini_conversion(self):
        declarations = gemini_tools()
        self.assertEqual(len(declarations), 1)
        decls = declarations[0]["functionDeclarations"]
        self.assertEqual(len(decls), len(TOOLS))
        walk = {d["name"]: d for d in decls}["walk"]["parameters"]
        self.assertEqual(walk["type"], "OBJECT")
        self.assertEqual(walk["properties"]["direction"]["type"], "STRING")
        self.assertEqual(walk["properties"]["direction"]["enum"],
                         ["forward", "backward"])
        self.assertEqual(walk["required"], ["direction"])
        self.assertEqual(walk["properties"]["duration_s"]["minimum"], 0.5)
        self.assertEqual(walk["properties"]["duration_s"]["maximum"], 60)

    def test_mcp_conversion_matches_the_registry(self):
        mcp = {t["name"]: t for t in mcp_tools()}
        registry = {t["name"]: t for t in TOOLS}
        for name, tool in registry.items():
            self.assertEqual(mcp[name]["inputSchema"], tool["parameters"])
            self.assertEqual(mcp[name]["description"], tool["description"])

    def test_flourish_enum_matches_the_backend(self):
        flourish = next(t for t in TOOLS if t["name"] == "flourish")
        self.assertEqual(flourish["parameters"]["properties"]["gesture"]["enum"],
                         list(FLOURISHES))


# ------------------------------------------------------------------ dispatch
class ToolDispatchTests(_Quiet):
    def setUp(self):
        super().setUp()
        reset_personality()
        self.addCleanup(reset_personality)
        self.robot, self.display = make_robot()

    def _call(self, name, args):
        return dispatch(name, args, self.robot, self.display)

    def test_walk_and_stop_track_state(self):
        out = self._call("walk", {"direction": "forward"})
        self.assertTrue(out["ok"])
        self.assertTrue(self.robot.walking)
        self.assertEqual(self.robot.last_command, "WALK F")
        self._call("stop", {})
        self.assertFalse(self.robot.walking)

    def test_walk_backward_with_duration_stops_immediately_in_mock(self):
        out = self._call("walk", {"direction": "backward", "duration_s": 2})
        self.assertIn("stopped", out)
        self.assertEqual(self.robot.log, ["WALK B", "STOP"])
        self.assertFalse(self.robot.walking)

    def test_pose_accepts_the_envelope(self):
        for left, right in ((166, -166), (-166, 166), (0, 0)):
            self.assertTrue(self._call("set_pose", {
                "swing_left_deg": left, "swing_right_deg": right})["ok"])

    def test_pose_rejects_out_of_envelope(self):
        out = self._call("set_pose", {"swing_left_deg": 167,
                                      "swing_right_deg": 0})
        self.assertFalse(out["ok"])
        self.assertIn("outside", out["error"])
        self.assertEqual(self.robot.log, [])     # nothing reached the MCU

    def test_roll_limits_are_asymmetric(self):
        # Left rolls inward at -8 (torso-limited) but outward to +28.6.
        out = self._call("set_pose", {"swing_left_deg": 0,
                                      "swing_right_deg": 0,
                                      "roll_left_deg": -9})
        self.assertFalse(out["ok"])
        self.assertTrue(out["pose"]["ok"])
        self.assertFalse(out["roll"]["ok"])
        out = self._call("set_pose", {"swing_left_deg": 0,
                                      "swing_right_deg": 0,
                                      "roll_left_deg": -8,
                                      "roll_right_deg": 8})
        self.assertTrue(out["ok"])
        self.assertFalse(validate_motion(0, 0, None, -8, 8))

    def test_lift_limits(self):
        self.assertTrue(self._call("set_lift", {"lift_mm": 25})["ok"])
        out = self._call("set_lift", {"lift_mm": 25.1})
        self.assertFalse(out["ok"])
        self.assertIn("outside", out["error"])

    def test_every_flourish_is_accepted(self):
        for gesture in FLOURISHES:
            self.assertTrue(self._call("flourish", {"gesture": gesture})["ok"],
                            gesture)

    def test_unknown_flourish_is_rejected(self):
        out = self._call("flourish", {"gesture": "moonwalk"})
        self.assertFalse(out["ok"])
        self.assertIn("unknown flourish", out["error"])

    def test_face_truncates_to_forty_characters(self):
        out = self._call("set_face", {"text": "X" * 60})
        self.assertTrue(out["ok"])
        self.assertEqual(len(out["text"]), 40)
        self.assertEqual(self.display.text, "X" * 40)
        self.assertEqual(out["mood"], "neutral")

    def test_face_keeps_the_mood(self):
        out = self._call("set_face", {"text": "ALERT", "mood": "alert"})
        self.assertEqual((out["text"], out["mood"]), ("ALERT", "alert"))

    def test_status_shape(self):
        self._call("walk", {"direction": "forward"})
        status = self._call("get_status", {})
        self.assertEqual(set(status), {"battery_v", "tilt_deg", "walking",
                                       "last_command", "mock"})
        self.assertTrue(status["walking"])
        self.assertTrue(status["mock"])
        self.assertIsNone(status["battery_v"])

    def test_unknown_tool(self):
        out = self._call("teleport", {})
        self.assertFalse(out["ok"])
        self.assertIn("unknown tool", out["error"])

    def test_personality_tool_partial_update(self):
        out = self._call("set_personality", {"humor": 10})
        self.assertTrue(out["ok"])
        self.assertEqual(out["personality"], {"humor": 10, "honesty": 100,
                                              "discretion": 50})
        self.assertIn("humor 10%", out["summary"])
        self.assertEqual(get_personality().humor, 10)

    def test_personality_tool_rejects_bad_input(self):
        before = get_personality().as_dict()
        self.assertFalse(self._call("set_personality", {"ego": 5})["ok"])
        self.assertFalse(self._call("set_personality", {"humor": "hot"})["ok"])
        self.assertEqual(get_personality().as_dict(), before)

    def test_missing_required_argument_raises(self):
        # The Gemini loop does not guard this; the MCP server wraps it.
        with self.assertRaises(KeyError):
            self._call("set_lift", {})
        with self.assertRaises(KeyError):
            self._call("set_pose", {"swing_left_deg": 0})

    def test_layout_has_no_collisions(self):
        self.assertEqual(layout_collisions(), [])


if __name__ == "__main__":
    unittest.main()
