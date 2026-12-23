# Testing TARS-mini

Two layers: an automated suite that needs nothing but `python3`, and manual
tests that need a real Gemini key, a real microphone/speaker, or the robot.

Rules that apply everywhere:

- **Never print, paste or commit the API key.** Pass it through the
  environment and check for it with `test -n`, as below.
- The automated suite never touches the network, a serial port or a servo.
  A green run says the code's logic is intact; it says nothing about the real
  Gemini schema, audio quality, servo direction or latency.
- Do not run trainings while testing the brain; the sim and firmware are
  separate workstreams.

## Automated suite (no key, no hardware, no extra packages)

```bash
python3 -m unittest discover -s tars/brain -p 'test_*.py' -v
```

Expected: **77 tests, OK** (66 in `test_brain.py`, 11 in
`test_personality.py`), in well under a second. Any Python 3.10+ works; the
repo pins 3.12 in the flake.

`test_brain.py` fakes the three boundaries instead of mocking the code under
test:

| Boundary | Fake | Covered |
|---|---|---|
| Gemini REST | `_FakeSession` records the POST body and replays canned replies | system prompt + tools + generation config in the request, model override in the URL, 10-turn history cap, tool-call loop and its 5-round bound, `tools=False`, empty candidates, HTTP errors |
| Gemini Live WebSocket | `_FakeWebsockets`/`_FakeWS` injected as `sys.modules["websockets"]` | setup frame (model, AUDIO modality, persona, tools), 20 ms realtime input chunking, audio assembly into the reply wav, text parts, interruption discarding buffered audio, setup/live errors, non-16 kHz input, missing key |
| MCU serial | `FakeSerial` injected as `sys.modules["serial"]` | port/baud/timeout opening, newline-terminated writes, walking state, duration timer scheduling `STOP`, write timeout propagating |
| MCP stdio | real `tars_mcp.handle()` plus a piped `main()` | initialize version negotiation, ping, notifications, tools/list, tools/call success, bad pose, unknown tool, missing argument, serial timeout, unknown method, parse error |
| Persona | snapshot assertions | exact dial-block wording at defaults and extremes, band boundaries at 20/21/45/46/75/76, only dial lines change between settings, prompt recomposition, singleton not mutated |

Also covered: wav helpers (roundtrip, stereo/8-bit rejection), the tool
registry (unique names, required keys exist, Gemini schema conversion, MCP
schema parity, flourish enum), and dispatch (every tool, envelope boundaries,
asymmetric hip-roll limits, 40-character face truncation, status shape,
personality clamping, unknown tool, missing-argument behaviour, layout
collisions).

Run one class while iterating:

```bash
python3 -m unittest test_brain.ToolDispatchTests -v   # from tars/brain
```

## What needs something real

| Test | Needs | Minimal manual test |
|---|---|---|
| Key is wired up | key | `test -n "${GEMINI_API_KEY:-}" && echo present \|\| echo absent` |
| One text turn | key, network | `gemini_live.py --text` |
| Tool-driving turn | key, network; MCU optional | ask it to walk, watch stderr or the serial line |
| Live audio roundtrip | key, network, mic, speaker | record 3 s, stream it, play the reply |
| Latency | key, network, mic, speaker | time the text and live commands |
| Voice audition | key, speaker | listen across dial settings |
| MCP client | nothing (hardware optional) | pipe JSON-RPC by hand, then point a client at it |
| Real motion | ESP32, servos, power | the hardware checklist below |

Dependencies for all of these: `nix develop .#brain` (or `nix develop`).
The system `python3` has no `requests`, `websockets` or `pyserial`.

### 1. Key present (never echo it)

```bash
test -n "${GEMINI_API_KEY:-}" && echo "key: present" || echo "key: absent"
# in a fresh shell, load it without leaving it in history:
read -rs GEMINI_API_KEY && export GEMINI_API_KEY
```

If it is absent, stop here: every Gemini test below needs it. A 400/401/403
from the API means a bad or expired key, not a code bug.

### 2. One text turn, no tools in the loop

```bash
python tars/brain/gemini_live.py --text "Introduce yourself in one line."
```

Pass: one to three short sentences in TARS's register - no "Certainly!",
no "As an AI", no offer of further help. The reply is spoken-style text, not
an essay.

### 3. A tool-driving text turn

```bash
# mock MCU: commands print as "[mcu] WALK F" on stderr
python tars/brain/gemini_live.py --text "Walk forward for one second, then stop."

# real MCU
python tars/brain/gemini_live.py --text "Walk forward for one second, then stop." \
    --serial /dev/ttyUSB0
```

Pass: the model actually calls `walk`/`stop` (you see the MCU lines or the
robot moves), and it does not claim motion that never happened.

### 4. Live API audio roundtrip

Needs the key, network, and a working mic/speaker. Input must be 16 kHz mono
16-bit PCM.

```bash
arecord -q -f S16_LE -r 16000 -c 1 -d 3 /tmp/ask.wav     # or any recorder
python tars/brain/gemini_live.py --live /tmp/ask.wav --out /tmp/reply.wav
aplay /tmp/reply.wav
```

Pass: the printed JSON has `reply_audio_s` > 0 and `out` set, the reply wav is
audible TARS speech that answers the question, and the face text (if any)
stays under 40 characters. An 8 kHz or stereo input is rejected on purpose:
convert with `ffmpeg -i in.wav -ar 16000 -ac 1 -sample_fmt s16 ask.wav`.

Without the key the Live path cannot run; the mock only writes a beep:

```bash
python tars/brain/gemini_live.py --live /tmp/ask.wav --mock --out /tmp/beep.wav
```

### 5. Latency

Measure wall time first; it is the honest end-to-end number:

```bash
/usr/bin/time -f "wall %e s" python tars/brain/gemini_live.py --text "hello"
/usr/bin/time -f "wall %e s" python tars/brain/gemini_live.py \
    --live /tmp/ask.wav --out /tmp/reply.wav
```

Note the model id in use (`GEMINI_MODEL`, `GEMINI_LIVE_MODEL`) with every
number. For time-to-first-audio, add a `time.monotonic()` stamp at the first
`inlineData` part in `live_stream` and print it next to `reply_audio_s`; the
current return value only reports the length of the reply, not when it
started. Record: text turn wall time, live setup time, first audio, total.
Judge against the 300 ms split rule in `PLAN.md`: anything above a second of
silence before the first word feels broken in conversation.

### 6. Voice audition

```bash
python tars/brain/personality.py humor=0
python tars/brain/gemini_live.py --text "The plan will probably work."
python tars/brain/personality.py humor=75
python tars/brain/gemini_live.py --text "The plan will probably work."
python tars/brain/personality.py humor=100
python tars/brain/gemini_live.py --text "The plan will probably work."
python tars/brain/personality.py --reset
```

Score each reply by ear: deadpan and short, no filler, no performed
enthusiasm, humor rises with the dial while the warning about a bad plan never
disappears. Same for `honesty` (diplomatic -> blunt) and `discretion`
(volunteers detail -> guarded). The persona text is tested automatically; only
the voice is not.

### 7. MCP without a client

```bash
printf '%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' \
  '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"set_face","arguments":{"text":"HELLO","mood":"humorous"}}}' \
  | python tars/mcp/tars_mcp.py
```

Pass: three JSON replies - capabilities, eight tools, and a `set_face` result
with `"ok": true`. Then point a real client at it (see `tars/mcp/mcp.json` or
the `opencode.json` snippet in `tars/README.md`) and call one tool from the UI.
Set `TARS_SERIAL` there only when the robot is connected.

## First hardware session checklist

Prerequisites: printed frame, ESP32-S3, PCA9685, six servos, fused 3S LiPo,
separate servo and logic rails, Pi (or dev host) with the brain deps. Read
`WIRING.md` before powering anything.

Pre-flight, nothing powered:

- [ ] Servo rail and logic rail are separate; common ground everywhere.
- [ ] 10 A fuse on the main line; 1000 uF at the servos, 100 uF at the MCU.
- [ ] Servos connected to the PCA9685 channels from `WIRING.md`
      (0/1 lift, 2/3 swing, 4/5 hip roll), legs still detached.
- [ ] No wire can short against the frame when the legs move.

Power and calibration, servos disconnected from the legs:

- [ ] Power only the PCA9685 + ESP32; measure 6 V servo rail and 5 V logic.
- [ ] `POSE 0 0`; trim `SWING_NEUTRAL` until both horns are vertical.
- [ ] `LIFT 0`; trim `LIFT_NEUTRAL` until both are level.
- [ ] Command an out-of-range pose and confirm the MCU rejects it.

Serial link from the brain:

- [ ] `ls -l /dev/ttyUSB*` (or ACM) and `id -nG | grep dialout`.
- [ ] `python tars/brain/tars_tools.py walk forward --duration 1 --serial /dev/ttyUSB0`
      - the same command the MCP and Gemini layers send.
- [ ] `python tars/brain/tars_tools.py status` - no telemetry yet, but
      `last_command` updates and `mock` is `false`.

Attach the legs, then on a stand or held by hand:

- [ ] `POSE -17 17` and `POSE 17 -17` clear the torso before enabling `WALK`.
- [ ] `STOP` holds the neutral pose; the physical switch also kills motion.
- [ ] Tilt the robot past 30 degrees: the firmware's fall-safe stops it.
- [ ] First `WALK F` for one second with a hand on the power, on a low desk.
- [ ] Check battery voltage before and after; stop below the safe cell
      voltage.
- [ ] Only then run the Gemini tool loop against the real serial port.

Audio on the real robot:

- [ ] Speaker and mic on different panels; amp enabled only when speaking.
- [ ] Record/playback works; echo cancellation is on before the Live stream,
      or TARS will answer itself.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ModuleNotFoundError: requests/websockets/serial` | use `nix develop .#brain` |
| HTTP 400/401/403 | key or model name; try a known model with `GEMINI_MODEL` |
| `setup failed: ...` on Live | bad key, model name, or the Live model retired |
| `expected mono 16-bit PCM wav` | convert: `ffmpeg -ar 16000 -ac 1 -sample_fmt s16` |
| `Live API input must be 16 kHz` | same conversion; no resampling in the bridge |
| `/dev/ttyUSB0` missing | data-capable cable, `dmesg`, board powered |
| permission denied on the port | add the user to `dialout`, re-login |
| servos twitch/reset mid-step | servo rail sagging: bigger UBEC, caps, common ground |
| TARS interrupts itself | echo cancellation missing or speaker too close to the mic |
