#!/usr/bin/env python3
"""Ambient eavesdrop gate.

Decides whether TARS should pop into an overheard conversation, without
keeping a Live API session open.

    # offline, rule-based, from a transcript file (one utterance per line)
    python tars/brain/ambient_gate.py --transcript tars/examples/room.txt --mock

    # same, but let Gemini make the call (needs GEMINI_API_KEY)
    GEMINI_API_KEY=... python tars/brain/ambient_gate.py --transcript tars/examples/room.txt

Each line is treated as one utterance; `--line-seconds` sets how much time
passes per line so the cooldown logic can be exercised deterministically.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tars_persona import INTERJECT_PROMPT  # noqa: E402

TRIGGERS = ("tars", "hey tars", "robot", "what do you think")
COOLDOWN_S = 120


def rule_decide(line: str, last_interject: float, now: float) -> tuple[bool, str]:
    low = line.lower().strip()
    if now - last_interject < COOLDOWN_S:
        return False, "cooldown"
    if any(t in low for t in TRIGGERS):
        return True, "addressed"
    if low.endswith("?"):
        return True, "question"
    if "wrong" in low or "actually" in low:
        return True, "correction-bait"
    return False, "not relevant"


def gemini_decide(line: str, recent: list[str], last_interject: float,
                  now: float) -> tuple[bool, str]:
    if now - last_interject < COOLDOWN_S:
        return False, "cooldown"
    from gemini_live import text_chat

    transcript = "\n".join(recent[-10:] + [line])
    answer = text_chat(INTERJECT_PROMPT.format(transcript=transcript)).upper()
    if answer.startswith("YES"):
        return True, "gemini"
    return False, "gemini"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--transcript", type=Path, help="file with one utterance per line")
    ap.add_argument("--mock", action="store_true", help="rules only, no API call")
    ap.add_argument("--line-seconds", type=float, default=30.0,
                    help="simulated time between utterances")
    args = ap.parse_args()

    lines = (args.transcript.read_text().splitlines() if args.transcript
             else sys.stdin.read().splitlines())

    recent: list[str] = []
    last = -1e9
    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        now = i * args.line_seconds
        decide = rule_decide if args.mock else gemini_decide
        if args.mock:
            yes, why = decide(line, last, now)
        else:
            yes, why = decide(line, recent, last, now)
        if yes:
            last = now
        flag = "INTERJECT" if yes else "listen   "
        print(f"[{now:7.1f}s] {flag} ({why:15s}) {line}")
        recent.append(line)


if __name__ == "__main__":
    main()
