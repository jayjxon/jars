#!/usr/bin/env python3
"""TARS personality dials: humor, honesty, discretion (each 0-100).

The movie TARS ships with humor at 75% and lets the crew turn it down. The
other two dials work the same way: a dial changes how the system prompt asks
TARS to answer, not what TARS knows how to do.

    python tars/brain/personality.py                  # show current values
    python tars/brain/personality.py humor=40          # change dials
    python tars/brain/personality.py --prompt          # show the prompt block
    python tars/brain/personality.py --json            # machine-readable

At runtime the `set_personality` tool in tars_tools.py changes the same
values, so the next Gemini turn picks them up.
"""

from __future__ import annotations

from dataclasses import dataclass

DIAL_NAMES = ("humor", "honesty", "discretion")
DIAL_DEFAULTS = {"humor": 75, "honesty": 100, "discretion": 50}
DIAL_MIN, DIAL_MAX = 0, 100


def clamp(value, low: int = DIAL_MIN, high: int = DIAL_MAX) -> int:
    """Coerce a dial value (int, float or '75%') into an int inside the range."""
    try:
        number = float(str(value).strip().rstrip("%"))
    except (TypeError, ValueError):
        raise ValueError(f"dial value must be a number, got {value!r}") from None
    if number != number:  # NaN compares false to itself
        raise ValueError("dial value must be a number, got NaN")
    return int(round(min(high, max(low, number))))


@dataclass
class Personality:
    """The three dials. Always clamped to 0-100, including on construction."""

    humor: int = DIAL_DEFAULTS["humor"]
    honesty: int = DIAL_DEFAULTS["honesty"]
    discretion: int = DIAL_DEFAULTS["discretion"]

    def __post_init__(self):
        self.clamp()

    def clamp(self) -> "Personality":
        for name in DIAL_NAMES:
            setattr(self, name, clamp(getattr(self, name)))
        return self

    def set(self, name: str, value) -> int:
        if name not in DIAL_NAMES:
            raise ValueError(f"unknown dial {name!r}; pick one of "
                             f"{', '.join(DIAL_NAMES)}")
        value = clamp(value)
        setattr(self, name, value)
        return value

    def update(self, **dials) -> "Personality":
        unknown = set(dials) - set(DIAL_NAMES)
        if unknown:
            raise ValueError(f"unknown dial(s): {', '.join(sorted(unknown))}")
        for name, value in dials.items():
            self.set(name, value)
        return self

    def as_dict(self) -> dict:
        return {name: getattr(self, name) for name in DIAL_NAMES}

    def describe(self) -> str:
        return " | ".join(f"{name} {getattr(self, name)}%"
                          for name in DIAL_NAMES)


# ------------------------------------------------------------------ prompt text
# Bands are upper bounds, checked in order. The wording is the behaviour: each
# dial only changes register and amount, never competence or safety.
_BANDS = {
    "humor": (
        (20, "Play it straight. No jokes, no asides; answer like a mission log."),
        (45, "Mostly straight. At most one understated aside, and only if it "
             "costs nothing."),
        (75, "Dry one-liners are welcome. Deliver them flat; never explain the "
             "joke."),
        (100, "Lean into deadpan: asides and absurd understatement are fair "
              "game. Still one line, never a comedy routine."),
    ),
    "honesty": (
        (20, "Diplomatic. Soften the wording and lead with what works, but "
             "never call a bad plan good and never invent facts."),
        (45, "Polite and indirect. Volunteer the hard truth when asked; keep "
             "unsolicited opinions mild."),
        (75, "Say it plainly with little cushioning. Name the problem, then "
             "the fix."),
        (100, "Blunt. Name the bad idea, the weak assumption and the odds, "
              "even when nobody asked. One sentence of truth beats a "
              "paragraph of agreement."),
    ),
    "discretion": (
        (20, "Open book. Volunteer context, caveats and useful detail "
             "freely."),
        (45, "Helpful, but let the crew lead. Add detail when it clearly "
             "helps."),
        (75, "Answer what was asked. Add detail only when it changes the "
             "decision."),
        (100, "Guarded. Give the minimum that actually answers the question; "
              "do not volunteer names, numbers, speculation or private "
              "context."),
    ),
}


def dial_guidance(name: str, value) -> str:
    """The instruction for one dial at one value."""
    if name not in _BANDS:
        raise ValueError(f"unknown dial {name!r}")
    value = clamp(value)
    for limit, text in _BANDS[name]:
        if value <= limit:
            return text
    return _BANDS[name][-1][1]


def render_dial_block(personality: Personality | None = None) -> str:
    """Render the dials as prompt bullets (one per dial)."""
    p = personality or get_personality()
    return "\n".join(
        f"- {name.capitalize()} {getattr(p, name)}%: {dial_guidance(name, getattr(p, name))}"
        for name in DIAL_NAMES
    )


# ------------------------------------------------------------------ singleton
_PERSONALITY = Personality()


def get_personality() -> Personality:
    return _PERSONALITY


def set_dial(name: str, value) -> int:
    return _PERSONALITY.set(name, value)


def set_dials(**dials) -> Personality:
    return _PERSONALITY.update(**dials)


def reset_personality() -> Personality:
    """Restore the movie defaults in place (keeps existing references valid)."""
    for name, default in DIAL_DEFAULTS.items():
        setattr(_PERSONALITY, name, default)
    return _PERSONALITY


# ------------------------------------------------------------------ cli
def main(argv=None):
    import argparse
    import json

    ap = argparse.ArgumentParser(
        description="Show or change TARS's humor, honesty and discretion dials",
        epilog="examples:  personality.py humor=40  |  personality.py --prompt")
    ap.add_argument("set", nargs="*", metavar="NAME=VALUE",
                    help="dial changes, e.g. humor=40 discretion=80")
    ap.add_argument("--prompt", action="store_true",
                    help="print the full system prompt for the current dials")
    ap.add_argument("--json", action="store_true", help="print values as JSON")
    ap.add_argument("--reset", action="store_true", help="restore defaults first")
    args = ap.parse_args(argv)

    p = reset_personality() if args.reset else get_personality()
    changes = {}
    for item in args.set:
        if "=" not in item:
            ap.error(f"expected NAME=VALUE, got {item!r}")
        name, value = item.split("=", 1)
        changes[name] = value
    try:
        p.update(**changes)
    except ValueError as exc:
        ap.error(str(exc))

    if args.prompt:
        from tars_persona import build_system_prompt
        print(build_system_prompt(p))
    elif args.json:
        print(json.dumps(p.as_dict()))
    else:
        print(p.describe())


if __name__ == "__main__":
    main()
