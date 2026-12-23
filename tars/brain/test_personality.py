#!/usr/bin/env python3
"""Unit tests for the personality dials and prompt composition.

    python -m unittest discover -s tars/brain -p 'test_*.py'
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from personality import (DIAL_DEFAULTS, Personality, clamp, get_personality,  # noqa: E402
                         render_dial_block, reset_personality, set_dials)
from tars_persona import build_system_prompt  # noqa: E402
from tars_tools import dispatch, gemini_tools, make_robot, mcp_tools  # noqa: E402


class DialTests(unittest.TestCase):
    def test_defaults_are_movie_like(self):
        p = Personality()
        self.assertEqual(p.as_dict(), {"humor": 75, "honesty": 100,
                                       "discretion": 50})
        self.assertEqual(DIAL_DEFAULTS, p.as_dict())

    def test_clamps_everywhere(self):
        self.assertEqual(clamp(-5), 0)
        self.assertEqual(clamp(130), 100)
        self.assertEqual(clamp("40%"), 40)
        self.assertEqual(clamp(49.6), 50)
        self.assertEqual(Personality(humor=-1, honesty=999).as_dict(),
                         {"humor": 0, "honesty": 100, "discretion": 50})
        for bad in ("hot", None, float("nan")):
            with self.assertRaises(ValueError):
                clamp(bad)

    def test_set_and_update(self):
        p = Personality()
        self.assertEqual(p.set("humor", 10), 10)
        self.assertEqual(p.humor, 10)
        p.update(honesty=20, discretion="200")
        self.assertEqual(p.as_dict(), {"humor": 10, "honesty": 20,
                                       "discretion": 100})
        with self.assertRaises(ValueError):
            p.set("ego", 50)
        with self.assertRaises(ValueError):
            p.update(humor=5, ego=5)   # rejected before any change
        self.assertEqual(p.humor, 10)

    def test_describe_and_block(self):
        p = Personality()
        self.assertEqual(p.describe(), "humor 75% | honesty 100% | discretion 50%")
        block = render_dial_block(p)
        self.assertEqual(len(block.splitlines()), 3)
        self.assertIn("Humor 75%", block)
        self.assertIn("Honesty 100%", block)
        self.assertIn("Discretion 50%", block)


class PromptTests(unittest.TestCase):
    def test_prompt_tracks_the_dials(self):
        quiet = build_system_prompt(Personality(humor=0, honesty=100,
                                               discretion=100))
        loud = build_system_prompt(Personality(humor=100, honesty=0,
                                              discretion=0))
        self.assertIn("Play it straight", quiet)
        self.assertIn("Guarded", quiet)
        self.assertIn("Blunt", quiet)
        self.assertIn("Lean into deadpan", loud)
        self.assertIn("Diplomatic", loud)
        self.assertIn("Open book", loud)
        self.assertNotEqual(quiet, loud)

    def test_prompt_keeps_voice_face_and_tools(self):
        prompt = build_system_prompt(Personality())
        for needle in ("spoken aloud", "40 characters", "set_face",
                       "set_personality", "walk", "stop", "flourish",
                       "Forward or backward only", "Personality dials"):
            self.assertIn(needle, prompt)
        self.assertIn("humor 75% | honesty 100% | discretion 50%", prompt)

    def test_prompt_forbids_assistant_boilerplate(self):
        prompt = build_system_prompt(Personality())
        for banned in ('"As an AI"', '"Certainly!"', '"I\'d be happy to"',
                       '"Great question"'):
            self.assertIn(banned, prompt)   # named in the Never list


class ToolTests(unittest.TestCase):
    def setUp(self):
        reset_personality()

    def tearDown(self):
        reset_personality()

    def test_set_personality_tool_is_registered(self):
        for tools in (gemini_tools()[0]["functionDeclarations"], mcp_tools()):
            names = [t["name"] for t in tools]
            self.assertIn("set_personality", names)
            self.assertIn("set_face", names)

    def test_dispatch_updates_and_clamps(self):
        robot, display = make_robot()
        out = dispatch("set_personality",
                       {"humor": "40", "discretion": 130}, robot, display)
        self.assertTrue(out["ok"])
        self.assertEqual(out["personality"], {"humor": 40, "honesty": 100,
                                              "discretion": 100})
        self.assertEqual(get_personality().humor, 40)
        self.assertIn("humor 40%", out["summary"])

    def test_dispatch_rejects_bad_dials(self):
        robot, display = make_robot()
        self.assertFalse(dispatch("set_personality", {"ego": 5},
                                  robot, display)["ok"])
        self.assertFalse(dispatch("set_personality", {"humor": "hot"},
                                  robot, display)["ok"])
        # the failed calls leave the dials alone
        self.assertEqual(get_personality().as_dict(), DIAL_DEFAULTS)

    def test_singleton_is_shared_by_prompt_and_tool(self):
        robot, display = make_robot()
        dispatch("set_personality", {"humor": 100}, robot, display)
        self.assertIn("Lean into deadpan", build_system_prompt())
        set_dials(honesty=0)
        self.assertIn("Diplomatic", build_system_prompt())


if __name__ == "__main__":
    unittest.main()
