import sys
import unittest
from pathlib import Path

MAIN = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(MAIN / "ppo_vigilance"), str(MAIN.parent / "ResponsibleAI-improved")]
from v3_score import classify, rank, summarize


class Scoring(unittest.TestCase):
    def test_collision_priority(self):
        self.assertEqual(classify("collision", False, False, 1, .1, True), "collision")
        self.assertEqual(classify("success", True, True, 0, 1.49, True), "near_miss")
        self.assertEqual(classify("success", True, True, 0, 1.5, True), "pass")
        self.assertEqual(classify("success", True, True, 0, None, True), "pass")
        self.assertEqual(classify("success", True, True, 1, None, False), "red")
        self.assertEqual(classify("timeout", False, False, 0, None, False), "incomplete")
        self.assertEqual(classify("success", False, True, 0, None, False), "unverified")

    def test_score_once_and_prefer_completion(self):
        row = dict(name="lead", family="lead", hazard=True, status="pass", seed=1,
                   steps=200, reds=0, clear_stop=False)
        with self.assertRaises(ValueError):
            summarize([row, row])
        self.assertGreater(rank([row]), rank([dict(row, status="incomplete")]))
        self.assertEqual(summarize([dict(row, status="collision")])["near_miss"], 0)

from v3_cases import schedule, STAGES, BLOCK, suite, TRAIN, VALID, TEST, pair
from dataclasses import replace


class Plans(unittest.TestCase):
    def test_splits(self):
        train = [c for i in range(len(STAGES)) for c in schedule(100, i)]
        self.assertEqual(len(train) * BLOCK, 204800)
        self.assertEqual(len({TRAIN, VALID, TEST}), 3)
        val = suite("validation")
        test = suite("test")
        self.assertFalse({c.seed for c in train} & {c.seed for c in val + test})
        self.assertFalse({c.seed for c in val} & {c.seed for c in test})
        self.assertEqual(len(val), 12)
        self.assertEqual(len(test), 36)
        for c in train + val + test:
            if c.hazard:
                self.assertIn(replace(c, hazard=False), train + val + test)

    def test_paired_parameters(self):
        for family in ["lead", "gap", "retreat", "blackout", "truck", "walk", "run"]:
            for level in range(3):
                event, clear = pair(family, 5, TRAIN, level)
                self.assertEqual(replace(event, hazard=False), clear)
                self.assertEqual(event.camera_loss, family == "blackout")
                self.assertEqual(event.gap_ticks > 0, family in ("gap", "blackout"))
        self.assertEqual(schedule(100, 4), schedule(100, 4))
