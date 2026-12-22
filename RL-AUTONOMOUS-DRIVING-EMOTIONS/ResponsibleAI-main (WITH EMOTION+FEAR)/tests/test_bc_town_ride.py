import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

MAIN = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(MAIN / "ppo_vigilance"), str(MAIN.parent / "ResponsibleAI-improved")]
from bc_town_ride import FPS, LapEncounters, RideCase


class TownRideTests(unittest.TestCase):
    def test_ten_minutes_are_nine_thousand_ticks(self):
        case = RideCase("route", 73003, (19, 139), False, 1, full=True)
        self.assertEqual(case.limit, 600 * FPS)
        self.assertEqual(case.limit, 9000)
        self.assertEqual(case.mode, "crossing")

    def test_five_minutes_are_four_thousand_five_hundred_ticks(self):
        case = RideCase("route", 73002, (95, 37), False, 1, full=True, seconds=300)
        self.assertEqual(case.limit, 4500)

    def test_repeat_signal_visit_is_counted_separately(self):
        tracker = LapEncounters()
        red = SimpleNamespace(light_id=33, light_state=0, light_m=.1)
        clear = SimpleNamespace(light_id=0, light_state=2, light_m=60)
        self.assertTrue(tracker.crossed_red(red, .2))
        self.assertFalse(tracker.crossed_red(red, .2))
        self.assertFalse(tracker.crossed_red(clear, .2))
        self.assertTrue(tracker.crossed_red(red, .2))
        self.assertEqual(tracker.red_violations, 2)
