import sys
import unittest
from pathlib import Path

MAIN = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(MAIN / "ppo_vigilance"), str(MAIN.parent / "ResponsibleAI-improved")]
from mixed_traffic_recovery import cases, rear_gap_m


class MixedTrafficTests(unittest.TestCase):
    def test_rear_gap_uses_bumper_distance_and_lane(self):
        self.assertAlmostEqual(rear_gap_m(-10., 0., 2.4, 1.8), 5.8)
        self.assertEqual(rear_gap_m(-3., 0., 2.4, 1.8), 0.)
        self.assertIsNone(rear_gap_m(5., 0., 2.4, 1.8))
        self.assertIsNone(rear_gap_m(-10., 3.4, 2.4, 1.8))

    def test_pedestrian_follow_and_clear_match(self):
        follow, clear, blackout = cases()
        self.assertTrue(follow.hazard)
        self.assertFalse(clear.hazard)
        self.assertEqual(follow.seed, clear.seed)
        self.assertEqual(follow.route, clear.route)
        self.assertTrue(blackout.camera_loss)
        self.assertGreater(blackout.gap_ticks, blackout.limit)
