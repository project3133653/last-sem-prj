"""Check the TransFuser++ pilot crossing without a simulator."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import carla
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transfuser_demo"))
from crossing_replay import Replay


class CrossingTests(unittest.TestCase):
    def make_trial(self, case="camera-loss", match_time=False):
        points = [0., 52.858660, 80.]
        route = [(SimpleNamespace(transform=carla.Transform(carla.Location(x=x))), None)
                 for x in points]
        planner = SimpleNamespace(compute_route_waypoints=lambda *args: route)
        with patch.dict(sys.modules, {"carla_env.navigation.planner": planner}), patch.object(sys, "path", sys.path[:]):
            return Replay(Mock(), Mock(), carla.Transform(), carla.Transform(), case,
                          84500, 20, match_time)

    def advance(self, trial, tick, x_m, speed_mps=10.):
        vehicle = Mock()
        vehicle.get_location.return_value = carla.Location(x=x_m)
        rgb = np.ones((1, 2, 4), dtype=np.uint8)
        lidar = np.ones((4, 4))
        data = {"rgb_front": (tick, rgb), "lidar": (tick, lidar)}
        with patch("crossing_replay.body_gap_m", return_value=.35):
            row = trial.step(tick, vehicle, speed_mps, data)
        self.assertIs(data["lidar"][1], lidar)
        self.assertEqual(data["rgb_front"][1].any(), not row[-1])
        return row

    def test_trigger_once_and_reset(self):
        replay = self.make_trial()
        self.assertFalse(self.advance(replay, 0, 47.)[1])
        self.assertTrue(self.advance(replay, 1, 47.1)[1])
        self.assertEqual(self.advance(replay, 2, 58.)[2], .35)
        self.assertEqual(replay.release, 1)
        self.assertEqual(replay.outcome, "passed")
        fresh = self.make_trial()
        self.assertIsNone(fresh.release)
        self.assertIsNone(fresh.minimum)
        self.assertEqual(fresh.masked, 0)

    def test_one_second_camera_only_loss_and_intact_control(self):
        for case, expected in [("camera-loss", list(range(7, 27))), ("intact", [])]:
            trial = self.make_trial(case)
            masked = [i for i in range(31) if self.advance(trial, i, 48.)[-1]]
            self.assertEqual(masked, expected)
            self.assertEqual(trial.before_site, len(expected))

    def test_timing_option_leaves_ego_speed_unchanged(self):
        trial = self.make_trial(match_time=True)
        self.assertFalse(self.advance(trial, 0, 33.)[1])
        self.assertTrue(self.advance(trial, 1, 34.)[1])
        self.assertEqual(trial.trigger_kmh, 36.)
        self.assertAlmostEqual(trial.time_s, 1.92, places=2)
