import sys
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import carla

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transfuser_demo"))
from drive import make_plan, overlay, read_frame


class DemoTests(unittest.TestCase):
    def test_pair_sensor_with_world_frame(self):
        queue = Queue()
        for frame in (10, 11):
            queue.put(SimpleNamespace(frame=frame, compass=frame / 10))
        self.assertEqual(read_frame(queue, 11, "imu").tolist(), [1.1])

    def test_skip_is_reported(self):
        queue = Queue()
        queue.put(SimpleNamespace(frame=13))
        with self.assertRaisesRegex(RuntimeError, "Missing frame 12"):
            read_frame(queue, 12, "gps")

    def test_overlay_does_not_change_input(self):
        pixels = np.zeros((512, 1024, 4), dtype=np.uint8)
        result = overlay(pixels, "front", 20, 42, carla.VehicleControl(), (28, 83))
        self.assertFalse(pixels.any())
        self.assertTrue(result.any())

    def test_route_reset_and_turns(self):
        agent = SimpleNamespace()
        poses = [carla.Transform(carla.Location(x=i)) for i in range(20)]
        follow, turn = [SimpleNamespace(name=s) for s in ("LANEFOLLOW", "RIGHT")]
        route = [(pose, turn if 8 <= i < 12 else follow) for i, pose in enumerate(poses)]
        planner = SimpleNamespace(interpolate_trajectory=lambda *args, **kwargs: (list(range(20)), route))
        with patch.dict(sys.modules, nav_planner=planner):
            for _ in range(2):
                goal = make_plan(agent, None, poses[0], poses[-1])
                self.assertEqual(agent._global_plan, [0, 8, 12, 19])
                self.assertEqual(goal.x, 19)
