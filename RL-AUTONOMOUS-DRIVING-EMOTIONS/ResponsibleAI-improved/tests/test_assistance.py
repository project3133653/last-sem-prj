import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import carla
import numpy as np

from carla_env.driving import Traffic, assisted_target, command
from carla_env.scenarios import Crossing, crossing_sites
from config import FPS


class AssistanceTests(unittest.TestCase):
    def test_cruise_does_not_change_raw_ppo_or_stop(self):
        clear = Traffic()
        self.assertEqual(command(1, 3, clear)[0], 12)
        self.assertEqual(assisted_target(12, 3, clear), (25, "cruise"))
        self.assertEqual(assisted_target(0, 3, clear)[0], 0)

    def test_signals_stop_hold_and_release(self):
        for state in (0, 1):
            approaching = Traffic(light_id=3, light_state=state, light_m=9)
            stopped = Traffic(light_id=3, light_state=state, light_m=2)
            self.assertLess(assisted_target(25, 6, approaching)[0], 25)
            self.assertEqual(assisted_target(12, 0, stopped)[0], 0)
        self.assertEqual(assisted_target(12, 0, Traffic(light_id=3, light_m=2))[0], 25)

    def test_concurrent_hazards(self):
        ped = Traffic(pedestrian_id=1, pedestrian_m=6)
        self.assertEqual(assisted_target(25, 4, ped), (0, "pedestrian"))
        lead = Traffic(2, 6, 5, light_id=4, light_m=1, light_state=2)
        self.assertEqual(assisted_target(25, 6, lead)[0], 0)

    def test_separated_crossings_avoid_obstructions_and_stop_lines(self):
        forward = carla.Vector3D(1, 0, 0)
        wp = SimpleNamespace(is_junction=False, transform=SimpleNamespace(
            get_forward_vector=lambda: forward))
        route = [wp] * 201
        sites = crossing_sites(route, np.arange(201), [50], 3, blocked={100})
        self.assertEqual(len(sites), 3)
        self.assertNotIn(100, sites)
        self.assertTrue(all(abs(i - 50) >= 8 for i in sites))
        self.assertTrue(all(gap >= 28 for gap in np.diff(sites)))
        with self.assertRaises(ValueError):
            crossing_sites(route[:40], np.arange(40), [], 3)

    def test_crossings_have_independent_one_shot_triggers(self):
        sites = [Crossing(Mock(), carla.Vector3D(0, 1, 0), d) for d in (50, 100, 150)]
        for tick, progress in [(10, 34), (100, 85), (200, 135), (300, 140)]:
            for site in sites:
                site.advance(tick, progress)
        self.assertEqual([s.trigger_tick for s in sites], [10, 100, 200])
        for s in sites:
            self.assertEqual(s.walker.apply_control.call_args.args[0].speed, 0)
            self.assertTrue(any(c.args[0].speed > 0 for c in s.walker.apply_control.call_args_list))

