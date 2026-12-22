import random
import unittest
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import numpy as np

from carla_env.dash_metrics import DashMetrics
from carla_env.driving import Traffic
from carla_env.scenarios import Scenario, dash_settings
from carla_env.state_commons import Route


def point(x, y=0):
    return Obj(x=x, y=y)


class DashTests(unittest.TestCase):
    def setUp(self):
        self.route = Route([Obj(transform=Obj(location=point(x))) for x in range(50)])
        self.ego = Obj(bounding_box=Obj(extent=point(2)), get_velocity=lambda: point(6))

    def sense(self, lateral, speed, roadside=False):
        walker = Obj(id=7, type_id="walker.pedestrian", is_alive=True,
                     get_transform=lambda: Obj(location=point(9, lateral)),
                     get_velocity=lambda: point(0, speed))
        return self.route.traffic(self.ego, 0, 0, [walker], [], roadside=roadside)

    def test_runner_detected_between_prediction_endpoints(self):
        for side in (1, -1):
            for offset in np.arange(3.2, -1.75, -0.25):
                self.assertEqual(self.sense(offset * side, -5.3 * side).pedestrian_id, 7)
            self.assertFalse(self.sense(-2.1 * side, -5.3 * side).pedestrian_id)
            self.assertFalse(self.sense(3.2 * side, 4 * side).pedestrian_id)

    def test_stationary_is_distinct_from_conflict(self):
        original = self.sense(3.2, 0)
        nearby = self.sense(3.2, 0, roadside=True)
        self.assertEqual(original.features(), Traffic().features())
        self.assertFalse(nearby.pedestrian_id)
        self.assertEqual(nearby.roadside_m, 9)
        self.assertEqual(nearby.features()[5:7], [False, 9 / 60])
        runner = self.sense(3.2, -4.7, roadside=True)
        self.assertEqual(runner.features()[5:7], [True, 9 / 60])
        self.assertEqual(nearby.features()[-2:], [0, 0])
        self.assertEqual(self.sense(7, 0, roadside=True).features(), original.features())

    def test_starting_to_run_does_not_create_a_gap_between_cues(self):
        for side in (-1, 1):
            for speed in (0, 0.6, 1.5, 3, 5.5):
                t = self.sense(3.2 * side, -speed * side, roadside=True)
                self.assertEqual(t.features()[6], 9 / 60)
            away = self.sense(3.2 * side, 2 * side, roadside=True)
            self.assertEqual(away.features(), Traffic().features())

    def test_seeded_sites_and_stationary_control(self):
        choices = [dash_settings(random.Random(s)) for s in range(32)]
        self.assertEqual(choices, [dash_settings(random.Random(s)) for s in range(32)])
        self.assertEqual({s for s, _, _ in choices}, {"left", "right"})
        self.assertTrue(all(5.6 <= d <= 9.2 and 3.8 <= v <= 5.5 for _, d, v in choices))
        env = Obj(mode="dash-clear", world=Mock(), steps=12, progress_m=20)
        scene = Scenario(env, 45)
        site = Mock(trigger_tick=None)
        scene.crossings = [site]
        scene.advance()
        site.advance.assert_not_called()
        self.assertIsNone(scene.trigger_tick)

    def test_no_response_or_exposure_is_not_zero_latency(self):
        metrics = DashMetrics(Obj(walker=Obj(id=9), side="left"))
        self.assertIsNone(metrics.result()["brake_from_warning_s"])
        metrics.row.update(start_tick=9, warning_tick=11, brake_tick=11)
        result = metrics.result()
        self.assertEqual(result["brake_from_warning_s"], 0)
        self.assertAlmostEqual(result["brake_from_start_s"], 2 / 15)
