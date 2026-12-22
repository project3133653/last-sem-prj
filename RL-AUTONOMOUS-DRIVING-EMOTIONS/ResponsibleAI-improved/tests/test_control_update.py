import unittest
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import carla

from carla_env.carla_route_env import CarlaRouteEnv
from carla_env.driving import CrossingStats, Traffic
from carla_env.rewards import combine_terms, reward_terms
from carla_env.scenarios import Crossing, crossing_sites
from run_common import parser


class ControlTests(unittest.TestCase):
    def test_acknowledge_before_tick(self):
        client = Mock()
        env = Obj(ego_id=20, client=client)
        client.apply_batch_sync.return_value = [Obj(error="")]
        CarlaRouteEnv._apply_control(env, carla.VehicleControl(brake=1.0))
        commands, tick = client.apply_batch_sync.call_args.args
        self.assertEqual(len(commands), 1)
        self.assertFalse(tick)
        client.apply_batch_sync.return_value = [Obj(error="failed")]
        with self.assertRaisesRegex(RuntimeError, "failed"):
            CarlaRouteEnv._apply_control(env, carla.VehicleControl())

    def test_crossing_cost_uses_pre_action_observation(self):
        clear = Traffic()
        hazard = Traffic(pedestrian_id=12, pedestrian_m=8)

        def score(decision, throttle):
            return combine_terms(reward_terms(0.2, 3, 0, 0, clear,
                                              decision=decision, throttle=throttle))

        self.assertAlmostEqual(score(hazard, 0) - score(hazard, 0.8), 0.8)
        self.assertEqual(score(clear, 0.8), score(hazard, 0))
        distant = Traffic(pedestrian_id=12, pedestrian_m=23)
        self.assertEqual(score(distant, 0.8), score(clear, 0))

    def test_early_stop_and_resume_metrics(self):
        stats = CrossingStats()
        for step, (actor, speed, action) in enumerate([
                (7, 5, 2), (7, 0.1, 0), (7, 0, 0), (0, 0.4, 2),
                (0, 1.2, 2), (9, 4.5, 0)], 1):
            stats.update(dict(step=step, decision_pedestrian_id=actor,
                              decision_pedestrian_m=11.1, speed_mps=speed, action=action))
        first, second = stats.encounters
        self.assertEqual(first["switches"], 1)
        self.assertEqual(first["stopped_ticks"], 2)
        self.assertEqual(first["first_stop_m"], 11.1)
        self.assertEqual(first["resume_tick"], 5)
        self.assertIsNone(second["first_stop_m"])
        self.assertIsNone(second["resume_tick"])
        self.assertFalse(CrossingStats().encounters)

    def test_fixed_evaluation_and_varied_training(self):
        self.assertFalse(parser().parse_args([]).vary_crossings)
        self.assertTrue(parser(training=True).parse_args([]).vary_crossings)
        self.assertTrue(parser().parse_args(["--vary_crossings"]).vary_crossings)

    def test_site_offsets_respect_spacing_and_stop_lines(self):
        wp = Obj(is_junction=False, transform=Obj(get_forward_vector=lambda: Obj(x=1, y=0)))
        route = [wp] * 201
        fixed = crossing_sites(route, range(201), [], 3)
        varied = crossing_sites(route, range(201), [100], 3, offsets=[10, -3, 8])
        self.assertEqual(fixed, [50, 100, 150])
        self.assertNotEqual(fixed, varied)
        self.assertTrue(all(abs(i - 100) >= 8 for i in varied))
        self.assertTrue(all(b - a >= 28 for a, b in zip(varied, varied[1:])))

    def test_crossing_trigger_is_owned_by_episode(self):
        for distance in (16, 18, 16):
            walker = Mock()
            crossing = Crossing(walker, carla.Vector3D(0, 1, 0), 40,
                                trigger_distance_m=distance, speed_mps=1.4)
            crossing.advance(1, 39 - distance)
            self.assertIsNone(crossing.trigger_tick)
            crossing.advance(2, 40 - distance)
            self.assertAlmostEqual(walker.apply_control.call_args.args[0].speed, 1.4)
            crossing.advance(80, 40)
            self.assertEqual(crossing.trigger_tick, 2)
            self.assertEqual(walker.apply_control.call_args.args[0].speed, 0)
