import unittest
from types import SimpleNamespace as Obj
from unittest.mock import Mock, call

from carla_env.dash_metrics import CrossingTraffic
from carla_env.scenarios import Scenario
from run_common import parser


class CombinedTrafficTests(unittest.TestCase):
    def test_overlay_is_explicit(self):
        self.assertFalse(parser().parse_args([]).with_traffic)
        args = parser().parse_args(["--scenario", "occluded", "--with_traffic"])
        self.assertTrue(args.with_traffic)
        self.assertEqual(args.scenario, "occluded")

    def test_hazards_before_traffic_and_no_duplicate_traffic(self):
        for mode, enabled, expected in [
            ("occluded", True, [call.hazard(), call.traffic()]),
            ("dash", True, [call.hazard(), call.traffic()]),
            ("crossing", False, [call.hazard()]),
            ("traffic", True, [call.traffic()]),
            ("clear", False, []),
        ]:
            with self.subTest(mode=mode):
                env = Obj(mode=mode, args=Obj(with_traffic=enabled), world=Mock())
                scenario = Scenario(env, 100)
                log = Mock()
                scenario._spawn_traffic = log.traffic
                scenario._spawn_hazards = log.hazard
                scenario.spawn()
                self.assertEqual(log.mock_calls, expected)

    def test_parked_vans_and_walkers_do_not_count_against_quota(self):
        points = [Mock() for _ in range(4)]
        for p in points:
            p.location.distance.return_value = 24
        env = Obj(mode="crossing", args=Obj(with_traffic=True, vehicles=2), route=[Mock()],
                  world=Mock(), manager=Mock(), map=Mock())
        env.map.get_spawn_points.return_value = points
        scenario = Scenario(env, 23)
        walker, van = Mock(), Mock()
        scenario.actors = [walker, van]
        scenario.crossings = [Obj(walker=walker)]
        scenario.parked = [van]
        cars = [Mock(), Mock()]
        env.world.try_spawn_actor.side_effect = cars
        scenario._spawn_traffic()
        self.assertEqual(scenario.actors, [walker, van, *cars])
        self.assertEqual(scenario.autopilot_vehicles, cars)
        scenario.close()
        for actor in [walker, van]:
            actor.set_autopilot.assert_not_called()
            actor.destroy.assert_called_once()
        for car in cars:
            self.assertEqual(car.set_autopilot.call_count, 2)
        self.assertFalse(scenario.actors)
        self.assertFalse(scenario.crossings)

    def test_traffic_counts_only_during_actual_walking(self):
        walker = Mock(id=7, is_alive=True)
        site = Obj(trigger_tick=None, walk_ticks=3, walker=walker)
        metrics = CrossingTraffic(site)
        vehicle = Mock(is_alive=True)
        vehicle.get_location.return_value.distance.return_value = 10.0
        vehicle.get_velocity.return_value.length.return_value = 2.5
        sample = CrossingTraffic.measure(Mock(), [vehicle])
        self.assertEqual(sample["nearest_moving_traffic_m"], 10)
        metrics.update(dict(step=1, **sample))
        site.trigger_tick = 1
        walker.get_velocity.return_value.length.return_value = 0
        metrics.update(dict(step=2, **sample))
        walker.get_velocity.return_value.length.return_value = 4
        metrics.update(dict(step=3, **sample))
        metrics.update(dict(step=4, nearest_traffic_m=5, nearest_moving_traffic_m=40))
        metrics.update(dict(step=5, **sample))
        self.assertEqual(metrics.row["moving_ticks"], 2)
        self.assertEqual(metrics.row["nearby_ticks"], 2)
        self.assertEqual(metrics.row["moving_traffic_ticks"], 1)
        self.assertEqual(metrics.row["min_vehicle_m"], 5)
        self.assertEqual(metrics.row["min_moving_vehicle_m"], 10)
