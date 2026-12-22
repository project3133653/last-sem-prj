import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import carla

from carla_env.carla_route_env import CarlaRouteEnv
from carla_env.scenarios import Crossing, Scenario
from eval_blind_pair import SITES, build_run, main, parse_options


class BlindPairTests(unittest.TestCase):
    def test_matched_baseline_options(self):
        for name, site in SITES.items():
            with self.subTest(name=name), patch("eval.load_policy") as load:
                load.return_value.action_space.n = 3
                load.return_value.num_timesteps = 102400
                run, _ = build_run(parse_options(["--gui"]), name)
                control, _ = build_run(parse_options(["--wait", "--gui"]), name)
                self.assertEqual(run.blind_pair, "cross")
                self.assertEqual(vars(run) | {"blind_pair": "wait"}, vars(control))
                self.assertTrue(run.original_braking and run.with_traffic and run.gui)
                self.assertFalse(run.assist or run.emergency_brake)
                self.assertEqual((run.seed, run.vehicles, run.scenario), (site.seed, 25, "occluded"))
                self.assertEqual(run.town, site.town)
                self.assertEqual(run.route, [site.start, site.end])
                self.assertEqual(run.pair_position_m, site.runner_m)

    def test_all_routes_have_separate_outputs(self):
        self.assertEqual(parse_options([]).site, "town02-28")
        with patch("eval_blind_pair.get_context") as context:
            process = context.return_value.Process
            process.return_value.exitcode = 0
            main(["--site", "all", "--video"])
        calls = [call.kwargs["args"] for call in process.call_args_list]
        self.assertEqual([name for _, name, _ in calls], list(SITES))
        self.assertEqual(len({root / name for _, name, root in calls}), len(SITES))
        self.assertTrue(all(options.video for options, _, _ in calls))
        self.assertEqual(process.return_value.join.call_count, len(SITES))
        for town in ("Town01", "Town02", "Town03"):
            routes = {(s.start, s.end) for s in SITES.values() if s.town == town}
            self.assertGreaterEqual(len(routes), 2)

    def test_private_traffic_manager_closes_once_between_maps(self):
        manager = Mock()
        env = SimpleNamespace(manager=manager, _cleanup=Mock(), video=None,
                              args=SimpleNamespace(gui=False))
        CarlaRouteEnv.close(env)
        CarlaRouteEnv.close(env)
        manager.set_synchronous_mode.assert_called_once_with(False)
        manager.shut_down.assert_called_once()

    def test_encounters_reset_and_waiting_runner(self):
        for condition in ("cross", "wait", "cross"):
            world = Mock()
            env = SimpleNamespace(world=world, args=SimpleNamespace(blind_pair=condition),
                                  route=[SimpleNamespace(transform=carla.Transform()) for _ in range(2)],
                                  path=SimpleNamespace(distance=[190, 202]), mode="occluded",
                                  steps=0, progress_m=178)
            scene = Scenario(env, 72007)
            runner = Crossing(Mock(), carla.Vector3D(y=-1), 202)
            scene.crossings.append(runner)
            scene._spawn_blind_pair()
            first, last = scene.crossings
            self.assertEqual((first.position_m, last.position_m), (190, 202))
            self.assertIs(last, runner)
            for tick, distance_m in enumerate((178, 179, 197, 197.5, 198)):
                env.steps, env.progress_m = tick, distance_m
                scene.advance()
            self.assertEqual(first.trigger_tick, 1)
            self.assertEqual(last.trigger_tick, 3 if condition == "cross" else None)
            self.assertEqual(last.walker.apply_control.called, condition == "cross")
            scene.close()
            first.walker.destroy.assert_called_once()
            self.assertFalse(scene.crossings)
