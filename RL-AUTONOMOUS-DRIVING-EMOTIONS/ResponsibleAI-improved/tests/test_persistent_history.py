import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import carla

from carla_env.driving import Traffic
from carla_env.history import History
from carla_env.scenarios import Crossing
from memory_trials import persistent_series


class PersistentHistoryTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = Path(directory.name) / "events.json"
        self.route = [SimpleNamespace(road_id=5, lane_id=1, s=i) for i in range(81)]
        self.warning = Traffic(pedestrian_id=8, pedestrian_m=5)

    def history(self, town="Test", route=None):
        return History(town, route or self.route, range(81), store_path=self.store)

    def record(self):
        history = self.history()
        history.observe(self.warning, 45)
        history.record_action(self.warning, 1, .4)
        history.observe(Traffic(pedestrian_id=8, pedestrian_m=2), 48)
        history.record_action(self.warning, 0, 1.)
        history.finish(55, outcome="passed")
        history.finish(55, outcome="passed")
        return history

    def test_round_trip_keeps_observed_encounter_and_memory(self):
        self.assertEqual(self.history().memory_input(Traffic(), 28), 0)
        self.record()
        record, = json.loads(self.store.read_text())["encounters"]
        self.assertEqual(record["segment"], ["Test", 5, 1, 5])
        self.assertEqual(record["context"]["pedestrian_m"], 5)
        self.assertAlmostEqual(record["peak_risk"], .92)
        self.assertEqual(record["actions"], {"12": 1, "0": 1})
        self.assertEqual(record["peak_brake"], 1.)
        self.assertEqual(record["outcome"], "passed")
        self.assertAlmostEqual(self.history().features("C", 25)[1], .9 * .92)

    def test_retrieval_is_route_local_and_yields_to_live_conflict(self):
        self.record()
        history = self.history()
        self.assertEqual(history.upcoming(24.99), 0)
        self.assertGreater(history.upcoming(25), 0)
        self.assertGreater(history.upcoming(59), 0)
        self.assertEqual(history.upcoming(60), 0)
        self.assertEqual(self.history("Other").upcoming(25), 0)
        opposite_lane = [SimpleNamespace(road_id=5, lane_id=-1, s=i) for i in range(81)]
        self.assertEqual(self.history(route=opposite_lane).upcoming(25), 0)
        self.assertEqual(history.memory_input(self.warning, 25), 0)
        self.assertGreater(history.memory_input(Traffic(), 25), 0)

    def test_clear_pass_decays_once_and_incomplete_pass_retains_risk(self):
        recent = self.record().upcoming(25)
        self.history().finish(59, outcome="timeout")
        self.assertAlmostEqual(self.history().upcoming(25), recent)
        history = self.history()
        history.finish(60)
        history.finish(61)
        self.assertAlmostEqual(self.history().upcoming(25), recent * .65)

    def test_two_instances_merge_separate_encounters(self):
        first, second = self.history(), self.history()
        first.observe(self.warning, 45)
        second.observe(self.warning, 65)
        first.finish(56)
        second.finish(75, outcome="collision", collision_id=8)
        records = json.loads(self.store.read_text())["encounters"]
        self.assertEqual([row["segment"][-1] for row in records], [5, 7])
        self.assertEqual(records[-1]["outcome"], "collision")
        self.assertGreater(self.history().upcoming(60), 0)

    def test_corrupt_store_is_ignored_and_preserved(self):
        for content in ('{', '{"version": 1, "segments": [null], "encounters": []}'):
            with self.subTest(content=content):
                self.store.write_text(content)
                with self.assertWarnsRegex(RuntimeWarning, "unavailable"):
                    history = self.history()
                self.assertEqual(history.upcoming(40), 0)
                history.observe(self.warning, 45)
                with self.assertWarnsRegex(RuntimeWarning, "left unchanged"):
                    history.finish(55)
                self.assertEqual(self.store.read_text(), content)

    def test_fixed_time_crossing_does_not_depend_on_ego_progress(self):
        fixed, = [trial for trial in persistent_series(84500, 1, "replay")
                  if trial.kind == "fixed-time"]
        for progress in [0, 80]:
            walker = Mock()
            crossing = Crossing(walker, carla.Vector3D(0, 1, 0), fixed.site_m,
                                fixed_trigger_tick=fixed.fixed_trigger_tick)
            crossing.advance(fixed.fixed_trigger_tick - 1, progress)
            self.assertIsNone(crossing.trigger_tick)
            self.assertEqual(walker.apply_control.call_args.args[0].speed, 0)
            crossing.advance(fixed.fixed_trigger_tick, progress)
            self.assertEqual(crossing.trigger_tick, fixed.fixed_trigger_tick)
            self.assertGreater(walker.apply_control.call_args.args[0].speed, 0)
