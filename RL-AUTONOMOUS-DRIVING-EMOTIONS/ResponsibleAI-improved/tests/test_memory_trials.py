import unittest
from types import SimpleNamespace as Obj

from carla_env.driving import Traffic
from carla_env.history import ConfirmTrack, History, TrackingGap, segment
from memory_trials import sequences
from summarize_memory import summarize


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.route = [Obj(road_id=5, lane_id=1, s=i) for i in range(81)]
        self.history = History("Test", self.route, range(81))
        self.warning = Traffic(pedestrian_id=8, pedestrian_m=5)

    def test_two_pulses_and_reset(self):
        h = self.history
        h.observe(self.warning, 45)
        initial = h.vigilance
        self.assertAlmostEqual(initial, 0.8 * self.warning.danger)
        h.observe(Traffic(), 45)
        self.assertAlmostEqual(h.vigilance, initial * h.decay)
        h.observe(self.warning, 45)
        self.assertEqual(h.vigilance, 1)
        h.reset()
        self.assertEqual(h.vigilance, 0)

    def test_one_update_per_encounter_and_empty_passage(self):
        h = self.history
        for _ in range(12):
            h.observe(self.warning, 45)
        self.assertEqual(h.upcoming(40), 0)
        h.finish(55)
        h.reset()
        self.assertEqual(h.upcoming(24), 0)
        self.assertAlmostEqual(h.upcoming(25), .72)
        h.finish(53)
        self.assertAlmostEqual(h.upcoming(25), .72)
        h.finish(62)
        self.assertAlmostEqual(h.upcoming(25), .72 * .65)
        self.assertEqual(History("Test", self.route, range(81)).upcoming(40), 0)

    def test_isolation_and_ablations(self):
        h = self.history
        h.observe(self.warning, 45)
        h.finish(55)
        h.reset()
        h.observe(self.warning, 45)
        self.assertEqual(h.features("A", 45), (0, 0))
        self.assertEqual(h.features("B", 45), (h.vigilance, 0))
        self.assertEqual(h.features("C", 45), (0, h.upcoming(45)))
        self.assertEqual(h.features("D", 45), (h.vigilance, h.upcoming(45)))
        self.assertNotIn(segment("Other", self.route[50]), h.memory)
        self.assertNotIn(segment("Test", Obj(road_id=5, lane_id=-1, s=50)), h.memory)

    def test_loss_begins_only_after_two_detections(self):
        gap = TrackingGap(15)
        for tick in range(10):
            self.assertFalse(gap.suppress())
            gap.detect(Traffic())
        for _ in range(2):
            self.assertFalse(gap.suppress())
            gap.detect(self.warning)
        self.assertTrue(all(gap.suppress() for _ in range(15)))
        self.assertFalse(gap.suppress())
        self.assertFalse(TrackingGap(15).suppress())

    def test_confirmation_resets_when_hidden(self):
        tracker = ConfirmTrack(3)
        self.assertEqual([tracker.filter({5: n})[5] for n in (3, 4, 0, 3, 7, 6)], [0, 0, 0, 0, 0, 6])
        self.assertEqual(ConfirmTrack(1).filter({6: 8}), {6: 8})

    def test_timeouts_and_collisions_are_not_safe_passes(self):
        common = dict(condition="gap", variant="A", confirmed_hidden=False,
                      trigger_kmh=12, approach_kmh=21)
        results = summarize([dict(common, outcome=outcome, time_s=seconds, min_gap_m=gap)
                             for outcome, seconds, gap in [
                                 ("passed", 10, 1.1), ("timeout", 20, None), ("collision", 4, 0.)]])
        self.assertEqual(results[0]["passed"], 1)
        self.assertEqual(results[0]["collisions"], 1)
        self.assertEqual(results[0]["timeouts"], 1)
        self.assertEqual(results[0]["passage_s"], 10)
        self.assertEqual(results[0]["gap_m"], .55)

    def test_hazards_and_controls_are_matched(self):
        schedules = list(sequences(84500, 4))
        self.assertEqual(schedules, list(sequences(84500, 4)))
        for i in range(0, len(schedules), 4):
            gap, retreat, intact, visits = schedules[i:i+4]
            self.assertEqual([t.kind for t in visits].count("runner"), 3)
            self.assertEqual([t.kind for t in visits].count("empty"), 2)
            for trials in ([gap[0], retreat[0], intact[0]], visits):
                self.assertEqual(len({(t.site_m, t.side, t.trigger_m, t.speed_mps, t.seed)
                                      for t in trials}), 1)
