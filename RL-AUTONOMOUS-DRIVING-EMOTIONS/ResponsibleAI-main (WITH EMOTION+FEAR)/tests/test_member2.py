"""Member 2 contract checks against the same traffic classes used in V3."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

MAIN = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(MAIN / "ppo_vigilance"), str(MAIN.parent / "ResponsibleAI-improved")]

import carla
import numpy as np
from carla_env.driving import Traffic
from carla_env.history import History, TrackingGap
from carla_env.occlusion import visible_actors
from carla_env.state_commons import Route


def actor(identifier, x, y, vx, vy=0., walker=False):
    pose = carla.Transform(carla.Location(x=x, y=y))
    velocity = carla.Vector3D(x=vx, y=vy)
    return SimpleNamespace(id=identifier, type_id="walker.pedestrian.test" if walker else "vehicle.test",
                           is_alive=True, get_velocity=lambda: velocity, get_transform=lambda: pose,
                           bounding_box=SimpleNamespace(extent=SimpleNamespace(x=2.)))


class Member2Snapshot(unittest.TestCase):
    def setUp(self):
        self.points = [SimpleNamespace(road_id=2, lane_id=1, s=i,
                       transform=carla.Transform(carla.Location(x=i))) for i in range(71)]
        self.path = Route(self.points)
        self.ego = actor(1, 0., 0., 8.)
        self.history = History("Town02", self.points, self.path.distance)

    def snapshot(self, *actors):
        return self.path.traffic(self.ego, 0, 0., list(actors), [], roadside=True)

    def test_bumper_gap_and_ttc_validity(self):
        t = self.snapshot(actor(2, 10., 0., 3.))
        self.assertEqual(t.gap_m, 6.)
        self.assertTrue(t.features()[3])
        self.assertAlmostEqual(t.ttc_s, 1.2)
        self.assertAlmostEqual(t.danger, .76)

    def test_equal_speed_receding_adjacent_and_behind(self):
        for x, y, speed, present in [(10., 0., 8., True), (10., 0., 10., True),
                                     (10., 3.5, 3., False), (-5., 0., 2., False)]:
            with self.subTest(x=x, y=y, speed=speed):
                t = self.snapshot(actor(2, x, y, speed))
                self.assertEqual(bool(t.lead_id), present)
                self.assertIsNone(t.ttc_s)
                self.assertFalse(t.features()[3])

    def test_nearest_only_and_combined_danger(self):
        far = actor(3, 17., 0., 0.)
        near = actor(2, 10., 0., 3.)
        walker = actor(4, 4., 0., 0., 1., True)
        for actors in [(far, near, walker), (near, walker, far)]:
            t = self.snapshot(*actors)
            self.assertEqual((t.lead_id,t.pedestrian_id), (2,4))
            self.assertAlmostEqual(t.danger, .84)
        self.assertEqual(Traffic().danger, 0.)
        self.assertEqual(self.snapshot(actor(2, 2., 0., 0.)).danger, 1.)

    def test_waiting_approaching_receding_hidden(self):
        for vy, active, distance in [(0., False, 10.), (-2., True, 10.), (2., False, 60.)]:
            walker = actor(5, 10., 3., 0., vy, True)
            t = self.snapshot(walker)
            self.assertEqual(bool(t.pedestrian_id), active)
            self.assertAlmostEqual(t.features()[6]*60, distance)
            self.assertAlmostEqual(t.danger, .6 if active else 0.)
            hidden = self.snapshot(*visible_actors([walker], {5: 0}))
            self.assertEqual(hidden, Traffic())

    def test_decay_second_pulse_saturation_and_reset(self):
        clear = Traffic()
        hazard = Traffic(pedestrian_id=5, pedestrian_m=10.)
        h = self.history
        h.observe(hazard, 0.)
        self.assertAlmostEqual(h.vigilance, .48)
        for _ in range(15):
            h.observe(clear, 0.)
        self.assertAlmostEqual(h.vigilance, .48/math.e)
        h.observe(hazard, 0.)
        self.assertAlmostEqual(h.vigilance, .48 * (1 + math.exp(-16/15)))
        h.observe(hazard, 0.)
        self.assertEqual(h.vigilance, 1.)
        h.reset()
        self.assertEqual(h.vigilance, 0.)

    def test_loss_and_reappearance(self):
        mask = TrackingGap(8)
        t = Traffic(pedestrian_id=4, pedestrian_m=5.)
        h = self.history
        for tick in range(11):
            lost = mask.suppress()
            self.assertEqual(lost, 2 <= tick < 10)
            seen = Traffic() if lost else t
            mask.detect(seen)
            h.observe(seen, 0.)
            if tick == 9:
                self.assertAlmostEqual(h.vigilance, math.exp(-8/15))
        self.assertEqual(h.vigilance, 1.)

    def test_history_slots_and_read_only_features(self):
        h = self.history
        h.observe(Traffic(pedestrian_id=4, pedestrian_m=5.), 0.)
        h.finish(8.)
        h.reset()
        h.observe(Traffic(lead_id=2, gap_m=6.), 0.)
        v, m = h.features("D",0.)
        self.assertGreater(min(v, m), 0.)
        for variant, expected in zip("ABCD", [(0.,0.),(v,0.),(0.,m),(v,m)]):
            np.testing.assert_allclose(h.features(variant,0.), expected)
        self.assertAlmostEqual(h.vigilance, .4)

