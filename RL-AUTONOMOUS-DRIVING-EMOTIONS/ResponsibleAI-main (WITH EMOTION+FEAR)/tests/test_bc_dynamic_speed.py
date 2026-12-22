from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

MAIN = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(MAIN / "ppo_vigilance"), str(MAIN.parent / "ResponsibleAI-improved")]
from bc_dynamic_speed import (
    DynamicCar, limited_target, post_clear_target_kmh, retained_crossing_vigilance, stopping_speed_mps,
)
from config import FPS
from carla_env.driving import Traffic, command


class DynamicSpeedTests(unittest.TestCase):
    def test_continuous_stopping_envelope(self):
        self.assertEqual(stopping_speed_mps(-1), 0.)
        speed = stopping_speed_mps(11.)
        self.assertAlmostEqual(.5 * speed + speed**2 / 4, 11.)
        self.assertGreater(stopping_speed_mps(12), speed)

    def test_respects_unchanged_and_stop_requests(self):
        for target in (0, 12, 25):
            self.assertEqual(limited_target(target, 5., Traffic())[0], target)
            self.assertEqual(limited_target(target, 5., Traffic(roadside_m=7))[0], target)
        traffic = Traffic(pedestrian_id=1, pedestrian_m=7)
        self.assertEqual(limited_target(0, 6., traffic)[0], 0.)
        low, reason = limited_target(25, 6., traffic)
        self.assertTrue(0. < low < 25.)
        self.assertEqual(reason, "dynamic_crossing")

    def test_lead_and_retained_crossing_limit(self):
        closing = Traffic(lead_id=1, gap_m=9., closing_mps=4.)
        lead, reason = limited_target(25., 6., closing)
        self.assertTrue(0. < lead < 25.)
        self.assertEqual(reason, "dynamic_lead")
        self.assertEqual(limited_target(25., 6., closing, (4.,)), (0., "dynamic_recovery"))

    def test_post_clear_low_speed_then_gradual_release(self):
        self.assertEqual(retained_crossing_vigilance(None, .25), 0.)
        for seconds, expected_kmh in ((0, 12.), (2, 12.), (3, 14.)):
            vigilance = retained_crossing_vigilance(seconds * FPS, .16)
            self.assertAlmostEqual(post_clear_target_kmh(vigilance), expected_kmh)
        self.assertIsNone(post_clear_target_kmh(retained_crossing_vigilance(9 * FPS, .16)))

    def test_higher_vigilance_keeps_the_actual_target_lower(self):
        car = DynamicCar.__new__(DynamicCar)
        car.dynamic_speed = True
        car.args = SimpleNamespace(assist=False, emergency_brake=False)
        car.recovery = SimpleNamespace(phase="clear", frames_since_clearance=4 * FPS,
                                       clearance_vigilance=.16)
        normal_target, *_, reason = car._speed_command(2, 2., Traffic())
        self.assertAlmostEqual(normal_target, 16.)
        self.assertEqual(reason, "dynamic_post_clear")
        car.recovery.clearance_vigilance = .28
        stronger_target, *_, reason = car._speed_command(2, 2., Traffic())
        self.assertEqual(stronger_target, 12.)
        self.assertEqual(reason, "dynamic_post_clear")
        car.recovery.frames_since_clearance = 12 * FPS
        self.assertEqual(car.post_clear_vigilance, 0.)
        self.assertEqual(car._speed_command(2, 2., Traffic())[0], 25.)

    def test_stop_uses_original_brake_logic(self):
        car = DynamicCar.__new__(DynamicCar)
        car.dynamic_speed = True
        car.args = type("Args", (), {"assist": False, "emergency_brake": False})()
        for t in (Traffic(), Traffic(light_id=1, light_state=0, light_m=4.)):
            self.assertEqual(car._speed_command(0, 2., t)[:4], command(0, 2., t))
