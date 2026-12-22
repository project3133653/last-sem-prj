import unittest
from dataclasses import replace

from carla_env.driving import Traffic, command


class RedLightBrakingTests(unittest.TestCase):
    red = Traffic(light_id=3, light_state=0, light_m=6.0)

    def test_original_braking_uses_regular_actuation_even_at_red(self):
        for action in (0, 1, 2):
            self.assertEqual(command(action, 3, self.red, original_braking=True),
                             command(action, 3, Traffic()))
        self.assertEqual(command(0, 3, self.red, original_braking=True), (0, 0, 1, False))
        self.assertLess(command(0, 3, self.red)[2], 1)

    def test_stop_approach_hold_and_green_release(self):
        # Replay a bumper approaching the line, then repeat from the start.
        for _ in range(2):
            brakes = []
            for distance_m, speed_mps in [(6, 3), (3, 2.2), (2, 0.5), (2, 0)]:
                traffic = replace(self.red, light_m=distance_m)
                target, throttle, brake, override = command(0, speed_mps, traffic)
                self.assertEqual((target, throttle, override), (0, 0, False))
                brakes.append(brake)
            self.assertEqual(brakes[0], 0)
            self.assertTrue(0 < brakes[1] < 1)
            self.assertEqual(brakes[2:], [1, 1])
            green = replace(traffic, light_state=2)
            self.assertEqual(command(2, 0, green), command(2, 0, Traffic()))

    def test_stop_keeps_full_brake_for_hazards_and_short_distances(self):
        for traffic in (replace(self.red, pedestrian_id=1, pedestrian_m=8),
                        replace(self.red, roadside_m=9),
                        replace(self.red, lead_id=2, gap_m=7),
                        replace(self.red, lead_id=2, gap_m=16, closing_mps=12),
                        replace(self.red, light_m=2.5)):
            with self.subTest(traffic=traffic):
                self.assertEqual(command(0, 3, traffic), (0, 0, 1, False))
        self.assertEqual(command(0, 7, self.red), (0, 0, 1, False))
        self.assertEqual(command(0, 0, self.red), (0, 0, 1, False))

    def test_other_commands_and_emergency_braking_unchanged(self):
        for traffic in (Traffic(), replace(self.red, light_m=12),
                        replace(self.red, light_state=1), replace(self.red, light_state=2)):
            self.assertEqual(command(0, 3, traffic), (0, 0, 1, False))
        for action in (1, 2):
            self.assertEqual(command(action, 3, self.red), command(action, 3, Traffic()))
            lead = replace(self.red, lead_id=4, gap_m=3, closing_mps=3)
            self.assertEqual(command(action, 3, lead, emergency_brake=True), (0, 0, 1, True))
