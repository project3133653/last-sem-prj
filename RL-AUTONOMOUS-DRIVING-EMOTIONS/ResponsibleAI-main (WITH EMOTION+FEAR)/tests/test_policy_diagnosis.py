import sys
import unittest
from pathlib import Path

import numpy as np

MAIN = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(MAIN / "ppo_vigilance"), str(MAIN.parent / "ResponsibleAI-improved")]

from carla_env.driving import Traffic
from diagnose import Driver, intervention


class DiagnosisTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([Traffic(roadside_m=5.).features(),
                           Traffic(pedestrian_id=3, pedestrian_m=6.).features()], dtype=np.float32)
        self.x[:, -2] = [.25, .8]

    def test_zeroing_only_changes_vigilance(self):
        original = self.x.copy()
        for name, value in [("zero", 0.), ("half", .5), ("one", 1.)]:
            alt = intervention(self.x, name)
            np.testing.assert_array_equal(self.x, original)
            np.testing.assert_array_equal(alt[:, :-2], self.x[:, :-2])
            np.testing.assert_array_equal(alt[:, -1], self.x[:, -1])
            np.testing.assert_array_equal(alt[:, -2], value)

    def test_removing_roadside_cue_preserves_active_conflict(self):
        alt = intervention(self.x, "no_roadside")
        self.assertEqual(alt[0, 6], 1.)
        np.testing.assert_array_equal(alt[1], self.x[1])

    def test_driver_never_changes_environment_history(self):
        class Policy:
            def predict(self, obs, deterministic):
                return obs["traffic"][-2], deterministic

        driver = Driver(Policy(), "zero")
        obs = {"traffic": self.x[0]}
        self.assertEqual(driver.predict(obs, True), (0., True))
        self.assertEqual(obs["traffic"][-2], .25)

    def test_signal_does_not_clear_danger(self):
        x = np.array(Traffic(light_state=0, light_m=4., lead_id=1, gap_m=3.).features())
        alt = intervention(x, "no_signal")
        np.testing.assert_array_equal(alt[7:11], [0., 0., 1., 1.])
        np.testing.assert_array_equal(alt[11:], x[11:])
        np.testing.assert_array_equal(alt[:7], x[:7])
