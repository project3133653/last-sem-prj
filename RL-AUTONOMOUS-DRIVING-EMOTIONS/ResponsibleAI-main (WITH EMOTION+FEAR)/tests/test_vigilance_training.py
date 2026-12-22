import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np

MAIN = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(MAIN / "ppo_vigilance"), str(MAIN.parent / "ResponsibleAI-improved")]
from observation import VigilanceObservation
from carla_env.driving import Traffic
from carla_env.history import History


class Drive(gym.Env):
    progress_m = 0.
    traffic = Traffic()
    reward = 1.01
    override = False

    def obs(self):
        return {"traffic": np.array(self.traffic.features(), np.float32)}

    def reset(self, **kwargs):
        self.traffic = Traffic()
        return self.obs(), {}

    def step(self, action):
        info = dict(base_reward=1., emotional_reward=.2, fear_penalty=.2,
                    override=self.override, assisted=False)
        return self.obs(), self.reward, False, False, info


class ModelBTests(unittest.TestCase):
    def setUp(self):
        self.car = Drive()
        route = [SimpleNamespace(road_id=1, lane_id=1, s=0)]
        self.history = History("Town02", route, [0.])
        self.env = VigilanceObservation(self.car, self.history)
        self.env.reset()

    def test_update_once_per_tick_without_changing_reward(self):
        self.car.traffic = Traffic(pedestrian_id=1, pedestrian_m=5.)
        obs, reward, _, _, info = self.env.step(2)
        self.assertEqual(info["vigilance"], 0.)
        self.assertEqual(reward, self.car.reward)
        np.testing.assert_allclose(obs["traffic"][-2:], [.64, 0.])
        np.testing.assert_allclose(obs["traffic"][:-2], self.car.traffic.features()[:-2])
        self.car.traffic = Traffic()
        obs, _, _, _, info = self.env.step(0)
        self.assertAlmostEqual(info["vigilance"], .64)
        self.assertAlmostEqual(obs["traffic"][-2], .64 * self.history.decay)
        self.assertEqual(info["memory"], 0.)

    def test_reset_and_multiple_events(self):
        self.car.traffic = Traffic(lead_id=1, gap_m=3.)
        self.env.step(2)
        obs, *_ = self.env.step(2)
        self.assertEqual(obs["traffic"][-2], 1.)
        obs, _ = self.env.reset()
        np.testing.assert_array_equal(obs["traffic"][-2:], [0., 0.])
        self.assertEqual(self.env.step(2)[-1]["vigilance"], 0.)

    def test_reject_reward_changes_and_overrides(self):
        self.car.reward += 1.
        with self.assertRaisesRegex(RuntimeError, "reward"):
            self.env.step(0)
        self.car.reward = 1.01
        self.car.override = True
        with self.assertRaisesRegex(RuntimeError, "override"):
            self.env.step(0)

