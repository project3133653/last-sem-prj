import sys
import tempfile
import unittest
from pathlib import Path

import gymnasium as gym
import torch

MAIN = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(MAIN / "ppo_vigilance"), str(MAIN.parent / "ResponsibleAI-improved")]
from carla_env.driving import Traffic
from curriculum import ROLLOUT, STAGES, save_checkpoint
from revised import REVISED, SignalFeatures
from run import initialize, plan_for, restore


class SampleDrive(gym.Env):
    observation_space = gym.spaces.Dict({
        "traffic": gym.spaces.Box(-1., 1., (14,)),
        "vehicle": gym.spaces.Box(-1., 1., (4,)),
    })
    action_space = gym.spaces.Discrete(3)


class RevisedTrainingTests(unittest.TestCase):
    def test_phase_features(self):
        traffic = torch.tensor([Traffic(light_state=i, light_m=5.).features()
                                for i in [0, 1, 2, 2]] + [Traffic().features()])
        vehicle = torch.zeros(5, 4)
        vehicle[3, 0] = .5
        extractor = SignalFeatures(SampleDrive.observation_space)
        out = extractor({"traffic": traffic, "vehicle": vehicle})
        self.assertEqual(out.shape[1], extractor.features_dim)
        torch.testing.assert_close(out[:3, -6:-3], torch.eye(3) * .75)
        torch.testing.assert_close(out[:3, -3:], torch.eye(3) * .75)
        torch.testing.assert_close(out[3, -3:], torch.zeros(3))
        torch.testing.assert_close(out[4, -6:], torch.zeros(6))
        torch.testing.assert_close(out[:, :14], traffic)

    def test_revised_budget(self):
        self.assertEqual(plan_for(100, STAGES)["total_steps"], 102400)
        plan = plan_for(100, REVISED, "revised")
        self.assertEqual(plan["total_steps"], 204800)
        self.assertEqual(len({s.name for s in REVISED}), len(REVISED))
        for stage in REVISED:
            self.assertEqual(stage.steps % (10 * ROLLOUT), 0)
        self.assertIn("dash", REVISED[3].schedule)
        self.assertIn("dash-clear", REVISED[3].schedule)

    def test_roadside_distance_is_not_an_active_conflict(self):
        waiting = Traffic(roadside_m=9.)
        self.assertAlmostEqual(waiting.features()[6], .15)
        self.assertEqual(waiting.features()[5], 0)
        self.assertEqual(waiting.danger, 0)
        self.assertTrue(plan_for(100, REVISED, "revised")["roadside"])

    def test_policy_reload(self):
        env = SampleDrive()
        torch.set_num_threads(2)
        model = initialize(env, 100, "revised")
        obs = env.observation_space.sample()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_checkpoint(model, root / "latest.zip")
            loaded = restore(root)
        self.assertEqual(loaded.training_profile, "revised")
        self.assertEqual(loaded.ent_coef, .015)
        self.assertEqual(model.predict(obs, deterministic=True)[0],
                         loaded.predict(obs, deterministic=True)[0])
