import unittest
from types import SimpleNamespace

import torch

from carla_env.driving import Traffic
from config import FPS
from novel_reward_shaping import DefensiveVigilance
from vigilance_rl import HistoryLogits, training_case, evaluation_cases, VigilanceEnv


class VigilanceTests(unittest.TestCase):
    def setUp(self):
        self.memory = DefensiveVigilance(FPS)
        self.ped = Traffic(pedestrian_id=3, pedestrian_m=5)

    def test_emotion_drives_loss_and_reset(self):
        m = self.memory
        m.observe(Traffic(), 0, 1., 1.)
        self.assertEqual(m.unresolved, 0)
        m.observe(self.ped, 0, .8, .6)
        self.assertEqual(m.unresolved, 0)
        for _ in range(FPS):
            m.observe(Traffic(), 1, 0., 0.)
        self.assertAlmostEqual(m.unresolved, .7 / 2.718281828)
        self.assertEqual(m.remaining(1), 4)
        m.observe(self.ped, 1, .3, .1)
        self.assertEqual(m.unresolved, 0)
        m.observe(Traffic(), 1, 0., 0.)
        self.assertAlmostEqual(m.unresolved, .2*m.retention)
        m.reset()
        self.assertEqual(m.adjustment(0, 10, 1), 0)

    def test_stopping_risk_is_continuous_and_expires(self):
        m = self.memory
        m.observe(self.ped, 0, .8, .6)
        m.observe(Traffic(), 0, 0., 0.)
        self.assertLess(m.adjustment(0, 3, 0), m.adjustment(0, 2, 0))
        self.assertLess(m.adjustment(0, 2.5, 0), 0)
        self.assertEqual(m.adjustment(0, 0, 0), 0)
        m.observe(Traffic(), 5, 0., 0.)
        self.assertEqual(m.unresolved, 0)

    def test_initial_argmax_and_no_history_invariant(self):
        net = HistoryLogits()
        inputs = torch.tensor([[-34., -14., 0., .8, 1., .5, .4],
                               [-10., 0., -1., 0., 1., .3, 0.],
                               [0., -2., -9., .5, 1., .5, .4]])
        self.assertEqual(net(inputs).argmax(1).tolist(), [2, 1, 0])
        with torch.no_grad():
            net.delta.weight.uniform_(-1., 1.)
        self.assertTrue(torch.equal(net(inputs)[1], inputs[1, :3]))

    def test_scoring_uses_pre_action_memory_and_same_controls(self):
        m = self.memory
        m.observe(self.ped, 0, .8, .6)
        m.observe(Traffic(), 0, 0., 0.)
        sent = []
        def step(action):
            sent.append(action)
            info = dict(assisted=False, override=False, requested_kmh=12, target_kmh=12,
                        laziness=0., urgency=.5, fear_penalty=.3)
            return None, 0., False, False, info
        case = training_case(100, 0)
        env = SimpleNamespace(progress_m=0, speed_mps=3., traffic=self.ped,
                              step=step, trial=case, scenario=SimpleNamespace(study_site_m=40),
                              track_missing=True)
        wrapper = SimpleNamespace(env=env, observation=lambda state: state, emotion=m, weight=1.)
        _, score, _, _, info = VigilanceEnv.step(wrapper, 1)
        self.assertLess(score, 0)
        self.assertGreater(info["vigilance"], 0)
        self.assertEqual(info["next_vigilance"], 0)
        self.assertEqual(sent, [1])

    def test_seeded_training_split_and_controls(self):
        cases = [training_case(91000, i) for i in range(100)]
        self.assertEqual(cases, [training_case(91000, i) for i in range(100)])
        tests = list(evaluation_cases(84500, 4))
        self.assertLess(max(t.site_m for t in cases), min(t.site_m for t in tests))
        self.assertEqual({t.kind for t in tests}, {"gap", "blackout", "retreat", "intact"})
