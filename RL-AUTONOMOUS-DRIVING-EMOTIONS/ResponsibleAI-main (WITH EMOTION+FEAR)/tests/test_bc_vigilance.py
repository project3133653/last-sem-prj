from dataclasses import replace
from pathlib import Path
import sys
import unittest

import torch

MAIN = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(MAIN / "ppo_vigilance"), str(MAIN.parent / "ResponsibleAI-improved")]
from bc_vigilance import BLOCK, CrossingLogits, cues, score, suite, training_cases, validation
from carla_env.driving import Traffic


class FrozenBaselineResponse(unittest.TestCase):
    def test_visible_retained_and_clear_cues(self):
        clear = Traffic()
        self.assertEqual(cues(clear, 6, 0, 0, 0), (0.,) * 6)
        self.assertEqual(cues(Traffic(lead_id=1, gap_m=5, closing_mps=4), 6, 0, 0, 0),
                         (0.,) * 6)
        visible = cues(Traffic(pedestrian_id=2, pedestrian_m=9), 6, 0, 0, 0)
        self.assertGreater(visible[0], 0)
        retained = cues(clear, 6, .8, 5, 7)
        self.assertTrue(all(v > 0 for v in retained[3:]))
        red = Traffic(light_id=3, light_state=0, light_m=9, pedestrian_id=2, pedestrian_m=9)
        self.assertEqual(cues(red, 6, .8, 5, 7), (0.,) * 6)

    def test_initial_policy_and_frozen_clear_logits(self):
        policy = CrossingLogits()
        inputs = torch.tensor([[-2., -1., -3., .8, 1., .8, .4, 1., .8, 0., .8, .3, .2],
                               [-2., -1., -3., 0., 1., .8, 0., 0., 0., 0., 0., 0., 0.]])
        prior = policy.pilot(inputs[:, :7])
        torch.testing.assert_close(policy(inputs).argmax(1), prior.argmax(1))
        self.assertTrue(all(not w.requires_grad for w in policy.pilot.parameters()))
        with torch.no_grad():
            policy.delta.weight[0].fill_(2)
        torch.testing.assert_close(policy(inputs)[1], prior[1])
        self.assertEqual(int(policy(inputs)[0].argmax()), 0)

    def test_disjoint_paired_training_blocks(self):
        train = training_cases(0)
        heldout = {case.seed for case in validation() + suite("test")}
        self.assertEqual(len(train) * BLOCK, 16384)
        self.assertFalse(heldout & {case.seed for case in train})
        self.assertTrue(all(replace(case, hazard=not case.hazard) in train for case in train))

    def test_clearance_and_collision_selection(self):
        row = dict(status="pass", hazard=True, min_gap_m=.5, clear_stop=False, reds=0)
        self.assertGreater(score([row]), score([dict(row, min_gap_m=0.)]))
        self.assertGreater(score([dict(row, min_gap_m=0.)]), score([dict(row, status="collision")]))
