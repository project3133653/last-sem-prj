from dataclasses import replace
from pathlib import Path
import sys
import unittest

import torch
from torch import nn

MAIN = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(MAIN / "ppo_vigilance"), str(MAIN.parent / "ResponsibleAI-improved")]
from carla_env.driving import Traffic
from config import FPS
from v3_cases import BLOCK, suite
from v4_profile import validation_cases
from v5 import START, score_checkpoint, stages
from v5_response import ConflictReward, ResponseActor


class ResponseTests(unittest.TestCase):
    def setUp(self):
        self.reward = ConflictReward()
        self.reward.reset()
        self.crossing = Traffic(pedestrian_id=1, pedestrian_m=10)

    def test_lost_track_expires_and_resets(self):
        self.reward.costs(self.crossing, 0, 6, .4)
        for tick in range(FPS):
            terms = self.reward.costs(Traffic(), tick * .4, 6, .4)
            self.assertTrue(terms["retained_conflict"])
            self.assertGreater(terms["conflict_cost"], 1)
        self.assertFalse(self.reward.costs(Traffic(), 6, 6, .4)["retained_conflict"])
        self.reward.costs(self.crossing, 0, 6, .4)
        self.reward.reset()
        self.assertEqual(self.reward.costs(Traffic(), 0, 6, .4)["conflict_cost"], 0)

    def test_stopping_and_curb_approach(self):
        self.assertGreater(self.reward.costs(self.crossing, 2, 6, .4)["conflict_cost"],
                           self.reward.costs(self.crossing, 2, 2, 0)["conflict_cost"])
        self.assertFalse(self.reward.costs(Traffic(), 13, 6, .4)["retained_conflict"])
        curb = Traffic(roadside_m=8)
        self.assertEqual(self.reward.costs(curb, 14, 3, 0)["curb_cost"], 0)
        self.assertGreater(self.reward.costs(curb, 14, 6, 0)["curb_cost"], 0)
        lead = Traffic(lead_id=2, gap_m=10, closing_mps=4)
        self.assertGreater(self.reward.costs(lead, 0, 6, .4)["conflict_cost"], 0)
        same_speed = replace(lead, closing_mps=0)
        self.assertEqual(self.reward.costs(same_speed, 0, 6, .4)["conflict_cost"], 0)

    def test_actor_initial_choice_and_frozen_clear_policy(self):
        actor = ResponseActor(nn.Identity(), nn.Linear(14, 3), 0)
        features = torch.tensor([Traffic().features(), self.crossing.features(),
                                 Traffic(light_state=0, light_m=3).features()])
        initial = actor.prior(features)
        torch.testing.assert_close(actor(features).argmax(1), initial.argmax(1))
        with torch.no_grad():
            actor.response.weight[0].fill_(1.)
        self.assertTrue(all(not p.requires_grad for p in actor.prior.parameters()))
        torch.testing.assert_close(actor(features)[[0, 2]], initial[[0, 2]])
        self.assertGreater(actor(features)[1, 0], initial[1, 0])

    def test_training_splits_and_pairs(self):
        cases = [case for name, blocks in stages() for case in blocks]
        self.assertEqual(START + BLOCK * len(cases), 204800)
        reserved = {c.seed for c in validation_cases() + suite("test")}
        for case in cases:
            self.assertNotIn(case.seed, reserved)
            if case.hazard:
                self.assertIn(replace(case, hazard=False), cases)

    def test_overlap_cannot_win_selection(self):
        rows = [dict(family=c.family, name=c.name, seed=c.seed, hazard=c.hazard,
                     status="pass", reds=0, steps=40, clear_stop=False, min_gap_m=2.,
                     first_brake=10 if c.hazard else None) for c in validation_cases()]
        self.assertTrue(score_checkpoint(rows, "test", 1)["eligible"])
        rows[0]["min_gap_m"] = 0.
        self.assertFalse(score_checkpoint(rows, "test", 1)["eligible"])
