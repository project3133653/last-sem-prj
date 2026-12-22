from dataclasses import replace
from pathlib import Path
import sys
import unittest

import gymnasium as gym
import torch

MAIN = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(MAIN / "ppo_vigilance"), str(MAIN.parent / "ResponsibleAI-improved")]
from carla_env.driving import Traffic
from v3_cases import BLOCK, TEST, VALID, suite
from v3_env import ends_block
from v4_profile import ApproachFeatures, STAGES, eligible, schedule, select, validation_cases


class TrainingChecks(unittest.TestCase):
    def test_schedule(self):
        validation = validation_cases()
        reserved = {c.seed for c in validation + suite("test")}
        self.assertEqual(len({(c.name, c.seed) for c in validation}), 20)
        total = 0
        for index in range(len(STAGES)):
            cases = schedule(100, index)
            self.assertEqual(cases, schedule(100, index))
            total += len(cases) * BLOCK
            self.assertTrue(any(c.family == "signal" for c in cases))
            if index:
                self.assertEqual(sum(c.family == "route" for c in cases), 18)
            for case in cases:
                self.assertNotIn(case.seed, reserved)
                self.assertNotIn(case.route, [VALID, TEST])
                if case.hazard:
                    self.assertEqual(cases.count(replace(case, hazard=False)), 1)
        self.assertEqual(total, 204800)

    def test_long_route_and_case_changes(self):
        cases = schedule(100, 1)
        self.assertFalse(ends_block(None, BLOCK))
        self.assertFalse(ends_block(cases, 1))
        for slot in range(1, 6):
            self.assertFalse(ends_block(cases, slot * BLOCK))
        for slot in (6, 7, len(cases)):
            self.assertTrue(ends_block(cases, slot * BLOCK))

    def test_no_promotion_for_violations_or_stalling(self):
        clean = [dict(family=f, status="pass", reds=0) for f in ("signal", "route", "gap")]
        self.assertTrue(eligible(clean))
        self.assertFalse(eligible(clean[1:]))
        self.assertFalse(eligible([dict(clean[0], status="incomplete"), *clean[1:]]))
        self.assertFalse(eligible([*clean[:2], dict(clean[2], reds=1)]))
        unsafe = dict(eligible=False, rank=[1])
        ok = dict(eligible=True, rank=[.75])
        self.assertIsNone(select([unsafe]))
        self.assertEqual(select([unsafe, ok]), ok)

    def test_approach_and_reset(self):
        space = gym.spaces.Dict({"vehicle": gym.spaces.Box(-1., 1., (4,)),
                                 "traffic": gym.spaces.Box(-1., 1., (14,))})
        features = ApproachFeatures(space)
        red = Traffic(light_state=0, light_m=5)
        scenes = [red, replace(red, light_state=2), replace(red, light_m=40),
                  Traffic(roadside_m=6), Traffic(), Traffic(), Traffic(pedestrian_id=1)]
        traffic = torch.tensor([s.features() for s in scenes])
        traffic[4, -2] = traffic[6, -2] = .8
        vehicle = torch.zeros(len(scenes), 4)
        vehicle[:, 0] = .5
        out = features(dict(traffic=traffic, vehicle=vehicle))
        self.assertEqual(out.shape[1], features.features_dim)
        extra = out[:, -6:]
        self.assertTrue((extra[0, :2] > 0).all())
        self.assertTrue((extra[1:3] == 0).all())
        self.assertTrue((extra[3, 2:4] > 0).all())
        self.assertTrue((extra[4, 4:] > 0).all())
        self.assertTrue((extra[5:] == 0).all())
