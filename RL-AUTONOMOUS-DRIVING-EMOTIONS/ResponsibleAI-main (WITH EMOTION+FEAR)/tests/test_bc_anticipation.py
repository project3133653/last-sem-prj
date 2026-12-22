from dataclasses import replace
from pathlib import Path
import sys
import unittest

import torch

MAIN = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(MAIN / "ppo_vigilance"), str(MAIN.parent / "ResponsibleAI-improved")]
from bc_anticipation import ApproachCues, AnticipationLogits, CalibratedLogits, FEATURES, EXTRA, train_schedule
from carla_env.driving import Traffic
from config import FPS
from crossing_recovery import WalkerTrack


class AnticipationTests(unittest.TestCase):
    def test_lead_slowdown_requires_same_track(self):
        cues = ApproachCues()
        steady = Traffic(lead_id=7, gap_m=12, closing_mps=0)
        self.assertEqual(cues.observe(steady, [], 0, 6)[:3], (0., 0., 0.))
        closing = replace(steady, gap_m=10, closing_mps=2)
        self.assertGreater(cues.observe(closing, [], 0, 6)[1], 0.)
        another = replace(closing, lead_id=8, closing_mps=3.)
        self.assertEqual(cues.observe(another, [], 0, 6)[1], 0.)
        self.assertEqual(cues.observe(Traffic(), [], 0, 6), (0.,) * EXTRA)

    def test_new_inward_motion_after_first_crossing(self):
        cues = ApproachCues()
        first = WalkerTrack(1, 50., 1., .6, True)
        waiting = WalkerTrack(2, 54., 3., 0., False)
        cues.observe(Traffic(), [first, waiting], 44., 5.)
        clear = replace(first, lateral_m=3., outward_mps=2., conflicts=False)
        self.assertEqual(cues.observe(Traffic(), [clear, waiting], 44., 5.)[4], 0.)
        inward = replace(waiting, outward_mps=-1.5)
        self.assertGreater(cues.observe(Traffic(), [clear, inward], 44., 5.)[4], 0.)
        cues.reset()
        self.assertEqual(cues.observe(Traffic(), [clear, inward], 44., 5.)[4], 0.)

    def test_context_remains_for_a_later_walker_then_expires(self):
        cues = ApproachCues()
        first = WalkerTrack(1, 60., 1., 1., True)
        next_walker = WalkerTrack(2, 61., 3., -1.5, False)
        cues.observe(Traffic(), [first], 50., 3.)
        for _ in range(4 * FPS):
            self.assertEqual(cues.observe(Traffic(), [], 50., 3.)[4], 0.)
        self.assertGreater(cues.observe(Traffic(), [next_walker], 50., 3.)[4], 0.)
        for _ in range(2 * FPS):
            cues.observe(Traffic(), [], 50., 3.)
        self.assertEqual(cues.observe(Traffic(), [next_walker], 50., 3.)[4], 0.)

    def test_layer_leaves_zero_cue_logits_identical(self):
        layer = AnticipationLogits()
        obs = torch.zeros(2, FEATURES + EXTRA)
        obs[:, :3] = torch.tensor([-1., -3., -2.])
        obs[1, FEATURES] = 1.
        torch.testing.assert_close(layer(obs).argmax(1), layer.prior(obs[:, :FEATURES]).argmax(1))
        with torch.no_grad():
            layer.delta.weight[0].fill_(1.)
        torch.testing.assert_close(layer(obs)[0], layer.prior(obs[:1, :FEATURES])[0])
        self.assertTrue(all(not p.requires_grad for p in layer.prior.parameters()))

    def test_risk_adjustment_can_only_favor_lower_speed(self):
        layer = AnticipationLogits()
        obs = torch.zeros(1, FEATURES + EXTRA)
        obs[0, :3] = torch.tensor([-1., -3., -2.])
        obs[0, FEATURES] = 1.
        for weight in (1., -1.):
            with torch.no_grad():
                layer.delta.weight.fill_(weight)
            self.assertEqual(int(layer(obs).argmax(1)), 0)

    def test_calibrated_layer_has_positive_gradient_and_clear_passthrough(self):
        layer = CalibratedLogits()
        obs = torch.zeros(2, FEATURES + EXTRA)
        obs[:, :3] = torch.tensor([-1., -2., -3.])
        obs[1, FEATURES + 1] = 1.
        torch.testing.assert_close(layer(obs)[0], layer.prior(obs[:1, :FEATURES])[0])
        prefs = layer.preferences(obs[1:, FEATURES:])
        self.assertTrue((prefs > 0).all())
        prefs.sum().backward()
        self.assertGreater(float(layer.delta.weight.grad.abs().sum()), 0.)

    def test_training_contains_matched_controls(self):
        cases = train_schedule()
        self.assertEqual(len(cases), 24)
        self.assertTrue(all(replace(c, hazard=not c.hazard) in cases for c in cases))
