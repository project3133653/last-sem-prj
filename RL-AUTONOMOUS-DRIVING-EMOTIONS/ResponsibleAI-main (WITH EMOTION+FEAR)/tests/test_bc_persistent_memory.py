from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

MAIN = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(MAIN / "ppo_vigilance"), str(MAIN.parent / "ResponsibleAI-improved")]

from bc_dynamic_speed import DynamicEnv
from bc_persistent_memory import MemoryEnv, parity_check, trials


class VigilanceMemoryTests(unittest.TestCase):
    def setUp(self):
        self.env = MemoryEnv.__new__(MemoryEnv)
        self.env.env = SimpleNamespace(unwrapped=SimpleNamespace(traffic=object(), progress_m=5.))
        self.env.store = Mock()
        self.env.events = Mock()
        self.env.memory_actor = Mock()
        self.env.memory_actor.obs_to_tensor.return_value = None, None
        self.env.memory_actor.get_distribution.return_value = SimpleNamespace(
            distribution=SimpleNamespace(logits=torch.tensor([[3., 2., 1.]])))
        self.obs = {"traffic": np.zeros(14, dtype=np.float32)}
        self.encoded = np.arange(17, dtype=np.float32)

    def test_empty_or_yielded_memory_uses_original_vigilance_inputs(self):
        self.env.events.memory_input.return_value = 0.
        with patch.object(DynamicEnv, "encode", return_value=self.encoded):
            self.assertIs(self.env.encode(self.obs), self.encoded)
        self.env.memory_actor.get_distribution.assert_not_called()

    def test_memory_changes_only_the_three_baseline_preferences(self):
        self.env.events.memory_input.return_value = .65
        original = self.encoded.copy()
        with patch.object(DynamicEnv, "encode", return_value=self.encoded):
            changed = self.env.encode(self.obs)
        np.testing.assert_array_equal(changed[:3], [3., 2., 1.])
        np.testing.assert_array_equal(changed[3:], original[3:])
        supplied = self.env.memory_actor.obs_to_tensor.call_args.args[0]["traffic"]
        self.assertAlmostEqual(float(supplied[-1]), .65)
        self.assertEqual(float(supplied[-2]), 0.)
        self.assertFalse(self.obs["traffic"].any())

    def test_parity_rejects_a_difference_in_the_actual_command(self):
        row = dict(step="1", policy_action="2", recovery_action="1", recovery_phase="track_lost",
                   control_reason="request", outcome="running", target_kmh="12",
                   command_throttle="0.2", command_brake="0", decision_memory="0")
        self.assertEqual(parity_check([row], [row]), 1)
        with self.assertRaises(ValueError):
            parity_check([row], [dict(row, command_brake="0.01")])

    def test_cases_share_route_and_site_across_arms(self):
        recording, comparison = trials()
        for recorded in recording:
            matched = [case for case in comparison if case.seed == recorded.seed]
            self.assertEqual(len(matched), 3)
            self.assertTrue(all((case.route, case.site_m) == (recorded.route, recorded.site_m)
                                for case in matched))
            self.assertEqual([case.gap_ticks for case in matched], [0, 0, 15])
