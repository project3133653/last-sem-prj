import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from eval import evaluation_args
from ppo_baseline import BASELINE, load_policy
from run_common import parser


class BaselineTests(unittest.TestCase):
    def test_default_unassisted_policy(self):
        with patch("eval.load_policy") as load:
            model = load.return_value
            model.action_space.n = 3
            model.roadside = True
            model.training_method = "ppo_bc"
            model.num_timesteps = 102400
            model.training_reward = "A2"
            args, selected = evaluation_args([])
            load.assert_called_once_with(BASELINE.resolve())
            self.assertIs(selected, model)
            self.assertFalse(args.assist or args.emergency_brake)
            self.assertTrue(args.roadside)
            self.assertEqual(args.training_method, "ppo_bc")
            self.assertEqual(args.training_reward, "A2")

    def test_original_braking_replay(self):
        with patch("eval.load_policy") as load:
            load.return_value.action_space.n = 3
            load.return_value.num_timesteps = 102400
            args, _ = evaluation_args(["--gui", "--original_braking"])
            load.assert_called_once_with(BASELINE.resolve())
            self.assertTrue(args.gui and args.original_braking)
            self.assertFalse(args.assist or args.emergency_brake)
        for option in ("--assist", "--emergency_brake"):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                evaluation_args(["--original_braking", option])

    def test_probe_never_loads_weights(self):
        with patch("eval.load_policy") as load:
            args, selected = evaluation_args(["--probe", "stop"])
            self.assertIsNone(selected)
            self.assertEqual(args.training_method, "scripted_probe")
            load.assert_not_called()

    def test_training_has_no_override_option(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser(training=True).parse_args(["--emergency_brake"])

    def test_reject_fit_before_loading_for_eval_and_resume(self):
        with tempfile.TemporaryDirectory() as folder, patch("ppo_baseline.PPO.load") as load:
            path = Path(folder) / "model.zip"
            path.touch()
            path.with_name("fit.json").write_text('{"method":"actor behaviour cloning"}')
            for resume in (False, True):
                with self.assertRaisesRegex(ValueError, "Behaviour-cloned"):
                    load_policy(path, resume=resume)
            load.assert_not_called()
