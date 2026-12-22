"""Launcher tests do not call PPO.learn or start CARLA."""
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
from ppo_baseline import fresh_policy

from curriculum import (Progress, ROLLOUT, STAGES, TOTAL, describe, resume,
                        save_checkpoint, stage_options)


class DummyDrivingEnv(gym.Env):
    observation_space = gym.spaces.Dict({"vehicle": gym.spaces.Box(-1, 1, (4,), np.float32)})
    action_space = gym.spaces.Discrete(3)


class CurriculumTests(unittest.TestCase):
    def test_stage_settings(self):
        options = SimpleNamespace(seed=100, port=2010, gui=True)
        self.assertEqual(TOTAL, 102400)
        outputs = set()
        for i, stage in enumerate(STAGES):
            args = stage_options(options, stage, i, Path("example"))
            self.assertTrue(args.gui)
            self.assertFalse(args.assist or args.emergency_brake or args.roadside)
            self.assertEqual(args.training_method, "ppo_only")
            self.assertEqual(args.steps % ROLLOUT, 0)
            self.assertEqual(args.route, stage.route)
            outputs.add(args.output_dir)
        self.assertEqual(len(outputs), 4)
        self.assertEqual(STAGES[-1].crossings, 3)
        self.assertIn("traffic", STAGES[-1].schedule)

    def test_resume_roundtrip_without_optimization(self):
        # Use an initialized model and synthetic counter for serialization only.
        model = fresh_policy(DummyDrivingEnv(), 123, ROLLOUT)
        model.num_timesteps = ROLLOUT
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "plan.json").write_text(json.dumps(describe(123)))
            save_checkpoint(model, root / "latest.zip")
            restored = resume(root, SimpleNamespace(seed=None))
            restored.set_env(DummyDrivingEnv())
            self.assertEqual(restored.num_timesteps, ROLLOUT)
            self.assertEqual(restored.training_method, "ppo_only")
            self.assertEqual(restored.training_reward, describe(123)["reward"])
            self.assertFalse((root / "latest.pending.zip").exists())
            with self.assertRaises(ValueError):
                resume(root, SimpleNamespace(seed=124))

            del model.training_method
            save_checkpoint(model, root / "latest.zip")
            with self.assertRaisesRegex(ValueError, "PPO-only"):
                resume(root, SimpleNamespace(seed=123))

    def test_progress_and_override_guard(self):
        stream = io.StringIO()
        progress = Progress(stream, Path("unused"), "signals")
        info = dict(scenario="clear", outcome="running", assisted=False, override=False,
                    requested_kmh=0, crossed_red=False, reward=0.25)
        progress.locals = {"infos": [info]}
        self.assertTrue(progress._on_step())
        self.assertEqual(progress.stops, 1)
        self.assertEqual(len(list(csv.DictReader(io.StringIO(stream.getvalue())))), 1)
        info["override"] = True
        with self.assertRaises(RuntimeError):
            progress._on_step()

