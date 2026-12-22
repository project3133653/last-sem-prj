"""Measure anticipation when a second pedestrian appears after the ego resumes."""
import argparse
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import torch
from stable_baselines3 import PPO

from bc_anticipation import (
    AnticipationDrills, AnticipationEnv, AnticipationReward, DelayedCrossing,
    Driver, RECENT_CONFLICT_S, evaluate_arm,
)
from ppo_baseline import BASELINE, load_policy
from run import OUTPUT
from v3_cases import TEST, VALID, pair
from v3_env import open_drills
from v3_score import write_json


class CrossingAfterResume(DelayedCrossing):
    following_offset_m = 11.

    def advance(self):
        car = self.env
        first, second = self.crossings
        first.advance(car.steps, car.progress_m)
        self.trigger_tick = first.trigger_tick
        if not car.drill.hazard or self.trigger_tick is None:
            return
        moving_again = car.steps - self.trigger_tick >= 45 and car.speed_mps > 1.
        if second.trigger_tick is None and moving_again and car.progress_m >= second.position_m - 9.:
            second.trigger_tick = car.steps
        if second.trigger_tick is not None:
            second.advance(car.steps, car.progress_m)


class ResumeDrills(AnticipationDrills):
    def reset(self, **kwargs):
        self.second_start_speed = self.second_start_tick = None
        if getattr(self.fixed, "family", None) != "follow":
            return super().reset(**kwargs)
        with patch("bc_anticipation.DelayedCrossing", CrossingAfterResume):
            obs, info = super().reset(**kwargs)
        self.target = self.env.scenario.crossings[1].position_m + 6.
        return obs, info

    def step(self, action):
        obs, reward, done, trunc, info = super().step(action)
        if self.second_start_tick is None and info["following_triggered"]:
            self.second_start_speed = info["decision_speed_mps"]
            self.second_start_tick = info["step"]
        return obs, reward, done, trunc, info

    def result(self, info):
        return dict(super().result(info), second_start_tick=self.second_start_tick,
                    second_start_speed_mps=self.second_start_speed)


class LiveAnticipationEnv(AnticipationEnv):
    def configure(self, variant):
        super().configure(variant)
        # Both arms keep the same recovery supervisor.
        self.enabled = True

    def step(self, action):
        obs, reward, done, trunc, info = super().step(action)
        info["anticipation_enabled"] = self.display_variant == "B"
        return obs, reward, done, trunc, info


class LiveDriver(Driver):
    def __init__(self, policy, use_cues, env):
        super().__init__(policy, use_cues)
        self.env = env

    def predict(self, obs, deterministic=True):
        return self(self.env, obs), None


def show(root, port, model):
    from v3_live import Viewer

    lead, same_speed = pair("lead", 632220, TEST, 2)
    following, waiting = [replace(c, family="follow") for c in pair("run", 541002, VALID, 2)]
    with open_drills(root, port, live=True, wrapper=ResumeDrills) as drills:
        drills.unwrapped.reward_fn = AnticipationReward()
        env = LiveAnticipationEnv(drills, load_policy(BASELINE))
        viewer = Viewer(drills.unwrapped,
                        {"A": LiveDriver(model, False, env), "B": LiveDriver(model, True, env)},
                        version="Anticipation",
                        model_labels={"A": "A   Cues off", "B": "B   Cues on"},
                        tour_indices=(0, 1, 2, 3))
        viewer.cases = [lead, following, same_speed, waiting]
        viewer.start_tour()
        viewer.run(env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--port", type=int, default=2120)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    model = PPO.load(args.checkpoint, device="cpu")
    model.policy.set_training_mode(False)
    mode = "live" if args.live else "resume"
    root = OUTPUT / f"bc-anticipation-{mode}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    root.mkdir()
    print("Output", root, flush=True)
    write_json(root / "plan.json", dict(checkpoint=str(args.checkpoint.resolve()),
                                       recent_conflict_s=RECENT_CONFLICT_S, video=False))
    if args.live:
        show(root, args.port, model)
        return
    cases = [replace(c, family="follow") for level in (1, 2)
             for c in pair("run", 541000 + level, VALID, level)]
    with open_drills(root, args.port, wrapper=ResumeDrills) as drills:
        drills.unwrapped.reward_fn = AnticipationReward()
        env = AnticipationEnv(drills, load_policy(BASELINE))
        report = {}
        for arm, enabled in (("reference", False), ("response", True)):
            report[arm] = evaluate_arm(env, model, cases, root, arm, enabled)
            for row in report[arm]:
                if row["hazard"]:
                    print(arm, row["seed"], row["status"], "second at", row["second_start_speed_mps"],
                          "clearance", row["min_gap_m"], flush=True)
        write_json(root / "comparison.json", report)
    print("Completed", root)


if __name__ == "__main__":
    main()
