"""Replay a saved Town02 vigilance evaluation in the live viewer."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import time

import pygame
from stable_baselines3 import PPO
import torch

from bc_anticipation import AnticipationDrills, AnticipationReward
from bc_dynamic_speed import DynamicCar, DynamicEnv, run_arm
from config import FPS
from ppo_baseline import BASELINE, load_policy
from v3_audit import fingerprint
from v3_cases import Case
from v3_env import open_drills
from v3_live import Viewer
from v3_score import summarize, write_json


PROJECT = Path(__file__).resolve().parents[3]
DEFAULT_PLAN = PROJECT / (
    "results_ppo+bc+vigilance _model/Town02-20261221-213744-444787/plan.json"
)


class ViewerClosed(Exception):
    pass


class EvaluationViewer(Viewer):
    def text(self, value, x, y, size=16, color=None):
        if y == 548 and x == 16:
            value = "Space   Pause / Resume     Esc   Stop evaluation"
        if y == 510 and x == 16:
            value = value.replace("Space to replay", "Evaluation")
        if color is None:
            return super().text(value, x, y, size)
        return super().text(value, x, y, size, color)

    def control(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                raise ViewerClosed()
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                raise ViewerClosed()
            if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                self.paused = not self.paused


class VisibleEvaluation(DynamicEnv):
    def __init__(self, drills, baseline, viewer, cases):
        super().__init__(drills, baseline)
        self.viewer = viewer
        self.index_by_case = {(case.name, case.seed): index for index, case in enumerate(cases)}
        self.last_info = self.last_result = None
        self.show_result_until = 0.

    def reset(self, **kwargs):
        while time.monotonic() < self.show_result_until or self.viewer.paused:
            self.viewer.control()
            self.viewer.clock.tick(FPS)
        obs = super().reset(**kwargs)
        self.viewer.index = self.index_by_case[(self.fixed.name, self.fixed.seed)]
        self.viewer.reds = 0
        self.last_info = self.last_result = None
        self.viewer.draw()
        return obs

    def step(self, action):
        self.viewer.control()
        while self.viewer.paused:
            self.viewer.draw(self.last_info)
            self.viewer.clock.tick(FPS)
            self.viewer.control()
        self.viewer.clock.tick(FPS)
        transition = super().step(action)
        self.last_info = transition[-1]
        self.viewer.reds += int(self.last_info["crossed_red"])
        self.viewer.draw(self.last_info)
        return transition

    def result(self, info):
        row = super().result(info)
        self.last_result = row
        self.viewer.draw(info, row)
        self.show_result_until = time.monotonic() + 1.
        return row


def project_path(saved_path):
    path = Path(saved_path)
    if path.is_absolute():
        source_root = path.parts.index("RL-AUTONOMOUS-DRIVING-EMOTIONS")
        path = Path(*path.parts[source_root:])
    return (PROJECT / path).resolve()


def load_plan(path):
    plan = json.loads(path.read_text())
    checkpoint = project_path(plan["checkpoint"])
    baseline = project_path(plan["baseline"])
    hashes = {project_path(file): digest for file, digest in plan["sha256"].items()
              if Path(file).suffix == ".zip"}
    if baseline != BASELINE or any(
        fingerprint(file) != hashes.get(file) for file in (checkpoint, baseline)
    ):
        raise ValueError("The policy files do not match the evaluation plan")
    cases = [Case(**{**case, "route": tuple(case["route"])})
             for group in plan["groups"].values() for case in group]
    if len(cases) != plan["episodes"] or FPS != plan["fps"]:
        raise ValueError("The episode count or simulator rate does not match the plan")
    return plan, checkpoint, hashes, cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--port", type=int, default=2250)
    args = parser.parse_args()
    root = args.output_dir.resolve()
    prior_path = args.plan.resolve()
    plan, checkpoint, checkpoint_hashes, cases = load_plan(prior_path)
    port = args.port
    root.mkdir(parents=True, exist_ok=False)
    started = datetime.now().astimezone().isoformat()
    write_json(root / "plan.json", dict(
        model=plan["model"], map=plan["map"], checkpoint=str(checkpoint),
        baseline=str(BASELINE), sha256={str(path): digest for path, digest in checkpoint_hashes.items()},
        replay_of=str(prior_path),
        episodes=len(cases), fps=FPS, groups=plan["groups"], port=port,
        gui=True, video=False, dynamic_speed=True, recovery=True,
        retained_vigilance=True, anticipation=True, persistent_location_memory=False,
        deterministic_policy=True,
    ))
    write_json(root / "status.json", dict(state="starting", started_local=started))
    torch.set_num_threads(2)
    model = PPO.load(checkpoint, device="cpu")
    model.policy.set_training_mode(False)
    baseline = load_policy(BASELINE)
    state = "failed"
    try:
        with open_drills(root, port, live=True, wrapper=AnticipationDrills, car_type=DynamicCar) as drills:
            car = drills.unwrapped
            assert car.args.gui and not car.args.video and car.args.town == plan["map"]
            car.reward_fn = AnticipationReward()
            car._display = lambda info: None
            viewer = EvaluationViewer(car, {"B": model}, version="Evaluation",
                                      model_labels={"B": "PPO+BC Vigilance"})
            viewer.cases = cases
            viewer.paused = False
            env = VisibleEvaluation(drills, baseline, viewer, cases)
            write_json(root / "status.json", dict(state="running", started_local=started))
            rows = run_arm(env, model, cases, root, True)
            assert len(rows) == len(cases)
            state = "completed"
    except (ViewerClosed, KeyboardInterrupt):
        state = "canceled"
        print("GUI evaluation stopped", flush=True)
    finally:
        pygame.quit()
        episodes = root / "dynamic" / "episodes.json"
        rows = json.loads(episodes.read_text()) if episodes.is_file() else []
        status = dict(state=state, started_local=started, completed_episodes=len(rows),
                      planned_episodes=len(cases))
        if rows:
            status["overall"] = summarize(rows)
        write_json(root / "status.json", status)
        if state == "completed":
            write_json(root / "summary.json", status)
        print("Evaluation status", json.dumps(status), flush=True)


if __name__ == "__main__":
    main()
