"""Live-only Town02 85211 replay using the saved earlier-stop experiment."""
from dataclasses import asdict
import json
from pathlib import Path
import sys

import cv2
import pygame
from stable_baselines3 import PPO
import torch

from bc_anticipation import AnticipationReward
from bc_anticipation_replay import LiveDriver
from bc_earlier_stop import EARLIER_STOP_MARGIN_M, StopCheckEnv
from bc_persistent_memory import (
    BASELINE, CHECKPOINT, SAVED_COLUMNS, MemoryCar, MemoryDrills,
    fingerprint, load_columns, load_policy, trials,
)
from diagnose_85211 import prior_retry_transport
from unittest.mock import patch
from v3_env import open_drills
from v3_live import TITLES, Viewer
from v3_score import write_json


class LiveMemoryViewer(Viewer):
    def draw(self, info=None, result=None):
        original = self.car.image
        page = original.copy()
        dashboard = cv2.resize(self.car.dashboard, (352, 176), interpolation=cv2.INTER_NEAREST)
        page[366:542, 748:1100] = dashboard
        cv2.rectangle(page, (748, 336), (1100, 365), (18, 32, 42), -1)
        cv2.putText(page, "Dashboard view 90 deg", (757, 357), cv2.FONT_HERSHEY_SIMPLEX,
                    .53, (223, 236, 245), 1, cv2.LINE_AA)
        if info is not None:
            memory = info["decision_memory"]
            frames = info["current_clearance_streak"]
            confirmed = info["confirmed_clearances"]
            cv2.rectangle(page, (12, 492), (591, 545), (18, 32, 42), -1)
            cv2.putText(page, f"Memory {memory:.2f}   Clearance {frames}/6   Confirmed {confirmed}",
                        (23, 526), cv2.FONT_HERSHEY_SIMPLEX, .68, (189, 236, 224), 1, cv2.LINE_AA)
        self.car.image = page
        try:
            super().draw(info, result)
        finally:
            self.car.image = original
        if result is not None and not self.result_path.exists():
            write_json(self.result_path, result)


def main():
    root = Path(__file__).resolve().parent
    source = root.parent / "vigilance-memory-20261223-164455"
    proof = root.parent / "vigilance-memory-earlier-stop-20261227-191335" / "evaluation-final" / "plan.json"
    plan = json.loads(proof.read_text())
    assert plan["extra_stop_distance_m"] == EARLIER_STOP_MARGIN_M
    for key, path in (("baseline", BASELINE), ("model", CHECKPOINT), ("columns", SAVED_COLUMNS)):
        if fingerprint(path) != plan[f"{key}_sha256"]:
            raise ValueError(f"Saved {key} does not match the tested run")
    case, = [c for c in trials()[1] if c.seed == 85211 and c.family == "dropout"]
    store = source / "stores/85211.json"
    assert store.is_file()
    write_json(root / "plan.json", dict(case=asdict(case), extra_stop_distance_m=EARLIER_STOP_MARGIN_M,
                                      camera_fov_deg=90, video=False, mode="live",
                                      store_sha256=fingerprint(store), response_sha256=fingerprint(CHECKPOINT)))
    torch.set_num_threads(2)
    response = PPO.load(CHECKPOINT, device="cpu")
    response.policy.set_training_mode(False)
    baseline, actor = load_policy(BASELINE), load_policy(BASELINE)
    load_columns(actor)
    actor.policy.set_training_mode(False)
    TITLES["dropout"] = "Pedestrian tracking dropout"
    with patch("v3_env.simulator", prior_retry_transport), \
            open_drills(root, int(sys.argv[1]), live=True, wrapper=MemoryDrills, car_type=MemoryCar) as drills:
        car = drills.unwrapped
        car.args.confirm_ticks = 6
        car.reward_fn = AnticipationReward()
        env = StopCheckEnv(drills, baseline, actor.policy, lambda _: store)
        env.recovery.extra_stop_distance_m = EARLIER_STOP_MARGIN_M
        viewer = LiveMemoryViewer(car, {"B": LiveDriver(response, True, env)}, version="Earlier stop",
                                  model_labels={"B": "Earlier stop · ON"}, tour_indices=(0,))
        viewer.cases = [case]
        viewer.result_path = root / "result.json"
        viewer.half_speed = True
        viewer.paused = False
        pygame.display.set_caption("CARLA | Town02 | Seed 85211 | Earlier stop")
        print("Viewer controls: Space pause/replay, R restart, S speed, Esc close", flush=True)
        viewer.run(env)


if __name__ == "__main__":
    main()
