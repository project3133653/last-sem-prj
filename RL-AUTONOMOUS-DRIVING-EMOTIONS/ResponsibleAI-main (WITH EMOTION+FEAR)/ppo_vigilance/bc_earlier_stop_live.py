"""Show Town02 seed 85211 live, with optional video and per-step CSV output."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
from unittest.mock import patch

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
from config import FPS, ROOT
from diagnose_85211 import prior_retry_transport
from v3_env import open_drills
from v3_live import TITLES, Viewer
from v3_score import write_json


class ReplayOutput:
    """Save one row and, if enabled, one video frame per simulator step."""

    def __init__(self, root, record_video):
        self.root = root
        self.record_video = record_video
        self.episode = 0
        self.stream = self.writer = self.video = None

    def start(self, episode):
        self.close()
        self.episode = episode
        self.folder = self.root if episode == 1 else self.root / f"replay-{episode:02d}"
        self.folder.mkdir(exist_ok=(episode == 1))
        self.stream = (self.folder / "steps.csv").open("x", newline="")
        self.writer = None
        self.last_step = 0

    def observe(self, screen, info, result):
        if self.stream is None or info is None or info["step"] <= self.last_step:
            return
        if self.writer is None:
            self.writer = csv.DictWriter(self.stream, fieldnames=list(info))
            self.writer.writeheader()
            if self.record_video:
                self.video = cv2.VideoWriter(str(self.folder / "replay.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), FPS,
                                             screen.get_size())
                if not self.video.isOpened():
                    raise RuntimeError(f"Could not open {self.folder / 'replay.mp4'}")
        self.writer.writerow(info)
        self.stream.flush()
        if self.video is not None:
            rgb = pygame.surfarray.array3d(screen).swapaxes(0, 1)
            self.video.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        self.last_step = info["step"]
        if result is not None:
            write_json(self.folder / "result.json", result)
            self.close()

    def close(self):
        if self.video is not None:
            self.video.release()
            self.video = None
        if self.stream is not None:
            self.stream.close()
            self.stream = None


class LiveMemoryViewer(Viewer):
    def __init__(self, car, driver, earlier_stop, output):
        mode = "ON" if earlier_stop else "OFF"
        super().__init__(car, {"B": driver}, version="Earlier stop",
                         model_labels={"B": f"Earlier stop · {mode}"}, tour_indices=(0,))
        self.output = output

    def draw(self, info=None, result=None):
        original = self.car.image
        page = original.copy()
        page[366:542, 748:1100] = cv2.resize(self.car.dashboard, (352, 176),
                                           interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(page, (748, 336), (1100, 365), (18, 32, 42), -1)
        cv2.putText(page, "Dashboard view 90 deg", (757, 357), cv2.FONT_HERSHEY_SIMPLEX,
                    .53, (223, 236, 245), 1, cv2.LINE_AA)
        if info is not None:
            memory = info["decision_memory"]
            streak = info["current_clearance_streak"]
            confirmed = info["confirmed_clearances"]
            cv2.rectangle(page, (12, 492), (591, 545), (18, 32, 42), -1)
            cv2.putText(page, f"Memory {memory:.2f}   Clearance {streak}/6   Confirmed {confirmed}",
                        (23, 526), cv2.FONT_HERSHEY_SIMPLEX, .68, (189, 236, 224), 1, cv2.LINE_AA)
        self.car.image = page
        try:
            super().draw(info, result)
        finally:
            self.car.image = original
        if self.car.episode != self.output.episode:
            self.output.start(self.car.episode)
        self.output.observe(self.screen, info, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, default=ROOT / "runs/vigilance-memory-20261223-164455")
    parser.add_argument("--port", type=int, default=2270)
    parser.add_argument("--earlier-stop", action="store_true",
                        help=f"Add {EARLIER_STOP_MARGIN_M:g} m to the unresolved-crossing STOP threshold")
    parser.add_argument("--record-video", action="store_true", help="Save the live HUD to replay.mp4")
    args = parser.parse_args()
    root, source = args.output_dir.resolve(), args.source_run.resolve()
    plan = json.loads((source / "plan.json").read_text())
    for name, path in (("baseline", BASELINE), ("response", CHECKPOINT), ("columns", SAVED_COLUMNS)):
        if fingerprint(path) != plan[f"{name}_sha256"]:
            raise ValueError(f"{name} does not match the archived experiment")
    case, = [c for c in trials()[1] if c.seed == 85211 and c.family == "dropout"]
    frozen, = [c for c in plan["comparison"] if c["seed"] == 85211 and c["family"] == "dropout"]
    if json.loads(json.dumps(asdict(case))) != frozen:
        raise ValueError("The archived 85211 case settings differ")
    store = source / "stores/85211.json"
    margin = EARLIER_STOP_MARGIN_M if args.earlier_stop else 0.
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "plan.json", dict(case=asdict(case), camera_fov_deg=90,
                                      extra_stop_distance_m=margin, record_video=args.record_video,
                                      store_sha256=fingerprint(store), response_sha256=fingerprint(CHECKPOINT)))
    torch.set_num_threads(2)
    response = PPO.load(CHECKPOINT, device="cpu")
    response.policy.set_training_mode(False)
    baseline, actor = load_policy(BASELINE), load_policy(BASELINE)
    load_columns(actor)
    actor.policy.set_training_mode(False)
    TITLES["dropout"] = "Pedestrian tracking dropout"
    output = ReplayOutput(root, args.record_video)
    try:
        with patch("v3_env.simulator", prior_retry_transport), \
                open_drills(root, args.port, live=True, wrapper=MemoryDrills, car_type=MemoryCar) as drills:
            car = drills.unwrapped
            car.args.confirm_ticks = plan["comparison_confirm_ticks"]
            car.reward_fn = AnticipationReward()
            env = StopCheckEnv(drills, baseline, actor.policy, lambda _: store)
            env.recovery.extra_stop_distance_m = margin
            viewer = LiveMemoryViewer(car, LiveDriver(response, True, env), args.earlier_stop, output)
            viewer.cases = [case]
            viewer.paused = False
            pygame.display.set_caption(
                f"CARLA | Town02 | Seed 85211 | Earlier stop {'ON' if args.earlier_stop else 'OFF'}")
            viewer.run(env)
    finally:
        output.close()


if __name__ == "__main__":
    main()
