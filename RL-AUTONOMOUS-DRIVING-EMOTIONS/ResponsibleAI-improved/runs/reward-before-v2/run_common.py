import argparse
import csv
import json
import os
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import torch
from stable_baselines3.common.utils import set_random_seed

from config import ROOT, ROUTES, SCENARIOS, TARGETS_KMH, FPS
from novel_reward_shaping import LAMBDA_EMOTIONAL, LAMBDA_FEAR
from carla_env.simulator import simulator
from carla_env.carla_route_env import CarlaRouteEnv


def parser(training=False):
    p = argparse.ArgumentParser(description="Town02 PPO baseline A with emotion and fear")
    p.add_argument("--port", type=int, default=2010)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--scenario", choices=SCENARIOS, default="clear")
    p.add_argument("--schedule", choices=SCENARIOS, nargs="+",
                   help="Cycle these scenarios on episode reset instead of a single scenario")
    p.add_argument("--route", type=int, nargs=2, default=ROUTES[0] if training else ROUTES[1], metavar=("START", "END"))
    p.add_argument("--max_steps", type=int, default=1500 if training else 2600)
    p.add_argument("--vehicles", type=int, default=25)
    p.add_argument("--gui", action="store_true")
    p.add_argument("--video", action="store_true")
    p.add_argument("--emergency_brake", action="store_true",
                   help="Override a moving request below 1.5 s lead TTC, logged separately")
    p.add_argument("--output_dir", type=Path)
    p.add_argument("--crossings", type=int, default=1 if training else 3,
                   help="Number of separate pedestrian sites per crossing episode")
    p.set_defaults(training=training, assist=False)
    return p


@contextmanager
def environment(args):
    if os.environ.get("CONDA_DEFAULT_ENV") != "carla-ppo":
        raise RuntimeError("Activate carla-ppo")
    if args.crossings < 1:
        raise ValueError("--crossings must be positive")
    if args.max_steps < 1 or args.vehicles < 1 or args.seed < 0:
        raise ValueError("Use positive step and vehicle counts and a nonnegative seed")
    args.schedule = args.schedule or [args.scenario]
    if len(args.schedule) > 1:
        args.scenario = "mixed"
    else:
        args.scenario = args.schedule[0]
    mode = "train" if args.training else "eval-assisted" if args.assist else "eval"
    print(f"{mode} | Town02 {args.route[0]} -> {args.route[1]} | {args.schedule}")
    if args.output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        args.output_dir = ROOT / "runs" / f"{mode}-A-{args.scenario}-{stamp}"
    args.output_dir.mkdir(parents=True, exist_ok=False)
    print(f"Output {args.output_dir.resolve()}")
    meta = dict(variant="A", map="Town02", fps=FPS, targets_kmh=TARGETS_KMH,
                emotion_weight=LAMBDA_EMOTIONAL, fear_weight=LAMBDA_FEAR, **vars(args))
    (args.output_dir / "run.json").write_text(json.dumps(meta, indent=2, default=str))
    set_random_seed(args.seed)
    torch.set_num_threads(2)
    with simulator(args) as (client, world):
        env = CarlaRouteEnv(client, world, args)
        try:
            yield env
        finally:
            env.close()


class Trace:
    def __init__(self, stream):
        self.stream = stream
        self.writer = None

    def write(self, info):
        if self.writer is None:
            self.writer = csv.DictWriter(self.stream, fieldnames=list(info))
            self.writer.writeheader()
        self.writer.writerow({key: info[key] for key in self.writer.fieldnames})
