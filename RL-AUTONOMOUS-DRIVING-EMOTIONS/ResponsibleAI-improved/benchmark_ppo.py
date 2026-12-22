"""Compare CPU and CUDA PPO throughput without reading or writing trained weights."""
import argparse
import json
import os
import time
from contextlib import nullcontext
from datetime import datetime

import gymnasium as gym
import torch

from carla_env.state_commons import Encoder
from config import ROOT, TARGETS_KMH
from curriculum import ROLLOUT, STAGES, stage_options
from ppo_baseline import fresh_policy
from run_common import environment
from train import TrainingTrace


class SyntheticDriving(gym.Env):
    """Repeat fixed policy-sized inputs. No physics, camera inference or CARLA."""
    def __init__(self, seed):
        self.observation_space = Encoder().space
        self.action_space = gym.spaces.Discrete(len(TARGETS_KMH))
        self.observation_space.seed(seed)
        self.samples = [self.observation_space.sample() for _ in range(ROLLOUT)]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.index = 0
        return self.samples[0], {}

    def step(self, action):
        self.index = (self.index + 1) % ROLLOUT
        return self.samples[self.index], float(self.index % 2), False, False, {}


def measure(model, rollouts, callback=None):
    # Warm up a complete rollout and optimizer update before starting the clock.
    model.learn(ROLLOUT, callback=callback, log_interval=None)
    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)
    start = time.perf_counter()
    model.learn(rollouts * ROLLOUT, callback=callback, reset_num_timesteps=False, log_interval=None)
    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)
    elapsed = time.perf_counter() - start
    return dict(seconds=elapsed, steps_per_second=rollouts * ROLLOUT / elapsed)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--carla", action="store_true", help="Use the headless Town02 signals stage")
    cli.add_argument("--port", type=int, default=2010)
    cli.add_argument("--seed", type=int, default=100)
    cli.add_argument("--rollouts", type=int, default=4, help="Timed 512-step rollouts per device")
    cli.add_argument("--gpu-first", action="store_true", help="Reverse the order for a repeat test")
    cli.set_defaults(gui=False)
    options = cli.parse_args()
    if os.environ.get("CONDA_DEFAULT_ENV") != "carla-ppo":
        cli.error("Activate carla-ppo first")
    if options.rollouts < 1:
        cli.error("Use at least one timed rollout")
    if not torch.cuda.is_available():
        cli.error("PyTorch cannot access CUDA. No comparison performed.")
    torch.set_num_threads(2)
    mode = "carla" if options.carla else "synthetic"
    root = ROOT / "runs" / f"benchmark-{mode}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    root.mkdir(parents=True)
    results = {}
    order = ("cuda", "cpu") if options.gpu_first else ("cpu", "cuda")
    summary = dict(mode=mode, gpu=torch.cuda.get_device_name(0), seed=options.seed,
                   warmup_steps=ROLLOUT, timed_steps=options.rollouts * ROLLOUT, results=results)
    print(f"{mode} | {summary['gpu']} | {summary['timed_steps']} timed steps per device")
    print(root)
    for device in order:
        args = stage_options(options, STAGES[0], 0, root / device)
        args.device = device
        args.steps = ROLLOUT + summary["timed_steps"]
        context = environment(args) if options.carla else nullcontext(SyntheticDriving(args.seed))
        with context as env:
            model = fresh_policy(env, args.seed, ROLLOUT, device=device)
            if model.device.type != device:
                raise RuntimeError(f"Requested {device}, got {model.device}")
            if options.carla:
                with (args.output_dir / "steps.csv").open("w", newline="") as stream:
                    results[device] = measure(model, options.rollouts, TrainingTrace(stream))
            else:
                results[device] = measure(model, options.rollouts)
            print(f"{device} | {results[device]['steps_per_second']:.1f} steps/s")
            (root / "summary.json").write_text(json.dumps(summary, indent=2))
            del model
    speedup = results["cuda"]["steps_per_second"] / results["cpu"]["steps_per_second"]
    print(f"CUDA throughput / CPU throughput = {speedup:.3f} (above 1 favors CUDA)")
    if not options.carla:
        print("Synthetic inputs only. Use --carla on an idle machine for simulator throughput.")


if __name__ == "__main__":
    main()
