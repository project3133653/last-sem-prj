"""Fresh PPO + observation-only vigilance using the pilot's Town02 curriculum."""
import argparse
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import datetime
import json
import os
from pathlib import Path
import time

import torch

from carla_env.history import History
from config import FPS
from curriculum import ROLLOUT, STAGES, describe, stage_options, save_checkpoint
from novel_reward_shaping import USE_NOVEL_REWARDS, LAMBDA_EMOTIONAL, LAMBDA_FEAR
from ppo_baseline import fresh_policy, load_policy
from run_common import environment, Trace
from train import TrainingTrace
from observation import VigilanceObservation
from revised import REVISED, PARAMS, fresh_revised_policy

OUTPUT = Path(__file__).resolve().parent / "runs"
TAU_S, ALPHA = 1., .8


def plan_for(seed, stages, profile="original"):
    plan = describe(seed)
    plan.update(variant="B", stages=[asdict(s) for s in stages], total_steps=sum(s.steps for s in stages),
                vigilance=True, tau_s=TAU_S, alpha=ALPHA, location_memory=False,
                emotion_weight=LAMBDA_EMOTIONAL, fear_weight=LAMBDA_FEAR,
                video=False, gui=False, fps=FPS, device="cpu")
    if profile == "revised":
        plan.update(profile=profile, ppo=PARAMS, features="SignalFeatures", roadside=True)
    return json.loads(json.dumps(plan))


@contextmanager
def session(args):
    args.variants = ["B"]
    args.video = args.gui = False
    with environment(args) as car:
        # The pilot labels every run with a variants list as "multiple".
        meta = args.output_dir / "run.json"
        record = json.loads(meta.read_text())
        record.update(variant="B", vigilance=True, location_memory=False, tau_s=TAU_S, alpha=ALPHA)
        meta.write_text(json.dumps(record, indent=2))
        history = History(args.town, car.route, car.path.distance, tau_s=TAU_S, alpha=ALPHA)
        yield VigilanceObservation(car, history)


def initialize(env, seed, profile="original"):
    model = (fresh_revised_policy(env, seed) if profile == "revised"
             else fresh_policy(env, seed, ROLLOUT))
    model.observation_variant = "B"
    return model


def restore(root):
    model = load_policy(root / "latest.zip", resume=True)
    if (getattr(model, "observation_variant", None) != "B"
            or model.n_steps != ROLLOUT or model.num_timesteps % ROLLOUT):
        raise ValueError("Expected a completed PPO rollout from this Model B trainer")
    return model


class Progress(TrainingTrace):
    def __init__(self, stream, root, stage, total):
        super().__init__(stream)
        self.stream, self.root, self.stage, self.total = stream, root, stage, total
        self.count = self.active = self.collisions = self.red = self.timeouts = 0
        self.start = time.monotonic()

    def _on_rollout_start(self):
        if self.count:
            save_checkpoint(self.model, self.root / "latest.zip")

    def _on_step(self):
        super()._on_step()
        info = self.locals["infos"][0]
        self.active += int(info["vigilance"] > .01)
        self.collisions += int(info["outcome"] == "collision")
        self.red += int(info["crossed_red"])
        self.timeouts += int(info["outcome"] == "timeout")
        self.count += 1
        if self.count % ROLLOUT == 0:
            self.stream.flush()
            rate = self.count / max(time.monotonic() - self.start, .001)
            print(f"[{self.stage}] {self.num_timesteps:,}/{self.total:,} | {rate:.1f} steps/s | "
                  f"V > 0.01 on {self.active}/{self.count} decisions | collisions {self.collisions} | "
                  f"red violations {self.red} | timeouts {self.timeouts}")
        return True


def check(options, root):
    # Exercise the real policy input with a hazard and the matched clear pass.
    stage = replace(STAGES[2], schedule=("crossing", "crossing-clear"), steps=ROLLOUT)
    args = stage_options(options, stage, 0, root)
    args.roadside = options.profile == "revised"
    with session(args) as env:
        for mode in stage.schedule:
            obs, _ = env.reset(seed=options.seed)
            if env.unwrapped.mode != mode or any(obs["traffic"][-2:]):
                raise RuntimeError("Scenario or history reset failed")
            peak = 0.
            with (root / f"{mode}.csv").open("w", newline="") as file:
                trace = Trace(file)
                for _ in range(stage.episode_limit):
                    obs, _, done, truncated, info = env.step(2)
                    trace.write(info)
                    if not env.observation_space.contains(obs):
                        raise RuntimeError("Observation out of bounds")
                    peak = max(peak, float(obs["traffic"][-2]))
                    if done or truncated:
                        break
            print(f"Scripted {mode}: {info['outcome']} | peak V {peak:.3f}")
            if (mode == "crossing") != (peak > 0.):
                raise RuntimeError("Expected vigilance only on the crossing")
        model = initialize(env, options.seed, options.profile)
        model.learn(ROLLOUT)
        save_checkpoint(model, root / "latest.zip")
        restored = restore(root)
        if restored.num_timesteps != ROLLOUT:
            raise RuntimeError("Incorrect checkpoint step")
        obs, _ = env.reset(seed=options.seed)
        with (root / "episode.csv").open("w", newline="") as file:
            trace = Trace(file)
            for _ in range(stage.episode_limit):
                action, _ = restored.predict(obs, deterministic=True)
                obs, _, done, truncated, info = env.step(int(action))
                trace.write(info)
                if done or truncated:
                    break
        print(f"Reloaded smoke model: {info['outcome']}, {info['progress_m']:.1f} m")
    print("Preflight complete. Smoke weights are separate from training.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int)
    cli.add_argument("--port", type=int, default=2110)
    cli.add_argument("--profile", choices=["original", "revised"])
    cli.add_argument("--short", action="store_true", help="One tenth of the profile budget")
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--plan", action="store_true")
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--resume", type=Path, metavar="RUN_DIR")
    options = cli.parse_args()
    options.gui = False
    if os.getenv("CONDA_DEFAULT_ENV") != "carla-ppo":
        cli.error("Activate carla-ppo")
    if not USE_NOVEL_REWARDS or (LAMBDA_EMOTIONAL, LAMBDA_FEAR) != (.10, .05):
        cli.error("Expected the shared emotion and fear reward weights")
    previous = None
    if options.resume:
        previous = json.loads((options.resume / "plan.json").read_text())
        if previous["total_steps"] in (10240, 20480):
            options.short = True
    if options.profile is None:
        options.profile = previous.get("profile", "original") if previous else "original"
    if options.seed is None:
        options.seed = previous["seed"] if previous else 100
    if not 0 <= options.seed <= 2**32 - 50001 or not 1 <= options.port <= 59535:
        cli.error("Invalid seed or port")
    stages = REVISED if options.profile == "revised" else STAGES
    if options.short:
        stages = [replace(s, steps=s.steps // 10) for s in stages]
    plan = plan_for(options.seed, stages, options.profile)
    if previous and plan != previous:
        cli.error("Seed or training settings do not match the previous run")
    total = plan["total_steps"]
    if options.plan:
        print(json.dumps(plan, indent=2))
        return
    torch.set_num_threads(2)
    model = restore(options.resume) if options.resume else None
    if model and getattr(model, "training_profile", "original") != options.profile:
        cli.error("Checkpoint profile does not match the plan")
    if model and model.num_timesteps >= total:
        cli.error("Already complete")
    label = "check" if options.check else "train"
    root = OUTPUT / f"{label}-B-{datetime.now():%Y%m%d-%H%M%S-%f}"
    root.mkdir(parents=True)
    print("Output:", root)
    if options.check:
        check(options, root)
        return
    (root / "plan.json").write_text(json.dumps(plan, indent=2))
    if model:
        (root / "resumed_from.txt").write_text(str(options.resume.resolve()))
        save_checkpoint(model, root / "latest.zip")
    print(f"PPO B | {total:,} steps | seed {options.seed} | vigilance on | memory off")
    stop_at = 0
    for index, stage in enumerate(stages):
        stop_at += stage.steps
        if model and model.num_timesteps >= stop_at:
            continue
        args = stage_options(options, stage, index, root)
        args.roadside = options.profile == "revised"
        args.steps = stop_at - (model.num_timesteps if model else 0)
        with session(args) as env:
            if model is None:
                model = initialize(env, options.seed, options.profile)
            else:
                model.set_env(env)
            with (args.output_dir / "steps.csv").open("w", newline="") as file:
                model.learn(args.steps, reset_num_timesteps=False, log_interval=4,
                            callback=Progress(file, root, stage.name, total))
            if model.num_timesteps != stop_at:
                raise RuntimeError("Unexpected training step count")
            save_checkpoint(model, root / "latest.zip")
            save_checkpoint(model, args.output_dir / "model.zip")
    save_checkpoint(model, root / "model.zip")
    print("Training complete:", root / "model.zip")


if __name__ == "__main__":
    main()
