"""Staged unassisted PPO training for the improved Town02 baseline."""
import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from carla_env.rewards import REWARD_VERSION
from config import PPO_PARAMS, ROOT
from ppo_baseline import fresh_policy, load_policy
from run_common import environment, parser
from train import TrainingTrace


@dataclass(frozen=True)
class Stage:
    name: str
    route: tuple
    schedule: tuple
    steps: int
    episode_limit: int
    crossings: int = 1


ROLLOUT = 512
STAGES = (
    Stage("signals", (70, 11), ("clear",), 20480, 1100),
    Stage("braking", (28, 83), ("lead", "lead-clear", "lead", "clear"), 20480, 400),
    Stage("pedestrians", (28, 83), ("crossing", "crossing-clear", "crossing", "lead"), 20480, 480),
    Stage("mixed", (28, 83), ("clear", "lead", "crossing", "traffic", "lead-clear",
                              "crossing-clear", "crossing", "lead"), 40960, 2600, 3),
)
TOTAL = sum(s.steps for s in STAGES)


def describe(seed):
    return dict(variant="A", reward=REWARD_VERSION, seed=seed, rollout=ROLLOUT, vary_crossings=True,
                ppo=PPO_PARAMS, training_method="ppo_only", assist=False, emergency_brake=False,
                stages=[asdict(s) for s in STAGES], total_steps=TOTAL)


def stage_options(options, stage, index, root):
    args = parser(training=True).parse_args([])
    args.route = stage.route
    args.schedule = list(stage.schedule)
    args.crossings = stage.crossings
    args.max_steps = stage.episode_limit
    args.seed = options.seed + 10000 * index
    args.port = options.port
    args.gui = options.gui
    args.output_dir = root / stage.name
    args.steps = stage.steps
    args.rollout = ROLLOUT
    return args


def save_checkpoint(model, path):
    # Replace the previous checkpoint only once the new zip is complete.
    pending = path.with_suffix(".pending.zip")
    model.save(pending)
    pending.replace(path)


class Progress(TrainingTrace):
    def __init__(self, stream, root, stage):
        super().__init__(stream)
        self.stream = stream
        self.root = root
        self.stage = stage
        self.count = self.stops = self.red = self.crashes = 0
        self.reward = 0.0
        self.start = time.monotonic()

    def _on_rollout_start(self):
        # SB3 invokes this after optimizing the preceding rollout.
        if self.count:
            self.stream.flush()
            save_checkpoint(self.model, self.root / "latest.zip")

    def _on_step(self):
        info = self.locals["infos"][0]
        if info["override"] or info["assisted"]:
            raise RuntimeError("Unexpected training override")
        super()._on_step()
        self.count += 1
        self.stops += int(info["requested_kmh"] == 0)
        self.red += int(info["crossed_red"])
        self.crashes += int(info["outcome"] == "collision")
        self.reward += info["reward"]
        if info["outcome"] != "running":
            print(f"  {info['scenario']} ended {info['outcome']} at "
                  f"{info['progress_m']:.1f} m, reward {self.reward:.1f}")
            self.reward = 0.0
        if self.count % 128 == 0:
            elapsed = max(0.001, time.monotonic() - self.start)
            rate = self.count / elapsed
            eta = (TOTAL - self.num_timesteps) / rate / 60
            print(f"[{self.stage}] {self.num_timesteps:,}/{TOTAL:,} "
                  f"({self.num_timesteps/TOTAL:.1%}) | {rate:.1f} steps/s | "
                  f"ETA ~{eta:.1f} min | STOP {self.stops/self.count:.1%} | "
                  f"red violations {self.red} | collisions {self.crashes}")
            self.stream.flush()
        return True


def preflight(env, stage):
    """Spawn every scenario and exercise the sensors without training."""
    seen = set()
    for mode in stage.schedule:
        if len(seen) == len(set(stage.schedule)):
            break
        obs, _ = env.reset()
        assert env.mode == mode and env.observation_space.contains(obs)
        seen.add(mode)
        if mode == "crossing":
            assert len(env.scenario.crossings) == stage.crossings
        if mode == "traffic":
            assert len(env.scenario.autopilot_vehicles) == env.args.vehicles
        for action in (2, 1, 0):
            obs, _, done, truncated, info = env.step(action)
            assert not (done or truncated or info["override"] or info["assisted"])
            assert env.observation_space.contains(obs)
        print(f"  Checked {mode} | {len(env.lights)} signals | "
              f"first state {env.traffic.light_state}, {env.traffic.light_m:.1f} m")
    if stage.name == "signals":
        phases = set()
        for _ in range(800):
            phases.add(env.traffic.light_state)
            if {0, 2}.issubset(phases):
                break
            env.step(0)
        if not env.traffic.light_id or not {0, 2}.issubset(phases):
            raise RuntimeError("No red/green cycle on the signal approach")
        print("  Confirmed both red and green from the start")


def train_stage(model, env, args, stage, root, stop_at):
    if model is None:
        model = fresh_policy(env, args.seed, ROLLOUT)
    else:
        model.set_env(env)
    remaining = stop_at - model.num_timesteps
    print(f"Training {stage.name} for {remaining:,} more steps")
    with (args.output_dir / "steps.csv").open("w", newline="") as stream:
        callback = Progress(stream, root, stage.name)
        model.learn(total_timesteps=remaining, reset_num_timesteps=False,
                    callback=callback, log_interval=4)
    if model.num_timesteps != stop_at:
        raise RuntimeError("Unexpected PPO step count")
    save_checkpoint(model, root / "latest.zip")
    save_checkpoint(model, args.output_dir / "model.zip")
    print(f"Stage checkpoint saved in {args.output_dir}")
    return model


def resume(root, options):
    previous = json.loads((root / "plan.json").read_text())
    if options.seed is None:
        options.seed = previous["seed"]
    if previous != json.loads(json.dumps(describe(options.seed))):
        raise ValueError("The saved curriculum or seed differs from this run")
    model = load_policy(root / "latest.zip", resume=True)
    if model.n_steps != ROLLOUT or model.num_timesteps % ROLLOUT or model.num_timesteps > TOTAL:
        raise ValueError("Expected a checkpoint from a completed curriculum rollout")
    return model


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=2010)
    cli.add_argument("--seed", type=int)
    cli.add_argument("--gui", action="store_true", help="Show the 15 Hz chase camera")
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--plan", action="store_true", help="Print stages without starting CARLA")
    modes.add_argument("--check", action="store_true", help="Check CARLA actors without training")
    modes.add_argument("--resume", type=Path, metavar="RUN_DIR", help="Continue the latest completed update")
    options = cli.parse_args()
    if os.environ.get("CONDA_DEFAULT_ENV") != "carla-ppo":
        cli.error("Use carla-ppo")
    model = resume(options.resume, options) if options.resume else None
    if options.seed is None:
        options.seed = 100
    if not 0 <= options.seed <= 2**32 - 40001 or not 1 <= options.port <= 59535:
        cli.error("Invalid seed or CARLA port")
    completed = model.num_timesteps if model else 0
    print(f"Baseline A | PPO only | {REWARD_VERSION} | {TOTAL:,} steps | seed {options.seed} | no assistance")
    for stage in STAGES:
        print(f"  {stage.name:14} {stage.steps:>7,} steps | Town02 {stage.route} | {stage.schedule}")
    if options.plan or completed == TOTAL:
        print("Plan only." if options.plan else "This run is already complete.")
        return
    label = "check" if options.check else "curriculum"
    root = ROOT / "runs" / f"{label}-A-{datetime.now():%Y%m%d-%H%M%S-%f}"
    root.mkdir(parents=True)
    (root / "plan.json").write_text(json.dumps(describe(options.seed), indent=2))
    print(f"Run folder {root}")
    if options.resume:
        print(f"Resuming at {completed:,} steps from {options.resume}")
        (root / "resumed_from.txt").write_text(str(options.resume.resolve()))
        save_checkpoint(model, root / "latest.zip")
    end = 0
    try:
        for index, stage in enumerate(STAGES):
            end += stage.steps
            if end <= completed:
                continue
            args = stage_options(options, stage, index, root)
            print(f"\nStage {index + 1}/{len(STAGES)} | {stage.name}")
            with environment(args) as env:
                if options.check:
                    preflight(env, stage)
                else:
                    model = train_stage(model, env, args, stage, root, end)
        if options.check:
            print("CARLA checks complete. No training performed.")
        else:
            save_checkpoint(model, root / "model.zip")
            print(f"Training complete. Final checkpoint {root / 'model.zip'}")
    finally:
        if (root / "latest.zip").exists() and not (root / "model.zip").exists():
            print(f"Resume from the latest update with ./start_training.sh --resume '{root}'")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)

