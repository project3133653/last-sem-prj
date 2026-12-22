"""Train an observation-only control and reward-shaped alternative from one frozen reference."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

from config import ROOT
from ppo_baseline import BASELINE, BASELINE_SHA256, load_policy
from run_common import environment, parser
from train import TrainingTrace
from vigilance_rl import HistoryPolicy, VigilanceEnv

PARAMS = dict(n_steps=512, batch_size=64, n_epochs=8, learning_rate=.002,
              gamma=.99, gae_lambda=.95, clip_range=.2, ent_coef=.01, target_kl=.025)


def setup(training, port, seed, root):
    args = parser(training=training).parse_args([])
    args.scenario, args.crossings, args.max_steps = "dash", 1, 310
    args.route, args.port, args.seed = (28, 83), port, seed
    args.roadside, args.output_dir = True, root
    args.reference, args.reference_sha256 = BASELINE, BASELINE_SHA256
    args.training_method = "ppo_history_branch"
    return args


def train(opt, name, root):
    args = setup(True, opt.port, opt.seed, root / name)
    args.variants = [name]
    args.vigilance_weight = opt.weight if name == "shaped" else 0.
    args.steps, args.ppo = opt.steps, PARAMS
    args.continue_pair = opt.continue_pair
    with environment(args) as carla_env, (args.output_dir / "steps.csv").open("w", newline="") as stream:
        env = VigilanceEnv(carla_env, load_policy(BASELINE), args.vigilance_weight, opt.seed, name)
        if opt.continue_pair:
            model = PPO.load(opt.continue_pair / name / "model.zip", env=env, device="cpu")
            if (model.reference_sha256 != BASELINE_SHA256 or model.vigilance_weight != args.vigilance_weight
                    or model.num_timesteps != opt.previous_steps):
                raise ValueError("Incompatible parent branch")
            model.set_random_seed(opt.seed)
        else:
            model = PPO(HistoryPolicy, env, policy_kwargs=dict(net_arch=dict(pi=[], vf=[32, 32])),
                        seed=opt.seed, device="cpu", verbose=1, **PARAMS)
            model.reference_sha256 = BASELINE_SHA256
            model.vigilance_weight = args.vigilance_weight
        model.learn(opt.steps, reset_num_timesteps=False, callback=[TrainingTrace(stream), CheckpointCallback(
            save_freq=4096, save_path=str(args.output_dir), name_prefix="history")])
        model.save(args.output_dir / "model.zip")
        weights = model.policy.action_net.delta.weight.detach().cpu().numpy()
        assert np.isfinite(weights).all() and np.any(weights)
        (args.output_dir / "weights.json").write_text(json.dumps(weights.tolist()))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=2050)
    cli.add_argument("--seed", type=int, default=91000)
    cli.add_argument("--steps", type=int, default=8192, help="PPO steps per arm")
    cli.add_argument("--weight", type=float, default=1.)
    cli.add_argument("--continue-pair", type=Path, help="Add an equal number of steps to both arms")
    opt = cli.parse_args()
    opt.previous_steps = 0
    if opt.continue_pair:
        opt.continue_pair = opt.continue_pair.resolve(strict=True)
        plan = json.loads((opt.continue_pair / "plan.json").read_text())
        if plan["ppo"] != PARAMS or plan["weight"] != opt.weight or plan["source"] != BASELINE_SHA256:
            cli.error("Parent PPO settings, vigilance weight or reference changed")
        opt.previous_steps = plan.get("previous_steps", 0) + plan["steps"]
    if opt.steps <= 0 or opt.steps % PARAMS["n_steps"] or not 0 < opt.weight < float("inf"):
        cli.error("Use positive weight and a positive multiple of 512 steps")
    root = ROOT / "runs" / f"vigilance-rl-{datetime.now():%Y%m%d-%H%M%S-%f}"
    root.mkdir(parents=True)
    print("Training pair", root)
    (root / "plan.json").write_text(json.dumps(dict(**vars(opt), ppo=PARAMS, source=BASELINE_SHA256), indent=2, default=str))
    for name in ("control", "shaped"):
        train(opt, name, root)
    print("Finished pair", root)


if __name__ == "__main__":
    main()
