"""Fresh V4 PPO with interleaved signal routes and matched crossing drills."""
import argparse
from dataclasses import asdict
from datetime import datetime
import os
from pathlib import Path
import shutil

import torch
from stable_baselines3.common.utils import set_random_seed

from curriculum import save_checkpoint
from novel_reward_shaping import USE_NOVEL_REWARDS, LAMBDA_EMOTIONAL, LAMBDA_FEAR
from ppo_baseline import load_policy
from revised import fresh_revised_policy
from run import OUTPUT
from v3 import Log, SEED, digest, plan
from v3_audit import audit_evaluation, audit_trace
from v3_cases import BLOCK, TRAIN, pair, suite
from v3_env import open_drills
from v3_reference import run_routes
from v3_score import evaluate, rank, summarize, write_json
from v4_profile import ApproachFeatures, STAGES, eligible, schedule, select, validation_cases


def fresh(env, variant):
    model = fresh_revised_policy(env, SEED, extractor=ApproachFeatures)
    model.observation_variant = variant
    model.training_profile = "v4"
    model.verbose = 0
    return model


def reload(path, variant, steps):
    model = load_policy(path, resume=True)
    if (model.training_profile != "v4" or model.observation_variant != variant
            or model.seed != SEED or model.num_timesteps != steps
            or not isinstance(model.policy.features_extractor, ApproachFeatures)
            or not all(torch.isfinite(p).all() for p in model.policy.parameters())):
        raise RuntimeError(f"Invalid V4 checkpoint at {path}")
    return model


def smoke(env, root, variant):
    cases = pair("gap", 420000, TRAIN, 1)
    env.configure(variant, cases)
    model = fresh(env, variant)
    model.learn(BLOCK)
    save_checkpoint(model, root / "smoke.zip")
    frozen = reload(root / "smoke.zip", variant, BLOCK)
    if digest(model) != digest(frozen):
        raise RuntimeError("Reload changed policy weights")
    env.configure(variant)
    evaluate(frozen, env, cases, root / "replay")
    audit_evaluation(root / "replay", variant)
    # Run one full journey through the training wrapper across rollout boundaries.
    route = schedule(SEED, 1)[:6]
    env.configure(variant, route)
    env.reset()
    with (root / "route.csv").open("x", newline="") as stream:
        from run_common import Trace
        trace = Trace(stream)
        while True:
            _, _, done, truncated, info = env.step(2)
            trace.write(info)
            if done or truncated:
                break
    audit_trace(root / "route.csv", variant)
    if env.tick <= BLOCK or info["outcome"] != "success":
        raise RuntimeError("Scripted long route did not finish")
    write_json(root / "smoke.json", dict(steps=BLOCK, route=env.result(info)))
    print("Smoke passed", variant, env.tick)


def train(env, root, variant):
    folder = root / variant
    folder.mkdir()
    stages = [schedule(SEED, i) for i in range(len(STAGES))]
    cfg = plan()
    cfg.update(profile="v4", variant=variant, vigilance=variant == "B", location_memory=False,
               features=ApproachFeatures.__name__, total_steps=sum(map(len, stages)) * BLOCK,
               validation=[asdict(c) for c in validation_cases()],
               selection="Both full routes must pass with zero reds. Rank eligible stages by family.",
               stages=[dict(name=name, steps=len(blocks) * BLOCK, schedule=[asdict(c) for c in blocks])
                       for name, blocks in zip(STAGES, stages)])
    write_json(folder / "plan.json", cfg)
    model = fresh(env, variant)
    write_json(folder / "initial.json", dict(weights=digest(model)))
    board = []
    total = 0
    for index, (name, blocks) in enumerate(zip(STAGES, stages)):
        stage = folder / name
        stage.mkdir()
        env.configure(variant, blocks)
        model.set_env(env, force_reset=True)
        set_random_seed(SEED + index)
        steps = len(blocks) * BLOCK
        total += steps
        with (stage / "steps.csv").open("x", newline="") as stream:
            model.learn(steps, reset_num_timesteps=False, log_interval=None,
                        callback=Log(stream, folder, variant, name))
        if env.tick != steps or model.num_timesteps != total:
            raise RuntimeError("Stage budget mismatch")
        path = stage / "model.zip"
        save_checkpoint(model, path)
        save_checkpoint(model, folder / "latest.zip")
        frozen = reload(path, variant, total)
        trace = audit_trace(stage / "steps.csv", variant)
        if len(trace) != steps or trace.seed.tolist() != [c.seed for c in blocks for _ in range(BLOCK)]:
            raise RuntimeError("Training trace disagrees with schedule")
        env.configure(variant)
        evaluate(frozen, env, validation_cases(), stage / "validation")
        rows = audit_evaluation(stage / "validation", variant)
        board.append(dict(name=name, steps=total, eligible=eligible(rows),
                          rank=rank(rows), metrics=summarize(rows)))
        best = select(board)
        if best is board[-1]:
            shutil.copy2(path, folder / "best.zip")
        write_json(folder / "selection.json", dict(best=best, stages=board))
        print("Validated", variant, board[-1])
    shutil.copy2(path, folder / "model.zip")
    print("Completed training", variant, total)
    env.configure(variant)
    evaluate(frozen, env, suite("test"), folder / "final-test")
    audit_evaluation(folder / "final-test", variant)
    return frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "train", "live"])
    parser.add_argument("--variant", choices=["A", "B"], default="B")
    parser.add_argument("--port", type=int, default=2110)
    parser.add_argument("--run", type=Path, help="Completed V4 run folder for live replay")
    args = parser.parse_args()
    if args.mode == "live" and args.run is None:
        parser.error("Specify --run for live replay")
    if args.mode != "live" and args.run is not None:
        parser.error("--run is only used for live replay")
    if os.environ.get("CONDA_DEFAULT_ENV") != "carla-ppo":
        raise RuntimeError("Activate carla-ppo")
    if not USE_NOVEL_REWARDS or (LAMBDA_EMOTIONAL, LAMBDA_FEAR) != (.10, .05):
        raise RuntimeError("Emotion/fear reward mismatch")
    torch.set_num_threads(2)
    root = OUTPUT / f"v4-{args.mode}-{args.variant}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    root.mkdir()
    print("Output", root)
    if args.mode == "live":
        import json

        from v3_live import Viewer

        folder = args.run / args.variant
        steps = json.loads((folder / "plan.json").read_text())["total_steps"]
        model = reload(folder / "model.zip", args.variant, steps)
        model.policy.set_training_mode(False)
        print(f"Live V4 Model {args.variant}, {steps:,} steps")
        with open_drills(root, args.port, live=True) as env:
            Viewer(env.unwrapped, {args.variant: model}, version=4).run(env)
        return
    with open_drills(root, args.port) as env:
        if args.mode == "smoke":
            smoke(env, root, args.variant)
            return
        model = train(env, root, args.variant)
    regression = root / "regression"
    regression.mkdir()
    run_routes(model, args.variant, root / args.variant / "model.zip", regression, args.port, [])
    print("Evaluation complete", root)


if __name__ == "__main__":
    main()
