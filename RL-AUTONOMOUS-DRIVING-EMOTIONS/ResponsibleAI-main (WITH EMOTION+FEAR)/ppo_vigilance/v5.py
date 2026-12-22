"""Continue the V4 signal checkpoint with PPO on observable hazard responses."""
import argparse
from dataclasses import asdict
from datetime import datetime
import json
import os
from pathlib import Path
import shutil

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed

from curriculum import save_checkpoint
from novel_reward_shaping import USE_NOVEL_REWARDS, LAMBDA_EMOTIONAL, LAMBDA_FEAR
from revised import PARAMS
from run import OUTPUT
from v3 import SEED, Log, digest, plan
from v3_audit import audit_evaluation, audit_trace, fingerprint
from v3_cases import BLOCK, TRAIN, pair, suite
from v3_env import open_drills
from v3_reference import run_routes
from v3_score import evaluate, rank, summarize, write_json
from v4 import reload as load_v4
from v4_profile import ApproachFeatures, eligible, schedule, select, validation_cases
from v5_response import ConflictReward, ResponsePolicy

START = 20480
PARAMETERS = dict(PARAMS, learning_rate=.0015, ent_coef=.025)
REWARD = "A3-conflict-v1"


def initialize(env, checkpoint):
    source = load_v4(checkpoint, "B", START)
    model = PPO(ResponsePolicy, env, seed=SEED, device="cpu", n_steps=BLOCK, batch_size=64,
                policy_kwargs=dict(features_extractor_class=ApproachFeatures), **PARAMETERS)
    model.policy.transfer(source.policy)
    model.training_profile = "v5"
    model.training_method = "ppo_only"
    model.training_reward = REWARD
    model.observation_variant = "B"
    model.num_timesteps = START
    model.parent_steps = START
    return model


def reload(path, steps):
    model = PPO.load(path, device="cpu")
    if (model.training_profile != "v5" or model.training_reward != REWARD
            or model.num_timesteps != steps or model.observation_variant != "B"
            or not isinstance(model.policy, ResponsePolicy)
            or not all(torch.isfinite(p).all() for p in model.policy.parameters())):
        raise RuntimeError(f"Invalid response checkpoint at {path}")
    return model


def stages():
    # Start with paired hazard drills. Retain all V4 training layouts and the
    # six consecutive blocks for each long route, with a new validation break.
    first = schedule(SEED, 1)
    return [("response", first[6:30]), ("braking", first[:6] + first[30:]),
            ("crossings", schedule(SEED, 2)), ("loss", schedule(SEED, 3)),
            ("mixed", schedule(SEED, 4))]


def response_metrics(rows):
    hazards = [row for row in rows if row["hazard"]]
    overlap = [r for r in hazards if r["status"] == "pass" and r["min_gap_m"] == 0]
    braked = [r for r in hazards if r["first_brake"] is not None]
    return dict(zero_gap_passes=len(overlap), braked_encounters=len(braked),
                positive_gap_passes=sum(r["status"] == "pass" and (r["min_gap_m"] or 0) > 0
                                        for r in hazards))


def score_checkpoint(rows, name, total):
    metrics = response_metrics(rows)
    counts = summarize(rows)
    return dict(name=name, steps=total,
                eligible=eligible(rows) and metrics["zero_gap_passes"] == 0
                and metrics["positive_gap_passes"] > 1 and metrics["braked_encounters"] > 0,
                rank=[-counts["collision"], metrics["positive_gap_passes"], *rank(rows)],
                metrics=dict(**counts, **metrics))


def check_trace(path, blocks):
    trace = audit_trace(path, "B")
    expected = np.repeat([case.seed for case in blocks], BLOCK)
    if not np.array_equal(trace.seed, expected):
        raise RuntimeError("Incorrect block schedule")
    np.testing.assert_allclose(trace.base_reward,
                               trace.original_base_reward - trace.conflict_cost - trace.curb_cost,
                               atol=1e-6)
    return trace


def smoke(env, root, checkpoint):
    cases = pair("gap", 420005, TRAIN, 1)
    env.configure("B")
    env.verify_cleanup = True
    trials = [evaluate(None, env, cases, root / f"repeat-{i}", lambda e, obs: 2)
              for i in range(2)]
    for hazard, clear in trials:
        if not hazard["masked"] or clear["status"] != "pass":
            raise RuntimeError("Expected a tracking gap and a successful clear drive")
    if [r["status"] for r in trials[0]] != [r["status"] for r in trials[1]]:
        raise RuntimeError("Inconsistent scripted outcomes")
    env.verify_cleanup = False
    model = initialize(env, checkpoint)
    before = digest(model)
    env.configure("B", cases)
    with (root / "steps.csv").open("x", newline="") as stream:
        model.learn(len(cases) * BLOCK, reset_num_timesteps=False,
                    callback=Log(stream, root, "B", "smoke"))
    check_trace(root / "steps.csv", cases)
    path = root / "smoke.zip"
    save_checkpoint(model, path)
    frozen = reload(path, START + len(cases) * BLOCK)
    if digest(frozen) != digest(model) or digest(frozen) == before:
        raise RuntimeError("PPO update or reload failed")
    env.configure("B")
    evaluate(frozen, env, cases, root / "replay")
    audit_evaluation(root / "replay", "B")
    print("Smoke passed", root)


def train(env, root, checkpoint):
    folder = root / "B"
    folder.mkdir()
    model = initialize(env, checkpoint)
    cfg = plan()
    cfg.update(profile="v5", variant="B", vigilance=True, location_memory=False,
               features="ApproachFeatures", policy="ResponsePolicy", ppo=PARAMETERS,
               reward=REWARD, reload_model=str(checkpoint.resolve()), parent_steps=START,
               parent_sha256=fingerprint(checkpoint), optimizer="fresh", frozen_signal_actor=True,
               validation=[asdict(c) for c in validation_cases()],
               stages=[dict(name=name, steps=len(blocks) * BLOCK, schedule=[asdict(c) for c in blocks])
                       for name, blocks in stages()])
    if START + sum(stage["steps"] for stage in cfg["stages"]) != cfg["total_steps"]:
        raise RuntimeError("Incorrect continuation budget")
    write_json(folder / "plan.json", cfg)
    write_json(folder / "initial.json", dict(weights=digest(model)))
    board = []
    total = START
    for index, (name, blocks) in enumerate(stages()):
        stage = folder / name
        stage.mkdir()
        env.configure("B", blocks)
        model.set_env(env, force_reset=True)
        set_random_seed(SEED + index)
        steps = len(blocks) * BLOCK
        total += steps
        with (stage / "steps.csv").open("x", newline="") as stream:
            model.learn(steps, reset_num_timesteps=False, log_interval=None,
                        callback=Log(stream, folder, "B", name))
        if env.tick != steps or model.num_timesteps != total:
            raise RuntimeError("Stage budget mismatch")
        path = stage / "model.zip"
        save_checkpoint(model, path)
        save_checkpoint(model, folder / "latest.zip")
        frozen = reload(path, total)
        check_trace(stage / "steps.csv", blocks)
        env.configure("B")
        evaluate(frozen, env, validation_cases(), stage / "validation")
        rows = audit_evaluation(stage / "validation", "B")
        board.append(score_checkpoint(rows, name, total))
        best = select(board)
        if best is board[-1]:
            shutil.copy2(path, folder / "best.zip")
        write_json(folder / "selection.json", dict(best=best, stages=board))
        print("Validated", board[-1])
    shutil.copy2(path, folder / "model.zip")
    print("Completed training B", total)
    env.configure("B")
    evaluate(frozen, env, suite("test"), folder / "final-test")
    rows = audit_evaluation(folder / "final-test", "B")
    write_json(folder / "final-test/response.json", response_metrics(rows))
    return frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "train"])
    parser.add_argument("--source", type=Path, required=True, help="V4 Model B signal checkpoint")
    parser.add_argument("--port", type=int, default=2120)
    args = parser.parse_args()
    if os.environ.get("CONDA_DEFAULT_ENV") != "carla-ppo":
        raise RuntimeError("Activate carla-ppo")
    if not USE_NOVEL_REWARDS or (LAMBDA_EMOTIONAL, LAMBDA_FEAR) != (.10, .05):
        raise RuntimeError("Emotion/fear reward mismatch")
    torch.set_num_threads(2)
    root = OUTPUT / f"v5-{args.mode}-B-{datetime.now():%Y%m%d-%H%M%S-%f}"
    root.mkdir()
    print("Output", root)
    with open_drills(root, args.port) as env:
        env.unwrapped.reward_fn = ConflictReward()
        if args.mode == "smoke":
            smoke(env, root, args.source)
            return
        model = train(env, root, args.source)
    regression = root / "regression"
    regression.mkdir()
    run_routes(model, "B", root / "B/model.zip", regression, args.port, [],
               reward_factory=ConflictReward)
    print("Evaluation complete", root)


if __name__ == "__main__":
    main()
