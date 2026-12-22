"""Version 3. Train B and A independently, then compare frozen policies."""
import argparse
from dataclasses import asdict
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from stable_baselines3.common.utils import set_random_seed

from curriculum import save_checkpoint
from novel_reward_shaping import USE_NOVEL_REWARDS, LAMBDA_EMOTIONAL, LAMBDA_FEAR
from ppo_baseline import load_policy
from revised import PARAMS, fresh_revised_policy
from run import OUTPUT
from train import TrainingTrace
from v3_cases import STAGES, BLOCK, schedule, suite, familiar, pair, TRAIN, Case
from v3_env import open_drills
from v3_score import evaluate, rank, write_json

SEED = 100


def plan():
    return dict(ppo=PARAMS, seed=SEED, fps=15, block_steps=BLOCK, town="Town02",
                reward="A3", emotion_weight=LAMBDA_EMOTIONAL, fear_weight=LAMBDA_FEAR,
                tau_s=1., alpha=.8, roadside=True, video=False, assist=False, emergency_brake=False,
                device="cpu", steering="PID", features="SignalFeatures", reload_model="",
                stages=[dict(name=name, steps=count * BLOCK,
                             schedule=[asdict(c) for c in schedule(SEED, i)])
                        for i, (name, count, _) in enumerate(STAGES)],
                total_steps=sum(n*BLOCK for _,n,_ in STAGES),
                validation=[asdict(c) for c in validation_cases()],
                test=[asdict(c) for c in suite("test")])


def validation_cases():
    return suite("validation") + [Case("signal", 590000, (70, 11), False, 1, full=True)]


def fresh(env, variant):
    model = fresh_revised_policy(env, SEED)
    model.observation_variant = variant
    model.training_profile = "v3"
    model.verbose = 0
    return model


def reload(path, variant, steps):
    model = load_policy(path, resume=True)
    if (model.observation_variant != variant or model.training_profile != "v3"
            or model.num_timesteps != steps or model.seed != SEED
            or not all(torch.isfinite(x).all() for x in model.policy.parameters())):
        raise RuntimeError(f"Checkpoint audit failed for {path}")
    return model


def digest(model):
    data = sha256()
    for p in model.policy.parameters():
        data.update(p.detach().cpu().numpy().tobytes())
    return data.hexdigest()


class Log(TrainingTrace):
    def __init__(self, stream, folder, variant, stage):
        super().__init__(stream)
        self.stream, self.folder, self.variant, self.stage = stream, folder, variant, stage
        self.started = time.monotonic()
        self.count = self.crashes = self.red = 0

    def _on_step(self):
        super()._on_step()
        info = self.locals["infos"][0]
        if (info["variant"] != self.variant or info["memory"] or
                (self.variant == "A" and info["vigilance"])):
            raise RuntimeError("Unexpected history configuration")
        self.count += 1
        self.crashes += int(info["outcome"] == "collision")
        self.red += int(info["crossed_red"])
        if self.count % 2048 == 0:
            self.stream.flush()
            speed = self.count / (time.monotonic() - self.started)
            print(f"Progress {self.variant} {self.stage} {self.num_timesteps:,} | "
                  f"{speed:.1f} steps/s | stage collisions {self.crashes} | red {self.red}")
        return True

    def _on_rollout_start(self):
        if self.count and self.count % 4096 == 0:
            save_checkpoint(self.model, self.folder / "latest.zip")


def verify_smoke(env, folder):
    # Same observation space, schedule and hyperparameters for all four interface checks.
    cases = pair("walk", 410000, TRAIN, 1)
    hashes = []
    for variant in "ABCD":
        env.configure(variant, cases)
        model = fresh(env, variant)
        hashes.append(digest(model))
        model.learn(BLOCK)
        checkpoint = folder / f"{variant}.zip"
        save_checkpoint(model, checkpoint)
        frozen = reload(checkpoint, variant, BLOCK)
        env.configure(variant)
        rows = evaluate(frozen, env, cases, folder / variant)
        if variant in "AC" and any(r["peak_v"] for r in rows):
            raise RuntimeError("Disabled history was active")
    if len(set(hashes)) != 1:
        raise RuntimeError("Initial policies differ")
    write_json(folder / "smoke.json", dict(weights=hashes[0], variants="ABCD", steps=BLOCK))


def train(env, root, variant, shared):
    folder = root / variant
    folder.mkdir()
    write_json(folder / "plan.json", dict(shared, variant=variant, vigilance=variant=="B",
                                          location_memory=False))
    model = fresh(env, variant)
    initial = digest(model)
    write_json(folder / "initial.json", dict(weights=initial))
    if variant == "A" and initial != json.loads((root / "B/initial.json").read_text())["weights"]:
        raise RuntimeError("A/B initial weights differ")
    best, total, board = None, 0, []
    for index, (name, count, _) in enumerate(STAGES):
        stage = folder / name
        stage.mkdir()
        cases = schedule(SEED, index)
        assert len(cases) == count
        env.configure(variant, cases)
        model.set_env(env, force_reset=True)
        set_random_seed(SEED + index)
        total += count * BLOCK
        with (stage / "steps.csv").open("x", newline="") as f:
            model.learn(count * BLOCK, reset_num_timesteps=False, log_interval=None,
                        callback=Log(f, folder, variant, name))
        if env.tick != count * BLOCK or model.num_timesteps != total:
            raise RuntimeError("Wrong stage duration")
        path = stage / "model.zip"
        save_checkpoint(model, path)
        save_checkpoint(model, folder / "latest.zip")
        frozen = reload(path, variant, total)
        env.configure(variant)
        rows = evaluate(frozen, env, validation_cases(), stage / "validation")
        key = rank(rows)
        board.append(dict(name=name, steps=total, rank=key))
        if best is None or key > best["rank"]:
            best = board[-1]
            shutil.copy2(path, folder / "best.zip")
        write_json(folder / "selection.json", dict(best=best, stages=board))
        print("Validated", variant, name, total, key, "best", best["name"])
    shutil.copy2(folder / "mixed/model.zip", folder / "model.zip")
    print("Completed training", variant, total)


def compare(env, root):
    for variant in ("B", "A"):
        folder = root / variant
        selection = json.loads((folder / "selection.json").read_text())["best"]
        for tag, steps in [("final", plan()["total_steps"]), ("best", selection["steps"])]:
            if tag == "best" and steps == plan()["total_steps"]:
                continue
            model = reload(folder / ("model.zip" if tag == "final" else "best.zip"), variant, steps)
            env.configure(variant)
            for split, cases in [("test", suite("test")), ("familiar", familiar())]:
                rows = evaluate(model, env, cases, folder / f"{tag}-{split}")
                print("Compared", variant, tag, split, sum(r["status"] == "pass" for r in rows), len(rows))
    print("Comparison complete", root)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["smoke", "train", "match", "live"])
    p.add_argument("--port", type=int, default=2110)
    p.add_argument("--run", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    if not USE_NOVEL_REWARDS or (LAMBDA_EMOTIONAL,LAMBDA_FEAR) != (.10, .05):
        raise RuntimeError("Emotion/fear reward mismatch")
    folder = OUTPUT / f"v3-{args.mode}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    folder.mkdir()
    print("Output", folder)
    if args.mode == "live":
        from v3_live import show
        show(args.run, folder, args.port)
        return
    shared = plan()
    write_json(folder / "schedule.json", shared)
    if args.mode == "smoke":
        with open_drills(folder, args.port) as env:
            verify_smoke(env, folder)
        return
    if args.mode == "match":
        # Reuse only a verified B run. A always starts from random initialization.
        from v3_audit import audit_variant
        if not args.run or json.loads((args.run/"schedule.json").read_text()) != json.loads(json.dumps(shared)):
            p.error("Supply a V3 source run with an identical schedule")
        source = args.run / "B"
        audit_variant(source)
        reload(source / "model.zip", "B", shared["total_steps"])
        shutil.copytree(source, folder / "B",
                        ignore=shutil.ignore_patterns("final-*", "best-*"))
        write_json(folder / "origin.json", dict(B=str(source.resolve()), A="fresh"))
    else:
        with open_drills(folder, args.port) as env:
            train(env, folder, "B", shared)
    # A fresh server and route cache per variant ensure that loading encoders
    # consumes exactly the same number of Torch RNG draws before sampling.
    baseline = folder / "server-A"
    baseline.mkdir()
    with open_drills(baseline, args.port) as env:
        train(env, folder, "A", shared)
    comparison = folder / "server-test"
    comparison.mkdir()
    with open_drills(comparison, args.port) as env:
        compare(env, folder)


if __name__ == "__main__":
    main()
