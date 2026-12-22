"""Matched dashboard/track interruptions, retreat and intact-control evaluation."""
import argparse
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch
from stable_baselines3 import PPO

from carla_env.dash_metrics import body_gap_m
from config import FPS, ROOT
from ppo_baseline import BASELINE, BASELINE_SHA256, load_policy
from run_common import environment, Trace
from train_vigilance import setup
from vigilance_rl import VigilanceEnv, evaluation_cases


def load_branch(root, name):
    if name == "baseline":
        return None
    model = PPO.load(root / name / "model.zip", device="cpu")
    if (model.reference_sha256 != BASELINE_SHA256
            or (model.vigilance_weight > 0) != (name == "shaped")):
        raise ValueError("Unexpected branch or reference checkpoint")
    return model


def evaluate(env, case, name, model, trace):
    obs, _ = env.reset(options={"case": case})
    car = env.unwrapped
    walker = car.scenario.crossings[0]
    changes = lost = stop_ticks = 0
    first = first_v = min_gap = None
    while True:
        nominal = int(np.argmax(obs[:3]))
        action = nominal if model is None else int(model.predict(obs, deterministic=True)[0])
        if not obs[3] and action != nominal:
            raise RuntimeError("Nonzero history response without uncertainty")
        changes += int(action != nominal)
        obs, _, done, truncated, info = env.step(action)
        if info["loss"]:
            lost += 1
            if first is None:
                first = info["requested_kmh"]
                first_v = info["vigilance"]
        if walker.trigger_tick is not None:
            gap = body_gap_m(car.ego, walker.walker)
            min_gap = gap if min_gap is None else min(gap, min_gap)
            stop_ticks += int(info["speed_mps"] < .2)
        trace.write(dict(arm=name, baseline_action=nominal, **info))
        if done or truncated:
            break
    return dict(**asdict(case), actual_site_m=car.scenario.study_site_m,
                arm=name, steps=car.steps, outcome=info["outcome"], time_s=car.steps / FPS,
                gap_m=min_gap, lost_ticks=lost, first_missing_kmh=first, first_v=first_v,
                stopped_s=stop_ticks / FPS, changed=changes, collision=car.collision_type)


def summarize(records):
    grouped = defaultdict(list)
    for row in records:
        grouped[row["kind"], row["arm"]].append(row)
    stats = []
    for (kind, name), rows in grouped.items():
        passed = [r["time_s"] for r in rows if r["outcome"] == "passed"]
        gaps = [r["gap_m"] for r in rows if r["gap_m"] is not None]
        stats.append(dict(kind=kind, arm=name, n=len(rows), passed=len(passed),
                          collisions=sum(r["outcome"] == "collision" for r in rows),
                          exposed=sum(r["lost_ticks"] > 0 for r in rows),
                          gap_m=round(median(gaps), 3) if gaps else None,
                          pass_s=round(median(passed), 3) if passed else None,
                          stopped_s=round(median(r["stopped_s"] for r in rows), 3)))
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pair", type=Path)
    p.add_argument("--port", type=int, default=2050)
    p.add_argument("--seed", type=int, default=84500)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--arms", nargs="+", choices=("baseline", "control", "shaped"),
                   default=["baseline", "control", "shaped"])
    p.add_argument("--cases", nargs="+", choices=("gap", "blackout", "retreat", "intact"))
    p.add_argument("--gui", action="store_true")
    p.add_argument("--video", action="store_true")
    opt = p.parse_args()
    if opt.count < 1:
        p.error("Use a positive count")
    root = ROOT / "runs" / f"eval-vigilance-{datetime.now():%Y%m%d-%H%M%S-%f}"
    args = setup(False, opt.port, opt.seed, root)
    args.pair = opt.pair.resolve(strict=True)
    args.variants, args.gui, args.video = opt.arms, opt.gui, opt.video
    args.count, args.cases = opt.count, opt.cases
    torch.set_num_threads(2)
    base = load_policy(BASELINE)
    models = {name: load_branch(args.pair, name) for name in opt.arms}
    records = []
    with environment(args) as car, (root / "steps.csv").open("w", newline="") as stream:
        trace = Trace(stream)
        # Both trained branches are frozen. Use the same A3 scoring for all arms.
        wrappers = {n: VigilanceEnv(car, base, 0., opt.seed, n) for n in models}
        for case in evaluation_cases(opt.seed, opt.count):
            if opt.cases and case.kind not in opt.cases:
                continue
            for n, model in models.items():
                row = evaluate(wrappers[n], case, n, model, trace)
                records.append(row)
                print(case.kind, n, row["outcome"], row["gap_m"], row["time_s"])
                stream.flush()
                (root / "results.json").write_text(json.dumps(records, indent=2))
    summary = summarize(records)
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
