"""Member 2 pilot follow-up. Replay baseline and both frozen responses on the same nine sites."""
import argparse
import csv
from datetime import datetime
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from carla_env.dash_metrics import body_gap_m
from carla_env.history import History
from config import ROOT, FPS
from eval_blind_pair import SITES, build_run, parse_options
from eval_vigilance import load_branch
from run_common import environment, Trace
from vigilance_rl import VigilanceEnv

BRANCHES = ROOT / "runs/vigilance-rl-20261219-130630-469241"
ARMS = ("baseline", "control", "shaped")


def episode(car, base, model, arm, condition, folder):
    car.args.blind_pair = condition
    car.trial = None
    adapter = VigilanceEnv(car, base, 0., car.args.seed, arm)
    adapter.emotion.reset()
    state, _ = car.reset(seed=car.args.seed)
    runner = car.scenario.crossings[-1]
    site = runner.position_m
    history = History(car.args.town, car.route, car.path.distance)
    minimum = passed = None
    reds = changes = cues = waits = visible = warned = 0
    first_conflict = first_cue = None
    cue_break = False
    with (folder / f"{condition}-{arm}.csv").open("x", newline="") as file:
        trace = Trace(file)
        while True:
            # Identical pilot network input and branch timing to VigilanceEnv.
            x = adapter.observation(state)
            nominal = int(np.argmax(x[:3]))
            action = nominal if model is None else int(model.predict(x, deterministic=True)[0])
            if action != nominal and not x[3]:
                raise RuntimeError("History changed action with zero unresolved salience")
            changes += int(action != nominal)
            before = car.progress_m
            px = car.visibility.get(runner.walker.id, 0)
            traffic = car.traffic
            is_runner = traffic.pedestrian_id == runner.walker.id
            if is_runner and not px:
                raise RuntimeError("Hidden runner exposed to the policy")
            cue = not traffic.pedestrian_id and traffic.roadside_m < 60.
            if bool(state["traffic"][5]) != bool(traffic.pedestrian_id):
                raise RuntimeError("Actor conflict flag mismatch")
            expected = traffic.pedestrian_m if traffic.pedestrian_id else traffic.roadside_m
            if not np.isclose(state["traffic"][6]*60., expected, atol=.001):
                raise RuntimeError("Actor distance mismatch")
            if is_runner and first_conflict is None:
                first_conflict = car.steps+1
            # Use the final site only. Geometry/instance IDs are evaluated after inference.
            near = 0 < site-before <= 15.
            target_cue = bool(near and px and cue and abs(traffic.roadside_m-(site-before)) < 1.)
            if target_cue and first_cue is None:
                first_cue = car.steps+1
            if near and first_cue and not first_conflict and not target_cue:
                cue_break = True
            cues += int(target_cue)
            visible += int(bool(px) and near)
            warned += int(is_runner)
            v = history.vigilance
            state, reward, done, truncated, info = car.step(action)
            if info["assisted"] or info["override"] or info["requested_kmh"] != info["target_kmh"]:
                raise RuntimeError("Intervention in unassisted test")
            adapter.emotion.observe(car.traffic, car.progress_m, info["urgency"], info["fear_penalty"])
            history.observe(car.traffic, car.progress_m)
            gap = body_gap_m(car.ego, runner.walker)
            minimum = gap if minimum is None else min(minimum, gap)
            reds += int(info["crossed_red"])
            waits += int(near and info["speed_mps"] < .2 and not info["legitimate_wait"])
            if car.progress_m >= site+5 and not info["collision_id"] and passed is None:
                passed = car.steps
            trace.write(dict(**info, arm=arm, condition=condition, nominal=nominal, branch_v=float(x[3]),
                             shadow_v=v, next_shadow_v=history.vigilance, runner_px=px,
                             target_cue=target_cue, runner_conflict=is_runner, runner_gap_m=gap,
                             runner_m=site, before_m=before))
            if done or truncated:
                break
    return dict(site=car.args.pair_site, seed=car.args.seed, town=car.args.town,
                start=car.args.route[0], end=car.args.route[1], arm=arm, condition=condition,
                steps=car.steps, outcome=info["outcome"], collision=car.collision_type,
                runner_collision=car.collision_id==runner.walker.id, trigger=runner.trigger_tick,
                runner_m=site, pass_step=passed, min_gap_m=minimum, reds=reds, changed=changes,
                near_wait_s=waits/FPS, near_visible=visible, cue_ticks=cues, conflict_ticks=warned,
                first_cue=first_cue, first_conflict=first_conflict, cue_break=cue_break,
                vehicles=len(car.scenario.autopilot_vehicles))


def run_site(name, dest, port):
    torch.set_num_threads(2)
    args, base = build_run(parse_options(["--site", name, "--port", str(port)]), name)
    args.output_dir = dest
    args.gui = args.video = False
    args.variants, args.branch_folder = list(ARMS), str(BRANCHES)
    if not args.roadside or args.assist or args.emergency_brake:
        raise ValueError("Unexpected pilot setup")
    models = {arm: load_branch(BRANCHES, arm) for arm in ARMS}
    rows = []
    with environment(args) as car:
        for condition in ("cross", "wait"):
            for arm in ARMS:
                row = episode(car, base, models[arm], arm, condition, dest)
                rows.append(row)
                (dest/"episodes.json").write_text(json.dumps(rows, indent=2))
                print(name, condition, arm, row["outcome"], row["pass_step"], flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=2120)
    cli.add_argument("--resume", type=Path)
    opt = cli.parse_args()
    root = opt.resume or Path(__file__).parent/"runs"/datetime.now().strftime("m2-pairs-%Y%m%d-%H%M%S-%f")
    root.mkdir(parents=True, exist_ok=bool(opt.resume))
    print(root, flush=True)
    records = []
    for name in SITES:
        dest = root/name
        if dest.exists() and (not (dest/"episodes.json").exists()
                              or len(json.loads((dest/"episodes.json").read_text())) != 6):
            dest.rename(root/(name+datetime.now().strftime("-partial-%H%M%S-%f")))
        if not dest.exists():
            child = get_context("spawn").Process(target=run_site, args=(name, dest, opt.port))
            child.start()
            child.join()
            if child.exitcode:
                raise SystemExit(f"Stopped at {name}, resume with --resume {root}")
        records.extend(json.loads((dest/"episodes.json").read_text()))
        with (root/"comparison.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
