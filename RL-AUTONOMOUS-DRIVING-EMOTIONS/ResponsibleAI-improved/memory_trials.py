"""Matched, short CARLA pedestrian trials. One fresh server per experiment."""
import argparse
import json
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from carla_env.dash_metrics import body_gap_m
from carla_env.history import History
from config import ROOT, FPS
from memory_adapter import SAVED_COLUMNS, fit_columns, load_columns
from ppo_baseline import BASELINE, load_policy
from run_common import Trace, environment, parser
from van_caution import VAN_CONFIDENCE, van_memory_input


@dataclass(frozen=True)
class Trial:
    group: str
    kind: str
    seed: int
    site_m: float
    side: str
    trigger_m: float
    speed_mps: float
    gap_ticks: int = 0
    fixed_trigger_tick: int = None

    @property
    def mode(self):
        if self.kind == "empty":
            return "parked"
        return "occluded" if self.group == "repeat" else "dash"


def sequences(seed, count):
    for i in range(count):
        side = ("right", "left")[i % 2]
        site = 53 + (i * 3) % 11
        speed = (4.1, 4.8, 5.3)[i % 3]
        distance = (5.8, 6.8, 7.8)[i % 3]
        for kind in ("gap", "retreat", "intact"):
            yield [Trial("tracking", kind, seed+i, site, side, distance, speed,
                         0 if kind == "intact" else 15)]
        visits = ("runner", "runner", "empty", "empty", "runner") if i % 2 == 0 else (
            "runner", "empty", "runner", "empty", "runner")
        # Trigger while the van still obscures the far curb. Verify per visit with pixels.
        trigger = (8.4, 7.6, 8.0)[i % 3]
        yield [Trial("repeat", kind, seed+i, site, side, trigger, speed) for kind in visits]


def episode(env, model, reference, history, trial, variant, visit, trace,
            *, save_memory=True, memory_condition=None, van_detector=None):
    env.trial = trial
    env.study_variant, env.study_visit = variant, visit
    env.args.schedule = [trial.mode]
    history.reset()
    state, _ = env.reset(seed=trial.seed)
    site = env.scenario.study_site_m
    walker = env.scenario.crossings[0] if env.scenario.crossings else None
    if walker:
        walker.fixed_trigger_tick = trial.fixed_trigger_tick
    minimum = trigger_speed = van_pixels = visible = at_start = warning = None
    approach, memory, vigilance = [], [], []
    first_reveal = first_brake = first_memory_slow = first_roadside = None
    lost, changes, stopped, live_changes = 0, 0, 0, 0
    van_detections = 0
    for _ in range(env.args.max_steps):
        before = env.progress_m
        distance = site - before
        speed = env.speed_mps * 3.6
        v, m = history.features(variant, before)
        van_score = None
        if van_detector is not None:
            van_score = van_detector.score(env.van_rgb)
            van_detections += int(van_score >= VAN_CONFIDENCE)
            v, m = 0.0, van_memory_input(van_score, env.traffic)
        elif memory_condition:
            m = history.memory_input(env.traffic, before)
        memory.append(m)
        vigilance.append(v)
        pixels = env.visibility.get(walker.walker.id) if walker else None
        if visible is None and pixels:
            visible = env.steps
        if warning is None and env.traffic.pedestrian_id:
            warning = env.steps
        if first_roadside is None and env.traffic.roadside_m < 60:
            first_roadside = env.steps
        if 10 < distance <= 30:
            approach.append(speed)
        nominal = int(reference.predict(state, deterministic=True)[0])
        state["traffic"][-2:] = v, m
        action = int(model.predict(state, deterministic=True)[0])
        if not (v or m) and action != nominal:
            raise RuntimeError("Inactive history changed baseline decision")
        if memory_condition and env.traffic.pedestrian_id:
            # Diagnostic only. Keep RGB and M fixed and remove only the live
            # pedestrian fields in a second prediction that is never applied.
            without_track = replace(env.traffic, pedestrian_id=0, pedestrian_m=60, roadside_m=60)
            traffic = np.array(without_track.features(), dtype=state["traffic"].dtype)
            traffic[-2:] = v, m
            without_action = int(model.predict(dict(state, traffic=traffic), deterministic=True)[0])
            live_changes += int(action != without_action)
        if first_memory_slow is None and m and action < nominal:
            first_memory_slow = dict(tick=env.steps, distance_m=distance, speed_kmh=speed)
        changes += int(action != nominal)
        missing = env.track_missing
        lost += int(missing)
        decision_traffic = env.traffic
        state, _, done, truncated, info = env.step(action)
        history.record_action(decision_traffic, action, info["brake"])
        if (first_brake is None and 0 <= distance <= 40 and speed > 2
                and info["command_brake"] >= .05):
            first_brake = dict(tick=env.steps - 1, distance_m=distance, speed_kmh=speed)
        if info["override"] or info["assisted"]:
            raise RuntimeError("Overridden action")
        history.observe(env.traffic, env.progress_m)
        if walker and walker.trigger_tick is not None:
            if trigger_speed is None:
                trigger_speed = speed
                at_start = pixels
                van_pixels = info["van_pixels"]
            if pixels and first_reveal is None:
                first_reveal = env.steps
            gap = body_gap_m(env.ego, walker.walker)
            minimum = gap if minimum is None else min(minimum, gap)
        if distance <= 20 and speed < .72:
            stopped += 1
        row = dict(variant=variant, visit=visit, kind=trial.kind, site_m=site,
                   site_distance_m=distance, vigilance=v, memory=m, track_missing=missing,
                   baseline_action=nominal, memory_condition=memory_condition, **info)
        if getattr(env.args, "van_caution_camera", False):
            row["rgb_van_confidence"] = van_score
        trace.write(row)
        if done or truncated or env.progress_m > site + 5:
            break
    result = ("passed" if env.progress_m > site + 5 and not done else info["outcome"])
    history.finish(env.progress_m, outcome=result, collision_id=env.collision_id, save=save_memory)
    return dict(**asdict(trial), variant=variant, visit=visit, actual_site_m=site,
                outcome=result, collision=env.collision_type, steps=env.steps,
                time_s=env.steps/FPS, stopped_s=stopped/FPS, lost_ticks=lost,
                approach_kmh=float(np.mean(approach)) if approach else None,
                trigger_kmh=trigger_speed, min_gap_m=minimum, warning_tick=warning,
                first_visible=visible, pixels_at_start=at_start,
                van_pixels_at_start=van_pixels, first_reveal=first_reveal,
                memory_condition=memory_condition, first_roadside_tick=first_roadside,
                first_brake=first_brake, first_memory_slow=first_memory_slow,
                actual_trigger_tick=walker.trigger_tick if walker else None,
                live_track_action_changes=live_changes,
                van_detections=van_detections,
                max_v=max(vigilance), max_m=max(memory), changed=changes,
                red=env.events.red_violations)


def persistent_series(seed, count, phase, site_m=None):
    for series in sequences(seed, count):
        if series[0].group != "repeat":
            continue
        runner = series[0]
        if site_m is not None:
            runner = replace(runner, site_m=site_m)
        if phase == "record":
            yield runner
        elif phase == "unrelated":
            yield replace(runner, kind="unrelated", site_m=76.2, side="right")
        else:
            yield runner
            yield replace(runner, kind="empty")
            yield replace(runner, kind="changed", side="left" if runner.side == "right" else "right",
                          trigger_m=runner.trigger_m + 3)
            yield replace(runner, kind="fixed-time", fixed_trigger_tick=116 + round((runner.site_m - 53) * 2.5))


def run_persistent(args, opt, reference, model):
    trials = list(persistent_series(opt.seed, opt.count, opt.persistent, opt.site_m))
    args.schedule = list(dict.fromkeys(t.mode for t in trials))
    if opt.persistent == "unrelated":
        args.route = (37, 24)
        args.max_steps = 600
    args.variants = ["C"]
    args.training_method = "ppo_bc + saved history columns"
    records = []
    sources = {trial.seed: opt.memory_dir / f"{trial.seed}.json" for trial in trials}
    for path in sources.values():
        if opt.persistent == "record" and path.exists():
            raise FileExistsError(f"Use a fresh directory for recording: {path}")
        if opt.persistent != "record" and not path.is_file():
            raise FileNotFoundError(f"Run the recording phase first: {path}")
    with environment(args) as env, (args.output_dir / "steps.csv").open("w", newline="") as file:
        trace = Trace(file)
        for trial in trials:
            conditions = ("record",) if opt.persistent == "record" else ("empty", "memory")
            for condition in conditions:
                store = sources[trial.seed] if condition != "empty" else None
                history = History(args.town, env.route, env.path.distance, store_path=store)
                row = episode(env, model, reference, history, trial, "C", len(records) + 1,
                              trace, save_memory=condition == "record", memory_condition=condition)
                records.append(row)
                print(trial.seed, trial.kind, condition, row["outcome"], row["time_s"])
                file.flush()
                (args.output_dir / "results.json").write_text(json.dumps(records, indent=2))
                if condition == "record" and not sources[trial.seed].is_file():
                    raise RuntimeError(f"No observed encounter recorded for seed {trial.seed}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=2020)
    cli.add_argument("--seed", type=int, default=84500)
    cli.add_argument("--count", type=int, default=4)
    cli.add_argument("--group", choices=["tracking", "repeat", "both"], default="both")
    cli.add_argument("--variants", nargs="+", choices=list("ABCD"), default=None)
    cli.add_argument("--confirm-ticks", type=int, default=1,
                     help="Visible frames required for structured walker detection at a van")
    cli.add_argument("--short", action="store_true",
                     help="At the van, run two hazards then one empty visit")
    cli.add_argument("--gui", action="store_true")
    cli.add_argument("--video", action="store_true")
    cli.add_argument("--persistent", choices=("record", "replay", "unrelated"),
                     help="Save a first visit or run matched frozen-policy comparisons in a new process")
    cli.add_argument("--memory-dir", type=Path, help="Directory for the independent per-seed event stores")
    cli.add_argument("--output-dir", type=Path)
    cli.add_argument("--route", type=int, nargs=2, metavar=("START", "END"))
    cli.add_argument("--site-m", type=float, help="Pin the trial site along the route")
    cli.add_argument("--max-steps", type=int, default=310)
    opt = cli.parse_args()
    if opt.confirm_ticks < 1:
        cli.error("Use at least one visible frame")
    if opt.count < 1:
        cli.error("Use a positive count")
    if bool(opt.persistent) != bool(opt.memory_dir):
        cli.error("--persistent and --memory-dir must be used together")
    args = parser().parse_args([])
    args.port, args.seed, args.gui, args.video = opt.port, opt.seed, opt.gui, opt.video
    args.crossings, args.max_steps, args.roadside = 1, opt.max_steps, True
    if opt.route is not None:
        args.route = opt.route
    args.model = BASELINE
    args.output_dir = opt.output_dir or ROOT / "runs" / f"memory-pilot-{datetime.now():%Y%m%d-%H%M%S-%f}"
    args.confirm_ticks = opt.confirm_ticks
    args.study = vars(opt)
    args.variants = opt.variants or {"tracking": "AB", "repeat": "ACD"}
    args.training_method = "ppo_bc + experimental history columns"
    args.training_reward = "A2"
    series = [s for s in sequences(opt.seed, opt.count) if opt.group in ("both", s[0].group)]
    if opt.short:
        series = [[s[0], s[0], next(t for t in s if t.kind == "empty")]
                  if s[0].group == "repeat" else s for s in series]
    args.schedule = list(dict.fromkeys(t.mode for s in series for t in s))
    torch.set_num_threads(2)
    reference, model = load_policy(BASELINE), load_policy(BASELINE)
    if opt.persistent:
        load_columns(model, SAVED_COLUMNS)
        args.history_columns = SAVED_COLUMNS
        run_persistent(args, opt, reference, model)
        return
    weights = fit_columns(model)
    records = []
    with environment(args) as env, (args.output_dir / "steps.csv").open("w", newline="") as file:
        np.save(args.output_dir / "history_columns.npy", weights)
        trace = Trace(file)
        for sequence in series:
            # M is empty throughout a single visit, so B and D are identical there.
            variants = opt.variants or ("AB" if sequence[0].group == "tracking" else "ACD")
            for variant in variants:
                history = History(args.town, env.route, env.path.distance)
                for visit, trial in enumerate(sequence, 1):
                    print(f"{variant} | {trial.kind} | visit {visit}")
                    row = episode(env, model, reference, history, trial, variant, visit, trace)
                    records.append(row)
                    print(row["outcome"], row["min_gap_m"], row["trigger_kmh"], row["changed"])
                    file.flush()
                    (args.output_dir / "results.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
