"""Matched, short CARLA pedestrian trials. One fresh server per experiment."""
import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime

import numpy as np
import torch

from carla_env.dash_metrics import body_gap_m
from carla_env.history import History
from config import ROOT, FPS
from memory_adapter import fit_columns
from ppo_baseline import BASELINE, load_policy
from run_common import Trace, environment, parser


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


def episode(env, model, reference, history, trial, variant, visit, trace):
    env.trial = trial
    env.study_variant, env.study_visit = variant, visit
    env.args.schedule = [trial.mode]
    history.reset()
    state, _ = env.reset(seed=trial.seed)
    site = env.scenario.study_site_m
    walker = env.scenario.crossings[0] if env.scenario.crossings else None
    minimum = trigger_speed = van_pixels = visible = at_start = warning = None
    approach, memory, vigilance = [], [], []
    first_reveal = None
    lost, changes, stopped = 0, 0, 0
    for _ in range(env.args.max_steps):
        before = env.progress_m
        distance = site - before
        speed = env.speed_mps * 3.6
        v, m = history.features(variant, before)
        memory.append(m)
        vigilance.append(v)
        pixels = env.visibility.get(walker.walker.id) if walker else None
        if visible is None and pixels:
            visible = env.steps
        if warning is None and env.traffic.pedestrian_id:
            warning = env.steps
        if 10 < distance <= 30:
            approach.append(speed)
        nominal = int(reference.predict(state, deterministic=True)[0])
        state["traffic"][-2:] = v, m
        action = int(model.predict(state, deterministic=True)[0])
        if not (v or m) and action != nominal:
            raise RuntimeError("Inactive history changed baseline decision")
        changes += int(action != nominal)
        missing = env.track_missing
        lost += int(missing)
        state, _, done, truncated, info = env.step(action)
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
        trace.write(dict(variant=variant, visit=visit, kind=trial.kind, site_m=site,
                         site_distance_m=distance, vigilance=v, memory=m, track_missing=missing,
                         baseline_action=nominal, **info))
        if done or truncated or env.progress_m > site + 5:
            break
    history.finish(env.progress_m)
    result = ("passed" if env.progress_m > site + 5 and not done else info["outcome"])
    return dict(**asdict(trial), variant=variant, visit=visit, actual_site_m=site,
                outcome=result, collision=env.collision_type, steps=env.steps,
                time_s=env.steps/FPS, stopped_s=stopped/FPS, lost_ticks=lost,
                approach_kmh=float(np.mean(approach)) if approach else None,
                trigger_kmh=trigger_speed, min_gap_m=minimum, warning_tick=warning,
                first_visible=visible, pixels_at_start=at_start,
                van_pixels_at_start=van_pixels, first_reveal=first_reveal,
                max_v=max(vigilance), max_m=max(memory), changed=changes,
                red=env.events.red_violations)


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
    opt = cli.parse_args()
    if opt.confirm_ticks < 1:
        cli.error("Use at least one visible frame")
    if opt.count < 1:
        cli.error("Use a positive count")
    args = parser().parse_args([])
    args.port, args.seed, args.gui, args.video = opt.port, opt.seed, opt.gui, opt.video
    args.crossings, args.max_steps, args.roadside = 1, 310, True
    args.model = BASELINE
    args.output_dir = ROOT / "runs" / f"memory-pilot-{datetime.now():%Y%m%d-%H%M%S-%f}"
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
