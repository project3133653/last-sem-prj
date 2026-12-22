"""Compare fixed targets and a continuous approach cap on the same frozen policy."""
import argparse
from dataclasses import asdict
from datetime import datetime
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from bc_anticipation import AnticipationDrills, AnticipationEnv, AnticipationReward, Driver
from carla_env.driving import actuate
from config import FPS, TARGETS_KMH
from crossing_recovery import audit_recovery, challenge_cases
from ppo_baseline import BASELINE, load_policy
from run import OUTPUT
from v3_audit import fingerprint
from v3_cases import TEST, VALID, familiar, pair, suite
from v3_env import SimulatorCar, open_drills
from v3_score import evaluate, write_json


POST_CLEAR_HOLD_S = 2.
POST_CLEAR_KMH_PER_S = 2.
POST_CLEAR_FULL_VIGILANCE = .20
POST_CLEAR_MAX_VIGILANCE = .30
POST_CLEAR_SPEED_RANGE_KMH = TARGETS_KMH[2] - TARGETS_KMH[1]


def retained_crossing_vigilance(frames_since_clearance, clearance_vigilance):
    """Retain at least a short period of caution after a confirmed conflict."""
    if frames_since_clearance is None:
        return 0.
    initial = min(POST_CLEAR_MAX_VIGILANCE, max(POST_CLEAR_FULL_VIGILANCE, clearance_vigilance))
    decay_s = max(0., frames_since_clearance / FPS - POST_CLEAR_HOLD_S)
    decay_per_s = POST_CLEAR_FULL_VIGILANCE * POST_CLEAR_KMH_PER_S / POST_CLEAR_SPEED_RANGE_KMH
    return max(0., initial - decay_per_s * decay_s)


def post_clear_target_kmh(vigilance):
    """Map retained vigilance to a speed ceiling between SLOW and GO."""
    if vigilance <= 0.:
        return None
    caution = min(1., vigilance / POST_CLEAR_FULL_VIGILANCE)
    return TARGETS_KMH[2] - POST_CLEAR_SPEED_RANGE_KMH * caution


def stopping_speed_mps(distance_m, deceleration_mps2=2.0, reaction_s=.5):
    """Speed that fits a reaction interval and smooth deceleration in distance."""
    offset = deceleration_mps2 * reaction_s
    return sqrt(offset * offset + 2 * deceleration_mps2 * max(0., distance_m)) - offset


def limited_target(requested_kmh, speed_mps, traffic, pending_distances_m=()):
    """Return the lower continuous target and the observable reason for it."""
    limits = [(requested_kmh, "request")]
    if requested_kmh <= 0:
        return limits[0]
    if traffic.lead_id:
        lead_mps = max(0., speed_mps - traffic.closing_mps)
        # Close slower near a moving lead, then track its actual speed.
        margin_m = traffic.gap_m - 4. - .7 * speed_mps
        closing_limit_mps = margin_m / 2.1 if margin_m < 0 else stopping_speed_mps(margin_m, 1.6, .65)
        limits.append((3.6 * max(0., lead_mps + closing_limit_mps), "dynamic_lead"))
    if traffic.pedestrian_id:
        limits.append((3.6 * stopping_speed_mps(traffic.pedestrian_m - 4.5), "dynamic_crossing"))
    if pending_distances_m:
        limits.append((3.6 * stopping_speed_mps(min(pending_distances_m) - 4.5), "dynamic_recovery"))
    return min(limits, key=lambda pair: pair[0])


class DynamicCar(SimulatorCar):
    dynamic_speed = False
    post_clear_ramp = True
    recovery = None

    @property
    def post_clear_vigilance(self):
        if not (self.dynamic_speed and self.post_clear_ramp and self.recovery):
            return 0.
        return retained_crossing_vigilance(self.recovery.frames_since_clearance,
                                           self.recovery.clearance_vigilance)

    def _speed_command(self, action, speed_mps, traffic):
        target, throttle, brake, override, reason = super()._speed_command(action, speed_mps, traffic)
        if not self.dynamic_speed or target == 0 or override:
            return target, throttle, brake, override, reason
        pending = ()
        if self.recovery and self.recovery.phase in ("track_lost", "checking_clearance"):
            pending = tuple(t.site_m - self.progress_m for t in self.recovery.pending.values())
        capped, label = limited_target(target, speed_mps, traffic, pending)
        post_clear = post_clear_target_kmh(self.post_clear_vigilance)
        if post_clear is not None and post_clear < capped:
            capped, label = post_clear, "dynamic_post_clear"
        if capped < target:
            throttle, brake = actuate(capped, speed_mps)
            return capped, throttle, brake, override, label
        return target, throttle, brake, override, reason


class DynamicEnv(AnticipationEnv):
    def __init__(self, env, baseline):
        super().__init__(env, baseline)
        self.unwrapped.recovery = self.recovery

    def configure(self, variant):
        super().configure(variant)
        # In the live comparison the recovery and anticipation settings match.
        self.enabled = True
        self.unwrapped.dynamic_speed = variant == "B"

    def reset(self, **kwargs):
        self.intermediate_count = 0
        self.min_intermediate_kmh = self.max_intermediate_kmh = None
        return super().reset(**kwargs)

    def step(self, action):
        post_clear_frames = self.recovery.frames_since_clearance
        post_clear_vigilance = self.unwrapped.post_clear_vigilance
        obs, reward, done, trunc, info = super().step(action)
        info["post_clear_frames"] = post_clear_frames
        info["post_clear_vigilance"] = post_clear_vigilance
        info["dynamic_speed"] = self.unwrapped.dynamic_speed
        target = info["target_kmh"]
        info["speed_limited"] = target < info["requested_kmh"]
        if target not in (0, 12, 25):
            self.intermediate_count += 1
            self.min_intermediate_kmh = (target if self.min_intermediate_kmh is None
                                         else min(self.min_intermediate_kmh, target))
            self.max_intermediate_kmh = (target if self.max_intermediate_kmh is None
                                         else max(self.max_intermediate_kmh, target))
        return obs, reward, done, trunc, info

    def result(self, info):
        return dict(super().result(info), intermediate_targets=self.intermediate_count,
                    min_intermediate_kmh=self.min_intermediate_kmh,
                    max_intermediate_kmh=self.max_intermediate_kmh)


def motion_metrics(trace):
    """Use the same 0.33 s velocity smoothing for both simulator arms."""
    velocity = trace.speed_mps.to_numpy()
    smooth = np.convolve(velocity, np.ones(5) / 5., mode="valid")
    jerk = np.diff(smooth, n=2) * FPS ** 2
    return dict(jerk_p95_mps3=float(np.percentile(np.abs(jerk), 95)) if len(jerk) else 0.,
                brake_steps_over_half=int(trace.command_brake.gt(.5).sum()),
                capped_frames=int(trace.speed_limited.sum()),
                intermediate_targets=int((~trace.target_kmh.isin([0, 12, 25])).sum()))


def run_arm(env, model, cases, root, enabled):
    env.unwrapped.dynamic_speed = enabled
    env.env.configure("A")
    folder = root / ("dynamic" if enabled else "fixed")
    evaluate(None, env, cases, folder, driver=Driver(model, True))
    rows = audit_recovery(folder, True, dynamic_speed=enabled)
    for row in rows:
        trace = pd.read_csv(folder / f"{row['name']}-{row['seed']}.csv", low_memory=False)
        if not trace.dynamic_speed.eq(enabled).all():
            raise RuntimeError("Invalid controller setting in replay")
        row.update(motion_metrics(trace))
        row["final_speed_mps"] = float(trace.speed_mps.iloc[-1])
    return rows


def validation_cases():
    return [*pair("lead", 551000, VALID, 2),
            *pair("walk", 551001, VALID, 1),
            *pair("gap", 551002, VALID, 2)]


def result_gate(fixed, dynamic):
    if len(fixed) != len(dynamic):
        return False
    for a, b in zip(fixed, dynamic):
        if (a["name"], a["seed"]) != (b["name"], b["seed"]):
            return False
        if b["reds"] > a["reds"] or (a["status"] == "pass" and b["status"] != "pass"):
            return False
        if not a["hazard"] and (b["steps"] > a["steps"] + 2 * FPS or b["clear_stop"]):
            return False
    return any(row["intermediate_targets"] for row in dynamic)


def show(root, port, model):
    from bc_anticipation_replay import LiveDriver
    from v3_live import Viewer

    lead, clear = pair("lead", 610100, TEST, 1)
    hard = pair("lead", 610200, TEST, 2)[0]
    temporary = pair("gap", 610203, TEST, 2)[0]
    persistent = next(c for c in challenge_cases() if c.seed == 620200)
    with open_drills(root, port, live=True, wrapper=AnticipationDrills,
                     car_type=DynamicCar) as drills:
        drills.unwrapped.reward_fn = AnticipationReward()
        env = DynamicEnv(drills, load_policy(BASELINE))
        driver = LiveDriver(model, True, env)
        viewer = Viewer(drills.unwrapped, {"B": driver, "A": driver},
                        version="Speed control",
                        model_labels={"A": "A  Fixed targets", "B": "B  Continuous cap"},
                        tour_indices=(0, 1, 2, 3, 4))
        viewer.cases = [lead, hard, clear, temporary, persistent]
        viewer.start_tour()
        viewer.run(env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--port", type=int, default=2120)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--validation-only", action="store_true")
    modes.add_argument("--live", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    checkpoint_sha = fingerprint(args.checkpoint)
    model = PPO.load(args.checkpoint, device="cpu")
    model.policy.set_training_mode(False)
    suffix = "live-" if args.live else ""
    root = OUTPUT / f"bc-dynamic-speed-{suffix}{datetime.now():%Y%m%d-%H%M%S-%f}"
    root.mkdir()
    if args.live:
        write_json(root / "plan.json", dict(checkpoint=str(args.checkpoint.resolve()),
                                           checkpoint_sha256=checkpoint_sha, video=False))
        print("Output", root, flush=True)
        show(root, args.port, model)
        return
    validation = validation_cases()
    regression = suite("test") + familiar()
    persistent = [case for case in challenge_cases() if case.seed == 620200]
    write_json(root / "plan.json", dict(checkpoint=str(args.checkpoint.resolve()),
                                       checkpoint_sha256=checkpoint_sha, video=False,
                                       validation=[asdict(c) for c in validation],
                                       regression=[asdict(c) for c in regression],
                                       persistent_blackout=[asdict(c) for c in persistent]))
    print("Output", root, flush=True)
    with open_drills(root, args.port, wrapper=AnticipationDrills, car_type=DynamicCar) as drills:
        drills.unwrapped.reward_fn = AnticipationReward()
        env = DynamicEnv(drills, load_policy(BASELINE))
        report = {}
        for name, cases in (("validation", validation), ("regression", regression),
                            ("persistent_blackout", persistent)):
            if name != "validation" and (args.validation_only or not report["validation"]["eligible"]):
                break
            folder = root / name
            folder.mkdir()
            fixed = run_arm(env, model, cases, folder, False)
            dynamic = run_arm(env, model, cases, folder, True)
            report[name] = dict(fixed=fixed, dynamic=dynamic, eligible=result_gate(fixed, dynamic))
            write_json(root / "comparison.json", report)
            print("Compared", name, "passing fixed and dynamic",
                  sum(r["status"] == "pass" for r in fixed), sum(r["status"] == "pass" for r in dynamic),
                  "eligible", report[name]["eligible"], flush=True)
    assert fingerprint(args.checkpoint) == checkpoint_sha
    print("Completed", root)


if __name__ == "__main__":
    main()
