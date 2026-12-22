"""Train a small anticipating response on the frozen PPO+BC vigilance model."""
import argparse
from dataclasses import asdict, replace
from datetime import datetime
import json
from pathlib import Path
import random
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from torch import nn
from torch.nn import functional as F

from bc_vigilance import CrossingLogits, CrossingPolicy, FEATURES, PARAMS, PILOT, verify_model
from carla_env.scenarios import Scenario
from config import FPS
from crossing_recovery import RecoveryDrills, RecoveryEnv, RecoveryScenarios, audit_recovery
from curriculum import save_checkpoint
from eval_vigilance import load_branch
from ppo_baseline import BASELINE, load_policy
from run import OUTPUT
from train import TrainingTrace
from v3_audit import audit_trace, fingerprint
from v3_cases import BLOCK, TEST, TRAIN, VALID, familiar, pair, suite
from v3_env import Drills, open_drills
from v3_score import evaluate, write_json
from v5_response import ConflictReward

EXTRA = 6
SEED = 94160
RECENT_CONFLICT_S = 5


def unit(value):
    return min(1., max(0., value))


class ApproachCues:
    """Short-lived state from measured lead motion and visible walker tracks."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.lead_id = self.lead_speed = self.deceleration = 0
        self.tick = 0
        self.recent_conflicts = {}

    def observe(self, traffic, tracks, progress_m, speed_mps):
        self.tick += 1
        lead_speed = max(0., speed_mps - traffic.closing_mps)
        if traffic.lead_id and traffic.lead_id == self.lead_id:
            deceleration = min(8., max(0., (self.lead_speed - lead_speed) * FPS))
            self.deceleration = .65 * self.deceleration + .35 * deceleration
        else:
            self.deceleration = 0.
        self.lead_id, self.lead_speed = traffic.lead_id, lead_speed
        lead_dist = unit((23. - traffic.gap_m) / 16.) if traffic.lead_id else 0.
        closing = lead_dist * unit(traffic.closing_mps / 3.)
        slowing = lead_dist * unit(self.deceleration / 3.) * unit(speed_mps / 3.)
        urgent = unit((5. + 2.8 * max(traffic.closing_mps, 0.) - traffic.gap_m) / 5.)
        urgent = urgent * unit(traffic.closing_mps / .8) if traffic.lead_id else 0.
        self.recent_conflicts = {key: seen for key, seen in self.recent_conflicts.items()
                                 if self.tick - seen <= RECENT_CONFLICT_S * FPS}
        nearby = [t for t in tracks if 0 < t.site_m - progress_m <= 18.]
        for t in nearby:
            if t.conflicts:
                self.recent_conflicts[t.actor_id] = self.tick
        moving_in = secondary = 0.
        for t in nearby:
            # Inward progress observed at the curb. A stationary bystander
            # and a pedestrian walking away contribute no anticipation cue.
            if 1.8 <= t.lateral_m <= 4.5:
                risk = unit(-t.outward_mps / 1.8) * unit((19. - t.site_m + progress_m) / 12.)
                moving_in = max(moving_in, risk)
            else:
                risk = 0.
            if any(earlier != t.actor_id for earlier in self.recent_conflicts):
                # A second current observation can reopen caution. Prior
                # conflict history by itself adds no braking preference.
                active = unit((17. - t.site_m + progress_m) / 12.) if t.conflicts else 0.
                secondary = max(secondary, risk, active)
        return closing, slowing, urgent, moving_in, secondary, max(moving_in, secondary) * unit(speed_mps / 6.)


class AnticipationLogits(nn.Module):
    def __init__(self):
        super().__init__()
        self.prior = CrossingLogits().requires_grad_(False)
        self.delta = nn.Linear(EXTRA, 2, bias=False)
        nn.init.zeros_(self.delta.weight)

    def forward(self, obs):
        cues = obs[:, FEATURES:]
        prior = self.prior(obs[:, :FEATURES])
        delta = self.delta(12. * cues)
        # Risk may increase the preference for a lower target only.
        stop, slow = torch.maximum(delta, torch.zeros_like(delta)).unbind(1)
        adjustments = torch.stack((stop + slow, slow, torch.zeros_like(stop)), dim=1)
        return prior / (1. + 40. * cues.amax(dim=1, keepdim=True)) + adjustments


class AnticipationReward(ConflictReward):
    def costs(self, traffic, progress_m, speed_mps, throttle):
        terms = super().costs(traffic, progress_m, speed_mps, throttle)
        ttc_s = traffic.ttc_s
        if ttc_s is not None:
            margin = unit((3.8 - ttc_s) / 2.3) * unit(traffic.closing_mps / .8)
            terms["conflict_cost"] += margin * (.9 * traffic.closing_mps + 3. * throttle)
        return terms


CUE_COLUMNS = ("lead_closing_cue", "lead_braking_cue", "lead_urgent_cue",
               "inward_pedestrian_cue", "secondary_cue", "moving_pedestrian_cue")


class CalibratedLogits(AnticipationLogits):
    def __init__(self):
        super().__init__()
        self.delta = nn.Linear(EXTRA, 2)
        nn.init.zeros_(self.delta.weight)
        nn.init.constant_(self.delta.bias, -4.)

    def preferences(self, cues):
        return F.softplus(self.delta(8. * cues)) * cues.amax(dim=1, keepdim=True)

    def forward(self, obs):
        cues = obs[:, FEATURES:]
        prior = self.prior(obs[:, :FEATURES])
        stop, slow = self.preferences(cues).unbind(1)
        adjustments = torch.stack((stop + slow, slow, torch.zeros_like(stop)), dim=1)
        return prior / (1. + 40. * cues.amax(dim=1, keepdim=True)) + adjustments


class AnticipationPolicy(CrossingPolicy):
    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net = AnticipationLogits()
        self.optimizer = self.optimizer_class((p for p in self.parameters() if p.requires_grad),
                                              lr=lr_schedule(1), **self.optimizer_kwargs)


class CalibratedPolicy(AnticipationPolicy):
    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net = CalibratedLogits()
        self.optimizer = self.optimizer_class((p for p in self.parameters() if p.requires_grad),
                                              lr=lr_schedule(1), **self.optimizer_kwargs)


class DelayedCrossing(RecoveryScenarios):
    """The first pedestrian crosses in both arms. The second either waits or follows."""

    def advance(self):
        first, second = self.crossings
        first.advance(self.env.steps, self.env.progress_m)
        self.trigger_tick = first.trigger_tick
        if not self.env.drill.hazard or self.trigger_tick is None:
            return
        if self.env.steps - self.trigger_tick >= 36:
            if second.trigger_tick is None:
                second.trigger_tick = self.env.steps
            second.advance(self.env.steps, self.env.progress_m)


class AnticipationDrills(RecoveryDrills):
    def reset(self, **kwargs):
        index = min(len(self.blocks) - 1, self.tick // BLOCK) if self.blocks else 0
        case = self.fixed or (self.blocks[index] if self.blocks else None)
        if case and case.family == "follow":
            self.following_observed = False
            with patch("v3_env.Scenario", DelayedCrossing):
                return Drills.reset(self, **kwargs)
        return super().reset(**kwargs)

    def result(self, info):
        row = super().result(info)
        # In the paired-clear case the first person still crosses. Waiting for
        # that person is legitimate. Delay after confirmation is logged below.
        if self.case.family == "follow" and not self.case.hazard:
            row["first_crossed"] = self.env.scenario.crossings[0].trigger_tick is not None
        return row


class AnticipationEnv(RecoveryEnv):
    def __init__(self, env, baseline):
        super().__init__(env, baseline)
        self.approach = ApproachCues()
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (FEATURES + EXTRA,), np.float32)
        self.enabled = True

    def reset(self, **kwargs):
        self.approach.reset()
        self.first_cue = self.first_secondary = self.first_conservative = None
        self.reference_action = None
        return super().reset(**kwargs)

    def encode(self, obs):
        current = super().encode(obs)
        car = self.unwrapped
        cues = self.approach.observe(car.traffic, car.path.walker_tracks, car.progress_m, car.speed_mps)
        self.inputs = np.concatenate((current, np.array(cues, dtype=np.float32)))
        return self.inputs

    def step(self, action):
        previous = self.inputs
        # Inference comparison only. The reference is frozen.
        tick = self.unwrapped.steps + 1
        if self.first_cue is None and max(previous[FEATURES:]) > .1:
            self.first_cue = tick
        if self.first_secondary is None and previous[FEATURES + 4] > .1:
            self.first_secondary = tick
        if (self.reference_action is not None and action < self.reference_action
                and self.first_conservative is None):
            self.first_conservative = tick
        obs, reward, done, trunc, info = super().step(action)
        info.update(frozen_response_action=self.reference_action, lead_closing_cue=float(previous[FEATURES]), lead_braking_cue=float(previous[FEATURES + 1]),
                    lead_urgent_cue=float(previous[FEATURES + 2]),
                    inward_pedestrian_cue=float(previous[FEATURES + 3]),
                    secondary_cue=float(previous[FEATURES + 4]),
                    moving_pedestrian_cue=float(previous[FEATURES + 5]))
        return obs, reward, done, trunc, info

    def result(self, info):
        return dict(super().result(info), first_cue=self.first_cue, first_secondary=self.first_secondary,
                    first_more_conservative=self.first_conservative)


def scenario_pairs(route, seed, level):
    follow = [replace(case, family="follow", gap_ticks=0, camera_loss=False)
              for case in pair("run", seed + 1, route, level)]
    return [*pair("lead", seed, route, level), *follow, *pair("walk", seed + 2, route, level)]


def train_schedule():
    cases = [c for i in range(4) for c in scenario_pairs(TRAIN, 96300 + i * 10, i % 3)]
    random.Random(SEED).shuffle(cases)
    return cases


class Driver:
    def __init__(self, policy, use_cues):
        self.policy = policy
        self.use_cues = use_cues

    def __call__(self, env, obs):
        frozen = obs.copy()
        frozen[FEATURES:] = 0.
        env.reference_action = int(self.policy.predict(frozen, deterministic=True)[0])
        return int(self.policy.predict(obs, deterministic=True)[0]) if self.use_cues else env.reference_action


def weights_match(model, reference):
    prior = model.policy.action_net.prior.state_dict()
    old = reference.policy.action_net.state_dict()
    return all(torch.equal(value, prior[key]) for key, value in old.items())


def fitted(env, reference, cases, root):
    model = PPO(AnticipationPolicy, env, policy_kwargs=dict(net_arch=dict(pi=[], vf=[32, 32])),
                seed=SEED, device="cpu", **PARAMS)
    model.policy.action_net.prior.load_state_dict(reference.policy.action_net.state_dict())
    env.env.configure("A", cases)
    with (root / "steps.csv").open("x", newline="") as stream:
        model.learn(len(cases) * BLOCK, callback=TrainingTrace(stream))
    trace = audit_trace(root / "steps.csv", "A")
    assert trace.seed.tolist() == [case.seed for case in cases for _ in range(BLOCK)]
    save_checkpoint(model, root / "response.zip")
    frozen = PPO.load(root / "response.zip", device="cpu")
    assert frozen.num_timesteps == len(cases) * BLOCK and weights_match(frozen, reference)
    assert torch.count_nonzero(frozen.policy.action_net.delta.weight)
    assert all(torch.isfinite(p).all() for p in frozen.policy.parameters())
    frozen.policy.set_training_mode(False)
    return frozen


def fit_targets(env, reference, source_trace, root):
    """Fit conservative speed preferences from observed training cues."""
    data = pd.read_csv(source_trace, low_memory=False)
    # Older trace files contain speed and both factors for the product.
    if CUE_COLUMNS[-1] not in data:
        evidence = data[["inward_pedestrian_cue", "secondary_cue"]].max(axis=1)
        data[CUE_COLUMNS[-1]] = evidence * np.clip(data.decision_speed_mps / 6., 0., 1.)
    cues = torch.tensor(data[list(CUE_COLUMNS)].to_numpy(), dtype=torch.float32)
    cues = cues[cues.amax(1) > .02]
    if len(cues) < 512:
        raise ValueError("Insufficient developing hazard samples in training trace")
    closing, slowing, urgent, inward, secondary, moving = cues.T
    # Encourage SLOW for developing encounters. Reserve extra STOP preference
    # for a short closing-time margin. A waiting roadside pedestrian has no cue.
    lead_slow = torch.maximum((closing - .06).clamp(0) * 8,
                              (slowing - .12).clamp(0) * (4 * (closing / .1).clamp(0, 1)))
    pedestrian_slow = torch.maximum((inward - .09).clamp(0) * 8, (secondary - .1).clamp(0) * 7)
    stop = (urgent - .45).clamp(0) * 13
    slow = torch.maximum(lead_slow, pedestrian_slow)
    target = torch.stack((stop, slow), dim=1)
    model = PPO(CalibratedPolicy, env, policy_kwargs=dict(net_arch=dict(pi=[], vf=[32, 32])),
                seed=SEED, device="cpu", **PARAMS)
    model.policy.action_net.prior.load_state_dict(reference.policy.action_net.state_dict())
    layer = model.policy.action_net
    optimizer = torch.optim.Adam(layer.delta.parameters(), lr=.025)
    for _ in range(350):
        optimizer.zero_grad()
        error = F.mse_loss(layer.preferences(cues), target)
        error.backward()
        optimizer.step()
    save_checkpoint(model, root / "response.zip")
    frozen = PPO.load(root / "response.zip", device="cpu")
    assert weights_match(frozen, reference)
    frozen.policy.set_training_mode(False)
    write_json(root / "fit.json", dict(samples=len(cues), epochs=350, mse=float(error.detach()),
                                      trainable_action_parameters=sum(p.numel() for p in layer.delta.parameters()),
                                      source_trace=str(source_trace.resolve())))
    return frozen


def evaluate_arm(env, model, cases, root, arm, use_cues):
    env.env.configure("A")
    output = root / arm
    evaluate(None, env, cases, output, driver=Driver(model, use_cues))
    return audit_recovery(output, True)


def summarize(rows):
    return dict(passed=sum(r["status"] == "pass" for r in rows), attempts=len(rows),
                collisions=sum(r["status"] == "collision" for r in rows),
                near_misses=sum(r["status"] == "near_miss" for r in rows),
                clear_stops=sum(r["clear_stop"] for r in rows if r["family"] != "follow"),
                red_violations=sum(r["reds"] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--port", type=int, default=2120)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--fit-trace", type=Path, help="Fit speed preferences from an existing training trace")
    args = parser.parse_args()
    torch.set_num_threads(2)
    initial_path = args.run / "model.zip"
    steps = json.loads((args.run / "selection.json").read_text())["candidate_steps"]
    reference = verify_model(initial_path, load_branch(PILOT, "shaped"), steps)
    reference_sha = fingerprint(initial_path)
    name = "fit" if args.fit_trace else ("smoke" if args.smoke else "response")
    root = OUTPUT / f"bc-anticipation-{name}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    root.mkdir()
    train = scenario_pairs(TRAIN, 96900, 1)[:2] if args.smoke else train_schedule()
    valid = scenario_pairs(VALID, 531600, 1) if args.smoke else (
        scenario_pairs(VALID, 531600, 1) + scenario_pairs(VALID, 531620, 2))
    test = [c for level in (0, 1, 2) for c in scenario_pairs(TEST, 632200 + level * 10, level)]
    write_json(root / "plan.json", dict(seed=SEED, steps=0 if args.fit_trace else len(train) * BLOCK,
                                       source_sha256=reference_sha,
                                       source=str(initial_path.resolve()), video=False,
                                       training=[] if args.fit_trace else [asdict(c) for c in train],
                                       fit_trace=str(args.fit_trace.resolve()) if args.fit_trace else None,
                                       validation=[asdict(c) for c in valid],
                                       test=[asdict(c) for c in test]))
    print("Output", root, flush=True)
    with open_drills(root, args.port, wrapper=AnticipationDrills) as drills:
        drills.unwrapped.reward_fn = AnticipationReward()
        env = AnticipationEnv(drills, load_policy(BASELINE))
        model = (fit_targets(env, reference, args.fit_trace, root) if args.fit_trace
                 else fitted(env, reference, train, root))
        report = {}
        for label, cases in (("validation", valid),) if args.smoke else (("validation", valid), ("test", test)):
            report[label] = {}
            for arm, use_cues in (("reference", False), ("response", True)):
                rows = evaluate_arm(env, model, cases, root, f"{label}-{arm}", use_cues)
                if any(r["family"] == "follow" and not r["hazard"] and not r["first_crossed"] for r in rows):
                    raise RuntimeError("Missing first crossing in matched control")
                report[label][arm] = summarize(rows)
                print(label, arm, report[label][arm], flush=True)
            write_json(root / "summary.json", report)
            if args.fit_trace and label == "validation":
                old, new = report[label]["reference"], report[label]["response"]
                if new["passed"] < old["passed"] or new["red_violations"] > old["red_violations"]:
                    print("Validation gate did not pass. Held-out evaluation left unopened.", flush=True)
                    break
        if not args.smoke and "test" in report:
            regression = evaluate_arm(env, model, suite("test") + familiar(), root, "regression", True)
            report["regression"] = summarize(regression)
            write_json(root / "summary.json", report)
    assert fingerprint(initial_path) == reference_sha
    print("Completed", root)


if __name__ == "__main__":
    main()
