"""Extend the pedestrian vigilance response of the frozen PPO+BC pilot."""
import argparse
from dataclasses import asdict, replace
from datetime import datetime
import json
from pathlib import Path
import random

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy

from config import FPS
from curriculum import save_checkpoint
from eval_vigilance import load_branch
from novel_reward_shaping import DefensiveVigilance, USE_NOVEL_REWARDS, LAMBDA_EMOTIONAL, LAMBDA_FEAR
from ppo_baseline import BASELINE, BASELINE_SHA256, load_policy
from run import OUTPUT
from train import TrainingTrace
from v3_audit import audit_evaluation, audit_trace, fingerprint
from v3_cases import BLOCK, TRAIN, VALID, familiar, pair, suite
from v3_env import open_drills
from v3_score import evaluate, write_json
from v5_response import ConflictReward
from vigilance_rl import HistoryLogits

PILOT = BASELINE.parent.parent / "vigilance-rl-20261219-130630-469241"
SEED = 91500
FEATURES = 13
PARAMS = dict(n_steps=BLOCK, batch_size=64, n_epochs=8, learning_rate=.0015,
              gamma=.99, gae_lambda=.95, clip_range=.2, ent_coef=.02, target_kl=.025)


def cues(traffic, speed_mps, unresolved, remaining_m, age_ticks):
    speed = min(1., speed_mps / 7)
    # Respect the reference policy in the final approach to a red line.
    red = traffic.light_id and traffic.light_state == 0 and traffic.light_m <= 12
    visible = min(1., max(0., (18 - traffic.pedestrian_m) / 9)) if traffic.pedestrian_id else 0.
    curb = .4 * min(1., max(0., (17 - traffic.roadside_m) / 8)) if not traffic.pedestrian_id else 0.
    if red:
        visible = curb = unresolved = 0.
    return (visible, visible * speed, curb, unresolved,
            unresolved * min(1., remaining_m / 15), unresolved * min(1., age_ticks / (FPS * 1.5)))


class CrossingLogits(nn.Module):
    """The old vigilance response is the prior for a learned pedestrian response."""

    def __init__(self):
        super().__init__()
        self.pilot = HistoryLogits().requires_grad_(False)
        self.delta = nn.Linear(FEATURES - 7, 3, bias=False)
        nn.init.zeros_(self.delta.weight)

    def forward(self, obs):
        extra = obs[:, 7:]
        risk = extra.amax(dim=1, keepdim=True)
        # Scaling the prior by a positive value allows exploration while
        # preserving its initial greedy action. Zero cues leave logits intact.
        return self.pilot(obs[:, :7]) / (1 + 30 * risk) + self.delta(12 * extra)


class CrossingPolicy(ActorCriticPolicy):
    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net = CrossingLogits()
        self.optimizer = self.optimizer_class((p for p in self.parameters() if p.requires_grad),
                                              lr=lr_schedule(1), **self.optimizer_kwargs)


class ResponseEnv(gym.Wrapper):
    def __init__(self, env, baseline):
        super().__init__(env)
        self.base = baseline.policy.eval().requires_grad_(False)
        self.history = DefensiveVigilance(FPS)
        self.display_variant = None
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (FEATURES,), np.float32)

    def configure(self, variant):
        """Set the viewer arm while keeping shared A–D observations disabled."""
        self.display_variant = variant
        self.env.configure("A")

    @property
    def fixed(self):
        return self.env.fixed

    @fixed.setter
    def fixed(self, case):
        self.env.fixed = case

    @torch.inference_mode()
    def encode(self, obs):
        car = self.unwrapped
        tensor, _ = self.base.obs_to_tensor(obs)
        logits = self.base.get_distribution(tensor).distribution.logits[0].cpu().numpy()
        v = self.history.unresolved
        remaining = self.history.remaining(car.progress_m)
        extra = cues(car.traffic, car.speed_mps, v, remaining, self.age)
        self.inputs = np.asarray([*logits, v, 1., car.speed_mps / 7., min(1., remaining / 15.), *extra],
                                 dtype=np.float32)
        self.peak = max(self.peak, v)
        return self.inputs

    def reset(self, **kwargs):
        self.history.reset()
        self.age = self.changes = 0
        self.peak = 0.
        obs, info = self.env.reset(**kwargs)
        return self.encode(obs), info

    def step(self, action):
        previous = self.inputs
        obs, reward, done, trunc, info = self.env.step(action)
        car = self.unwrapped
        if self.display_variant is not None:
            shown_v = float(previous[3]) if self.display_variant == "B" else 0.
            car.vigilance_hud = (shown_v, info["track_missing"], info["camera_lost"])
            info["variant"] = self.display_variant
        self.history.observe(car.traffic, car.progress_m, info["urgency"], info["fear_penalty"])
        self.age = self.age + 1 if self.history.unresolved else 0
        nominal = int(np.argmax(previous[:3]))
        self.changes += int(action != nominal)
        info.update(baseline_action=nominal, defensive_vigilance=float(previous[3]),
                    visible_cue=float(previous[7]), roadside_cue=float(previous[9]),
                    crossing_age_ticks=self.age)
        return self.encode(obs), reward, done, trunc, info

    def result(self, info):
        return dict(self.env.result(info), variant=info["variant"],
                    peak_defensive_vigilance=self.peak, actions_changed=self.changes)


def training_cases(stage):
    items = []
    families = ("gap", "blackout", "run", "walk", "retreat", "gap", "blackout", "run")
    for cycle in range(2):
        for i, family in enumerate(families):
            seed = 95000 + stage * 1000 + cycle * 100 + i
            cases = pair(family, seed, TRAIN, (stage + cycle + i) % 3)
            if family in ("gap", "blackout"):
                cases = [replace(case, gap_ticks=(8, 12, 15, 20)[(stage + cycle + i) % 4])
                         for case in cases]
            items.extend(cases)
    random.Random(SEED + stage).shuffle(items)
    return items


def validation():
    cases = suite("validation")
    for i, family in enumerate(("gap", "blackout", "run")):
        cases.extend(pair(family, 530300 + i, VALID, 2))
    return cases


class Arm:
    def __init__(self, name, pilot, candidate=None):
        self.name = name
        self.pilot, self.candidate = pilot, candidate

    def predict(self, obs, deterministic=True):
        return self(None, obs), None

    def __call__(self, env, obs):
        if self.name == "baseline":
            return int(np.argmax(obs[:3]))
        if self.name == "pilot":
            return int(self.pilot.predict(obs[:7], deterministic=True)[0])
        if self.name == "no-history":
            obs = obs.copy()
            obs[3] = obs[6] = 0
            obs[10:] = 0
        return int(self.candidate.predict(obs, deterministic=True)[0])


def result_counts(rows):
    def clear(r):
        return r["status"] == "pass" and (r["min_gap_m"] is None or r["min_gap_m"] > 0)

    return dict(attempts=len(rows), passes=sum(r["status"] == "pass" for r in rows),
                collisions=sum(r["status"] == "collision" for r in rows),
                hazard_passes=sum(r["hazard"] and clear(r) for r in rows),
                controls=sum(not r["hazard"] and clear(r) for r in rows),
                zero_gap_passes=sum(r["hazard"] and r["status"] == "pass" and not clear(r) for r in rows),
                clear_stops=sum(r["clear_stop"] for r in rows),
                reds=sum(r["reds"] for r in rows))


def score(rows):
    c = result_counts(rows)
    return [-c["collisions"], c["hazard_passes"], -c["zero_gap_passes"], c["controls"],
            -c["reds"], -c["clear_stops"]]


def evaluate_arm(env, pilot, cases, output, name, model=None):
    env.env.configure("A")
    evaluate(None, env, cases, output, driver=Arm(name, pilot, model))
    return audit_evaluation(output, "A")


def create_model(env, pilot):
    model = PPO(CrossingPolicy, env, policy_kwargs=dict(net_arch=dict(pi=[], vf=[32, 32])),
                seed=SEED, device="cpu", **PARAMS)
    model.policy.action_net.pilot.load_state_dict(pilot.policy.action_net.state_dict())
    model.reference_sha256 = BASELINE_SHA256
    model.pilot_sha256 = fingerprint(PILOT / "shaped/model.zip")
    model.training_method = "ppo_bc_vigilance_response"
    return model


def verify_model(path, pilot, steps):
    model = PPO.load(path, device="cpu")
    assert model.num_timesteps == steps and model.reference_sha256 == BASELINE_SHA256
    assert all(torch.isfinite(p).all() for p in model.policy.parameters())
    old = pilot.policy.action_net.state_dict()
    current = model.policy.action_net.pilot.state_dict()
    assert all(torch.equal(value, current[key]) for key, value in old.items())
    return model


def run(args, folder):
    base = load_policy(BASELINE)
    pilot = load_branch(PILOT, "shaped")
    reference_sha = fingerprint(BASELINE)
    assert reference_sha == BASELINE_SHA256
    with open_drills(folder, args.port) as drills:
        drills.unwrapped.reward_fn = ConflictReward()
        env = ResponseEnv(drills, base)
        if args.smoke:
            cases = pair("gap", 97801, TRAIN, 1)
            evaluate_arm(env, pilot, cases, folder / "scripted", "baseline")
            drills.configure("A", cases)
            model = create_model(env, pilot)
            model.learn(2 * BLOCK)
            path = folder / "smoke.zip"
            save_checkpoint(model, path)
            reloaded = verify_model(path, pilot, 2 * BLOCK)
            assert torch.count_nonzero(reloaded.policy.action_net.delta.weight)
            evaluate_arm(env, pilot, cases, folder / "learned", "candidate", reloaded)
            return

        valid_cases = validation()
        reference = evaluate_arm(env, pilot, valid_cases, folder / "validation-pilot", "pilot")
        model = create_model(env, pilot)
        best = None
        for stage in range(args.stages):
            cases = training_cases(stage)
            drills.configure("A", cases)
            model.set_env(env, force_reset=True)
            name = f"stage-{stage + 1:02d}"
            output = folder / name
            output.mkdir()
            write_json(output / "schedule.json", [asdict(case) for case in cases])
            with (output / "steps.csv").open("x", newline="") as stream:
                model.learn(len(cases) * BLOCK, reset_num_timesteps=False,
                            callback=TrainingTrace(stream))
            trace = audit_trace(output / "steps.csv", "A")
            assert trace.seed.tolist() == [case.seed for case in cases for _ in range(BLOCK)]
            path = output / "model.zip"
            save_checkpoint(model, path)
            frozen = verify_model(path, pilot, model.num_timesteps)
            val = evaluate_arm(env, pilot, valid_cases, output / "validation", "candidate", frozen)
            key = score(val)
            print("Validation", name, model.num_timesteps, result_counts(val))
            if best is None or key > best[0]:
                best = key, path, model.num_timesteps
        model = verify_model(best[1], pilot, best[2])
        gap_cases = suite("test")
        # Report familiar routes/occlusion separately from the held-out drills.
        sets = {"drills": gap_cases, "familiar": familiar()}
        report = {}
        for label, cases in sets.items():
            report[label] = {}
            for arm in ("baseline", "pilot", "candidate", "no-history") if label == "drills" else (
                    "baseline", "pilot", "candidate"):
                out = folder / f"{label}-{arm}"
                rows = evaluate_arm(env, pilot, cases, out, arm, model)
                report[label][arm] = result_counts(rows)
                print(label, arm, report[label][arm])
                write_json(folder / "summary.json", report)
        selected = "candidate" if best[0] >= score(reference) else "pilot"
        write_json(folder / "selection.json", dict(selected=selected, candidate=str(best[1]),
                                                   candidate_steps=best[2], candidate_score=best[0],
                                                   pilot_score=score(reference)))
        if selected == "candidate":
            save_checkpoint(model, folder / "model.zip")
        assert fingerprint(BASELINE) == reference_sha
        print("Completed", folder, "selected", selected)


def live(folder, port, run_dir):
    from v3_live import Viewer

    selection = json.loads((run_dir / "selection.json").read_text())
    if selection["selected"] != "candidate":
        raise ValueError("This run did not select the extended response")
    pilot = load_branch(PILOT, "shaped")
    model = verify_model(run_dir / "model.zip", pilot, selection["candidate_steps"])
    model.policy.set_training_mode(False)
    baseline = load_policy(BASELINE)
    print("Live PPO+BC comparison", run_dir / "model.zip", model.num_timesteps, flush=True)
    with open_drills(folder, port, live=True) as drills:
        drills.unwrapped.reward_fn = ConflictReward()
        env = ResponseEnv(drills, baseline)
        viewer = Viewer(drills.unwrapped, {"B": model, "A": Arm("baseline", pilot)},
                        version="PPO+BC", model_labels={"A": "A  PPO+BC", "B": "B  + Vigilance"})
        keys = (("gap", 610203, True), ("blackout", 610204, True),
                ("run", 610202, True), ("gap", 610203, False), ("lead", 610200, True))
        indices = {(c.family, c.seed, c.hazard): i for i, c in enumerate(viewer.cases)}
        viewer.tour_indices = [indices[key] for key in keys]
        viewer.start_tour()
        viewer.run(env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=2120, type=int)
    parser.add_argument("--stages", default=1, type=int)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--live", type=Path, metavar="RUN_DIR")
    args = parser.parse_args()
    if args.stages < 1:
        parser.error("--stages must be positive")
    if not USE_NOVEL_REWARDS or (LAMBDA_EMOTIONAL, LAMBDA_FEAR) != (.10, .05):
        raise RuntimeError("Expected the shared emotion and fear terms")
    torch.set_num_threads(2)
    tag = "live" if args.live else "smoke" if args.smoke else "extension"
    folder = OUTPUT / f"bc-vigilance-{tag}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    folder.mkdir()
    print("Output", folder)
    if args.live:
        live(folder, args.port, args.live)
        return
    write_json(folder / "plan.json", dict(seed=SEED, stages=args.stages, ppo=PARAMS,
                                         baseline=str(BASELINE), pilot=str(PILOT),
                                         video=False, train_steps_per_stage=len(training_cases(0)) * BLOCK,
                                         reward="A3 + ConflictReward", heldout=[asdict(c) for c in suite("test")]))
    run(args, folder)


if __name__ == "__main__":
    main()
