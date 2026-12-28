"""Evaluate persistent memory inside the existing frozen vigilance stack."""
import argparse
import csv
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from bc_anticipation import AnticipationDrills, AnticipationReward, Driver
from bc_dynamic_speed import DynamicCar, DynamicEnv
from carla_env.history import History
from config import FPS
from memory_adapter import SAVED_COLUMNS, load_columns
from ppo_baseline import BASELINE, load_policy
from v3_audit import fingerprint
from v3_cases import Case
from v3_env import open_drills
from v3_score import evaluate, write_json


CHECKPOINT = (Path(__file__).resolve().parent /
              "runs/bc-anticipation-fit-20261221-104712-573235/response.zip")


@dataclass(frozen=True)
class MemoryCase(Case):
    @property
    def mode(self):
        return "occluded" if self.hazard else "parked"

    @property
    def limit(self):
        return 300 * FPS


def trials():
    cases = (
        MemoryCase("hidden", 85210, (37, 24), True, 1, site_m=76.162,
                   trigger_m=8.4, speed_mps=4.1),
        MemoryCase("hidden", 85211, (28, 83), True, 1, site_m=52.859,
                   trigger_m=7.6, speed_mps=4.8),
        MemoryCase("hidden", 85212, (11, 34), True, 1, site_m=74.258,
                   trigger_m=8., speed_mps=5.3),
    )
    by_kind = [cases,
               tuple(replace(c, family="van-only", hazard=False) for c in cases),
               tuple(replace(c, family="dropout", gap_ticks=15) for c in cases)]
    return (
        [replace(c, family="record", trigger_m=12., speed_mps=4.1) for c in cases],
        [c for kind in by_kind for c in kind],
    )


class MemoryCar(DynamicCar):
    def reset(self, **kwargs):
        # Pass the pinned fixture to Scenario and use its existing tracking
        # gap simulator on occluded drives. This is outside policy input.
        self.trial = self.drill
        return super().reset(**kwargs)


class MemoryDrills(AnticipationDrills):
    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        self.site = self.unwrapped.scenario.study_site_m
        self.target = self.site + 6.
        return result


class MemoryEnv(DynamicEnv):
    def __init__(self, env, baseline, memory_actor, store, record=False):
        super().__init__(env, baseline)
        self.memory_actor = memory_actor
        self.store = store
        self.record = record

    def reset(self, **kwargs):
        self.events = None
        self.decision_memory = 0.
        return super().reset(**kwargs)

    @torch.inference_mode()
    def encode(self, obs):
        encoded = super().encode(obs)
        car = self.unwrapped
        if self.store is None:
            return encoded
        if self.events is None:
            self.events = History(car.args.town, car.route, car.path.distance,
                                  store_path=self.store(self.fixed))
        self.events.observe(car.traffic, car.progress_m)
        self.decision_memory = self.events.memory_input(car.traffic, car.progress_m)
        if self.decision_memory:
            traffic = obs["traffic"].copy()
            traffic[-1] = self.decision_memory
            tensor, _ = self.memory_actor.obs_to_tensor(dict(obs, traffic=traffic))
            encoded[:3] = self.memory_actor.get_distribution(tensor).distribution.logits[0].cpu().numpy()
        return encoded

    def step(self, action):
        car = self.unwrapped
        memory, progress, traffic = self.decision_memory, car.progress_m, car.traffic
        obs, reward, done, truncated, info = super().step(action)
        if self.events is not None and self.record:
            self.events.record_action(traffic, int(info["recovery_action"]), info["brake"])
            if done or truncated:
                self.events.finish(car.progress_m, outcome=info["outcome"],
                                   collision_id=car.collision_id)
        info.update(decision_memory=memory, decision_progress_m=progress)
        return obs, reward, done, truncated, info


def run_arm(root, port, model, base, memory_actor, cases, arm, store=None, *, record=False):
    folder = root / arm
    folder.mkdir()
    with open_drills(folder, port, wrapper=MemoryDrills, car_type=MemoryCar) as drills:
        car = drills.unwrapped
        car.reward_fn = AnticipationReward()
        car.args.confirm_ticks = 1 if record else 6
        env = MemoryEnv(drills, base, memory_actor, store, record)
        env.configure("B")
        rows = evaluate(None, env, cases, folder / "episodes", driver=Driver(model, True))
    return rows


def trace_path(root, arm, case):
    return root / arm / "episodes" / f"{case.name}-{case.seed}.csv"


def read_trace(root, arm, case):
    with trace_path(root, arm, case).open() as stream:
        return list(csv.DictReader(stream))


def parity_check(reference, empty):
    exact = ("step", "policy_action", "recovery_action", "recovery_phase", "control_reason", "outcome")
    if len(reference) != len(empty):
        raise ValueError(f"Empty-store replay length changed: {len(reference)} vs {len(empty)}")
    for old, new in zip(reference, empty):
        if any(old[key] != new[key] for key in exact) or float(new["decision_memory"]):
            raise ValueError(f"Empty store changed the decision at step {old['step']}")
        for field in ("target_kmh", "command_throttle", "command_brake"):
            if not np.isclose(float(old[field]), float(new[field]), rtol=0, atol=1e-4):
                raise ValueError(f"Empty store changed {field} at step {old['step']}")
    return len(reference)


def score(root, arm, cases, episodes):
    rows = []
    for case, episode in zip(cases, episodes, strict=True):
        trace = read_trace(root, arm, case)
        site = episode["site_m"]
        first_brake = next((row for row in trace if (
            0 <= site - float(row["decision_progress_m"]) <= 40
            and float(row["decision_speed_mps"]) * 3.6 > 2
            and float(row["command_brake"]) >= .05)), None)
        if abs(site - case.site_m) > .6:
            raise ValueError(f"{case.seed} {case.name}: crossing placement shifted to {site}")
        if any(float(row["decision_memory"]) and int(row["decision_pedestrian_id"]) for row in trace):
            raise ValueError("Memory did not yield to the live pedestrian conflict")
        rows.append(dict(episode, arm=arm, seconds=episode["steps"] / FPS,
                         max_memory=max(float(row["decision_memory"]) for row in trace),
                         brake_distance_m=(site - float(first_brake["decision_progress_m"])
                                           if first_brake else None),
                         brake_tick=int(first_brake["step"]) if first_brake else None,
                         first_memory_tick=next((int(r["step"]) for r in trace
                                                 if float(r["decision_memory"])), None)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--phase", required=True, choices=("plan", "parity", "record", "compare"))
    parser.add_argument("--port", type=int, default=2160)
    args = parser.parse_args()
    root = args.output_dir.resolve()
    recording, cases = trials()
    plan = dict(recording=[asdict(c) for c in recording], comparison=[asdict(c) for c in cases],
                max_steps=300 * FPS, comparison_confirm_ticks=6, recording_confirm_ticks=1,
                video=False, baseline_sha256=fingerprint(BASELINE),
                response_sha256=fingerprint(CHECKPOINT), columns_sha256=fingerprint(SAVED_COLUMNS))
    if args.phase == "plan":
        root.mkdir(parents=True)
        write_json(root / "plan.json", plan)
        print(root)
        return
    import json
    if json.loads((root / "plan.json").read_text()) != json.loads(json.dumps(plan)):
        raise ValueError("The fixed cases or checkpoint fingerprints changed")
    torch.set_num_threads(2)
    response = PPO.load(CHECKPOINT, device="cpu")
    response.policy.set_training_mode(False)
    baseline, memory_model = load_policy(BASELINE), load_policy(BASELINE)
    load_columns(memory_model)
    memory_model.policy.set_training_mode(False)
    common = (root, args.port, response, baseline, memory_model.policy)

    if args.phase == "parity":
        empty_path = root / "empty.json"
        write_json(empty_path, dict(version=1, segments=[], encounters=[]))
        run_arm(*common, cases[:1], "parity-vigilance")
        run_arm(*common, cases[:1], "parity-empty", lambda _: empty_path)
        steps = parity_check(read_trace(root, "parity-vigilance", cases[0]),
                             read_trace(root, "parity-empty", cases[0]))
        write_json(root / "parity.json", dict(seed=cases[0].seed, matched_ticks=steps))
        print(f"Empty-store parity passed for {steps} ticks")
        return

    if not (root / "parity.json").is_file():
        raise ValueError("Verify empty-store parity first")

    def store(case):
        return root / "stores" / f"{case.seed}.json"

    if args.phase == "record":
        if any(store(c).exists() for c in recording):
            raise FileExistsError("Use a fresh run directory to record again")
        rows = run_arm(*common, recording, "record", store, record=True)
        write_json(root / "recordings.json", score(root, "record", recording, rows))
        return

    if any(not store(c).is_file() for c in recording):
        raise ValueError("At least one recording did not produce a memory store")
    before = [fingerprint(store(c)) for c in recording]
    rows = []
    for arm, source in (("vigilance", None), ("combined", store)):
        episodes = run_arm(*common, cases, arm, source)
        rows.extend(score(root, arm, cases, episodes))
        write_json(root / "results.json", rows)
    if [fingerprint(store(c)) for c in recording] != before:
        raise ValueError("A comparison modified the recorded memory")


if __name__ == "__main__":
    main()
