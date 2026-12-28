"""Evaluate the optional earlier recovery STOP margin on fixed Town02 cases."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
from unittest.mock import patch

from stable_baselines3 import PPO
import torch

from bc_anticipation import AnticipationDrills, AnticipationReward, Driver
from bc_dynamic_speed import DynamicCar
from bc_persistent_memory import (
    BASELINE, CHECKPOINT, SAVED_COLUMNS, MemoryCar, MemoryDrills, MemoryEnv,
    fingerprint, load_columns, load_policy, trials,
)
from config import FPS
from crossing_recovery import CLEAR_TICKS, challenge_cases
from diagnose_85211 import prior_retry_transport
from v3_env import open_drills
from v3_score import evaluate, write_json


EARLIER_STOP_MARGIN_M = 1.5


class StopCheckEnv(MemoryEnv):
    def step(self, action):
        before = {actor: pending.clear_ticks for actor, pending in self.recovery.pending.items()}
        confirmed = self.recovery.confirmed
        obs, reward, done, timeout, info = super().step(action)
        evidence = []
        if self.recovery.confirmed > confirmed:
            for track in self.unwrapped.path.walker_tracks:
                if track.actor_id in before and track.actor_id not in self.recovery.pending:
                    evidence.append(dict(asdict(track),
                                         consecutive_frames=before[track.actor_id] + 1))
        streak = max((pending.clear_ticks for pending in self.recovery.pending.values()), default=0)
        info.update(extra_stop_distance_m=self.recovery.extra_stop_distance_m,
                    confirmed_clearances=self.recovery.confirmed,
                    current_clearance_streak=streak,
                    release_evidence=json.dumps(evidence, separators=(",", ":")))
        return obs, reward, done, timeout, info


def read_trace(folder, case):
    with (folder / "episodes" / f"{case.name}-{case.seed}.csv").open() as stream:
        return list(csv.DictReader(stream))


def stationary(row):
    return float(row["speed_mps"]) <= .10


def score(case, episode, trace, reference):
    stopped = [r for r in trace if stationary(r)
               and r["next_recovery_phase"] in ("track_lost", "checking_clearance")]
    previous = [r for r in reference if stationary(r)
                and r["next_recovery_phase"] in ("track_lost", "checking_clearance")]
    stop = stopped[-1] if stopped else None
    distance = float(stop["site_m"]) - float(stop["progress_m"]) if stop else None
    old_distance = float(previous[-1]["site_m"]) - float(previous[-1]["progress_m"]) if previous else None
    releases = [dict(tick=int(r["step"]), tracks=json.loads(r["release_evidence"])) for r in trace
                if r["release_evidence"] != "[]"]
    assert len(releases) == episode["confirmed_clear"]
    assert all(track["consecutive_frames"] == CLEAR_TICKS and not track["conflicts"]
               for release in releases for track in release["tracks"])
    if releases:
        assert releases[0]["tick"] == episode["first_release_step"]
    blackout_hold = None
    if case.family == "blackout":
        masked = [r for r in trace if r["camera_lost"] == "True"]
        first_hold = next((i for i, r in enumerate(masked) if stationary(r)), None)
        if first_hold is not None:
            hold = masked[first_hold:]
            blackout_hold = dict(mask_start_tick=int(masked[0]["step"]),
                                 start_tick=int(hold[0]["step"]), end_tick=int(hold[-1]["step"]),
                                 stop_command_throughout_mask=all(
                                     float(r["target_kmh"]) == 0 and float(r["command_throttle"]) == 0
                                     for r in masked),
                                 held_to_end=(int(hold[-1]["step"]) == int(trace[-1]["step"])
                                              and all(stationary(r) and float(r["target_kmh"]) == 0
                                                      and float(r["command_throttle"]) == 0
                                                      for r in hold)))
    first_mask = next(i for i, r in enumerate(reference) if r["track_missing"] == "True")
    decision_fields = ("policy_action", "recovery_action", "recovery_cap", "target_kmh",
                       "command_throttle", "command_brake")
    before_mask_differences = [dict(step=b["step"], fields=[k for k in decision_fields if a[k] != b[k]])
                               for a, b in zip(reference[:first_mask], trace[:first_mask])
                               if any(a[k] != b[k] for k in decision_fields)]
    return dict(episode, duration_s=episode["steps"] / FPS, actual_stop_distance_m=distance,
                archived_stop_distance_m=old_distance, stop_tick=int(stop["step"]) if stop else None,
                extra_actual_stop_distance_m=(distance - old_distance
                                              if distance is not None and old_distance is not None else None),
                releases=releases, blackout_hold=blackout_hold,
                longest_clearance_streak=max([int(r["current_clearance_streak"]) for r in trace]
                                             + [CLEAR_TICKS for _ in releases]),
                before_dropout_differences=before_mask_differences)


def run_cases(root, port, cases, model, base, actor, lookup, margin):
    blackout = cases[0].family == "blackout"
    folder = root / ("blackout" if blackout else "dropouts")
    folder.mkdir()
    wrapper, car_type = (AnticipationDrills, DynamicCar) if blackout else (MemoryDrills, MemoryCar)
    with open_drills(folder, port, wrapper=wrapper, car_type=car_type) as drills:
        drills.unwrapped.reward_fn = AnticipationReward()
        drills.unwrapped.args.confirm_ticks = 6
        env = StopCheckEnv(drills, base, actor, None if blackout else lookup)
        env.configure("B")
        env.recovery.extra_stop_distance_m = margin
        rows = evaluate(None, env, cases, folder / "episodes", driver=Driver(model, True))
    return folder, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--blackout-trace", type=Path, required=True)
    parser.add_argument("--port", type=int, default=2240)
    parser.add_argument("--earlier-stop", action="store_true",
                        help=f"Add {EARLIER_STOP_MARGIN_M:g} m to the unresolved-crossing STOP threshold")
    args = parser.parse_args()
    root, source = args.output_dir.resolve(), args.source_run.resolve()
    root.mkdir(parents=True, exist_ok=False)
    margin = EARLIER_STOP_MARGIN_M if args.earlier_stop else 0.
    manifest = json.loads((source / "plan.json").read_text())
    for key, path in (("baseline", BASELINE), ("response", CHECKPOINT), ("columns", SAVED_COLUMNS)):
        if fingerprint(path) != manifest[f"{key}_sha256"]:
            raise ValueError(f"Unexpected {key} fingerprint")
    dropouts = [case for case in trials()[1] if case.family == "dropout"]
    blackout, = [case for case in challenge_cases() if case.seed == 620200]
    assert blackout.gap_ticks == 500
    if [json.loads(json.dumps(asdict(case))) for case in dropouts] != [
            case for case in manifest["comparison"] if case["family"] == "dropout"]:
        raise ValueError("Archived dropout cases changed")
    write_json(root / "plan.json", dict(extra_stop_distance_m=margin, default_extra_stop_distance_m=0.,
                                      model_sha256=fingerprint(CHECKPOINT),
                                      baseline_sha256=fingerprint(BASELINE), columns_sha256=fingerprint(SAVED_COLUMNS),
                                      video=False, cases=[asdict(case) for case in (*dropouts, blackout)]))

    def lookup(case):
        return source / "stores" / f"{case.seed}.json"

    memory = [fingerprint(lookup(case)) for case in dropouts]
    torch.set_num_threads(2)
    model = PPO.load(CHECKPOINT, device="cpu")
    model.policy.set_training_mode(False)
    base, actor = load_policy(BASELINE), load_policy(BASELINE)
    load_columns(actor)
    actor.policy.set_training_mode(False)
    result = []
    with patch("v3_env.simulator", prior_retry_transport):
        for port, cases in ((args.port, dropouts), (args.port + 10, [blackout])):
            folder, episodes = run_cases(root, port, cases, model, base, actor.policy, lookup, margin)
            for case, episode in zip(cases, episodes, strict=True):
                reference = (args.blackout_trace if case.family == "blackout" else
                             source / "combined-retry/episodes" / f"{case.name}-{case.seed}.csv")
                with reference.open() as stream:
                    prior = list(csv.DictReader(stream))
                result.append(score(case, episode, read_trace(folder, case), prior))
            write_json(root / "results.json", result)
    if [fingerprint(lookup(case)) for case in dropouts] != memory:
        raise ValueError("The redrives modified the recorded memory")


if __name__ == "__main__":
    main()
