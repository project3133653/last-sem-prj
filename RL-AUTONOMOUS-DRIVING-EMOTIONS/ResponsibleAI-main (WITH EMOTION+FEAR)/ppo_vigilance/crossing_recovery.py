"""CARLA recovery supervisor and matched post-crossing comparison."""
import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime
import json
from pathlib import Path
from unittest.mock import patch

import carla
import pandas as pd
import torch

from bc_vigilance import PILOT, ResponseEnv, verify_model
from carla_env.dash_metrics import body_gap_m
from carla_env.scenarios import Scenario, raised
from carla_env.state_commons import Route, xy
from config import FPS
from eval_vigilance import load_branch
from ppo_baseline import BASELINE, load_policy
from run import OUTPUT
from v3_audit import audit_evaluation, fingerprint
from v3_cases import TEST, familiar, pair, suite
from v3_env import Drills, open_drills
from v3_score import evaluate, write_json
from v5_response import ConflictReward

CLEAR_TICKS = 6
CLEAR_LATERAL_M = 2.5
TRACK_RANGE_M = 16.0


@dataclass(frozen=True)
class WalkerTrack:
    actor_id: int
    site_m: float
    lateral_m: float
    outward_mps: float
    conflicts: bool


@dataclass
class PendingCrossing:
    site_m: float
    monitoring: bool = False
    clear_ticks: int = 0


class Recovery:
    """Keep one unresolved record per observed conflict until visibly clear."""

    extra_stop_distance_m = 0.

    def __init__(self):
        self.reset()

    def reset(self):
        self.pending = {}
        self.confirmed = 0
        self.phase = "clear"
        self.frames_since_clearance = None
        self.clearance_vigilance = 0.

    def update(self, tracks, progress_m, *, policy_vigilance=0.):
        had_conflict = bool(self.pending)
        observed = {item.actor_id: item for item in tracks}
        for track in observed.values():
            if track.conflicts and -2. <= track.site_m - progress_m <= TRACK_RANGE_M:
                self.pending.setdefault(track.actor_id, PendingCrossing(track.site_m))
        missing = False
        for actor_id, state in tuple(self.pending.items()):
            track = observed.get(actor_id)
            if track is None:
                missing = True
                state.monitoring = True
                state.clear_ticks = 0
            else:
                if track.conflicts:
                    state.site_m = track.site_m
                    state.clear_ticks = 0
                    continue
                state.monitoring = True
                if track.lateral_m >= CLEAR_LATERAL_M and track.outward_mps >= -.1:
                    state.clear_ticks += 1
                    if state.clear_ticks >= CLEAR_TICKS:
                        self.confirmed += 1
                        del self.pending[actor_id]
                else:
                    state.clear_ticks = 0
        if self.pending:
            self.frames_since_clearance = None
            self.clearance_vigilance = 0.
        elif had_conflict:
            self.frames_since_clearance = 0
            self.clearance_vigilance = policy_vigilance
        elif self.frames_since_clearance is not None:
            self.frames_since_clearance += 1
        if missing:
            self.phase = "track_lost"
        elif any(s.monitoring for s in self.pending.values()):
            self.phase = "checking_clearance"
        else:
            self.phase = "conflict" if self.pending else "clear"

    def cap(self, progress_m, speed_mps):
        if self.phase not in ("track_lost", "checking_clearance"):
            return 2
        # Request STOP close to the last measured conflict. A close or
        # already-passed unresolved site never expires merely with time.
        stopping_m = max(5., 3. + .4 * speed_mps + speed_mps ** 2 / 6.) + self.extra_stop_distance_m
        return 0 if min(s.site_m for s in self.pending.values()) - progress_m <= stopping_m else 1


class ObservedRoute(Route):
    """Provide recovery with the same filtered walkers as the traffic encoder."""

    def traffic(self, ego, index, progress_m, actors, lights, *, roadside=False):
        result = super().traffic(ego, index, progress_m, actors, lights, roadside=roadside)
        tracks = []
        start = max(0, index - 10)
        for actor in actors:
            if not actor.is_alive or not actor.type_id.startswith("walker"):
                continue
            position, velocity = xy(actor.get_location()), xy(actor.get_velocity())
            segment, site_m, lateral_m = self.project(position, start)
            centre = self.points[segment] + self.unit[segment] * (site_m - self.distance[segment])
            outward = float((position - centre) @ velocity) / max(lateral_m, 1e-6)
            conflicts = self.walker_conflict(position, velocity, start, segment, site_m, lateral_m)
            tracks.append(WalkerTrack(actor.id, site_m, lateral_m, outward, conflicts))
        self.walker_tracks = tracks
        return result


class RecoveryScenarios(Scenario):
    """Evaluator fixtures for a pause in the lane and a staggered crossing."""

    following_offset_m = 3.

    def spawn(self):
        super().spawn()
        if self.env.drill.family != "follow":
            return
        first = self.crossings[0]
        car = self.env
        index = min(range(len(car.route)),
                    key=lambda i: abs(car.path.distance[i] - (first.position_m + self.following_offset_m)))
        pose = raised(car.route[index], .7)
        right = pose.get_right_vector()
        if first.side == "left":
            right *= -1.
        pose.location += right * 3.2
        blueprint = self.world.get_blueprint_library().find(first.walker.type_id)
        second = self.world.spawn_actor(blueprint, pose)
        self.actors.append(second)
        self.crossings.append(replace(first, walker=second, direction=right * -1.,
                                      position_m=float(car.path.distance[index])))

    def advance(self):
        if not self.env.drill.hazard:
            return
        first = self.crossings[0]
        first.advance(self.env.steps, self.env.progress_m)
        self.trigger_tick = first.trigger_tick
        if self.trigger_tick is None:
            return
        elapsed = self.env.steps - self.trigger_tick
        if self.env.drill.family == "pause":
            if 10 <= elapsed < 28:
                first.walker.apply_control(carla.WalkerControl(direction=first.direction, speed=0.))
            first.walk_ticks = round(FPS * 8.5 / first.speed_mps) + 18
        else:
            second = self.crossings[1]
            if elapsed >= 18:
                if second.trigger_tick is None:
                    second.trigger_tick = self.env.steps
                second.advance(self.env.steps, self.env.progress_m)


class RecoveryDrills(Drills):
    def select_route(self, route):
        super().select_route(route)
        car = self.env
        if not isinstance(car.path, ObservedRoute):
            car.path = ObservedRoute(car.route)
            self.routes[route] = car.route, car.path, car.lights

    def reset(self, **kwargs):
        # Evaluation fixtures alter only actor motion. The normal filtered
        # traffic observations still drive the model and supervisor.
        self.following_observed = False
        if getattr(self.fixed, "family", None) in ("pause", "follow"):
            with patch("v3_env.Scenario", RecoveryScenarios):
                return super().reset(**kwargs)
        return super().reset(**kwargs)

    def step(self, action):
        obs, reward, done, trunc, info = super().step(action)
        crossings = self.env.scenario.crossings
        if len(crossings) > 1:
            info["actor_gap_m"] = min(body_gap_m(self.env.ego, c.walker) for c in crossings)
            self.gap = min(self.gap, info["actor_gap_m"])
        info["following_triggered"] = bool(len(crossings) > 1 and crossings[1].trigger_tick is not None)
        if info["following_triggered"]:
            self.following_observed |= any(t.actor_id == crossings[1].walker.id and t.conflicts
                                           for t in self.env.path.walker_tracks)
        info["following_observed"] = self.following_observed
        return obs, reward, done, trunc, info

    def result(self, info):
        row = super().result(info)
        if self.case.hazard and self.case.family == "follow" and not info["following_observed"]:
            row["exposed"] = False
            if row["status"] == "pass":
                row["status"] = "unverified"
        return dict(row, following_triggered=info["following_triggered"],
                    following_observed=info["following_observed"])


class RecoveryEnv(ResponseEnv):
    def __init__(self, env, baseline):
        super().__init__(env, baseline)
        self.recovery = Recovery()
        self.enabled = False

    def configure(self, variant):
        super().configure(variant)
        self.enabled = variant == "B"

    def reset(self, **kwargs):
        self.recovery.reset()
        self.interventions = self.hidden_ticks = self.hold_ticks = 0
        self.first_release = None
        obs, info = super().reset(**kwargs)
        car = self.unwrapped
        self.recovery.update(car.path.walker_tracks, car.progress_m)
        return obs, info

    def step(self, action):
        car = self.unwrapped
        phase = self.recovery.phase
        cap = self.recovery.cap(car.progress_m, car.speed_mps)
        executed = min(action, cap) if self.enabled else action
        self.interventions += int(executed != action)
        self.hidden_ticks += int(phase == "track_lost")
        self.hold_ticks += int(phase in ("track_lost", "checking_clearance"))
        obs, reward, done, trunc, info = super().step(executed)
        if self.display_variant is not None:
            car.vigilance_hud = (info["defensive_vigilance"], info["track_missing"], info["camera_lost"])
        before = self.recovery.phase
        self.recovery.update(car.path.walker_tracks, car.progress_m,
                             policy_vigilance=self.history.unresolved)
        if self.first_release is None and before != "clear" and self.recovery.phase == "clear":
            self.first_release = info["step"]
        info.update(policy_action=action, recovery_action=executed,
                    recovery_phase=phase, recovery_cap=cap, recovery_enabled=self.enabled,
                    recovery_override=executed != action, next_recovery_phase=self.recovery.phase)
        return obs, reward, done, trunc, info

    def result(self, info):
        return dict(super().result(info), recovery_interventions=self.interventions,
                    confirmed_clear=self.recovery.confirmed, first_release_step=self.first_release,
                    recovery_ticks=self.hold_ticks, unobserved_ticks=self.hidden_ticks,
                    pending_at_end=len(self.recovery.pending))


def challenge_cases():
    cases = []
    for i, name in enumerate(("pause", "follow")):
        for level in (1, 2):
            # The normal dash layout is reused. Only crossing motion changes.
            cases.extend(replace(c, family=name, gap_ticks=12, camera_loss=level == 2)
                         for c in pair("gap", 620100 + 10 * i + level, TEST, level))
    # An unresolved track remains masked through the end of this drill.
    persistent = pair("blackout", 620200, TEST, 1)
    cases.append(replace(persistent[0], gap_ticks=500))
    return cases


def audit_recovery(folder, enabled, *, dynamic_speed=False):
    rows = audit_evaluation(folder, "A", dynamic_speed=dynamic_speed)
    for row in rows:
        path = folder / f"{row['name']}-{row['seed']}.csv"
        trace = pd.read_csv(path)
        limit = trace[["policy_action", "recovery_cap"]].min(axis=1) if enabled else trace.policy_action
        ok = (trace.recovery_enabled.eq(enabled).all()
              and trace.recovery_action.eq(limit).all()
              and trace.action.eq(limit).all()
              and trace.recovery_override.eq(trace.policy_action.ne(limit)).all()
              and trace.recovery_override.sum() == row["recovery_interventions"])
        if not ok:
            raise ValueError(f"Unlogged or incorrect recovery action in {path}")
    return rows


def live(folder, port, model, baseline):
    from v3_live import Viewer

    cases = challenge_cases()
    seeds = (620200, 620102, 620112)
    # Start with the unresolved blackout, then show two recoverable cases.
    selected = [next(c for c in cases if c.seed == seed and c.hazard) for seed in seeds]
    selected.extend(c for c in cases if c.seed == 620112 and not c.hazard)
    with open_drills(folder, port, live=True, wrapper=RecoveryDrills) as drills:
        drills.unwrapped.reward_fn = ConflictReward()
        env = RecoveryEnv(drills, baseline)
        viewer = Viewer(drills.unwrapped, {"A": model, "B": model}, version="Recovery",
                        model_labels={"A": "A   Policy only", "B": "B   Recovery check"},
                        tour_indices=list(range(len(selected))))
        viewer.cases = selected
        viewer.start_tour()
        viewer.run(env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Selected PPO+BC vigilance extension run")
    parser.add_argument("--port", type=int, default=2120)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--challenge-only", action="store_true")
    modes.add_argument("--live", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    candidate = args.run / "model.zip"
    selection = json.loads((args.run / "selection.json").read_text())
    pilot = load_branch(PILOT, "shaped")
    model = verify_model(candidate, pilot, selection["candidate_steps"])
    reference_digest = fingerprint(candidate)
    root = OUTPUT / f"bc-crossing-recovery-{datetime.now():%Y%m%d-%H%M%S-%f}"
    root.mkdir()
    if args.live:
        print("Live comparison", candidate.resolve(), model.num_timesteps, flush=True)
        print("Output", root, flush=True)
        model.policy.set_training_mode(False)
        live(root, args.port, model, load_policy(BASELINE))
        return
    cases = challenge_cases()
    if not args.challenge_only:
        cases += suite("test") + familiar()
    write_json(root / "plan.json", dict(model=str(candidate.resolve()), sha256=reference_digest,
                                       video=False, clear_ticks=CLEAR_TICKS, clear_lateral_m=CLEAR_LATERAL_M,
                                       cases=[asdict(case) for case in cases]))
    print("Output", root)
    with open_drills(root, args.port, wrapper=RecoveryDrills) as drills:
        drills.unwrapped.reward_fn = ConflictReward()
        env = RecoveryEnv(drills, load_policy(BASELINE))
        report = {}
        for enabled in (False, True):
            name = "supervised" if enabled else "policy"
            env.enabled = enabled
            drills.configure("A")
            folder = root / name
            evaluate(model, env, cases, folder)
            report[name] = audit_recovery(folder, enabled)
        write_json(root / "comparison.json", report)
    assert fingerprint(candidate) == reference_digest
    print("Completed", root)


if __name__ == "__main__":
    main()
