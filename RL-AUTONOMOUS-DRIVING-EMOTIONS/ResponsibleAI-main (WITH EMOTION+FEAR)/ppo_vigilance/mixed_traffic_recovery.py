"""Replay pedestrian recovery with controlled following and opposing CARLA traffic."""
import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
from unittest.mock import patch

import carla
import torch

from bc_vigilance import PILOT, verify_model
from carla_env.carla_route_env import sensor_transforms
from carla_env.scenarios import Scenario, raised
from crossing_recovery import RecoveryDrills, RecoveryEnv, RecoveryScenarios, audit_recovery, challenge_cases
from eval_vigilance import load_branch
from ppo_baseline import BASELINE, load_policy
from run import OUTPUT
from v3_audit import fingerprint
from v3_env import Drills, open_drills
from v3_score import evaluate, write_json
from v5_response import ConflictReward


class CrossingTraffic(RecoveryScenarios):
    """Keep the pedestrian scripts and populate the two traffic roles."""

    def _spawn_traffic(self):
        car = self.env
        start = car.route[0]
        forward = start.transform.get_forward_vector()
        right = start.transform.get_right_vector()
        origin = start.transform.location
        previous = [wp for wp in start.previous(12)
                    if (wp.transform.location - origin).dot(forward) < -7
                    and abs((wp.transform.location - origin).dot(right)) < 4
                    and wp.transform.get_forward_vector().dot(forward) > .65]
        if not previous:
            raise RuntimeError("No connected approach spawn point behind the ego vehicle")
        car.manager.set_random_device_seed(self.seed)
        self.contacts = set()
        self.follower = self.spawn_driven(previous[0], "225,101,52", 25., "follower")
        car.manager.set_path(self.follower, [wp.transform.location for wp in car.route[::4]])
        site_m = self.crossings[0].position_m
        candidates = []
        for i, wp in enumerate(car.route):
            if wp.is_junction or car.path.distance[i] - site_m < 24:
                continue
            other = wp.get_left_lane()
            if other is None or other.lane_type != carla.LaneType.Driving:
                continue
            forward = wp.transform.get_forward_vector()
            if forward.dot(other.transform.get_forward_vector()) < -.85 and not other.is_junction:
                candidates.append((abs(car.path.distance[i] - site_m - 46), other))
        if not candidates:
            raise RuntimeError("No opposing driving lane near the crossing")
        opposite = min(candidates, key=lambda row: row[0])[1]
        self.oncoming = self.spawn_driven(opposite, "71,131,223", 19., "oncoming")
        print("Moving traffic spawned behind and opposite the ego vehicle", flush=True)

    def spawn_driven(self, waypoint, color, speed_kmh, role):
        car = self.env
        library = self.world.get_blueprint_library()
        blueprint = library.find("vehicle.audi.a2")
        blueprint.set_attribute("color", color)
        vehicle = self.world.spawn_actor(blueprint, raised(waypoint))
        self.actors.append(vehicle)
        vehicle.set_autopilot(True, car.manager.get_port())
        self.autopilot_vehicles.append(vehicle)
        manager = car.manager
        manager.auto_lane_change(vehicle, False)
        manager.set_desired_speed(vehicle, speed_kmh)
        manager.distance_to_leading_vehicle(vehicle, 3.)
        sensor = self.world.spawn_actor(library.find("sensor.other.collision"), carla.Transform(),
                                        attach_to=vehicle)
        car.sensors.append(sensor)
        sensor.listen(lambda event: self.contacts.add((role, event.other_actor.type_id)))
        return vehicle

    def advance(self):
        if self.env.drill.family in ("pause", "follow"):
            super().advance()
        else:
            Scenario.advance(self)


def rear_gap_m(longitudinal_m, lateral_m, ego_half_m, follower_half_m):
    """Measure a rear bumper gap only when the follower is behind the ego lane."""
    if longitudinal_m >= 0 or abs(lateral_m) > 2.2:
        return None
    return max(0., -longitudinal_m - ego_half_m - follower_half_m)


class MixedDrills(RecoveryDrills):
    def reset(self, **kwargs):
        self.following_observed = False
        self.rear_min = self.oncoming_min = None
        self.rear_moving = self.oncoming_moving = 0
        self.rear_queued = 0
        # The scenario sends only the same filtered traffic observations as the
        # original environment. The extra rear/head-on metrics are evaluator-only.
        with patch("v3_env.Scenario", CrossingTraffic):
            return Drills.reset(self, **kwargs)

    def step(self, action):
        obs, reward, done, trunc, info = super().step(action)
        car = self.env
        follower, oncoming = car.scenario.follower, car.scenario.oncoming
        pose = car.ego.get_transform()
        delta = follower.get_location() - pose.location
        gap_m = rear_gap_m(delta.dot(pose.get_forward_vector()), delta.dot(pose.get_right_vector()),
                          car.ego.bounding_box.extent.x, follower.bounding_box.extent.x)
        rear_speed = follower.get_velocity().length()
        oncoming_speed = oncoming.get_velocity().length()
        if gap_m is not None:
            self.rear_min = gap_m if self.rear_min is None else min(self.rear_min, gap_m)
            self.rear_queued += int(car.speed_mps < .2 and rear_speed < .2 and gap_m < 15.)
        oncoming_distance = oncoming.get_location().distance(pose.location)
        self.oncoming_min = (oncoming_distance if self.oncoming_min is None
                             else min(self.oncoming_min, oncoming_distance))
        self.rear_moving += int(rear_speed > .5)
        self.oncoming_moving += int(oncoming_speed > .5)
        info.update(rear_gap_m=gap_m, rear_speed_mps=rear_speed, oncoming_speed_mps=oncoming_speed,
                    oncoming_distance_m=oncoming_distance,
                    traffic_contacts=sorted(car.scenario.contacts),
                    background_vehicles=len(car.scenario.autopilot_vehicles))
        return obs, reward, done, trunc, info

    def result(self, info):
        row = super().result(info)
        return dict(row, rear_min_gap_m=self.rear_min, rear_queued_ticks=self.rear_queued,
                    oncoming_min_distance_m=self.oncoming_min,
                    rear_motion_ticks=self.rear_moving, oncoming_motion_ticks=self.oncoming_moving,
                    background_vehicles=info["background_vehicles"],
                    traffic_contacts=info["traffic_contacts"])


def cases():
    keys = ((620112, True), (620112, False), (620200, True))
    return [next(c for c in challenge_cases() if (c.seed, c.hazard) == key) for key in keys]


def run_live(root, port, model):
    from v3_live import Viewer

    wide = carla.Transform(carla.Location(x=-15, z=6), carla.Rotation(pitch=-21))
    with patch.dict(sensor_transforms, spectator=wide), (
            open_drills(root, port, live=True, wrapper=MixedDrills, with_traffic=True)) as drills:
        drills.unwrapped.reward_fn = ConflictReward()
        env = RecoveryEnv(drills, load_policy(BASELINE))
        viewer = Viewer(drills.unwrapped, {"B": model, "A": model}, version="Traffic",
                        model_labels={"A": "A   Policy only", "B": "B   Recovery check"},
                        tour_indices=list(range(len(cases()))))
        viewer.cases = cases()
        viewer.start_tour()
        viewer.run(env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Selected PPO+BC vigilance checkpoint folder")
    parser.add_argument("--port", type=int, default=2120)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    selection = json.loads((args.run / "selection.json").read_text())
    path = args.run / "model.zip"
    model = verify_model(path, load_branch(PILOT, "shaped"), selection["candidate_steps"])
    model.policy.set_training_mode(False)
    mode = "live" if args.live else "evaluation"
    root = OUTPUT / f"bc-mixed-traffic-{mode}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    root.mkdir()
    print("Output", root, flush=True)
    if args.live:
        run_live(root, args.port, model)
        return
    write_json(root / "plan.json", dict(model=str(path.resolve()), sha256=fingerprint(path),
                                       traffic=["following", "oncoming"], video=False,
                                       cases=[asdict(case) for case in cases()]))
    with open_drills(root, args.port, wrapper=MixedDrills, with_traffic=True) as drills:
        drills.unwrapped.reward_fn = ConflictReward()
        env = RecoveryEnv(drills, load_policy(BASELINE))
        report = {}
        for enabled in (False, True):
            arm = "supervised" if enabled else "policy"
            env.enabled = enabled
            drills.configure("A")
            evaluate(model, env, cases(), root / arm)
            rows = audit_recovery(root / arm, enabled)
            for row in rows:
                if (row["background_vehicles"] != 2 or row["rear_min_gap_m"] is None
                        or row["oncoming_min_distance_m"] > 15
                        or min(row["rear_motion_ticks"], row["oncoming_motion_ticks"]) < 15):
                    raise RuntimeError(f"Two moving vehicles were not verified in {row['name']}")
            report[arm] = rows
        write_json(root / "comparison.json", report)
    print("Completed", root)


if __name__ == "__main__":
    main()
