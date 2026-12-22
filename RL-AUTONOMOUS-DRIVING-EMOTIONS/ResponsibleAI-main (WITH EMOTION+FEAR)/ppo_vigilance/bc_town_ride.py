"""Timed CARLA drive of the frozen PPO+BC stack on a city circuit."""
import argparse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from stable_baselines3 import PPO

from bc_anticipation import AnticipationDrills, AnticipationReward, Driver
from bc_dynamic_speed import DynamicCar, DynamicEnv
from carla_env import carla_route_env
from carla_env.driving import Encounters
from carla_env.navigation.global_route_planner import GlobalRoutePlanner
from carla_env.navigation.global_route_planner_dao import GlobalRoutePlannerDAO
from carla_env.navigation.local_planner import RoadOption
from carla_env.simulator import simulator
from carla_env.state_commons import Route, xy
from config import FPS
from ppo_baseline import BASELINE, load_policy
from run import OUTPUT
from run_common import Trace, parser
from v3_audit import fingerprint
from v3_cases import Case
from v3_score import write_json

TOWN_ROUTES = {
    "Town02": ((95, 37, 33), 73002, 10),
    "Town03": ((19, 139, 147), 73003, 6),
}


@dataclass(frozen=True)
class RideCase(Case):
    seconds: int = 600

    @property
    def limit(self):
        return self.seconds * FPS

    @property
    def mode(self):
        return "crossing"


class LapEncounters(Encounters):
    """Count a later visit to the same signal as a separate crossing."""

    def __init__(self):
        super().__init__()
        self.previous_signal = None

    def crossed_red(self, previous, advanced_m):
        if previous.light_id != self.previous_signal:
            self.crossed.clear()
            self.previous_signal = previous.light_id
        return super().crossed_red(previous, advanced_m)


def circuit(world_map, anchors, duration_s):
    spawns = world_map.get_spawn_points()
    planner = GlobalRoutePlanner(GlobalRoutePlannerDAO(world_map, 1.))
    planner.setup()
    graph = planner._graph
    changes = (RoadOption.CHANGELANELEFT, RoadOption.CHANGELANERIGHT)
    graph.remove_edges_from([(a, b) for a, b, attrs in graph.edges(data=True) if attrs["type"] in changes])
    waypoint_list = []
    for origin, destination in zip(anchors, anchors[1:] + anchors[:1]):
        for wp, _ in planner.trace_route(spawns[origin].location, spawns[destination].location):
            if not waypoint_list or wp.transform.location.distance(waypoint_list[-1].transform.location) > .08:
                waypoint_list.append(wp)
    if waypoint_list[-1].transform.location.distance(waypoint_list[0].transform.location) < .08:
        waypoint_list.pop()
    positions = np.array([[w.transform.location.x, w.transform.location.y, w.transform.location.z]
                          for w in waypoint_list])
    delta = np.roll(positions, -1, axis=0) - positions
    spacing = np.linalg.norm(delta, axis=1)
    headings = delta[:, :2] / np.linalg.norm(delta[:, :2], axis=1)[:, None]
    if spacing.max() > 2.5 or (headings * np.roll(headings, -1, axis=0)).sum(1).min() < .65:
        raise RuntimeError("Circuit contains a disconnected or abrupt waypoint join")
    length_m = float(spacing.sum())
    required_m = 25 / 3.6 * duration_s + 100
    laps = max(1, int(np.ceil(required_m / length_m)))
    return waypoint_list * laps + waypoint_list[:1], length_m, laps


def route_lights(world, route):
    """Include each stop-line occurrence on the circuit, including later laps."""
    lights = []
    heights = np.array([w.transform.location.z for w in route.waypoints])
    for actor in world.get_actors().filter("traffic.traffic_light*"):
        for waypoint in actor.get_stop_waypoints():
            stop = waypoint.transform
            offset = xy(stop.location) - route.points[:-1]
            along = np.clip((offset * route.unit).sum(axis=1), 0, route.lengths)
            residual = np.linalg.norm(offset - route.unit * along[:, None], axis=1)
            heading = route.unit @ xy(stop.get_forward_vector())
            near = np.flatnonzero((residual < 1.6) & (heading > .7)
                                  & (np.abs(heights[:-1] - stop.location.z) < 2.))
            for group in np.split(near, np.flatnonzero(np.diff(near) > 1) + 1):
                if group.size:
                    i = group[np.argmin(residual[group])]
                    lights.append((float(route.distance[i] + along[i]), actor))
    return lights


class RideCar(DynamicCar):
    def reset(self, **kwargs):
        with patch.object(carla_route_env, "Encounters", LapEncounters):
            return super().reset(**kwargs)


class RideEnv(DynamicEnv):
    def __init__(self, drills, baseline, folder):
        super().__init__(drills, baseline)
        self.folder = folder
        self.stream = self.last = None
        self.visit = 0

    def reset(self, **kwargs):
        self.finish()
        obs, info = super().reset(**kwargs)
        self.visit += 1
        self.stream = (self.folder / f"ride-{self.visit:02d}.csv").open("x", newline="")
        self.trace = Trace(self.stream)
        self.last = None
        self.max_speed_mps = 0.
        self.collision = ""
        self.reds = 0
        return obs, info

    def snapshot(self, status):
        car = self.unwrapped
        return dict(visit=self.visit, map=car.args.town, status=status, ticks=car.steps,
                    elapsed_sim_s=car.steps / FPS, target_sim_s=car.ride_duration_s,
                    progress_m=car.progress_m, route_length_m=float(car.path.distance[-1]),
                    speed_kmh=car.speed_mps * 3.6, max_speed_kmh=self.max_speed_mps * 3.6,
                    collision=self.collision, red_violations=self.reds,
                    background_vehicles=len(car.scenario.autopilot_vehicles),
                    pedestrians_spawned=len(car.scenario.crossings),
                    crossings_triggered=sum(c.trigger_tick is not None for c in car.scenario.crossings),
                    recovery_interventions=self.interventions, intermediate_targets=self.intermediate_count)

    def step(self, action):
        obs, reward, done, trunc, info = super().step(action)
        self.trace.write(info)
        self.last = info
        self.max_speed_mps = max(self.max_speed_mps, info["speed_mps"])
        self.reds += int(info["crossed_red"])
        self.collision = info["collision_type"]
        if done or trunc:
            self.finish(info["outcome"])
        elif info["step"] % (5 * FPS) == 0:
            self.stream.flush()
            write_json(self.folder / "progress.json", self.snapshot("driving"))
            if info["step"] % (60 * FPS) == 0:
                print(f"Ride {info['step'] / FPS:.0f} s, {info['progress_m']:.1f} m", flush=True)
        return obs, reward, done, trunc, info

    def ride_status(self, outcome):
        if outcome == "timeout" and self.unwrapped.steps >= self.env.case.limit:
            return "duration_reached"
        return outcome

    def finish(self, outcome="viewer_closed"):
        if self.stream is None:
            return
        self.stream.close()
        self.stream = None
        status = self.ride_status(outcome)
        row = self.snapshot(status)
        write_json(self.folder / f"ride-{self.visit:02d}-summary.json", row)
        write_json(self.folder / "progress.json", row)
        print("Ride result", row, flush=True)

    def result(self, info):
        row = super().result(info)
        if self.ride_status(info["outcome"]) == "duration_reached":
            row["display_status"] = "Ride time complete"
        return row


class RideDriver(Driver):
    def __init__(self, policy, env):
        super().__init__(policy, True)
        self.env = env

    def predict(self, obs, deterministic=True):
        return self(self.env, obs), None


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("--town", choices=TOWN_ROUTES, default="Town03")
    cli.add_argument("--seconds", type=int, default=600)
    cli.add_argument("--port", type=int, default=2130)
    cli.add_argument("--headless", action="store_true")
    opt = cli.parse_args()
    if opt.seconds <= 0:
        cli.error("--seconds must be positive")
    anchors, traffic_seed, crossings = TOWN_ROUTES[opt.town]
    torch.set_num_threads(2)
    model = PPO.load(opt.checkpoint, device="cpu")
    model.policy.set_training_mode(False)
    tag = "check" if opt.headless else "live"
    folder = OUTPUT / f"bc-{opt.town.lower()}-ride-{tag}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    folder.mkdir()
    print("Output", folder, flush=True)
    args = parser().parse_args([])
    args.town, args.port, args.output_dir = opt.town, opt.port, folder
    args.gui, args.video, args.roadside = not opt.headless, False, True
    args.route = anchors[:2]
    args.seed, args.schedule, args.with_traffic = traffic_seed, ["crossing"], True
    args.vehicles, args.crossings = 12, crossings
    ride = RideCase("route", traffic_seed, args.route, False, 1, full=True, seconds=opt.seconds)
    with simulator(args) as (client, world):
        waypoint_list, lap_m, laps = circuit(world.get_map(), anchors, opt.seconds)
        car = RideCar(client, world, args)
        try:
            car.route, car.path = waypoint_list, Route(waypoint_list)
            car.lights = route_lights(world, car.path)
            car.reward_fn = AnticipationReward()
            car.ride_duration_s = opt.seconds
            car.route_label = f"{opt.town}   City circuit"
            metadata = dict(map=opt.town, anchors=anchors, route_length_m=float(car.path.distance[-1]),
                            lap_m=lap_m, planned_laps=laps, target_sim_s=opt.seconds, seed=traffic_seed,
                            vehicles=args.vehicles, crossings=args.crossings, stop_line_occurrences=len(car.lights),
                            checkpoint=str(opt.checkpoint.resolve()), checkpoint_sha256=fingerprint(opt.checkpoint),
                            dynamic_speed=True, recovery=True, post_clear_ramp=True, video=False)
            write_json(folder / "plan.json", metadata)
            print("Route ready", metadata, flush=True)
            env = RideEnv(AnticipationDrills(car), load_policy(BASELINE), folder)
            driver = RideDriver(model, env)
            try:
                if opt.headless:
                    env.configure("B")
                    env.fixed = ride
                    obs, _ = env.reset(seed=traffic_seed)
                    while True:
                        obs, _, done, trunc, _ = env.step(driver(env, obs))
                        if done or trunc:
                            break
                else:
                    from v3_live import Viewer

                    viewer = Viewer(car, {"B": driver}, version="Town ride",
                                    model_labels={"B": "PPO+BC + Vigilance"}, tour_indices=(0,))
                    viewer.cases = [ride]
                    viewer.start_tour()
                    viewer.run(env)
            finally:
                env.finish()
        finally:
            car.close()


if __name__ == "__main__":
    main()
