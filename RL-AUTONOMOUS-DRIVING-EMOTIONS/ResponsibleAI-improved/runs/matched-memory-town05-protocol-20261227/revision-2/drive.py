"""Execute the approved Town05 fixtures with the unchanged frozen controller."""
import argparse
import csv
import json
import os
import random
import subprocess
import sys
import traceback
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import carla
import numpy as np
import torch

from bc_anticipation import AnticipationReward, Driver
from bc_earlier_stop import StopCheckEnv
from bc_persistent_memory import (
    BASELINE, CHECKPOINT, SAVED_COLUMNS, MemoryCar, MemoryDrills,
    fingerprint, load_columns, load_policy,
)
from carla_env import carla_route_env
from carla_env.history import History, segment
from carla_env.scenarios import Crossing, Scenario, raised
from carla_env.simulator import simulator
from config import ENCODER, FPS
from crossing_recovery import ObservedRoute
from run_common import parser

ROOT = Path(__file__).resolve().parent
PLAN = ROOT / "approved-protocol.json"
MASTER = ROOT / "drives.csv"
PROTECTED = (CHECKPOINT, BASELINE, SAVED_COLUMNS, ENCODER)


def dump(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def fingerprints():
    return {str(path): fingerprint(path) for path in PROTECTED}


def inputs():
    plan = json.loads(PLAN.read_text())
    assert sha256(MASTER.read_bytes()).hexdigest() == plan["schedule_sha256"]
    with MASTER.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 96 and [int(r["run"]) for r in rows] == list(range(1, 97))
    return plan, rows


class FixedActors(Scenario):
    def spawn(self):
        car = self.env
        row = car.fixture
        site = car.route[54]
        self.study_site_m = float(car.path.distance[54])
        library = self.world.get_blueprint_library()
        walker_pose = raised(site, .7)
        right = walker_pose.get_right_vector()
        walker_pose.location += right * 3.45
        if row["trigger_tick"]:
            walker = self.world.spawn_actor(library.find("walker.pedestrian.0001"), walker_pose)
            self.actors.append(walker)
        van_pose = raised(site, .45)
        van_pose.location += right * 2.72 - van_pose.get_forward_vector() * 4.15
        van = self.world.spawn_actor(library.find("vehicle.mercedes.sprinter"), van_pose)
        self.actors.append(van)
        self.parked.append(van)
        van.apply_control(carla.VehicleControl(hand_brake=True, brake=1.0))
        if row["trigger_tick"]:
            self.crossings.append(Crossing(
                walker, right * -1, self.study_site_m, speed_mps=4.1,
                walk_ticks=round(FPS * 8.5 / 4.1),
                fixed_trigger_tick=int(row["trigger_tick"]), van=van))


class FixedDrills(MemoryDrills):
    def select_route(self, route):
        car = self.env
        if not isinstance(car.path, ObservedRoute):
            car.path = ObservedRoute(car.route)
        self.history = History(car.args.town, car.route, car.path.distance, tau_s=1., alpha=.8)

    def reset(self, **kwargs):
        with patch("v3_env.Scenario", FixedActors):
            result = super().reset(**kwargs)
        self.target = self.site + 5.
        return result


def vec(value):
    return [float(value.x), float(value.y), float(value.z)]


def pose(actor):
    transform = actor.get_transform()
    return [*vec(transform.location), float(transform.rotation.yaw)]


def box(actor):
    bounds = actor.bounding_box
    return dict(center=vec(bounds.location), extent=vec(bounds.extent), yaw=bounds.rotation.yaw)


def telemetry(car, crossing):
    return dict(tick=car.steps, ego_pose=pose(car.ego), ego_progress_m=car.progress_m,
                ego_speed_mps=car.speed_mps, walker_pose=pose(crossing.walker) if crossing else None,
                walker_speed_mps=crossing.walker.get_velocity().length() if crossing else None,
                walker_pixels=car.visibility.get(crossing.walker.id, 0) if crossing else 0,
                visible_streak=car.confirm.streak.get(crossing.walker.id, 0) if crossing else 0,
                detected=bool(car.traffic.pedestrian_id))


def drive(client, world, row, plan, folder, state):
    torch.set_num_threads(2)
    seed = int(row["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    response = torch_model()
    baseline, memory = load_policy(BASELINE), load_policy(BASELINE)
    load_columns(memory)
    memory.policy.set_training_mode(False)
    road, lane = int(row["road"]), int(row["lane"])
    station = int(row["station_m"])
    route = [world.get_map().get_waypoint_xodr(road, lane, s)
             for s in range(int(row["start_station_m"]), station + 17)]
    if len(route) != 71 or any(
            w is None or w.road_id != road or w.lane_id != lane
            or abs(w.s - (station - 54 + i)) > plan["placement_tolerance_m"]
            for i, w in enumerate(route)):
        raise ValueError("The installed route does not match the fixed lane and stations.")
    intended = segment(row["town"], route[54])
    args = parser().parse_args([])
    args.town, args.route, args.schedule = row["town"], (0, 1), ["clear"]
    args.gui, args.video, args.roadside = False, False, True
    args.confirm_ticks = int(row["confirm_frames"])
    args.crossings, args.vary_crossings = 1, True
    with patch.object(carla_route_env, "compute_route_waypoints",
                      return_value=[(w, None) for w in route]):
        car = MemoryCar(client, world, args)
    car.fixture = row
    car.reward_fn = AnticipationReward()
    record = row["visit"] == "exposure"
    store_file = folder.parent / f"exposure-{row['site']}-{row['store']}.json"
    source = store_file if record else folder.parent / f"exposure-{row['site']}-on.json"
    store = (lambda _: source) if (record or row["store"] == "on") else None
    if row["site"].startswith("U"):
        assert not source.exists()
    env = StopCheckEnv(FixedDrills(car), baseline, memory.policy, store, record)
    env.configure("B")
    env.recovery.extra_stop_distance_m = plan["extra_stop_margin_m"]
    env.env.fixed = SimpleNamespace(
        mode="occluded" if row["trigger_tick"] else "parked",
        family="fixed", route=(0, 1), limit=plan["limit_ticks"], seed=seed,
        camera_loss=False, gap_ticks=0, ego_mps=0., name=row["site"], full=False)
    driver = Driver(response, True)
    try:
        obs, _ = env.reset()
        for sensor in car.sensors:
            if sensor.type_id.startswith("sensor.camera."):
                assert float(sensor.attributes["fov"]) == plan["camera_fov_deg"]
        assert env.enabled and car.dynamic_speed and car.video is None
        site_m = env.env.site
        crossings = car.scenario.crossings
        crossing = crossings[0] if crossings else None
        trigger = int(row["trigger_tick"]) if crossing else None
        assert (crossing is not None) == bool(row["trigger_tick"])
        assert (crossing is None or crossing.fixed_trigger_tick == trigger)
        state.update(start_M=env.decision_memory, intended_segment=list(intended), site_m=site_m,
                     stored_M_at_reset=env.events.memory.get(intended, 0.) if env.events else 0.,
                     collision=False, collision_type=None, min_gap_m=None, first_visible_tick=None,
                     first_confirmed_tick=None, first_detection_tick=None, first_nonzero_M_tick=None,
                     brake_tick=None, brake_onset_s=None, brake_upstream_m=None, brake_speed_mps=None,
                     passage_s=None, release_pose=None, actual_trigger_tick=None, motion_end_tick=None,
                     outcome="running", steps=0)
        dump(folder / "geometry.json", dict(route=car.path.points.tolist(),
                                           distance=car.path.distance.tolist(), site_m=site_m,
                                           ego_box=box(car.ego), walker_box=box(crossing.walker) if crossing else None,
                                           van_pose=pose(car.scenario.parked[0])))
        with (folder / "ticks.jsonl").open("x") as stream:
            while True:
                tick = car.steps
                row_at_tick = telemetry(car, crossing)
                pixels, detected = row_at_tick["walker_pixels"], row_at_tick["detected"]
                if pixels and state["first_visible_tick"] is None:
                    state["first_visible_tick"] = tick
                if crossing and row_at_tick["visible_streak"] >= args.confirm_ticks and state["first_confirmed_tick"] is None:
                    state["first_confirmed_tick"] = tick
                if detected and state["first_detection_tick"] is None:
                    state["first_detection_tick"] = tick
                if env.decision_memory and state["first_nonzero_M_tick"] is None:
                    state["first_nonzero_M_tick"] = tick
                    state["first_nonzero_M"] = env.decision_memory
                if crossing and tick == trigger:
                    state["release_pose"] = row_at_tick
                row_at_tick["M"] = env.decision_memory
                action = driver(env, obs)
                obs, _, done, truncated, info = env.step(action)
                if crossing:
                    gap = info["actor_gap_m"]
                    if gap is not None:
                        state["min_gap_m"] = gap if state["min_gap_m"] is None else min(gap, state["min_gap_m"])
                upstream = site_m - float(info["decision_progress_m"])
                if (state["brake_tick"] is None and 0 <= upstream <= 40
                        and info["decision_speed_mps"] * 3.6 > 2 and info["command_brake"] >= .05):
                    state.update(brake_tick=tick, brake_onset_s=tick / FPS, brake_upstream_m=upstream,
                                 brake_speed_mps=info["decision_speed_mps"])
                for name in ("policy_action", "recovery_action", "recovery_cap", "recovery_phase",
                             "command_throttle", "command_brake", "target_kmh", "steer"):
                    row_at_tick[name] = info[name]
                stream.write(json.dumps(row_at_tick, allow_nan=False) + "\n")
                state.update(steps=car.steps, outcome=info["outcome"],
                             collision=bool(car.collision_id), collision_type=car.collision_type,
                             actual_trigger_tick=crossing.trigger_tick if crossing else None)
                if done or truncated:
                    break
            if info["outcome"] in ("passed_site", "success"):
                state["passage_s"] = car.steps / FPS
            if crossing:
                final_tick = car.steps
                stream.write(json.dumps(telemetry(car, crossing), allow_nan=False) + "\n")
                state["motion_end_tick"] = final_tick
                if not state["collision"] and final_tick < trigger + crossing.walk_ticks:
                    car.ego_id = None
                    for sensor in car.sensors:
                        sensor.stop()
                        sensor.destroy()
                    car.sensors.clear()
                    car.ego.destroy()
                    car.ego = None
                    for tick in range(final_tick, trigger + crossing.walk_ticks):
                        car.steps = tick
                        car.scenario.advance()
                        world.tick()
                        stream.write(json.dumps(dict(tick=tick + 1, actor_only=True,
                                                     walker_pose=pose(crossing.walker),
                                                     walker_speed_mps=crossing.walker.get_velocity().length()))
                                     + "\n")
                    state["motion_end_tick"] = trigger + crossing.walk_ticks
                state["actual_trigger_tick"] = crossing.trigger_tick
        confirmed = state["first_detection_tick"]
        if confirmed is not None and state["brake_tick"] is not None:
            state["brake_relative_to_detection_s"] = (state["brake_tick"] - confirmed) / FPS
        if state["release_pose"]:
            state["actual_upstream_at_trigger_m"] = site_m - state["release_pose"]["ego_progress_m"]
        if record:
            data = json.loads(store_file.read_text()) if store_file.exists() else {}
            values = {tuple(item["segment"]): item["risk"] for item in data.get("segments", [])}
            state["recorded_M"] = values.get(intended, 0.)
            state["recorded_segments"] = [list(k) for k in values]
    finally:
        car.close()


def torch_model():
    from stable_baselines3 import PPO
    model = PPO.load(CHECKPOINT, device="cpu")
    model.policy.set_training_mode(False)
    return model


def worker(plan, row, output, port):
    folder = output / f"{int(row['run']):02d}"
    folder.mkdir()
    state = dict(row, invalid_reason=None)
    try:
        client = carla.Client("127.0.0.1", port)
        client.set_timeout(25.)
        world = client.get_world()
        assert world.get_map().name.split("/")[-1] == row["town"]
        drive(client, world, row, plan, folder, state)
    except Exception as exc:
        state["invalid_reason"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    dump(folder / "result.json", state)
    print(row["run"], row["site"], row["visit"], row["store"], state.get("outcome"),
          state.get("steps"), state.get("recorded_M"), state.get("invalid_reason"), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=28320)
    cli.add_argument("--run", type=int)
    cli.add_argument("--output", type=Path, required=True)
    options = cli.parse_args()
    plan, rows = inputs()
    output = options.output.resolve()
    if options.run:
        worker(plan, rows[options.run - 1], output, options.port)
        return
    output.mkdir()
    before = fingerprints()
    for tag, path in zip(("model_sha256", "baseline_sha256", "columns_sha256"), PROTECTED):
        assert before[str(path)] == plan["sha256"][tag]
    dump(output / "fingerprints-before.json", before)
    with simulator(SimpleNamespace(town="Town05", port=options.port, output_dir=output)):
        for row in rows:
            n = int(row["run"])
            folder = output / f"{n:02d}"
            with (output / f"drive-{n:02d}.log").open("x") as log:
                try:
                    process = subprocess.run(
                        [sys.executable, "-u", __file__, "--port", str(options.port),
                         "--run", str(n), "--output", str(output)],
                        stdout=log, stderr=subprocess.STDOUT, timeout=1200, check=False)
                    failure = f"Worker exited {process.returncode}"
                except subprocess.TimeoutExpired:
                    failure = "Worker wall limit of 1200 s"
            if not (folder / "result.json").exists():
                folder.mkdir(exist_ok=True)
                dump(folder / "result.json", dict(row, invalid_reason=failure))
                # A killed worker cannot clean up its episode actors.
                client = carla.Client("127.0.0.1", options.port)
                client.set_timeout(25.)
                world = client.get_world()
                for actor in world.get_actors():
                    if actor.type_id.startswith(("vehicle.", "sensor.", "walker.")) and actor.is_alive:
                        actor.destroy()
                world.tick()
            state = json.loads((folder / "result.json").read_text())
            print(f'{n:02d}/96 {row["site"]} {row["visit"]} {row["store"]}: '
                  f'{state.get("outcome")} {state.get("invalid_reason") or ""}', flush=True)
    after = fingerprints()
    dump(output / "fingerprints-after.json", after)
    assert before == after


if __name__ == "__main__":
    main()
