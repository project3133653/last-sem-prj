"""Capture observer-only dashboard stills of the archived 85211 trajectory."""
import csv
from dataclasses import asdict
import json
from pathlib import Path
from queue import Queue
import sys
from unittest.mock import patch

import numpy as np
from PIL import Image
from stable_baselines3 import PPO
import torch

from carla_env.occlusion import visibility
from carla_env.wrappers import sensor_transforms
from bc_persistent_memory import (
    BASELINE, CHECKPOINT, SAVED_COLUMNS, AnticipationReward, Driver, MemoryDrills,
    MemoryEnv, fingerprint, load_columns, load_policy, open_drills, trials,
)
from diagnose_85211 import DiagnosticCar, prior_retry_transport

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "vigilance-memory-20261223-164455"
DIAG = ROOT.parent / "vigilance-memory-85211-diagnosis-20261227-184738"
CAPTURE_TICKS = (208, 209)
STEPS = 210
COMPARED = (
    "step", "policy_action", "recovery_action", "action", "track_missing", "camera_lost",
    "recovery_phase", "next_recovery_phase", "recovery_cap", "control_reason", "target_kmh",
    "command_throttle", "command_brake", "throttle", "brake", "decision_memory",
    "walker_pixels", "progress_m", "speed_mps",
)


class CaptureCar(DiagnosticCar):
    """Sample a second instance camera without exposing it to the policy."""

    def _snapshot(self, frame):
        observation = super()._snapshot(frame)
        if self.steps == 170:
            camera = self.world.get_blueprint_library().find("sensor.camera.instance_segmentation")
            camera.set_attribute("fov", "100")
            camera.set_attribute("image_size_x", "160")
            camera.set_attribute("image_size_y", "80")
            self.wide_sensor = self.world.spawn_actor(camera, sensor_transforms["dashboard"],
                                                      attach_to=self.ego)
            self.sensors.append(self.wide_sensor)
            self.wide_frames = Queue()
            self.wide_sensor.listen(self.wide_frames.put)
        return observation


def capture(car, env):
    tick, frame = car.steps, car.diagnostic_frame
    wide = car._frame(car.wide_frames, frame)
    native = car.diagnostic_mask
    walker, = [crossing.walker for crossing in car.scenario.crossings]
    wide_pose = car.wide_sensor.get_transform()
    native_pose = car.instance_sensor.get_transform()
    assert np.allclose(wide_pose.get_matrix(), native_pose.get_matrix(), rtol=0, atol=1.e-6)
    inverse = np.asarray(wide_pose.get_inverse_matrix(), dtype=float)
    fov = float(car.wide_sensor.attributes["fov"])
    # The existing matcher uses width/2 focal length. Scale the projection
    # coordinates for offline matching; the original live matcher is untouched.
    inverse[1:3] /= np.tan(np.deg2rad(fov) / 2)
    targets = car.scenario.parked + [walker]
    matched = visibility(wide, inverse, targets)[walker.id]
    pending = env.recovery.pending.get(walker.id)
    for label, array in (("rgb-90", car.dashboard), ("visibility-90-raw", native),
                         ("visibility-100-raw", wide)):
        Image.fromarray(array).save(ROOT / f"tick-{tick}-{label}.png")
    vertices = [tuple((v.x, v.y, v.z)) for v in walker.bounding_box.get_world_vertices(walker.get_transform())]
    return dict(tick=tick, frame=frame, native_fov=90, observer_fov=fov, image_size=[160, 80],
                native_walker_pixels=car.visibility[walker.id],
                observer_walker_pixels=matched, native_pedestrian_tag_pixels=int((native[..., 0] == 12).sum()),
                observer_pedestrian_tag_pixels=int((wide[..., 0] == 12).sum()),
                dropout_active=car.track_missing, recovery_phase=env.recovery.phase,
                qualifying_clearance_frames=pending.clear_ticks if pending else None,
                walker_box_world_vertices=vertices, camera_world_matrix=native_pose.get_matrix(),
                walker_ground_truth=[walker.get_location().x, walker.get_location().y, walker.get_location().z])


def main():
    plan=json.loads((SOURCE / "plan.json").read_text())
    for name, path in (("baseline", BASELINE), ("response", CHECKPOINT), ("columns", SAVED_COLUMNS)):
        if fingerprint(path) != plan[f"{name}_sha256"]:
            raise ValueError(f"Changed checkpoint or columns: {name}")
    case, = [c for c in trials()[1] if c.seed == 85211 and c.family == "dropout"]
    frozen, = [c for c in plan["comparison"] if c["seed"] == case.seed and c["family"] == case.family]
    assert json.loads(json.dumps(asdict(case))) == frozen
    store = SOURCE / "stores" / f"{case.seed}.json"
    stored_sha = fingerprint(store)
    archived = SOURCE / "combined-retry/episodes/dropout-85211.csv"
    with archived.open() as stream:
        baseline_trace = list(csv.DictReader(stream))[:STEPS]
    torch.set_num_threads(2)
    response=PPO.load(CHECKPOINT,device="cpu")
    response.policy.set_training_mode(False)
    base, actor=load_policy(BASELINE), load_policy(BASELINE)
    load_columns(actor)
    actor.policy.set_training_mode(False)
    root = ROOT / "simulator"
    root.mkdir()
    photos = []
    mismatches = []
    numeric_error = {}
    with patch("v3_env.simulator", prior_retry_transport), \
            open_drills(root, int(sys.argv[1]), wrapper=MemoryDrills, car_type=CaptureCar) as drills:
        car = drills.unwrapped
        car.reward_fn = AnticipationReward()
        car.args.confirm_ticks=plan["comparison_confirm_ticks"]
        env=MemoryEnv(drills, base, actor.policy, lambda _: store)
        env.configure("B")
        env.fixed = case
        obs, _ = env.reset(seed=case.seed)
        driver = Driver(response, True)
        with (ROOT / "trajectory.csv").open("x", newline="") as stream:
            sink = None
            for prior in baseline_trace:
                obs, _, done, finished, info = env.step(driver(env, obs))
                if sink is None:
                    sink = csv.DictWriter(stream, fieldnames=list(info))
                    sink.writeheader()
                sink.writerow(info)
                for key in COMPARED:
                    if str(info[key]) != prior[key]:
                        if key in ("target_kmh", "command_throttle", "command_brake", "throttle", "brake",
                                   "progress_m", "speed_mps"):
                            deviation = abs(float(info[key]) - float(prior[key]))
                            numeric_error[key] = max(numeric_error.get(key, 0.), deviation)
                        else:
                            mismatches.append(dict(tick=car.steps, key=key, value=info[key], archived=prior[key]))
                if car.steps in CAPTURE_TICKS:
                    photos.append(capture(car, env))
                if done or finished:
                    raise RuntimeError(f"Run ended before capture finished: {info['outcome']}")
    assert stored_sha == fingerprint(store)
    result=dict(case=asdict(case), observer_passive=True, verified_through_tick=STEPS, tick_data=photos,
                exact_comparison_mismatches=mismatches, max_numeric_differences=numeric_error)
    (ROOT / "capture.json").write_text(json.dumps(result, indent=2) + "\n")
    for photo in photos:
        print(photo["tick"], photo["frame"], photo["native_walker_pixels"], photo["observer_walker_pixels"],
              photo["native_pedestrian_tag_pixels"], photo["observer_pedestrian_tag_pixels"])
    print("Decision mismatches", mismatches, "Numeric differences", numeric_error)
    if mismatches or any(value > .0001 for value in numeric_error.values()):
        raise ValueError("The captured trajectory failed parity with the archive")


if __name__ == "__main__":
    main()
