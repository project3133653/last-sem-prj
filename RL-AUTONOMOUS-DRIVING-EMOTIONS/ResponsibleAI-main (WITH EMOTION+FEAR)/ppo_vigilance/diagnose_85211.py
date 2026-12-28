"""Log observation and recovery evidence for the fixed Town02 dropout replay."""
import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
import json
from pathlib import Path
from unittest.mock import patch

import carla
import numpy as np
from stable_baselines3 import PPO
import torch

from bc_anticipation import AnticipationReward, Driver
from bc_persistent_memory import (
    BASELINE, CHECKPOINT, SAVED_COLUMNS, MemoryCar, MemoryDrills, MemoryEnv,
    fingerprint, load_columns, load_policy, run_arm, score, trials,
)
from crossing_recovery import CLEAR_LATERAL_M, CLEAR_TICKS
from v3_env import open_drills, simulator
from v3_score import evaluate, write_json


def xyz(vector):
    return np.array((vector.x, vector.y, vector.z))


def pose(transform):
    r = transform.rotation
    return dict(position=xyz(transform.location).tolist(),
                yaw=r.yaw, pitch=r.pitch, roll=r.roll)


def screen(points, inverse, width, height, focal):
    camera = np.column_stack((points, np.ones(len(points)))) @ inverse.T
    front = camera[:, 0] > .01
    depth = np.maximum(camera[:, 0], .01)
    x = width / 2 + focal * camera[:, 1] / depth
    y = height / 2 - focal * camera[:, 2] / depth
    return np.column_stack((x, y)), front


def box_in_view(vertices, inverse, width, height, focal):
    coordinates, front = screen(vertices, inverse, width, height, focal)
    if not front.any():
        return None, False
    lower, upper = coordinates.min(axis=0), coordinates.max(axis=0)
    visible = bool(np.all(upper > 0) and np.all(lower < (width, height)))
    return [*lower.tolist(), *upper.tolist()], visible


def foreground(car, camera, sample, parked, walker, walker_pose, ego_pose):
    location = carla.Location(x=float(sample[0]), y=float(sample[1]), z=float(sample[2]))
    hits = sorted(car.world.cast_ray(camera.location, location),
                  key=lambda hit: hit.location.distance(camera.location))
    for hit in hits:
        if (hit.label == carla.CityObjectLabel.Pedestrians
                or walker.bounding_box.contains(hit.location, walker_pose)
                or car.ego.bounding_box.contains(hit.location, ego_pose)):
            # Ray hits on the target itself or the camera's own vehicle are
            # not foreground occluders of the walking body.
            continue
        for actor, transform in parked:
            if actor.bounding_box.contains(hit.location, transform):
                return f"{actor.type_id}:{actor.id}"
        return "unlabelled" if hit.label == carla.CityObjectLabel.NONE else str(hit.label)
    return None


def occlusion_samples(car, camera, vertices, walker, walker_pose, ego_pose,
                      inverse, width, height, focal):
    centre = vertices.mean(axis=0)
    right, up = xyz(camera.get_right_vector()), xyz(camera.get_up_vector())
    samples = np.array([centre + right * (x * walker.bounding_box.extent.y)
                        + up * (y * walker.bounding_box.extent.z)
                        for y in (-.7, 0., .7) for x in (-.65, 0., .65)])
    coordinates, front = screen(samples, inverse, width, height, focal)
    in_view = front & (coordinates >= 0).all(axis=1) & (coordinates < (width, height)).all(axis=1)
    blockers = Counter()
    unknown = 0
    parked = [(actor, actor.get_transform()) for actor in car.scenario.parked]
    for sample in samples[in_view]:
        label = foreground(car, camera, sample, parked, walker, walker_pose, ego_pose)
        if label == "unlabelled":
            unknown += 1
        elif label is not None:
            blockers[label] += 1
    rays = int(in_view.sum())
    lower = sum(blockers.values()) / rays if rays else None
    return dict(occlusion_fraction_estimate=lower if not unknown else None,
                occlusion_fraction_lower_bound=lower, unlabelled_rays=unknown,
                rays_in_view=rays, occluders=dict(blockers))


class DiagnosticCar(MemoryCar):
    def _frame(self, queue, frame):
        image = super()._frame(queue, frame)
        if queue is self.instances:
            self.diagnostic_mask = image
            self.diagnostic_frame = frame
        return image


class DiagnosticEnv(MemoryEnv):
    def __init__(self, env, baseline, memory_actor, store, output):
        super().__init__(env, baseline, memory_actor, store)
        self.output = output

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.frames_absent = 0
        self.track_seen = False
        self.previously_observed = False
        self.record_frame(before={}, confirmed_before=self.recovery.confirmed, command=None)
        return obs, info

    def step(self, action):
        before = {key: asdict(value) for key, value in self.recovery.pending.items()}
        confirmed_before = self.recovery.confirmed
        obs, reward, done, timeout, info = super().step(action)
        self.record_frame(before, confirmed_before, info)
        return obs, reward, done, timeout, info

    def record_frame(self, before, confirmed_before, command):
        # Diagnostic reads happen after the controller has consumed the frame.
        # No output from this method enters an observation, state or command.
        car = self.unwrapped
        walker = car.scenario.crossings[0].walker
        transform = walker.get_transform()
        ego_pose = car.ego.get_transform()
        camera = car.instance_sensor.get_transform()
        inverse = np.asarray(camera.get_inverse_matrix())
        vertices = np.array([xyz(p) for p in walker.bounding_box.get_world_vertices(transform)])
        mask = car.diagnostic_mask
        height, width = mask.shape[:2]
        fov = float(car.instance_sensor.attributes["fov"])
        focal = width / (2 * np.tan(np.deg2rad(fov) / 2))
        box, projected_inside = box_in_view(vertices, inverse, width, height, focal)
        rays = (occlusion_samples(car, camera, vertices, walker, transform, ego_pose,
                                  inverse, width, height, focal) if projected_inside else
                dict(occlusion_fraction_estimate=None, occlusion_fraction_lower_bound=None,
                     unlabelled_rays=0, rays_in_view=0, occluders={}))
        mask_tags = {}
        if projected_inside:
            x0, y0, x1, y1 = box
            window = mask[max(0, int(y0)):min(height, int(np.ceil(y1))),
                          max(0, int(x0)):min(width, int(np.ceil(x1))), 0]
            mask_tags = dict(Counter(map(int, window.ravel())))
        walker_id = walker.id
        raw = car.visibility.get(walker_id, 0)
        # At the image edge the rendered silhouette can extend just outside
        # the approximate projected box, so record both sources.
        inside = projected_inside or raw > 0
        streak = car.confirm.streak.get(walker_id, 0)
        confirmed_pixels = raw if streak >= car.confirm.frames else 0
        track = next((t for t in car.path.walker_tracks if t.actor_id == walker_id), None)
        self.track_seen |= track is not None
        self.frames_absent = self.frames_absent + 1 if self.track_seen and track is None else 0
        if not raw:
            rejection = "outside_camera_view" if not inside else "no_matched_walker_pixels"
        elif not confirmed_pixels:
            rejection = "visibility_confirmation_streak"
        elif car.track_missing:
            rejection = "simulated_dropout"
        elif track is None:
            rejection = "not_forwarded_to_recovery_tracks"
        else:
            rejection = None
        track_removal = rejection if self.previously_observed and track is None else None
        self.previously_observed = track is not None
        pending = self.recovery.pending.get(walker_id)
        if self.recovery.confirmed > confirmed_before:
            reason = "six_consecutive_observed_nonconflicting_outward_or_stationary_clear_frames"
        elif pending is None:
            reason = "no_pending_crossing"
        elif track is None:
            reason = "no_observed_track_reset_clear_ticks"
        elif track.conflicts:
            reason = "observed_conflict_reset_clear_ticks"
        elif track.lateral_m < CLEAR_LATERAL_M:
            reason = "observed_lateral_distance_below_threshold"
        elif track.outward_mps < -.1:
            reason = "observed_inward_motion"
        else:
            reason = "positive_clearance_evidence_streak_incomplete"
        row = dict(tick=car.steps, frame=car.diagnostic_frame, ego=pose(ego_pose),
                   speed_mps=car.speed_mps, progress_m=car.progress_m, camera=pose(camera),
                   walker_ground_truth=pose(transform), walker_id=walker_id,
                   projected_box_xyxy=box, image_width=width, image_height=height,
                   inside_camera_view=inside, projected_box_intersects_view=projected_inside,
                   camera_horizontal_fov_deg=fov, raw_walker_pixels=raw, roi_semantic_tags=mask_tags,
                   raw_detections=[dict(actor_id=walker_id, pixels=raw, confidence=None)] if raw else [],
                   confirmed_pixels=confirmed_pixels, visibility_streak=streak,
                   minimum_visibility_frames=car.confirm.frames, detector_confidence=None,
                   dropout_active=bool(car.track_missing), camera_loss=bool(car.track_missing and self.fixed.camera_loss),
                   dropout_frames_used=car.track.hidden, dropout_limit=car.track.duration,
                   walker_tracks=[asdict(track) for track in car.path.walker_tracks],
                   observed_track=track is not None, observed_track_id=track.actor_id if track else None,
                   consecutive_missing_frames_diagnostic=self.frames_absent, filter_rejection=rejection,
                   track_removal_reason=track_removal,
                   track_state="observed" if track else "pending_unobserved" if pending else "unseen",
                   recovery_phase=self.recovery.phase, clearance_reason=reason,
                   clear_ticks=pending.clear_ticks if pending else None, clear_ticks_required=CLEAR_TICKS,
                   clearance_confirmed=self.recovery.confirmed, recovery_cap_next=self.recovery.cap(
                       car.progress_m, car.speed_mps),
                   pending_before=before, pending_sites={key: asdict(value)
                                                        for key, value in self.recovery.pending.items()},
                   next_memory=self.decision_memory, throttle=car.control.throttle,
                   brake=car.control.brake, **rays)
        if command:
            row.update({k: command[k] for k in ("policy_action", "recovery_action", "action", "target_kmh",
                                                "control_reason", "command_throttle", "command_brake",
                                                "throttle", "brake", "outcome", "collision_type")})
            row.update(decision_tick=car.steps - 1, recovery_cap_applied=command["recovery_cap"])
        self.output.write(json.dumps(row, allow_nan=False) + "\n")


@contextmanager
def prior_retry_transport(args):
    with simulator(args) as (client, world):
        client.set_timeout(25.)
        yield client, world


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source-run", type=Path, required=True)
    cli.add_argument("--output-dir", type=Path, required=True)
    cli.add_argument("--port", type=int, default=2190)
    cli.add_argument("--unchanged", action="store_true")
    args = cli.parse_args()
    root = args.output_dir.resolve()
    source = args.source_run.resolve()
    plan = json.loads((source / "plan.json").read_text())
    for key, path in (("baseline", BASELINE), ("response", CHECKPOINT), ("columns", SAVED_COLUMNS)):
        if fingerprint(path) != plan[f"{key}_sha256"]:
            raise ValueError(f"The original {key} fingerprint differs")
    case, = [c for c in trials()[1] if c.seed == 85211 and c.family == "dropout"]
    frozen_case, = [c for c in plan["comparison"] if c["seed"] == 85211 and c["family"] == "dropout"]
    if json.loads(json.dumps(asdict(case))) != frozen_case:
        raise ValueError("The original 85211 replay settings differ")
    store = source / "stores" / "85211.json"
    store_sha = fingerprint(store)
    def lookup(_):
        return store

    torch.set_num_threads(2)
    response = PPO.load(CHECKPOINT, device="cpu")
    response.policy.set_training_mode(False)
    baseline, actor = load_policy(BASELINE), load_policy(BASELINE)
    load_columns(actor)
    actor.policy.set_training_mode(False)
    label = "unchanged" if args.unchanged else "instrumented"
    root.mkdir(parents=True, exist_ok=True)
    with patch("v3_env.simulator", prior_retry_transport):
        if args.unchanged:
            rows = run_arm(root, args.port, response, baseline, actor.policy, [case], label, lookup)
        else:
            folder = root / label
            folder.mkdir()
            with open_drills(folder, args.port, wrapper=MemoryDrills, car_type=DiagnosticCar) as drills, \
                    (folder / "frames.jsonl").open("x") as output:
                car = drills.unwrapped
                car.reward_fn = AnticipationReward()
                car.args.confirm_ticks = plan["comparison_confirm_ticks"]
                env = DiagnosticEnv(drills, baseline, actor.policy, lookup, output)
                env.configure("B")
                rows = evaluate(None, env, [case], folder / "episodes", driver=Driver(response, True))
    if fingerprint(store) != store_sha:
        raise ValueError("Replay modified its source memory")
    write_json(root / f"{label}-result.json", score(root, label, [case], rows))


if __name__ == "__main__":
    main()
