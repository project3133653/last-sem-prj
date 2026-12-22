"""Deterministic camera encoding and route-relative traffic measurements."""
import gymnasium as gym
import numpy as np
import torch

from config import ENCODER
from vae.models import VAE
from carla_env.driving import Traffic


def xy(v):
    return np.array([v.x, v.y])


class Route:
    def __init__(self, waypoints):
        self.waypoints = waypoints
        self.points = np.array([xy(w.transform.location) for w in waypoints])
        delta = np.diff(self.points, axis=0)
        lengths = np.linalg.norm(delta, axis=1)
        self.distance = np.r_[0, np.cumsum(lengths)]
        self.unit = delta / np.maximum(lengths[:, None], 1e-6)
        self.lengths = lengths

    def project(self, point, start=0, count=70):
        section = slice(start, start + count)
        delta = point - self.points[:-1][section]
        unit = self.unit[section]
        along = np.clip((delta * unit).sum(axis=1), 0, self.lengths[section])
        residual = np.linalg.norm(delta - along[:, None] * unit, axis=1)
        i = int(residual.argmin())
        return start + i, float(self.distance[start + i] + along[i]), float(residual[i])

    def walker_conflict(self, position, velocity, index, segment, distance, lateral):
        """Test the current lane and the swept path during the next 1.5 s."""
        if lateral < 1.8:
            return True
        # A runner can be on opposite sides of the road at both endpoints.
        # Compute the closest approach to the projected road centre too.
        centre = self.points[segment] + self.unit[segment] * (distance - self.distance[segment])
        speed_sq = float(velocity @ velocity)
        if speed_sq < 1e-8:
            return False
        closest_s = float((centre - position) @ velocity) / speed_sq
        if 0 < closest_s < 1.5 and np.linalg.norm(position + closest_s * velocity - centre) < 1.8:
            return True
        _, _, future_lateral = self.project(position + velocity * 1.5, index)
        return future_lateral < 1.8

    def traffic(self, ego, index, progress_m, actors, lights, *, roadside=False):
        front = ego.bounding_box.extent.x
        speed_mps = float(xy(ego.get_velocity()) @ self.unit[index])
        lead_id, gap_m, closing = 0, 60.0, 0.0
        ped_id, ped_m = 0, 60.0
        roadside_m = 60.0
        for actor in actors:
            if not actor.is_alive:
                continue
            transform = actor.get_transform()
            i, distance, lateral = self.project(xy(transform.location), index)
            ahead = distance - progress_m
            if ahead <= 0 or ahead > 60:
                continue
            if actor.type_id.startswith("walker"):
                # Only pedestrians on or immediately approaching the path.
                velocity = xy(actor.get_velocity())
                if ahead < ped_m and self.walker_conflict(
                        xy(transform.location), velocity, index, i, distance, lateral):
                    ped_id, ped_m = actor.id, ahead
                elif roadside and 1.8 <= lateral <= 4.2:
                    # Keep the roadside cue as a walker starts toward the lane.
                    # Dropping it on first motion created a pre-warning GO pulse.
                    centre = self.points[i] + self.unit[i] * (distance - self.distance[i])
                    if (centre - xy(transform.location)) @ velocity >= 0:
                        roadside_m = min(roadside_m, ahead)
                continue
            if lateral > 1.65 or self.unit[i] @ xy(transform.get_forward_vector()) < 0.7:
                continue
            gap = max(0.0, ahead - front - actor.bounding_box.extent.x)
            if gap < gap_m:
                lead_id, gap_m = actor.id, gap
                closing = speed_mps - float(xy(actor.get_velocity()) @ self.unit[i])
        light_id, light_m, state = 0, 60.0, 2
        for stop_m, light in lights:
            remaining = stop_m - progress_m - front
            if 0 <= remaining < light_m:
                light_id, light_m = light.id, remaining
                state = {"Red": 0, "Yellow": 1}.get(str(light.get_state()), 2)
        return Traffic(lead_id, gap_m, closing, ped_id, ped_m, light_id, light_m, state, roadside_m)


class Encoder:
    def __init__(self):
        self.vae = VAE(64)
        checkpoint = torch.load(ENCODER, map_location="cpu", weights_only=False)
        self.vae.load_state_dict(checkpoint["state_dict"])
        self.vae.eval()
        self.space = gym.spaces.Dict({
            "camera": gym.spaces.Box(-1.0, 1.0, (64,), np.float32),
            "vehicle": gym.spaces.Box(-1.0, 1.0, (4,), np.float32),
            "traffic": gym.spaces.Box(-1.0, 1.0, (14,), np.float32),
            "waypoints": gym.spaces.Box(-1.0, 1.0, (15, 2), np.float32),
        })

    @torch.inference_mode()
    def observe(self, env, rgb):
        frame = torch.from_numpy(rgb.copy()).permute(2, 0, 1).unsqueeze(0).float() / 255
        mean, _ = self.vae.encode(frame)
        transform = env.ego.get_transform()
        local = np.array([xy(transform.get_forward_vector()), xy(transform.get_right_vector())])
        ids = np.minimum(np.arange(15) + env.index + 1, len(env.route) - 1)
        points = (env.path.points[ids] - xy(transform.location)) @ local.T
        obs = dict(camera=mean[0].numpy() / 4, waypoints=points / 20,
                   vehicle=[env.speed_mps / 12, env.control.steer,
                            env.control.throttle, env.control.brake],
                   traffic=env.traffic.features())
        return {key: np.clip(np.asarray(value, np.float32), -1, 1) for key, value in obs.items()}
