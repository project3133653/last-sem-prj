"""Town02 pedestrian trials from the December 19 vigilance evaluation."""
from math import hypot
from pathlib import Path
import sys

import carla
import numpy as np

# From eval-vigilance-20261219-132710-808223/results.json and steps.csv.
# The last field is the interval from runner release to the first masked
# baseline observation, in 15 Hz pilot ticks. No scenario fields go to the model.
# Seed: (actual site in metres, side, release distance, runner m/s, delay)
LAYOUTS = {
    84500: (52.858660, "right", 5.8, 4.1, 5),
    84501: (55.858652, "left", 6.8, 4.8, 4),
    84502: (59.858647, "right", 7.8, 5.3, 4),
    84503: (61.858652, "left", 5.8, 4.1, 5),
    84504: (53.858662, "right", 6.8, 4.8, 4),
    84505: (56.858655, "left", 7.8, 5.3, 4),
    84506: (59.858647, "right", 5.8, 4.1, 5),
    84507: (62.858654, "left", 6.8, 4.8, 4),
    84508: (54.858650, "right", 7.8, 5.3, 4),
    84509: (57.858657, "left", 5.8, 4.1, 5),
}


def body_gap_m(car, walker):
    # Same planar footprint estimate as the pilot's carla_env/dash_metrics.py.
    pose = car.get_transform()
    delta = walker.get_location() - pose.location
    box = car.bounding_box
    right, forward = pose.get_right_vector(), pose.get_forward_vector()
    lat = abs(delta.x * right.x + delta.y * right.y - box.location.y)
    lon = abs(delta.x * forward.x + delta.y * forward.y - box.location.x)
    radius = max(walker.bounding_box.extent.x, walker.bounding_box.extent.y)
    return max(0., hypot(max(0., lon - box.extent.x), max(0., lat - box.extent.y)) - radius)


def xy(location):
    return np.array([location.x, location.y])


# Baseline speed at release in km/h, read from each blackout trace.
PILOT_SPEED_KMH = dict(enumerate(
    [10.869, 10.896, 10.894, 10.868, 10.941, 10.935, 10.868, 10.938, 10.935, 10.870],
    start=84500))


class Replay:
    def __init__(self, world, world_map, start, end, case, seed, fps, match_time):
        self.case, self.seed, self.fps = case, seed, fps
        self.site, self.side, self.trigger, self.speed, delay = LAYOUTS[seed]
        self.delay = round(delay * fps / 15)
        self.release = self.trigger_kmh = self.minimum = None
        self.time_s = self.trigger * 3.6 / PILOT_SPEED_KMH[seed] if match_time else None
        self.actual_release_m = None
        self.masked = self.before_site = 0
        self.status = "Waiting at curb"
        # Use the pilot planner only for the scenario's reference distances.
        # TransFuser++ continues to use its own navigation plan.
        pilot = Path(__file__).resolve().parents[2] / "ResponsibleAI-improved"
        sys.path.append(str(pilot))
        from carla_env.navigation.planner import compute_route_waypoints
        route = compute_route_waypoints(world_map, world_map.get_waypoint(start.location),
                                        world_map.get_waypoint(end.location))
        self.points = np.array([xy(w.transform.location) for w, _ in route[:90]])
        self.delta = np.diff(self.points, axis=0)
        self.length = np.linalg.norm(self.delta, axis=1)
        self.dist = np.r_[0., self.length.cumsum()]
        self.unit = self.delta / np.maximum(self.length[:, None], 1e-6)
        index = int(np.argmin(abs(self.dist - self.site)))
        if abs(self.dist[index] - self.site) > 0.01:
            raise RuntimeError("The Town02 crossing does not match the pilot waypoint")
        pose = route[index][0].transform
        pose.location.z += 0.7
        right = pose.get_right_vector() * (1. if self.side == "right" else -1.)
        pose.location += right * 3.2
        self.direction = right * -1.
        bp = world.get_blueprint_library().find("walker.pedestrian.0001")
        self.walker = world.spawn_actor(bp, pose)
        world.reset_all_traffic_lights()
        threshold = f"{self.time_s:.2f} s" if match_time else f"{self.trigger} m"
        print(f"Pilot layout {seed}, {case}, {self.site:.2f} m, from {self.side}, "
              f"release at {threshold}, runner {self.speed} m/s")

    def project(self, location):
        offsets = xy(location) - self.points[:-1]
        along = np.clip((offsets * self.unit).sum(axis=1), 0., self.length)
        residual = np.linalg.norm(offsets - along[:, None] * self.unit, axis=1)
        i = int(residual.argmin())
        return float(self.dist[i] + along[i]), float(residual[i])

    def step(self, tick, car, speed_mps, inputs):
        progress, deviation = self.project(car.get_location())
        remaining_m = self.site - progress
        threshold_m = max(0., speed_mps) * self.time_s if self.time_s else self.trigger
        if self.release is None and remaining_m <= threshold_m:
            self.actual_release_m = round(remaining_m, 3)
            self.release = tick
            self.trigger_kmh = round(speed_mps * 3.6, 2)
            print(f"Runner released at {self.trigger_kmh} km/h ego speed")
        gap = None
        moving = loss = False
        if self.release is not None:
            elapsed = tick - self.release
            moving = elapsed < round(self.fps * 8.5 / self.speed)
            loss = self.case == "camera-loss" and self.delay <= elapsed < self.delay + self.fps
            gap = body_gap_m(car, self.walker)
            self.minimum = gap if self.minimum is None else min(self.minimum, gap)
            self.status = "RGB off / LiDAR live" if loss else "Crossing / sensors live"
        self.walker.apply_control(carla.WalkerControl(direction=self.direction,
                                                     speed=self.speed if moving else 0.))
        if loss:
            frame, image = inputs["rgb_front"]
            inputs["rgb_front"] = frame, np.zeros_like(image)
            self.masked += 1
            self.before_site += int(progress < self.site)
        self.outcome = None
        if deviation > 3.:
            self.outcome = "off_route"
        elif self.release is not None and progress > self.site + 5:
            self.outcome = "passed"
        return [progress, self.release is not None, gap, loss]

    def summary(self):
        return dict(case=self.case, layout_seed=self.seed, site_m=self.site, side=self.side,
                    pilot_trigger_m=self.trigger, release_m=self.actual_release_m, target_time_s=self.time_s,
                    walker_mps=self.speed, trigger_tick=self.release,
                    trigger_speed_kmh=self.trigger_kmh, min_gap_m=self.minimum,
                    camera_loss_frames=self.masked, camera_loss_before_site=self.before_site,
                    fps=self.fps, lidar_live=True)
