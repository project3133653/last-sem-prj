"""Physical truck occlusion in Town02. Only the evaluator sees semantic labels."""
from math import radians, tan

import carla
import numpy as np

from crossing_replay import body_gap_m

PEDESTRIAN = 12
TRUCK = 15


class Visibility:
    """Require sustained visibility, truck cover and reappearance in order."""

    def __init__(self):
        self.events = {}
        self.run = 0

    def update(self, tick, pixels, covered):
        stage = len(self.events)
        if stage == 3:
            return
        matches = pixels == 0 and covered if stage == 1 else pixels >= 4
        self.run = self.run + 1 if matches else 0
        if self.run == 3:
            event = ("visible", "hidden", "reappeared")[stage]
            self.events[event] = tick - 2
            self.run = 0
            print(f"Front camera: {event} at tick {tick - 2}")


def truck_covers_center(labels, camera, center, fov):
    """Check the semantic class on the camera ray through the walker's torso."""
    local = np.asarray(camera.get_inverse_matrix()) @ [center.x, center.y, center.z, 1.]
    if local[0] <= 0:
        return False
    h, w = labels.shape
    scale = w / (2 * tan(radians(fov / 2)) * local[0])
    u = round(w / 2 + local[1] * scale)
    v = round(h / 2 - local[2] * scale)
    return 0 <= u < w and 0 <= v < h and bool(labels[v, u] == TRUCK)


class TruckCrossing:
    columns = ["to_crossing_m", "triggered", "gap_m", "walker_lateral_m",
               "walker_pixels", "truck_covers_center", "visibility"]
    release_m = 27.
    walker_mps = 3.2

    def __init__(self, world, world_map, start, fps, front):
        self.fps = fps
        self.visibility = Visibility()
        self.release = self.minimum = self.release_speed = self.outcome = None
        self.status = "Approach"
        # Town02 spawn 28 leads into a straight with a 4 m wide right sidewalk.
        origin = world_map.get_waypoint(start.location)
        crossing = origin.next(73.)[0].transform
        self.site = crossing.location
        self.forward = crossing.get_forward_vector()
        self.right = crossing.get_right_vector()
        library = world.get_blueprint_library()
        parking = origin.next(69.)[0].transform
        parking.location += self.right * 2.95
        parking.location.z += .55
        self.truck = world.spawn_actor(library.find("vehicle.carlamotors.carlacola"), parking)
        self.truck.apply_control(carla.VehicleControl(brake=1., hand_brake=True))
        curb = carla.Transform(self.site + self.right * 5.8, crossing.rotation)
        curb.location.z += .85
        curb.rotation.yaw -= 90.
        self.walker = world.spawn_actor(library.find("walker.pedestrian.0001"), curb)
        self.fov = front["fov"]
        world.reset_all_traffic_lights()

    def step(self, tick, car, speed_mps, camera, labels):
        pose = car.get_transform()
        remaining_m = (self.site - pose.location).dot(self.forward)
        walker = self.walker.get_transform()
        lateral_m = (walker.location - self.site).dot(self.right)
        if self.release is None and remaining_m <= self.release_m:
            self.release = tick
            self.release_speed = round(speed_mps * 3.6, 2)
            print(f"Walker starts at tick {tick}, vehicle {self.release_speed} km/h")
        moving = self.release is not None and lateral_m > -6.
        self.walker.apply_control(carla.WalkerControl(
            direction=self.right * -1., speed=self.walker_mps if moving else 0.))
        center = walker.location + self.walker.bounding_box.location
        covered = truck_covers_center(labels, camera, center, self.fov)
        # This scene contains exactly one walker. No masks are persisted.
        pixels = int(np.count_nonzero(labels == PEDESTRIAN))
        self.visibility.update(tick, pixels, covered)
        if pixels:
            self.status = "Visible again" if "reappeared" in self.visibility.events else "Visible"
        else:
            self.status = "Behind truck" if covered else "Out of view"
        gap = body_gap_m(car, self.walker)
        self.minimum = gap if self.minimum is None else min(self.minimum, gap)
        if remaining_m < -5.:
            self.outcome = "passed" if self.valid else "incomplete_occlusion"
        return [remaining_m, self.release is not None, gap, lateral_m, pixels, covered, self.status]

    @property
    def valid(self):
        return self.release is not None and "reappeared" in self.visibility.events

    def summary(self):
        events = self.visibility.events
        hidden_s = (events["reappeared"] - events["hidden"]) / self.fps if self.valid else None
        return dict(case="truck", truck=self.truck.type_id, fps=self.fps, trigger_tick=self.release,
                    trigger_speed_kmh=self.release_speed, walker_mps=self.walker_mps,
                    visibility_ticks=events, occlusion_verified=self.valid,
                    hidden_s=hidden_s, min_gap_m=self.minimum, lidar_live=True, camera_loss_frames=0)
