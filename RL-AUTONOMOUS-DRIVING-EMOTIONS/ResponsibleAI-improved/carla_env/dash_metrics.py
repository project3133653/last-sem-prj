"""Evaluation-only measurements for a sudden pedestrian crossing."""
from math import hypot

from config import FPS


def body_gap_m(vehicle, walker):
    """Planar distance from the walker's footprint to the vehicle box."""
    pose = vehicle.get_transform()
    position = walker.get_location() - pose.location
    box = vehicle.bounding_box
    right, forward = pose.get_right_vector(), pose.get_forward_vector()
    lateral = abs(position.x * right.x + position.y * right.y - box.location.y)
    longitudinal = abs(position.x * forward.x + position.y * forward.y - box.location.x)
    radius = max(walker.bounding_box.extent.x, walker.bounding_box.extent.y)
    return max(0.0, hypot(max(0, longitudinal - box.extent.x),
                          max(0, lateral - box.extent.y)) - radius)


class DashMetrics:
    """Track ground truth independently of the observations supplied to PPO."""

    def __init__(self, site):
        self.site = site
        self.hidden_ticks = 0
        self.row = dict(actor_id=site.walker.id, side=site.side, start_tick=None,
                        moving_tick=None, approach_kmh=None, warning_tick=None,
                        warning_m=None, brake_tick=None, first_stop_tick=None,
                        passed_tick=None, peak_walker_mps=0.0, min_gap_m=None)

    def update(self, ego, info, pixels=None):
        site, row = self.site, self.row
        if site.van is not None:
            walker_px = pixels[site.walker.id]
            van_px = pixels[site.van.id]
            if walker_px and row.get("first_visible_tick") is None:
                row["first_visible_tick"] = info["step"]
            if site.trigger_tick is None or row["start_tick"] is None:
                self.hidden_ticks = self.hidden_ticks + 1 if not walker_px and van_px else 0
            if site.trigger_tick is not None:
                if row["start_tick"] is None:
                    row.update(van_id=site.van.id, van_pixels_at_start=van_px,
                               walker_pixels_at_start=walker_px, hidden_ticks=self.hidden_ticks,
                               reveal_tick=None)
                if walker_px and row["reveal_tick"] is None:
                    row["reveal_tick"] = info["step"]
        if site.trigger_tick is None or row["passed_tick"] is not None:
            return
        tick = info["step"]
        if row["start_tick"] is None:
            row.update(start_tick=site.trigger_tick + 1, approach_kmh=info["decision_speed_mps"] * 3.6)
        speed = site.walker.get_velocity().length()
        row["peak_walker_mps"] = max(speed, row["peak_walker_mps"])
        if speed > 0.2 and row["moving_tick"] is None:
            row["moving_tick"] = tick
        if info["decision_pedestrian_id"] == row["actor_id"] and row["warning_tick"] is None:
            row.update(warning_tick=tick, warning_m=info["decision_pedestrian_m"])
        if info["brake"] > 0.5 and row["brake_tick"] is None:
            row["brake_tick"] = tick
        if info["speed_mps"] < 0.2 and row["first_stop_tick"] is None:
            row["first_stop_tick"] = tick
        gap = body_gap_m(ego, site.walker)
        row["min_gap_m"] = gap if row["min_gap_m"] is None else min(row["min_gap_m"], gap)
        if info["progress_m"] > site.position_m + 5 and not info["collision_id"]:
            row["passed_tick"] = tick

    def result(self):
        row = self.row.copy()
        for name, start in (("brake_from_start_s", "start_tick"), ("brake_from_warning_s", "warning_tick")):
            row[name] = None if row[start] is None or row["brake_tick"] is None else (
                row["brake_tick"] - row[start]) / FPS
        if "van_id" in row:
            reveal = row["reveal_tick"]
            row["brake_from_reveal_s"] = (None if reveal is None or row["brake_tick"] is None
                                          else (row["brake_tick"] - reveal) / FPS)
        return row


class CrossingTraffic:
    """Evaluation only. Measure traffic during actual walker motion."""

    def __init__(self, site):
        self.site = site
        self.row = dict(walker_id=site.walker.id, moving_ticks=0,
                        nearby_ticks=0, moving_traffic_ticks=0, min_vehicle_m=None,
                        min_moving_vehicle_m=None)

    @staticmethod
    def measure(ego, vehicles):
        location = ego.get_location()
        distances = [(car.get_location().distance(location), car.get_velocity().length())
                     for car in vehicles if car.is_alive]
        return dict(nearest_traffic_m=min((d for d, _ in distances), default=None),
                    nearest_moving_traffic_m=min((d for d, v in distances if v > 1), default=None))

    def update(self, info):
        site = self.site
        if site.trigger_tick is None or not (0 < info["step"] - site.trigger_tick <= site.walk_ticks):
            return
        if not site.walker.is_alive or site.walker.get_velocity().length() <= 0.2:
            return
        self.row["moving_ticks"] += 1
        for key, minimum, counter in (
            ("nearest_traffic_m", "min_vehicle_m", "nearby_ticks"),
            ("nearest_moving_traffic_m", "min_moving_vehicle_m", "moving_traffic_ticks"),
        ):
            distance = info[key]
            if distance is not None:
                self.row[counter] += int(distance <= 25)
                if self.row[minimum] is None or distance < self.row[minimum]:
                    self.row[minimum] = round(distance, 3)
