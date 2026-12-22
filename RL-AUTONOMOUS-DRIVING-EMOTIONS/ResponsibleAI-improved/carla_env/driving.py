"""Pure control, observation and scoring logic. Distances use metres."""
from dataclasses import dataclass
from math import sqrt

from config import FPS, TARGETS_KMH


@dataclass(frozen=True)
class Traffic:
    lead_id: int = 0
    gap_m: float = 60.0
    closing_mps: float = 0.0
    pedestrian_id: int = 0
    pedestrian_m: float = 60.0
    light_id: int = 0
    light_m: float = 60.0
    light_state: int = 2  # red 0, yellow 1, green or absent 2
    roadside_m: float = 60.0

    @property
    def ttc_s(self):
        if self.lead_id and self.closing_mps > 0:
            return max(0.0, self.gap_m) / self.closing_mps
        return None

    @property
    def danger(self):
        ttc = self.ttc_s
        return max(0.0, 1 - self.gap_m / 12 if self.lead_id else 0.0,
                   1 - ttc / 5 if ttc is not None else 0.0,
                   1 - self.pedestrian_m / 25 if self.pedestrian_id else 0.0)

    def features(self):
        # Last two slots reserved for vigilance and location memory. A uses neither.
        return [bool(self.lead_id), self.gap_m / 60, self.closing_mps / 20,
                self.ttc_s is not None, (self.ttc_s if self.ttc_s is not None else 10) / 10,
                # Distance describes the active conflict first. If none, the
                # opt-in actor can see a waiting person without a conflict flag.
                bool(self.pedestrian_id),
                (self.pedestrian_m if self.pedestrian_id else self.roadside_m) / 60,
                self.light_state == 0, self.light_state == 1, self.light_state == 2,
                self.light_m / 60, self.danger, 0.0, 0.0]


def assisted_target(requested_kmh, speed_mps, traffic):
    """Evaluation-only speed assistance. Use measured traffic, never trigger labels."""
    if requested_kmh == 0:
        return 0, "policy"
    target = requested_kmh
    reason = "policy"
    if requested_kmh == 12 and traffic.danger < 0.1 and not traffic.pedestrian_id:
        target, reason = 25, "cruise"

    # Limit the approach speed using the distance left for braking. light_m
    # and gap_m are bumper distances. pedestrian_m is from the ego centre.
    limits = []
    if traffic.light_id and traffic.light_state in (0, 1):
        limits.append((traffic.light_m - 2.0, "red" if traffic.light_state == 0 else "yellow"))
    if traffic.pedestrian_id:
        limits.append((traffic.pedestrian_m - 6.0, "pedestrian"))
    if traffic.lead_id:
        lead_mps = max(0, speed_mps - traffic.closing_mps)
        # Follow a moving car with a time gap. Stop behind stationary traffic.
        following_kmh = 3.6 * max(0, lead_mps + (traffic.gap_m - 4 - 1.5 * speed_mps) / 2)
        if following_kmh < target:
            target, reason = following_kmh, "following"
        if traffic.ttc_s is not None and traffic.ttc_s < 1.5:
            return 0, "lead brake"
        if lead_mps < 0.5:
            limits.append((traffic.gap_m - 3.0, "lead stop"))
    for distance_m, hazard in limits:
        limit = 0 if distance_m <= 1.0 else 3.6 * sqrt(2 * 1.8 * distance_m)
        if limit < target:
            target, reason = limit, hazard
    return (0 if target < 2 else target), reason


def actuate(target, speed_mps):
    error = target - speed_mps * 3.6
    throttle = min(0.8, max(0.0, 0.16 * error))
    brake = 1.0 if target == 0 else min(0.85, max(0.0, -0.10 * error))
    return throttle, brake


def stop_brake(speed_mps, traffic):
    """Modulate a STOP request only on an unobstructed final red approach."""
    if (not traffic.light_id or traffic.light_state != 0 or
            traffic.light_m > 8.0 or speed_mps < 0.3 or
            traffic.pedestrian_id or traffic.roadside_m <= 15 or
            (traffic.lead_id and traffic.gap_m <= 15) or
            (traffic.ttc_s is not None and traffic.ttc_s < 1.5)):
        return 1.0

    # light_m is already measured from the bumper. Reserve the same 2 m
    # clearance as the reward profile and one tick for brake response.
    remaining_m = traffic.light_m - 2.0 - speed_mps / FPS
    if remaining_m <= 0:
        return 1.0
    decel_mps2 = speed_mps ** 2 / (2 * remaining_m)
    # At low speeds even gentle braking can lock the wheels in CARLA.
    # Coast until the approach needs 2 m/s², then ramp to full brake at 5.
    return min(1.0, max(0.0, (decel_mps2 - 2.0) / 3.0))


def command(action, speed_mps, traffic, emergency_brake=False, *, original_braking=False):
    requested = TARGETS_KMH[action]
    if requested == 0 and not original_braking:
        return 0, 0.0, stop_brake(speed_mps, traffic), False
    ttc = traffic.ttc_s
    override = bool(emergency_brake and requested and ttc is not None and ttc < 1.5)
    target = 0 if override else requested
    return target, *actuate(target, speed_mps), override


class Encounters:
    """One count per continuous encounter. Defer near misses until the lead leaves."""
    def __init__(self):
        self.lead = 0
        self.pedestrian = 0
        self.near = False
        self.leads = self.pedestrians = self.near_misses = 0
        self.red_violations = 0
        self.crossed = set()

    def update(self, traffic, collision_id=0, ended=False):
        if traffic.lead_id != self.lead:
            self.near_misses += int(self.near and not collision_id)
            self.lead = traffic.lead_id
            self.leads += int(bool(self.lead))
            self.near = False
        if traffic.pedestrian_id != self.pedestrian:
            self.pedestrian = traffic.pedestrian_id
            self.pedestrians += int(bool(self.pedestrian))
        if traffic.ttc_s is not None and traffic.ttc_s < 1.5:
            self.near = True
        if ended:
            self.near_misses += int(self.near and not collision_id)
            self.near = False

    def crossed_red(self, previous, advanced_m):
        if (previous.light_state == 0 and previous.light_id and
                0 <= previous.light_m < advanced_m and previous.light_id not in self.crossed):
            self.crossed.add(previous.light_id)
            self.red_violations += 1
            return True
        return False


class CrossingStats:
    """Summarize decisions during each continuous pedestrian conflict."""

    def __init__(self):
        self.encounters = []
        self.active = None
        self.last_action = None
        self.pending = None

    def update(self, info):
        actor_id = info["decision_pedestrian_id"]
        step = info["step"]
        if self.active and self.active["actor_id"] != actor_id:
            self.pending = self.active if self.active["stopped_ticks"] else None
            self.active = None
        if self.pending and info["speed_mps"] > 1.0:
            self.pending["resume_tick"] = step
            self.pending = None
        if not actor_id:
            return
        if not self.active:
            self.active = dict(actor_id=actor_id, first_tick=step, switches=0,
                               stopped_ticks=0, first_stop_m=None, resume_tick=None)
            self.encounters.append(self.active)
            self.last_action = info["action"]
            self.pending = None
        self.active["last_tick"] = step
        self.active["switches"] += int(info["action"] != self.last_action)
        self.last_action = info["action"]
        if info["speed_mps"] < 0.2:
            if not self.active["stopped_ticks"]:
                self.active["first_stop_m"] = round(info["decision_pedestrian_m"], 2)
            self.active["stopped_ticks"] += 1
