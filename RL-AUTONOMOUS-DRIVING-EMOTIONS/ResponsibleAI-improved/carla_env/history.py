"""Observation-only vigilance and spatial memory for repeated pedestrian trials."""
from math import exp

from config import FPS


def segment(town, waypoint):
    return town, waypoint.road_id, waypoint.lane_id, int(waypoint.s // 10)


class History:
    def __init__(self, town, route, distances, tau_s=1.0, alpha=0.8, eta=0.9, beta=0.65):
        self.keys = [segment(town, wp) for wp in route]
        self.distances = distances
        self.decay = exp(-1 / (FPS * tau_s))
        self.alpha, self.eta, self.beta = alpha, eta, beta
        self.memory = {}
        self.reset()

    def reset(self):
        self.vigilance = 0.0
        self.observed = {}
        self.tracked = {}

    def upcoming(self, progress_m):
        return max((self.memory.get(k, 0) for k, d in zip(self.keys, self.distances)
                    if progress_m <= d <= progress_m + 25), default=0.0)

    def observe(self, traffic, progress_m):
        """Update only from this tick's policy-visible, route-relative measurements."""
        self.vigilance = min(1., self.vigilance * self.decay + self.alpha * traffic.danger)
        actor = traffic.pedestrian_id
        if actor:
            if actor not in self.tracked:
                location = progress_m + traffic.pedestrian_m
                i = min(range(len(self.keys)), key=lambda j: abs(self.distances[j] - location))
                self.tracked[actor] = self.keys[i]
            key = self.tracked[actor]
            self.observed[key] = max(self.observed.get(key, 0), traffic.danger)

    def finish(self, progress_m):
        # Commit once per visited site. Do not forget on an incomplete approach.
        ends = dict(zip(self.keys, self.distances))
        for key, risk in list(self.memory.items()):
            if key not in self.observed and key in ends and progress_m > ends[key]:
                self.memory[key] = self.beta * risk
        for key, severity in self.observed.items():
            old = self.memory.get(key, 0)
            self.memory[key] = old + self.eta * severity * (1 - old)

    def features(self, variant, progress_m):
        return (self.vigilance if variant in ("B", "D") else 0.,
                self.upcoming(progress_m) if variant in ("C", "D") else 0.)


class TrackingGap:
    """Drop the structured track after two detected frames. RGB remains live."""
    def __init__(self, duration):
        self.duration = duration
        self.seen = self.hidden = 0

    def suppress(self):
        if self.seen >= 2 and self.hidden < self.duration:
            self.hidden += 1
            return True
        return False

    def detect(self, traffic):
        self.seen += int(bool(traffic.pedestrian_id))


class ConfirmTrack:
    """Require consecutive visible frames before releasing structured detections."""
    def __init__(self, frames):
        self.frames = frames
        self.streak = {}

    def filter(self, pixels):
        for actor_id, count in pixels.items():
            self.streak[actor_id] = self.streak.get(actor_id, 0) + 1 if count else 0
        return {actor: count if self.streak[actor] >= self.frames else 0
                for actor, count in pixels.items()}
