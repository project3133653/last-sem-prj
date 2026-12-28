"""Observation-only vigilance and spatial memory for repeated pedestrian encounters."""
import json
import warnings
from fcntl import LOCK_EX, flock
from math import exp, isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

from config import FPS, TARGETS_KMH


def segment(town, waypoint):
    return town, waypoint.road_id, waypoint.lane_id, int(waypoint.s // 10)


class History:
    def __init__(self, town, route, distances, tau_s=1.0, alpha=0.8, eta=0.9, beta=0.65,
                 *, store_path=None):
        self.keys = [segment(town, wp) for wp in route]
        self.distances = distances
        self.decay = exp(-1 / (FPS * tau_s))
        self.alpha, self.eta, self.beta = alpha, eta, beta
        self.store_path = Path(store_path) if store_path is not None else None
        self.memory = {}
        if self.store_path is not None:
            try:
                self.memory, _ = self._read_store()
            except (OSError, ValueError) as error:
                warnings.warn(f"Event memory unavailable at {self.store_path}: {error}", RuntimeWarning)
        self.reset()

    def reset(self):
        self.vigilance = 0.0
        self.observed = {}
        self.tracked = {}
        self.encounters = {}
        self.encounter_end_m = {}
        self.finished = False

    def upcoming(self, progress_m):
        return max((self.memory.get(k, 0) for k, d in zip(self.keys, self.distances)
                    if progress_m <= d <= progress_m + 25), default=0.0)

    def memory_input(self, traffic, progress_m):
        """Use prior events for anticipation until a live conflict is observed."""
        return 0.0 if traffic.pedestrian_id else self.upcoming(progress_m)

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
            if self.store_path is not None:
                if actor not in self.encounters:
                    self.encounters[actor] = dict(
                        segment=list(key),
                        context=dict(pedestrian_m=traffic.pedestrian_m,
                                     roadside_m=traffic.roadside_m,
                                     lead_gap_m=traffic.gap_m if traffic.lead_id else None,
                                     lead_closing_mps=traffic.closing_mps if traffic.lead_id else None,
                                     light_state=traffic.light_state if traffic.light_id else None,
                                     light_m=traffic.light_m if traffic.light_id else None),
                        peak_risk=0.0, actions={}, peak_brake=0.0)
                encounter = self.encounters[actor]
                encounter["peak_risk"] = min(1.0, max(encounter["peak_risk"], traffic.danger))
                self.encounter_end_m[actor] = progress_m + traffic.pedestrian_m

    def record_action(self, traffic, action, brake):
        """Record requests and peak applied brake during an observed conflict."""
        if traffic.pedestrian_id in self.encounters:
            encounter = self.encounters[traffic.pedestrian_id]
            counts = encounter["actions"]
            target = str(TARGETS_KMH[int(action)])
            counts[target] = counts.get(target, 0) + 1
            encounter["peak_brake"] = max(encounter["peak_brake"], float(brake))

    def finish(self, progress_m, *, outcome="incomplete", collision_id=0, save=True):
        ends = dict(zip(self.keys, self.distances))
        passed = {key for key, end in ends.items() if progress_m > end}
        if self.store_path is None:
            self._update(self.memory, passed)
            return
        if self.finished:
            return
        self.finished = True
        for actor, encounter in self.encounters.items():
            encounter["outcome"] = ("collision" if actor == collision_id else
                                    "passed" if progress_m > self.encounter_end_m[actor] else
                                    "incomplete")
            encounter["drive_outcome"] = outcome
        if save:
            self._save_store(passed)
        else:
            self._update(self.memory, passed)

    def _update(self, memory, passed):
        for key in (memory.keys() & passed) - self.observed.keys():
            memory[key] *= self.beta
        for key, severity in self.observed.items():
            old = memory.get(key, 0)
            memory[key] = old + self.eta * severity * (1 - old)

    def _read_store(self):
        try:
            with self.store_path.open() as stream:
                data = json.load(stream)
        except FileNotFoundError:
            return {}, []
        if (not isinstance(data, dict) or data.get("version") != 1
                or not isinstance(data.get("segments"), list)
                or not isinstance(data.get("encounters"), list)):
            raise ValueError("invalid event memory format")
        memory = {}
        for row in data["segments"]:
            if not isinstance(row, dict):
                raise ValueError("invalid segment record")
            key, risk = row.get("segment"), row.get("risk")
            if (not isinstance(key, list) or len(key) != 4 or not isinstance(key[0], str)
                    or any(type(item) is not int for item in key[1:])
                    or type(risk) not in (int, float) or not 0 <= risk <= 1 or not isfinite(risk)):
                raise ValueError("invalid segment or risk")
            memory[tuple(key)] = risk
        for row in data["encounters"]:
            if (not isinstance(row, dict) or not isinstance(row.get("segment"), list)
                    or not isinstance(row.get("context"), dict)
                    or not isinstance(row.get("actions"), dict)
                    or type(row.get("peak_risk")) not in (int, float)
                    or not 0 <= row["peak_risk"] <= 1
                    or row.get("outcome") not in ("passed", "collision", "incomplete")
                    or not isinstance(row.get("drive_outcome"), str)):
                raise ValueError("invalid encounter record")
        return memory, data["encounters"]

    def _save_store(self, passed):
        path = self.store_path
        if not (self.encounters or passed):
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_name(path.name + ".lock").open("a") as lock:
            flock(lock, LOCK_EX)
            try:
                memory, encounters = self._read_store()
            except (OSError, ValueError) as error:
                warnings.warn(f"Event memory left unchanged at {path}: {error}", RuntimeWarning)
                return
            previous = memory.copy()
            self._update(memory, passed)
            if self.encounters or memory != previous:
                data = dict(version=1, segments=[dict(segment=k, risk=v) for k, v in memory.items()],
                            encounters=encounters + list(self.encounters.values()))
                temporary = None
                try:
                    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
                        temporary = Path(stream.name)
                        json.dump(data, stream, indent=2, allow_nan=False)
                        stream.write("\n")
                    temporary.replace(path)
                finally:
                    if temporary is not None:
                        temporary.unlink(missing_ok=True)
            self.memory = memory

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
