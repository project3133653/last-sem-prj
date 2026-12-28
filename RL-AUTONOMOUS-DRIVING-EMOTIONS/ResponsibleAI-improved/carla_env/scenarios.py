"""Episode-owned actors. Only the environment advances the simulation."""
from dataclasses import dataclass
import random
import carla

from config import FPS
from carla_env.state_commons import Route, xy
from carla_env.navigation.controller import PIDLateralController


def raised(waypoint, height=0.35):
    transform = waypoint.transform
    transform.location.z += height
    return transform


def crossing_sites(route, distances, stop_lines, count, blocked=(), offsets=()):
    """Find separated straight approaches, avoiding junctions and stop lines."""
    length = distances[-1]
    candidates = []
    for i in range(3, len(route) - 3):
        position = distances[i]
        if i in blocked or position < 22 or length - position < 10:
            continue
        if any(abs(position - stop) < 8 for stop in stop_lines):
            continue
        section = route[i-3:i+4]
        if any(w.is_junction for w in section):
            continue
        forward = xy(route[i].transform.get_forward_vector())
        if all(forward @ xy(w.transform.get_forward_vector()) > 0.98 for w in section):
            candidates.append(i)
    indices = []
    for site in range(count):
        # Reserve space for later crossings even on short routes.
        earliest = distances[indices[-1]] + 28 if indices else 22
        latest = length - 10 - 28 * (count - site - 1)
        choices = [i for i in candidates if earliest <= distances[i] <= latest]
        if not choices:
            raise ValueError(f"Route cannot fit {count} crossings. Reduce --crossings or change --route.")
        ideal = 24.0 if count == 1 else length * (site + 1) / (count + 1)
        if offsets:
            ideal += offsets[site]
        indices.append(min(choices, key=lambda i: abs(distances[i] - ideal)))
    return indices


def dash_settings(rng):
    """Random curb, trigger distance from the ego centre, and run speed."""
    return rng.choice(("left", "right")), rng.uniform(5.6, 9.2), rng.uniform(3.8, 5.5)


@dataclass
class Crossing:
    walker: carla.Walker
    direction: carla.Vector3D
    position_m: float
    trigger_tick: int = None
    trigger_distance_m: float = 16.0
    speed_mps: float = 1.5
    side: str = "right"
    walk_ticks: int = FPS * 5
    van: object = None
    retreat_ticks: int = None
    fixed_trigger_tick: int = None

    def advance(self, steps, progress_m):
        ready = (progress_m >= self.position_m - self.trigger_distance_m
                 if self.fixed_trigger_tick is None else steps >= self.fixed_trigger_tick)
        if self.trigger_tick is None and ready:
            self.trigger_tick = steps
        walking = self.trigger_tick is not None and steps - self.trigger_tick < self.walk_ticks
        retreat = walking and self.retreat_ticks and steps - self.trigger_tick >= self.retreat_ticks
        if retreat and steps - self.trigger_tick >= 2 * self.retreat_ticks:
            walking = False
        self.walker.apply_control(carla.WalkerControl(
            direction=self.direction * -1.0 if retreat else self.direction,
            speed=self.speed_mps if walking else 0.0))


class Scenario:
    def __init__(self, env, seed):
        self.env = env
        self.world = env.world
        self.rng = random.Random(seed)
        self.seed = seed
        self.actors = []
        self.autopilot_vehicles = []
        self.parked = []
        self.waiting_walker = None
        self.trigger_tick = None
        self.lead = None
        self.crossings = []

    def spawn(self):
        # Reserve pedestrian sites, parked vans and scripted leads first.
        if self.env.mode not in ("traffic", "clear"):
            self._spawn_hazards()
            if getattr(self.env.args, "blind_pair", None):
                self._spawn_blind_pair()
        if self.env.mode == "traffic" or self.env.args.with_traffic:
            self._spawn_traffic()

    def _spawn_blind_pair(self):
        """Add a visible crossing 12 m upstream of the last parked van."""
        env = self.env
        runner = self.crossings[-1]
        position_m = runner.position_m - 12.0
        index = min(range(len(env.route)), key=lambda i: abs(env.path.distance[i] - position_m))
        transform = raised(env.route[index], 0.7)
        right = transform.get_right_vector()
        transform.location += right * 3.45
        walker = self.world.spawn_actor(
            self.world.get_blueprint_library().find("walker.pedestrian.0001"), transform)
        self.actors.append(walker)
        warning = Crossing(walker, right * -1.0, float(env.path.distance[index]),
                           trigger_distance_m=11.0, speed_mps=3.6, walk_ticks=round(FPS * 8.5 / 3.6))
        self.crossings.insert(-1, warning)

        # Both visits have the same actors. Only the last walker's motion differs.
        runner.trigger_distance_m = 4.6
        runner.speed_mps = 5.2
        runner.walk_ticks = round(FPS * 8.5 / runner.speed_mps)
        self.waiting_walker = runner.walker if env.args.blind_pair == "wait" else None
        print(f"Paired crossings at {warning.position_m:.1f} and {runner.position_m:.1f} m")

    def _spawn_traffic(self):
        env = self.env
        env.manager.set_random_device_seed(self.seed)
        # Independent streams let the same seed reproduce the walker setup.
        rng = random.Random(self.seed)
        points = list(env.map.get_spawn_points())
        rng.shuffle(points)
        library = self.world.get_blueprint_library()
        models = ["vehicle.audi.a2", "vehicle.nissan.micra", "vehicle.mini.cooper_s",
                  "vehicle.tesla.model3", "vehicle.audi.tt", "vehicle.toyota.prius"]
        reserved = [a.get_location() for a in self.actors]
        if self.crossings:
            # Prefer streets around the route, including cross streets. Preserve
            # the seeded shuffle within each group, then fill from the rest.
            route = [wp.transform.location for wp in env.route[::8]]
            points.sort(key=lambda p: not any(p.location.distance(q) < 30 for q in route))
        for point in points:
            if point.location.distance(env.route[0].transform.location) < 15:
                continue
            if any(point.location.distance(q) < 8 for q in reserved):
                continue
            car = self.world.try_spawn_actor(library.find(rng.choice(models)), point)
            if car:
                self.actors.append(car)
                car.set_autopilot(True, env.manager.get_port())
                self.autopilot_vehicles.append(car)
            if len(self.autopilot_vehicles) >= env.args.vehicles:
                break
        if not self.autopilot_vehicles:
            raise RuntimeError("No traffic could spawn")
        print(f"Traffic Manager vehicles: {len(self.autopilot_vehicles)}/{env.args.vehicles}")

    def _spawn_hazards(self):
        env = self.env
        mode = env.mode
        library = self.world.get_blueprint_library()
        if mode.startswith("lead"):
            self.lead = self.world.spawn_actor(library.find("vehicle.audi.a2"), raised(env.route[14]))
            self.actors.append(self.lead)
            self.lead_steering = PIDLateralController(
                self.lead, K_P=1.8, K_D=0.08, K_I=0, dt=1/FPS)
            self.lead_start = env.route[14].transform.location
            # The lead must continue beyond the ego finish instead of turning back.
            self.lead_route = list(env.route)
            for _ in range(40):
                successors = self.lead_route[-1].next(1.0)
                if not successors:
                    break
                self.lead_route.append(successors[0])
            self.lead_path = Route(self.lead_route)
            self.lead_index = 14
        elif mode in ("crossing", "dash", "dash-clear", "occluded", "parked"):
            dash = mode != "crossing"
            stops = [distance for distance, _ in env.lights]
            # Preserve the original controlled training fixture on the old route.
            blocked = set()
            vary = dash or env.args.vary_crossings
            offsets = [self.rng.uniform(-12, 12) for _ in range(env.args.crossings)] if vary else []
            if dash and env.args.crossings == 1:
                offsets = [self.rng.uniform(0, 34)]
                if mode in ("occluded", "parked") and env.args.town == "Town02" and tuple(env.args.route) == (28, 83):
                    # Stay clear of the entry bend and the following junction.
                    offsets = [28 + offsets[0] * 0.38]
            if mode in ("occluded", "parked"):
                # A van needs a straight segment along its entire length.
                for k in range(8, len(env.route)):
                    heading = xy(env.route[k].transform.get_forward_vector())
                    if any(w.is_junction or heading @ xy(w.transform.get_forward_vector()) < 0.995
                           for w in env.route[k-8:k]):
                        blocked.add(k)
            trial = getattr(env, "trial", None)
            if trial:
                offsets = [trial.site_m - 24.]
            pair_m = getattr(env.args, "pair_position_m", None)
            if pair_m is not None:
                # The single-site search uses 24 m as its reference position.
                offsets = [pair_m - 24.0]
            # Keep dash randomization matched. No trigger details go to the actor.
            pending = None
            while (len(self.parked) if mode == "parked" else len(self.crossings)) < env.args.crossings:
                if (not vary and env.args.town == "Town02" and env.args.crossings == 1
                        and tuple(env.args.route) == (0, 72) and not blocked):
                    sites = [24]
                else:
                    sites = crossing_sites(env.route, env.path.distance, stops, env.args.crossings, blocked, offsets)
                i = sites[len(self.parked) if mode == "parked" else len(self.crossings)]
                transform = raised(env.route[i], 0.7)
                right = transform.get_right_vector()
                if pending is None or mode not in ("occluded", "parked"):
                    pending = dash_settings(self.rng) if dash else ("right", 16, 1.5)
                side, trigger, speed = pending
                if trial:
                    self.study_site_m = float(env.path.distance[i])
                    side, trigger, speed = trial.side, trial.trigger_m, trial.speed_mps
                if pair_m is not None:
                    if abs(env.path.distance[i] - pair_m) > 0.6:
                        raise RuntimeError(f"Cannot place the fixed crossing at {pair_m} m on {env.args.town}")
                    side = "right"
                if side == "left":
                    right = right * -1.0
                walker = None
                if mode != "parked":
                    transform.location += right * (3.45 if mode == "occluded" else 3.2)
                    walker = self.world.try_spawn_actor(library.find("walker.pedestrian.0001"), transform)
                    if walker is None:
                        blocked.add(i)
                        continue
                    self.actors.append(walker)
                van = None
                if mode in ("occluded", "parked"):
                    parking = raised(env.route[i], 0.45)
                    parking.location += right * 2.72 - parking.get_forward_vector() * 4.15
                    van = self.world.try_spawn_actor(library.find("vehicle.mercedes.sprinter"), parking)
                    if van is None:
                        if walker is not None:
                            self.world.tick()
                            walker.destroy()
                            self.actors.remove(walker)
                        blocked.add(i)
                        continue
                    self.actors.append(van)
                    van.apply_control(carla.VehicleControl(hand_brake=True, brake=1.0))
                    if mode == "parked":
                        self.parked.append(van)
                        pending = None
                        continue
                pending = None
                if van is not None:
                    self.parked.append(van)
                crossing = Crossing(walker, right * -1.0, float(env.path.distance[i]))
                crossing.van = van
                if trial and trial.kind == "retreat":
                    crossing.retreat_ticks = 4
                if dash:
                    crossing.side = side
                    crossing.trigger_distance_m = trigger
                    crossing.speed_mps = speed
                    crossing.walk_ticks = round(FPS * 8.5 / speed)
                elif vary:
                    crossing.trigger_distance_m = self.rng.uniform(15, 20)
                    crossing.speed_mps = self.rng.uniform(1.25, 1.8)
                self.crossings.append(crossing)
            print("Crossing sites (m)", [round(site.position_m, 1) for site in self.crossings])

    def start(self):
        if self.lead:
            self.lead.set_target_velocity(self.lead.get_transform().get_forward_vector() * 5.0)

    def advance(self):
        env = self.env
        if self.lead:
            distance_m = self.lead.get_location().distance(self.lead_start)
            if distance_m >= 12 and self.trigger_tick is None:
                self.trigger_tick = env.steps
            braking = (env.mode == "lead" and self.trigger_tick is not None
                       and env.steps - self.trigger_tick < FPS * 4)
            speed = self.lead.get_velocity().length()
            throttle = 0 if braking else min(0.65, max(0, 0.45 * (7.8 - speed)))
            if braking:
                self.lead.apply_control(carla.VehicleControl(brake=1.0))
                return
            # Follow the same route after the initial straight.
            self.lead_index, _, _ = self.lead_path.project(
                xy(self.lead.get_location()), max(0, self.lead_index - 2), 10)
            if self.lead_index + 5 >= len(self.lead_route):
                self.actors.remove(self.lead)
                self.lead.destroy()
                self.lead = None
                return
            target = self.lead_route[self.lead_index + 5]
            steer = float(self.lead_steering.run_step(target))
            self.lead.apply_control(carla.VehicleControl(throttle=throttle, steer=steer))
        if env.mode == "dash-clear":
            return
        for crossing in self.crossings:
            if crossing.walker is self.waiting_walker:
                continue
            crossing.advance(env.steps, env.progress_m)
            if self.trigger_tick is None:
                self.trigger_tick = crossing.trigger_tick

    def close(self):
        # The manager exists for the entire schedule, including pedestrian episodes.
        if self.autopilot_vehicles:
            for car in self.autopilot_vehicles:
                if car.is_alive:
                    car.set_autopilot(False, self.env.manager.get_port())
            self.world.tick()
            self.autopilot_vehicles.clear()
        for actor in self.actors:
            if actor.is_alive:
                actor.destroy()
        self.actors.clear()
        self.crossings.clear()
        self.parked.clear()
