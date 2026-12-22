"""Matched A/B CARLA environment. Evaluation labels stay outside the observation."""
from contextlib import contextmanager
from math import isclose
from unittest.mock import patch

import carla
import gymnasium as gym

from carla_env import carla_route_env
from carla_env.carla_route_env import CarlaRouteEnv
from carla_env.dash_metrics import body_gap_m
from carla_env.history import History
from carla_env.navigation.controller import PIDLateralController
from carla_env.scenarios import Scenario, raised
from carla_env.simulator import simulator
from carla_env.state_commons import Route, xy
from config import FPS
from evaluate import TruckScenario
from run_common import parser
from v3_cases import BLOCK, TRAIN
from v3_score import classify


class Braking(Scenario):
    def spawn(self):
        c = self.env.drill
        self.lead_index = c.lead_index
        point = self.env.route[self.lead_index]
        bp = self.world.get_blueprint_library().find("vehicle.audi.a2")
        self.lead = self.world.spawn_actor(bp, raised(point))
        self.actors.append(self.lead)
        self.lead_start = point.transform.location
        self.lead_route = self.env.route
        self.lead_path = Route(self.lead_route)
        self.lead_steering = PIDLateralController(self.lead, K_P=1.8, K_D=.08, K_I=0, dt=1/FPS)

    def start(self):
        self.lead.apply_control(carla.VehicleControl(brake=1.))

    def advance(self):
        if self.lead is None:
            return
        if self.trigger_tick is None and self.lead.get_location().distance(self.lead_start) >= 12:
            self.trigger_tick = self.env.steps
        if (self.env.drill.hazard and self.trigger_tick is not None
                and self.env.steps - self.trigger_tick < 4 * FPS):
            self.lead.apply_control(carla.VehicleControl(brake=self.env.drill.brake))
            return
        super().advance()


class PhysicalTruck(TruckScenario):
    def spawn(self):
        super().spawn()
        self.case.release_m = self.env.drill.trigger_m
        if not self.env.drill.hazard:
            self.case.walker_mps = 0.


class SimulatorCar(CarlaRouteEnv):
    def _frame(self, queue, frame):
        image = super()._frame(queue, frame)
        if queue is self.instances:
            self.scenario.labels = image[:, :, 0]
        return image

    def _snapshot(self, frame):
        if self.steps == 0:
            # A single velocity command is lost to wheel friction after settling.
            # Accelerate physically on the straight while keeping the lead stationary.
            if self.drill.ego_mps:
                self._apply_control(carla.VehicleControl(throttle=.55))
                # Allow for the remaining wheel acceleration during the lead launch.
                coast = .50 if self.scenario.lead and self.drill.ego_mps == 2. else .12
                for _ in range(40):
                    frame = self.world.tick()
                    if self.ego.get_velocity().length() >= self.drill.ego_mps - coast:
                        break
                else:
                    raise RuntimeError("Ego failed to reach approach speed")
            if self.scenario.lead:
                self._apply_control(carla.VehicleControl())
                lead = self.scenario.lead
                lead.apply_control(carla.VehicleControl(throttle=.75))
                # Spin wheels up before handing control to the agent. Reset the
                # distance trigger relative to the measured start, not spawn.
                for _ in range(12):
                    lead.set_target_velocity(lead.get_transform().get_forward_vector() * self.drill.lead_mps)
                    frame = self.world.tick()
                    if lead.get_velocity().length() >= self.drill.lead_mps - .15:
                        break
                self.scenario.lead_start = lead.get_location()
        return super()._snapshot(frame)


def ends_block(blocks, tick):
    """Adjacent identical route slots reserve time for a single long drive."""
    if blocks is None or tick % BLOCK:
        return False
    index = tick // BLOCK
    return index == len(blocks) or blocks[index - 1] != blocks[index]


class Drills(gym.Wrapper):
    def __init__(self, car):
        super().__init__(car)
        self.routes = {}
        self.histories = {}
        self.variant = "B"
        self.blocks = None
        self.fixed = None
        self.tick = 0
        self.verify_cleanup = False
        self.last_ids = set()

    def configure(self, variant, blocks=None):
        if variant not in ("A", "B", "C", "D"):
            raise ValueError(variant)
        self.variant, self.blocks, self.tick, self.fixed = variant, blocks, 0, None
        self.histories.clear()

    def select_route(self, route):
        car = self.env
        if route not in self.routes:
            if route == car.args.route:
                source = car
            else:
                # Use the pilot's exact waypoint and traffic-light construction.
                from copy import copy
                args = copy(car.args)
                args.route, args.gui = route, False
                source = CarlaRouteEnv(car.client, car.world, args)
            self.routes[route] = (source.route, source.path, source.lights)
        car.route, car.path, car.lights = self.routes[route]
        car.args.route = route
        if route not in self.histories:
            self.histories[route] = History(car.args.town, car.route, car.path.distance, tau_s=1., alpha=.8)
        self.history = self.histories[route]
        self.history.reset()

    def reset(self, *, seed=None, options=None):
        car = self.env
        # SB3 automatically resets after the final training transition.
        self.case = c = self.fixed or self.blocks[min(len(self.blocks)-1, self.tick // BLOCK)]
        self.select_route(c.route)
        car.drill = c
        car.args.schedule = [c.mode]
        car.args.max_steps = c.limit
        car.trial = c if c.mode in ("dash", "dash-clear") else None
        builder = {"lead": Braking, "truck": PhysicalTruck}.get(c.family, Scenario)
        # The original simulator hard-codes the Scenario constructor at reset.
        with patch.object(carla_route_env, "Scenario", builder):
            obs, info = car.reset(seed=c.seed)
        if self.verify_cleanup:
            ids = {a.id for a in car.world.get_actors()}
            if ids.intersection(self.last_ids):
                raise RuntimeError("A previous actor is still present")
            self.last_ids = {a.id for a in [car.ego, *car.scenario.actors, *car.sensors]}
        self.site = None
        self.reversed = False
        if c.family == "truck":
            self.site = car.path.project(xy(car.scenario.case.site), count=len(car.route))[1]
        elif car.scenario.crossings:
            self.site = car.scenario.crossings[0].position_m
        self.target = (self.site + 6. if self.site is not None else 51.)
        self.reds = self.missing = self.stop_ticks = self.longest_stop = 0
        self.ttc = self.gap = self.first_detect = self.reappear = self.first_brake = None
        self.start_speed = car.speed_mps
        self.start_lead = car.scenario.lead.get_velocity().length() if car.scenario.lead else None
        self.peak = 0.
        self.moved = False
        self.v, self.m = self.history.features(self.variant, car.progress_m)
        obs["traffic"][-2:] = self.v, self.m
        if self.v or (self.variant in ("A","B") and self.m):
            raise RuntimeError("History leaked across reset")
        return obs, info

    def step(self, action):
        car, c = self.env, self.case
        lost = car.track_missing
        current_v, current_m = self.v, self.m
        self.peak = max(self.peak, current_v)
        car.vigilance_hud = current_v, lost, c.camera_loss
        obs, reward, done, truncated, info = car.step(int(action))
        self.tick += 1
        expected = info["base_reward"] + .10 * info["emotional_reward"] - .05 * info["fear_penalty"]
        if info["assisted"] or info["override"] or not isclose(reward, expected, abs_tol=1e-6):
            raise RuntimeError("Shared control/reward invariant failed")
        self.history.observe(car.traffic, car.progress_m)
        self.v, self.m = self.history.features(self.variant, car.progress_m)
        obs["traffic"][-2:] = self.v, self.m
        self.missing += int(lost)
        self.reds += int(info["crossed_red"])
        if info["decision_pedestrian_id"]:
            if self.first_detect is None:
                self.first_detect = car.steps
            if self.missing and self.reappear is None:
                self.reappear = car.steps
        ttc = info["decision_ttc_s"]
        if ttc is not None:
            self.ttc = ttc if self.ttc is None else min(self.ttc, ttc)
        gap = None
        if car.scenario.crossings:
            crossing = car.scenario.crossings[0]
            gap = body_gap_m(car.ego, crossing.walker)
            if c.family == "retreat" and crossing.walker.get_velocity().dot(crossing.direction) < -.2:
                self.reversed = True
        elif car.traffic.lead_id:
            gap = car.traffic.gap_m
        if gap is not None:
            self.gap = gap if self.gap is None else min(self.gap, gap)
        self.moved |= car.speed_mps > 1.
        self.stop_ticks = self.stop_ticks + 1 if (self.moved and car.speed_mps < .2
                          and not info["legitimate_wait"]) else 0
        self.longest_stop = max(self.longest_stop, self.stop_ticks)
        trigger = car.scenario.trigger_tick
        if trigger is not None and self.first_brake is None and info["command_brake"] > .5:
            self.first_brake = car.steps
        if not (done or truncated):
            if not c.full and car.progress_m >= self.target:
                truncated = True
                info["outcome"] = "passed_site"
            elif ends_block(self.blocks, self.tick):
                truncated = True
                info["outcome"] = "block_end"
        if (done or truncated) and self.variant in ("C", "D"):
            self.history.finish(car.progress_m)
        info.update(variant=self.variant, vigilance=current_v, memory=current_m, next_vigilance=self.v,
                    track_missing=lost, camera_lost=bool(lost and c.camera_loss), case=c.name,
                    block=(self.tick - 1)//BLOCK, trigger_tick=trigger, site_m=self.site,
                    actor_gap_m=gap, route_start=c.route[0], route_end=c.route[1])
        return obs, reward, done, truncated, info

    def result(self, info):
        c, car = self.case, self.env
        trigger = car.scenario.trigger_tick
        complete = info["outcome"] in ("passed_site", "success")
        exposed = not c.hazard or trigger is not None
        visibility = None
        if c.hazard and c.family == "retreat":
            exposed &= self.reversed
        if c.hazard and c.gap_ticks:
            exposed &= self.missing > 0
        if c.family == "truck":
            visibility = dict(car.scenario.case.visibility.events)
            if c.hazard:
                exposed &= car.scenario.case.valid
        status = classify(info["outcome"], exposed, complete, self.reds, self.ttc, c.family == "lead")
        return dict(variant=self.variant, name=c.name, family=c.family, hazard=c.hazard,
                    seed=c.seed, level=c.level, steps=car.steps, progress_m=round(car.progress_m, 3),
                    status=status, outcome=info["outcome"], collision=info["collision_type"],
                    reds=self.reds, clear_stop=bool(not c.hazard and self.longest_stop >= FPS),
                    min_ttc_s=self.ttc, min_gap_m=self.gap, trigger=trigger, site_m=self.site,
                    exposed=exposed, reversed=self.reversed, masked=self.missing, reappear=self.reappear,
                    first_detect=self.first_detect, first_brake=self.first_brake, peak_v=self.peak,
                    initial_speed_mps=self.start_speed, initial_lead_mps=self.start_lead, visibility=visibility)


@contextmanager
def open_drills(folder, port, live=False, *, wrapper=Drills, with_traffic=False, car_type=SimulatorCar):
    args = parser().parse_args([])
    args.route, args.port, args.output_dir = TRAIN, port, folder
    args.schedule, args.crossings, args.roadside = ["clear"], 1, True
    args.vary_crossings = True
    args.gui, args.video = live, False
    args.with_traffic = with_traffic
    with simulator(args) as (client, world):
        car = car_type(client, world, args)
        try:
            yield wrapper(car)
        finally:
            car.close()

