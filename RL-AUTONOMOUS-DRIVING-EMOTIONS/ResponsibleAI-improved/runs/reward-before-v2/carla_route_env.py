"""Gymnasium driving baseline. Each action advances one synchronous CARLA tick."""
from dataclasses import asdict
from queue import Queue

import carla
import cv2
import gymnasium as gym
import numpy as np
import pygame

from config import FPS, TARGETS_KMH
from carla_env.driving import Encounters, actuate, assisted_target, command
from carla_env.navigation.controller import PIDLateralController
from carla_env.navigation.planner import compute_route_waypoints
from carla_env.rewards import Reward, base_reward
from carla_env.scenarios import Scenario, raised
from carla_env.state_commons import Encoder, Route, xy
from carla_env.wrappers import sensor_transforms


class CarlaRouteEnv(gym.Env):
    def __init__(self, client, world, args):
        self.world = world
        self.map = world.get_map()
        self.args = args
        self.encoder = Encoder()
        self.observation_space = self.encoder.space
        self.action_space = gym.spaces.Discrete(len(TARGETS_KMH))
        self.reward_fn = Reward()
        self.episode = 0
        self.sensors = []
        self.scenario = self.ego = self.video = self.manager = None
        self.clock = pygame.time.Clock()
        points = self.map.get_spawn_points()
        endpoints = [self.map.get_waypoint(points[i].location) for i in args.route]
        self.route = [wp for wp, _ in compute_route_waypoints(self.map, *endpoints)]
        if len(self.route) < 26:
            raise ValueError("Choose a route with at least 26 waypoints")
        self.path = Route(self.route)
        self.lights = []
        for light in world.get_actors().filter("traffic.traffic_light*"):
            for stop in light.get_stop_waypoints():
                i, distance, lateral = self.path.project(
                    xy(stop.transform.location), count=len(self.route))
                if lateral < 1.6 and self.path.unit[i] @ xy(stop.transform.get_forward_vector()) > 0.7:
                    self.lights.append((distance, light))
        if "traffic" in args.schedule:
            self.manager = client.get_trafficmanager(args.port + 6000)
            self.manager.set_synchronous_mode(True)
        if args.gui:
            pygame.display.init()
            self.display = pygame.display.set_mode((1120, 560))
            pygame.display.set_caption("CARLA | A | Emotion + Fear | " + args.scenario)
        if args.video:
            self.video = cv2.VideoWriter(str(args.output_dir / "replay.avi"),
                                         cv2.VideoWriter_fourcc(*"MJPG"), FPS, (1120, 560))
            if not self.video.isOpened():
                raise RuntimeError("Could not open video recorder")

    def _camera(self, mount, width, height):
        bp = self.world.get_blueprint_library().find("sensor.camera.rgb")
        bp.set_attribute("image_size_x", str(width))
        bp.set_attribute("image_size_y", str(height))
        sensor = self.world.spawn_actor(bp, sensor_transforms[mount], attach_to=self.ego)
        self.sensors.append(sensor)
        frames = Queue()
        sensor.listen(frames.put)
        return frames

    def _collision(self, event):
        if event.actor.id == self.ego_id:
            self.collision_id = event.other_actor.id or -1
            self.collision_type = event.other_actor.type_id

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._cleanup()
        self.episode_seed = seed if seed is not None else self.args.seed + self.episode
        self.mode = self.args.schedule[self.episode % len(self.args.schedule)]
        self.episode += 1
        self.steps = self.index = self.collision_id = 0
        self.collision_type = ""
        self.events = Encounters()
        self.reward_fn.reset()
        library = self.world.get_blueprint_library()
        self.ego = self.world.spawn_actor(library.find("vehicle.tesla.model3"), raised(self.route[0]))
        self.ego_id = self.ego.id
        self.steering = PIDLateralController(self.ego, K_P=1.8, K_D=0.08, K_I=0, dt=1/FPS)
        self.scenario = Scenario(self, self.episode_seed)
        self.scenario.spawn()
        self.world.reset_all_traffic_lights()
        collision = self.world.spawn_actor(library.find("sensor.other.collision"),
                                           carla.Transform(), attach_to=self.ego)
        self.sensors.append(collision)
        collision.listen(self._collision)
        self.camera = self._camera("dashboard", 160, 80)
        self.viewer = self._camera("spectator", 1120, 560) if self.video or self.args.gui else None
        # Settle the suspension before exposing the first observation.
        self.ego.apply_control(carla.VehicleControl(brake=1.0))
        for _ in range(7):
            self.world.tick()
        self.scenario.start()
        observation = self._snapshot(self.world.tick())
        self.events.update(self.traffic)
        print(f"Episode {self.episode}, seed {self.episode_seed}, {self.mode}, "
              f"{len(self.scenario.actors)} traffic actors, gap {self.traffic.gap_m:.1f} m")
        return observation, {}

    @staticmethod
    def _frame(queue, frame):
        image = queue.get(timeout=10)
        while image.frame < frame:
            image = queue.get(timeout=10)
        if image.frame != frame:
            raise RuntimeError(f"Camera frame {image.frame} ahead of simulation {frame}")
        return np.frombuffer(image.raw_data, np.uint8).reshape(image.height, image.width, 4)[:, :, 2::-1]

    def _snapshot(self, frame):
        rgb = self._frame(self.camera, frame)
        if self.viewer:
            self.image = self._frame(self.viewer, frame).copy()
        self.control = self.ego.get_control()
        self.speed_mps = self.ego.get_velocity().length()
        location = xy(self.ego.get_location())
        self.index, self.progress_m, self.deviation_m = self.path.project(location, max(0, self.index-2), 10)
        self.traffic = self.path.traffic(self.ego, self.index, self.progress_m,
                                         self.scenario.actors, self.lights)
        return self.encoder.observe(self, rgb)

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"Expected STOP, SLOW or GO (0..2), got {action}")
        previous = self.traffic
        old_speed, old_progress = self.speed_mps, self.progress_m
        requested = TARGETS_KMH[int(action)]
        if self.args.assist:
            target, reason = assisted_target(requested, old_speed, previous)
            override = target != requested
            throttle, brake = actuate(target, old_speed)
        else:
            target, throttle, brake, override = command(int(action), old_speed, previous,
                                                       self.args.emergency_brake)
            reason = "lead brake" if override else "request"
        waypoint = self.route[min(self.index + 5, len(self.route) - 1)]
        steer = float(self.steering.run_step(waypoint))
        self.scenario.advance()
        self.ego.apply_control(carla.VehicleControl(steer=steer, throttle=throttle, brake=brake))
        self.steps += 1
        frame = self.world.tick()
        observation = self._snapshot(frame)
        advanced = self.progress_m - old_progress
        crossed_red = self.events.crossed_red(previous, advanced)
        outcome = "running"
        if self.collision_id:
            outcome = "collision"
        elif self.deviation_m > 3:
            outcome = "off_route"
        elif self.path.distance[-1] - self.progress_m < 2:
            outcome = "success"
        elif self.steps >= self.args.max_steps:
            outcome = "timeout"
        terminated = outcome in ("success", "collision", "off_route")
        truncated = outcome == "timeout"
        self.events.update(self.traffic, self.collision_id, terminated or truncated)
        base = base_reward(advanced, self.speed_mps, self.deviation_m,
                           self.speed_mps-old_speed, self.traffic, crossed_red, outcome)
        scores = self.reward_fn.score(self, base)
        info = dict(journey=self.episode, scenario=self.mode, seed=self.episode_seed, step=self.steps,
                    frame=frame, elapsed_s=self.steps/FPS, progress_m=self.progress_m,
                    speed_mps=self.speed_mps, deviation_m=self.deviation_m,
                    action=int(action), requested_kmh=requested, assisted=self.args.assist,
                    control_reason=reason, decision_light_state=previous.light_state,
                    decision_light_m=previous.light_m, decision_pedestrian_m=previous.pedestrian_m,
                    target_kmh=target, override=override, throttle=self.control.throttle,
                    brake=self.control.brake, steer=self.control.steer,
                    decision_ttc_s=previous.ttc_s, ttc_s=self.traffic.ttc_s,
                    ttc_valid=self.traffic.ttc_s is not None, danger=self.traffic.danger,
                    collision_id=self.collision_id, collision_type=self.collision_type,
                    crossed_red=crossed_red, outcome=outcome, **asdict(self.traffic), **scores)
        if self.viewer:
            self._display(info)
        return observation, scores["reward"], terminated, truncated, info

    def _display(self, info):
        mode = "ASSISTED" if self.args.assist else "DIRECT"
        light = ("RED", "YELLOW", "GREEN")[self.traffic.light_state] if self.traffic.light_id else "-"
        text = (f"{mode} | {self.mode}   {self.speed_mps*3.6:.1f} km/h   "
                f"Request {info['requested_kmh']}   Target {info['target_kmh']:.1f}   "
                f"{info['control_reason']}   Light {light}   Ped {self.events.pedestrians}")
        cv2.rectangle(self.image, (0, 0), (1120, 40), (18, 32, 42), -1)
        cv2.putText(self.image, text, (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (230, 245, 255), 1, cv2.LINE_AA)
        if self.video:
            self.video.write(cv2.cvtColor(self.image, cv2.COLOR_RGB2BGR))
        if self.args.gui:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    raise KeyboardInterrupt
            pygame.surfarray.blit_array(self.display, self.image.swapaxes(0, 1))
            pygame.display.flip()
            self.clock.tick(FPS)

    def _cleanup(self):
        self.ego_id = None
        if self.scenario:
            self.scenario.close()
        for sensor in self.sensors:
            sensor.stop()
            sensor.destroy()
        self.sensors.clear()
        if self.ego:
            self.ego.destroy()
            self.ego = None

    def close(self):
        self._cleanup()
        if self.manager:
            self.manager.set_synchronous_mode(False)
        if self.video:
            self.video.release()
        if self.args.gui:
            pygame.display.quit()
