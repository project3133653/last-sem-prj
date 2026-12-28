"""Gymnasium driving baseline. Each action advances one synchronous CARLA tick."""
from dataclasses import asdict
from queue import Queue

import carla
import cv2
import gymnasium as gym
import numpy as np
import pygame

from config import FPS, TARGETS_KMH
from carla_env.history import ConfirmTrack, TrackingGap
from carla_env.driving import Encounters, actuate, assisted_target, command
from carla_env.navigation.controller import PIDLateralController
from carla_env.navigation.planner import compute_route_waypoints
from carla_env.occlusion import visible_actors, visibility
from carla_env.rewards import Reward, combine_terms, reward_terms
from carla_env.scenarios import Scenario, raised
from carla_env.state_commons import Encoder, Route, xy
from carla_env.wrappers import sensor_transforms


def draw_status(image, town, mode, scenario, cars, info, encounters):
    light = ("RED", "YELLOW", "GREEN")[info["light_state"]] if info["light_id"] else "-"
    traffic = f" + {cars} cars" if cars else ""
    control = f"Target {info['target_kmh']:.1f}"
    if info["override"] or info["assisted"]:
        control = f"Request {info['requested_kmh']}   {control}   {info['control_reason']}"
    text = (f"{town} | {mode} | {scenario}{traffic}   {info['speed_mps']*3.6:.1f} km/h   "
            f"{control}   Light {light}   Ped {encounters}")
    font = cv2.FONT_HERSHEY_SIMPLEX
    width = cv2.getTextSize(text, font, 0.65, 1)[0][0]
    scale = 0.65 * min(1, (image.shape[1] - 32) / width)
    cv2.rectangle(image, (0, 0), (image.shape[1], 40), (18, 32, 42), -1)
    cv2.putText(image, text, (14, 27), font, scale, (230, 245, 255), 1, cv2.LINE_AA)


def draw_pair_status(image, info, condition):
    """Show the driver's decision-time cues only on the observer display."""
    cue = "No pedestrian cue"
    if info["decision_pedestrian_id"]:
        cue = f"Crossing   {info['decision_pedestrian_m']:.1f} m"
    elif info["decision_roadside_m"] < 60:
        cue = f"Roadside   {info['decision_roadside_m']:.1f} m"
    action = ("STOP", "SLOW", "GO")[info["action"]]
    title = "Paired crossing" if condition == "cross" else "Curbside control"
    color = (111, 226, 204)
    if info["outcome"] != "running":
        title = info["outcome"].replace("_", " ").upper()
        if info["outcome"] == "collision":
            title = "Pedestrian collision" if info["collision_type"].startswith("walker.") else "Collision"
            color = (255, 126, 101)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.rectangle(image, (10, 460), (390, 550), (18, 32, 42), -1)
    cv2.putText(image, "PPO+BC   /   " + title, (22, 485), font, .60, color, 2, cv2.LINE_AA)
    cv2.putText(image, f"{action}    Brake {info['brake']:.0%}    {info['elapsed_s']:.1f} s",
                (22, 511), font, .56, (242, 245, 250), 1, cv2.LINE_AA)
    cv2.putText(image, cue, (22, 537), font, .56, (242, 245, 250), 1, cv2.LINE_AA)


class CarlaRouteEnv(gym.Env):
    def __init__(self, client, world, args):
        self.client = client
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
        if any(i < 0 or i >= len(points) for i in args.route):
            raise ValueError(f"{args.town} spawn indices must be between 0 and {len(points)-1}")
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
        if args.with_traffic or "traffic" in args.schedule:
            self.manager = client.get_trafficmanager(args.port + 6000)
            self.manager.set_synchronous_mode(True)
        if args.gui:
            pygame.display.init()
            self.display = pygame.display.set_mode((1120, 560))
            pygame.display.set_caption(f"CARLA | {args.town} | A | Emotion + Fear | {args.scenario}")
        if args.video:
            self.video = cv2.VideoWriter(str(args.output_dir / "replay.avi"),
                                         cv2.VideoWriter_fourcc(*"MJPG"), FPS, (1120, 560))
            if not self.video.isOpened():
                raise RuntimeError("Could not open video recorder")

    def _camera(self, mount, width, height, kind="rgb"):
        bp = self.world.get_blueprint_library().find("sensor.camera." + kind)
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
        self.confirm = ConfirmTrack(getattr(self.args, "confirm_ticks", 1))
        self.track = TrackingGap(self.trial.gap_ticks) if getattr(self, "trial", None) else None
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
        self.van_camera = None
        if getattr(self.args, "van_caution_camera", False):
            from van_caution import DASHBOARD_SIZE

            self.van_camera = self._camera("dashboard", *DASHBOARD_SIZE)
        self.instances = (self._camera("dashboard", 160, 80, "instance_segmentation")
                          if self.mode == "occluded" else None)
        self.visibility = {}
        self.instance_sensor = self.sensors[-1] if self.instances else None
        self.viewer = self._camera("spectator", 1120, 560) if self.video or self.args.gui else None
        # Settle the suspension before exposing the first observation.
        self._apply_control(carla.VehicleControl(brake=1.0))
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
        if self.van_camera is not None:
            self.van_rgb = self._frame(self.van_camera, frame)
        actors = self.scenario.actors
        if self.instances:
            mask = self._frame(self.instances, frame)
            inverse = self.instance_sensor.get_transform().get_inverse_matrix()
            # Only the parked vans and walkers belong to the visibility test.
            targets = self.scenario.parked + [c.walker for c in self.scenario.crossings]
            self.visibility = visibility(mask, inverse, targets)
            actors = visible_actors(actors, self.confirm.filter(self.visibility))
            self.dashboard = rgb.copy()
        if self.viewer:
            self.image = self._frame(self.viewer, frame).copy()
        self.control = self.ego.get_control()
        self.speed_mps = self.ego.get_velocity().length()
        location = xy(self.ego.get_location())
        self.index, self.progress_m, self.deviation_m = self.path.project(location, max(0, self.index-2), 10)
        self.track_missing = bool(self.track and self.track.suppress())
        if self.track_missing:
            if getattr(self.trial, "camera_loss", False):
                rgb = np.zeros_like(rgb)
            actors = [a for a in actors if not a.type_id.startswith("walker.")]
        self.traffic = self.path.traffic(self.ego, self.index, self.progress_m,
                                         actors, self.lights,
                                         roadside=self.args.roadside)
        if self.track:
            self.track.detect(self.traffic)
        return self.encoder.observe(self, rgb)

    def _apply_control(self, control):
        # Wait for the command to reach the server. The environment alone ticks.
        command = carla.command.ApplyVehicleControl(self.ego_id, control)
        response, = self.client.apply_batch_sync([command], False)
        if response.error:
            raise RuntimeError(f"CARLA rejected ego control: {response.error}")

    def _speed_command(self, action, speed_mps, traffic):
        requested = TARGETS_KMH[int(action)]
        # Policy STOP uses the same brake pressure in both modes. Stops
        # forced by an assistance rule still get immediate full braking.
        if self.args.assist and requested != 0:
            target, reason = assisted_target(requested, speed_mps, traffic)
            override = target != requested
            throttle, brake = actuate(target, speed_mps)
        else:
            target, throttle, brake, override = command(
                int(action), speed_mps, traffic, self.args.emergency_brake,
                original_braking=getattr(self.args, "original_braking", False),
            )
            reason = "lead brake" if override else "request"
            if requested == 0 and brake < 1.0:
                reason = "red approach"
        return target, throttle, brake, override, reason

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"Expected STOP, SLOW or GO (0..2), got {action}")
        previous = self.traffic
        self.decision_pixels = self.visibility
        old_speed, old_progress = self.speed_mps, self.progress_m
        requested = TARGETS_KMH[int(action)]
        target, throttle, brake, override, reason = self._speed_command(action, old_speed, previous)
        waypoint = self.route[min(self.index + 5, len(self.route) - 1)]
        steer = float(self.steering.run_step(waypoint))
        self.scenario.advance()
        self._apply_control(carla.VehicleControl(steer=steer, throttle=throttle, brake=brake))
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
        terms = reward_terms(advanced, self.speed_mps, self.deviation_m,
                             self.speed_mps - old_speed, self.traffic, crossed_red, outcome,
                             decision=previous, throttle=throttle)
        scores = self.reward_fn.score(self, combine_terms(terms))
        info = dict(journey=self.episode, scenario=self.mode, seed=self.episode_seed, step=self.steps,
                    frame=frame, elapsed_s=self.steps/FPS, progress_m=self.progress_m,
                    speed_mps=self.speed_mps, deviation_m=self.deviation_m,
                    action=int(action), requested_kmh=requested, assisted=self.args.assist,
                    walker_pixels=sum(self.decision_pixels.get(c.walker.id, 0) for c in self.scenario.crossings),
                    van_pixels=sum(self.decision_pixels.get(v.id, 0) for v in self.scenario.parked),
                    decision_speed_mps=old_speed, decision_roadside_m=previous.roadside_m,
                    control_reason=reason, decision_light_state=previous.light_state,
                    decision_light_m=previous.light_m, decision_pedestrian_id=previous.pedestrian_id,
                    decision_pedestrian_m=previous.pedestrian_m,
                    target_kmh=target, override=override, command_throttle=throttle,
                    command_brake=brake, throttle=self.control.throttle,
                    brake=self.control.brake, steer=self.control.steer,
                    decision_ttc_s=previous.ttc_s, ttc_s=self.traffic.ttc_s,
                    ttc_valid=self.traffic.ttc_s is not None, danger=self.traffic.danger,
                    collision_id=self.collision_id, collision_type=self.collision_type,
                    crossed_red=crossed_red, outcome=outcome, **asdict(self.traffic), **terms, **scores)
        if self.viewer:
            self._display(info)
        return observation, scores["reward"], terminated, truncated, info

    def _display(self, info):
        mode = "ASSISTED" if self.args.assist else "DIRECT"
        cars = len(self.scenario.autopilot_vehicles) if self.args.with_traffic else 0
        scenario = self.mode
        if getattr(self.args, "pair_site", None):
            start, end = self.args.route
            scenario = f"Route {start} -> {end}"
        draw_status(self.image, self.args.town, mode, scenario, cars, info, self.events.pedestrians)
        if hasattr(self, "vigilance_hud"):
            v, missing, camera_loss = self.vigilance_hud
            channel = ("camera + track lost" if camera_loss else "track lost") if missing else "live"
            text = f"Decision input   {channel}    |    Vigilance {v:.2f}"
            cv2.rectangle(self.image, (0, 40), (670, 79), (18, 32, 42), -1)
            cv2.putText(self.image, text, (14, 67), cv2.FONT_HERSHEY_SIMPLEX, .68,
                        (255, 190, 90) if missing else (205, 235, 255), 2, cv2.LINE_AA)
        if self.instances:
            self.image[390:550, 790:1110] = cv2.resize(self.dashboard, (320, 160))
        pair = getattr(self.args, "blind_pair", None)
        if pair:
            draw_pair_status(self.image, info, pair)
        if self.video:
            self.video.write(cv2.cvtColor(self.image, cv2.COLOR_RGB2BGR))
        if self.args.gui:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    raise KeyboardInterrupt
            pygame.surfarray.blit_array(self.display, self.image.swapaxes(0, 1))
            pygame.display.flip()
            self.clock.tick(FPS)
            if pair and info["outcome"] != "running":
                # Leave the result visible without ticking the simulation again.
                for _ in range(5 * FPS):
                    if pygame.event.get([pygame.QUIT, pygame.KEYDOWN]):
                        break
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
            # Release the private Traffic Manager while its server is still alive.
            self.manager.shut_down()
            self.manager = None
        if self.video:
            self.video.release()
        if self.args.gui:
            pygame.display.quit()
