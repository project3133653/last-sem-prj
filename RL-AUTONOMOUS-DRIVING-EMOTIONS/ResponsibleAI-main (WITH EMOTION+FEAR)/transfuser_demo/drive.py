"""Watch one frozen TransFuser++ checkpoint drive a Town02 route."""
import argparse
from contextlib import ExitStack
import csv
from datetime import datetime
import json
import os
from queue import Queue, Empty
import signal
import sys

import carla
import cv2
import numpy as np
import pygame

from prepare import LOCAL, MODEL, REV, verify
from server import simulator
from crossing_replay import Replay, LAYOUTS
from truck_crossing import TruckCrossing

FPS = 20
SIZE = (1024, 512)
LIDAR = dict(range=85, rotation_frequency=10, channels=64, upper_fov=10,
             lower_fov=-30, points_per_second=600000, atmosphere_attenuation_rate=0.004,
             dropoff_general_rate=0.45, dropoff_intensity_limit=0.8, dropoff_zero_intensity=0.4)


def make_plan(agent, world_map, start, end):
    from nav_planner import interpolate_trajectory
    gps, route = interpolate_trajectory(world_map, [start.location, end.location], max_len=1200)
    if len(route) < 10:
        raise ValueError("Choose two distinct, connected spawn points")
    # Leaderboard sends sparse waypoints at maneuvers and at most ~200 m apart.
    indices = [0]
    gap_m = 0.
    for i in range(1, len(route)):
        pose, option = route[i]
        previous, last_option = route[i - 1]
        if (option.name.startswith("CHANGELANE") or gap_m > 200 or i == len(route) - 1
                or (option != last_option and not last_option.name.startswith("CHANGELANE"))):
            indices.append(i)
            gap_m = 0.
        else:
            gap_m += pose.location.distance(previous.location)
    agent._global_plan = [gps[i] for i in indices]
    agent._global_plan_world_coord = [route[i] for i in indices]
    return route[-1][0].location


def attach(world, car, spec, stack):
    blueprint = world.get_blueprint_library().find(spec["type"])
    if spec["type"].startswith("sensor.camera."):
        settings = dict(image_size_x=spec["width"], image_size_y=spec["height"], fov=spec["fov"])
    elif spec["id"] == "lidar":
        settings = LIDAR
    else:
        # Emit once per synchronous tick. An independent 0.05 s IMU timer
        # can skip a frame due to floating point drift.
        settings = dict(sensor_tick=0.0)
    for name, value in settings.items():
        blueprint.set_attribute(name, str(value))
    transform = carla.Transform(carla.Location(spec["x"], spec["y"], spec["z"]),
                                carla.Rotation(spec["pitch"], spec["yaw"], spec["roll"]))
    sensor = world.spawn_actor(blueprint, transform, attach_to=car)
    queue = Queue()
    sensor.listen(queue.put)
    stack.callback(sensor.stop)
    return queue


def read_frame(queue, frame, name):
    try:
        while True:
            item = queue.get(timeout=8)
            if item.frame >= frame:
                break
    except Empty as exc:
        raise RuntimeError(f"{name} timed out on frame {frame}") from exc
    if item.frame != frame:
        raise RuntimeError(f"Missing frame {frame} from {name}, received {item.frame}")
    if name == "visibility":
        labels = np.frombuffer(item.raw_data, np.uint8).reshape(item.height, item.width, 4)
        return item.transform, labels[:, :, 2].copy()
    if name == "gps":
        return np.array([item.latitude, item.longitude, item.altitude])
    if name == "imu":
        return np.array([item.compass])  # SensorAgent consumes only the last element.
    if name == "lidar":
        return np.frombuffer(item.raw_data, np.float32).reshape(-1, 4).copy()
    return np.frombuffer(item.raw_data, np.uint8).reshape(item.height, item.width, 4).copy()


def overlay(frame, view, speed_kmh, distance_m, action, route):
    image = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    # Keep viewer graphics off the sensor frames supplied to the driver.
    image[:43] = (26, 23, 16)
    image[-43:] = (26, 23, 16)
    def label(x, y, text, color=(244, 240, 237), scale=.55):
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
    mint = (185, 230, 79)
    label(18, 28, "TransFuser++", mint, .68)
    label(200, 28, f"Town02   /   {route[0]} to {route[1]}")
    label(465, 28, f"{distance_m:5.0f} m driven")
    label(680, 28, "Chase" if view == "chase" else "Front camera")
    label(875, 29, f"{speed_kmh:4.1f} km/h", mint, .72)
    for x, name, amount, color in [(18, "Throttle", action.throttle, mint),
                                   (260, "Brake", action.brake, (98, 119, 255))]:
        label(x, 497, name)
        cv2.rectangle(image, (x + 80, 487), (x + 205, 493), (74, 70, 61), -1)
        if amount:
            cv2.rectangle(image, (x + 80, 487), (x + 80 + int(125 * amount), 493), color, -1)
    label(510, 497, f"Steer  {action.steer:+.2f}")
    label(735, 497, "TAB  Camera       ESC  Exit", (201, 192, 180))
    return image


def drive(world, agent, args, output, stack):
    world_map = world.get_map()
    points = world_map.get_spawn_points()
    if not all(0 <= i < len(points) for i in args.route):
        raise ValueError(f"Spawn points range from 0 to {len(points)-1}")
    start, end = (points[i] for i in args.route)
    goal = make_plan(agent, world_map, start, end)
    bp = world.get_blueprint_library().find("vehicle.lincoln.mkz_2020")
    bp.set_attribute("role_name", "hero")
    car = world.spawn_actor(bp, start)
    specs = [s for s in agent.sensors() if s["id"] != "speed"]
    replay = None
    if args.case == "truck":
        front = next(s for s in specs if s["id"] == "rgb_front")
        replay = TruckCrossing(world, world_map, start, FPS, front)
        specs.append(dict(front, id="visibility", type="sensor.camera.semantic_segmentation"))
    elif args.case:
        replay = Replay(world, world_map, start, end, args.case, args.seed, FPS, args.match_time)
    if not args.headless or args.record:
        specs.append(dict(id="chase", type="sensor.camera.rgb", x=-6.2, y=0, z=3.1,
                          pitch=-13, yaw=0, roll=0, width=SIZE[0], height=SIZE[1], fov=90))
    queues = {s["id"]: attach(world, car, s, stack) for s in specs}
    hits = []
    collision = world.spawn_actor(world.get_blueprint_library().find("sensor.other.collision"),
                                  carla.Transform(), attach_to=car)
    collision.listen(lambda event: hits.append(event.other_actor.type_id))
    stack.callback(collision.stop)
    if not args.headless:
        pygame.display.init()
        stack.callback(pygame.quit)
        screen = pygame.display.set_mode(SIZE)
        pygame.display.set_caption("TransFuser++   |   CARLA 0.9.15   |   Town02")
        clock = pygame.time.Clock()
    if args.record:
        writer = cv2.VideoWriter(str(output / "drive.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
        if not writer.isOpened():
            raise RuntimeError("Could not open MP4 writer")
        stack.callback(writer.release)
    stream = stack.enter_context((output / "drive.csv").open("w", newline=""))
    log = csv.writer(stream)
    extra = ["route_m", "triggered", "gap_m", "camera_loss"] if replay else []
    if args.case == "truck":
        extra = replay.columns
    log.writerow(["frame", "time_s", "speed_kmh", "distance_m", "goal_distance_m",
                  "steer", "throttle", "brake", "x_m", "y_m"] + extra)
    view = "front" if args.case == "truck" else "chase"
    distance_m = peak_kmh = 0.
    previous = start.location
    outcome = "time_limit"
    if not args.headless:
        print("Driving. TAB switches camera. ESC or Q exits.")
    for tick in range(args.seconds * FPS):
        frame = world.tick(15.)
        inputs = {key: (frame, read_frame(queue, frame, key)) for key, queue in queues.items()}
        chase = inputs.pop("chase", (frame, None))[1]
        pose = car.get_transform()
        speed_mps = car.get_velocity().dot(pose.get_forward_vector())
        inputs["speed"] = (frame, {"speed": speed_mps})
        if args.case == "truck":
            camera, labels = inputs.pop("visibility")[1]
            row = replay.step(tick, car, speed_mps, camera, labels)
        else:
            row = replay.step(tick, car, speed_mps, inputs) if replay else []
        action = agent.run_step(inputs, tick / FPS)
        car.apply_control(action)
        speed_kmh = 3.6 * speed_mps if abs(speed_mps) > 0.01 else 0.0
        peak_kmh = max(speed_kmh, peak_kmh)
        distance_m += pose.location.distance_2d(previous)
        previous = pose.location
        goal_m = previous.distance_2d(goal)
        log.writerow([frame, tick / FPS, speed_kmh, distance_m, goal_m, action.steer,
                      action.throttle, action.brake, previous.x, previous.y] + row)
        if tick % 100 == 0:
            print(f"{tick/FPS:5.1f} s   {speed_kmh:4.1f} km/h   {distance_m:5.1f} m driven")
        if not args.headless or args.record:
            image = overlay(chase if view == "chase" else inputs["rgb_front"][1],
                            view, speed_kmh, distance_m, action, args.route)
            if replay:
                cv2.rectangle(image, (0, 43), (390, 78), (26, 23, 16), -1)
                cv2.putText(image, f"{args.seed or 'Truck'}   {replay.status}", (18, 67),
                            cv2.FONT_HERSHEY_SIMPLEX, .57, (185, 230, 79), 1, cv2.LINE_AA)
            if args.record:
                writer.write(image)
            if not args.headless:
                screen.blit(pygame.image.frombuffer(image.tobytes(), SIZE, "BGR"), (0, 0))
                pygame.display.flip()
                # Slow only the live viewer around the crossing. Keep the 50 ms physics step.
                slow = args.case == "truck" and replay.release is not None
                clock.tick(8 if slow else FPS)
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and
                                                     event.key in (pygame.K_ESCAPE, pygame.K_q)):
                        outcome = "closed"
                    elif event.type == pygame.KEYDOWN and event.key == pygame.K_TAB:
                        view = "front" if view == "chase" else "chase"
        if hits:
            outcome = "collision"
        elif replay and replay.outcome and outcome != "closed":
            outcome = replay.outcome
        elif goal_m < 4:
            outcome = "arrived"
        if outcome != "time_limit":
            break
    result = dict(outcome=outcome, town="Town02", route=args.route, checkpoint="all_towns/model_0030_0.pth",
                  revision=REV, distance_m=round(distance_m, 2), peak_kmh=round(peak_kmh, 2),
                  frames=tick+1, goal_distance_m=round(goal_m, 2), collision_with=hits[:1])
    if replay:
        result.update(replay.summary())
    print(result)
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", type=int, nargs=2, metavar=("START", "END"))
    parser.add_argument("--case", choices=["intact", "camera-loss", "truck"],
                        help="Crossing on Town02 route 28 to 83. LiDAR stays live.")
    parser.add_argument("--match-time", action="store_true",
                        help="Release at a comparable estimated time to the site, changing the distance")
    parser.add_argument("--seed", type=int, choices=LAYOUTS, help="Pilot layout ID (default 84500)")
    parser.add_argument("--port", type=int, default=2090)
    parser.add_argument("--seconds", type=int, default=120, help="Maximum simulated seconds")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--record", action="store_true", help="Save a video in the run folder")
    args = parser.parse_args()
    if args.case:
        if args.route and args.route != [28, 83]:
            parser.error("Crossing tests require Town02 route 28 83")
        args.route = [28, 83]
        if args.case == "truck":
            if args.record or args.match_time or args.seed is not None:
                parser.error("The truck test uses live sensors, a fixed layout and no recording")
        else:
            args.seed = args.seed or 84500
    elif args.seed is not None or args.match_time:
        parser.error("--seed and --match-time require --case")
    else:
        args.route = args.route or [28, 57]
    if args.seconds <= 0 or not 1024 <= args.port <= 65533:
        parser.error("Use a positive duration and port 1024–65533")
    output = LOCAL / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True)
    print("Run folder:", output)
    verify()
    from sensor_agent import SensorAgent
    import torch
    if not torch.cuda.is_available():
        sys.exit("TransFuser++ requires a CUDA GPU.")
    torch.set_num_threads(2)
    os.environ.update(IS_BENCH2DRIVE="0", DEBUG_CHALLENGE="0", DIRECT="1", COMPILE="0")
    from nav_planner import RoutePlanner, _get_latlon_ref

    class TownAgent(SensorAgent):
        def _init(self):
            # The local simulator supplies the map reference. Avoid solving
            # for it numerically from one waypoint near the origin.
            self.lat_ref, self.lon_ref = self.map_reference
            self._route_planner = RoutePlanner(self.config.route_planner_min_distance,
                                                self.config.route_planner_max_distance,
                                                self.lat_ref, self.lon_ref)
            self._route_planner.set_route(self._global_plan, True)
            self.initialized = True

    agent = TownAgent()
    agent.setup(str(MODEL))
    print(f"Loaded TransFuser++ on {torch.cuda.get_device_name()}. Starting CARLA...")
    with simulator(args.port, output) as world, ExitStack() as stack:
        agent.map_reference = _get_latlon_ref(world.get_map())
        outcome = drive(world, agent, args, output, stack)
    return int(outcome == "collision" or (args.case == "truck" and outcome not in ("closed", "passed")))


if __name__ == "__main__":
    def terminate(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, terminate)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Drive interrupted.")
