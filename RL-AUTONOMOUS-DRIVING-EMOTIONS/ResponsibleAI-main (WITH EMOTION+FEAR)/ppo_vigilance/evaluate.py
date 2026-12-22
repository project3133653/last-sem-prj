"""Deterministic Town02 comparison. Save only numerical traces and summaries."""
import argparse
from contextlib import ExitStack
from datetime import datetime
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch

from carla_env import carla_route_env
from carla_env.scenarios import Scenario
from config import FPS, ROOT
from ppo_baseline import load_policy
from run import OUTPUT, session
from run_common import environment, parser, Trace
from vigilance_rl import evaluation_cases

TRUCK_DEMO = Path(__file__).resolve().parents[1] / "transfuser_demo"


class TruckScenario(Scenario):
    """Reuse the actual truck placement, pedestrian controls and visibility checks."""
    def spawn(self):
        demo_path = str(TRUCK_DEMO)
        if demo_path not in sys.path:
            sys.path.append(demo_path)
        from truck_crossing import TruckCrossing

        start = self.env.map.get_spawn_points()[28]
        self.case = TruckCrossing(self.world, self.env.map, start, FPS, {"fov": 90})
        self.actors.extend([self.case.truck, self.case.walker])
        self.parked.append(self.case.truck)
        self.crossings.append(SimpleNamespace(walker=self.case.walker))

    def advance(self):
        car = self.env
        self.case.step(car.steps, car.ego, car.speed_mps,
                       car.instance_sensor.get_transform(), self.labels)
        self.trigger_tick = self.case.release


def trial(env, model, variant, name, seed, path):
    car = env.unwrapped
    trials = {case.kind: case for case in evaluation_cases(seed, 1)}
    car.trial = trials.get(name)
    car.args.schedule = [mode_for(name)]
    with ExitStack() as scope, path.open("x", newline="") as stream:
        if name == "truck":
            frame_reader = car._frame

            def read_frame(queue, frame):
                rgb = frame_reader(queue, frame)
                if queue is car.instances:
                    car.scenario.labels = rgb[:, :, 0]
                return rgb

            scope.enter_context(patch.object(car, "_frame", read_frame))
            scope.enter_context(patch.object(carla_route_env, "Scenario", TruckScenario))
        obs, _ = env.reset(seed=seed)
        trace = Trace(stream)
        red = missing = stops = close_red = 0
        peak = 0.
        while True:
            peak = max(peak, float(obs["traffic"][-2]))
            lost = car.track_missing
            missing += int(lost)
            action = int(model.predict(obs, deterministic=True)[0])
            obs, _, done, truncated, info = env.step(action)
            if info["override"] or info["assisted"]:
                raise RuntimeError("Unexpected assisted action")
            trace.write(dict(info, variant=variant, case=name, track_missing=lost))
            red += int(info["crossed_red"])
            if info["decision_light_state"] == 0 and info["decision_light_m"] <= 10:
                close_red += 1
                stops += int(action == 0)
            if done or truncated:
                break
        result = dict(variant=variant, case=name, seed=seed, outcome=info["outcome"],
                      collision=info["collision_type"], red=red, stop_requests_at_red=stops,
                      decisions_at_red=close_red, steps=car.steps, progress_m=round(car.progress_m, 2),
                      trigger=car.scenario.trigger_tick, missing=missing, peak_v=round(peak, 4))
        if name == "truck":
            case = car.scenario.case
            result.update(visibility=case.visibility.events, valid_occlusion=case.valid,
                          minimum_gap_m=case.minimum)
        return result


def mode_for(name):
    return {"truck": "occluded", "blackout": "dash", "intact": "dash",
            "signals": "clear"}.get(name, name)


def evaluation_routes():
    cases = [("clear", 71001), ("lead", 71002), ("lead-clear", 71002),
             ("crossing", 71003), ("crossing-clear", 71003),
             ("intact", 84500), ("blackout", 84500)]
    if (TRUCK_DEMO / "truck_crossing.py").is_file():
        cases.append(("truck", 71004))
    return [((28, 83), cases), ((70, 11), [("signals", 71005)])]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model_b", type=Path)
    cli.add_argument("--model-a", type=Path, default=ROOT / "runs/curriculum-A-20261219-114504-622024/model.zip")
    cli.add_argument("--port", type=int, default=2110)
    options = cli.parse_args()
    torch.set_num_threads(2)
    root = OUTPUT / f"eval-B-{datetime.now():%Y%m%d-%H%M%S-%f}"
    root.mkdir(parents=True)
    print("Evaluation", root)
    results = []
    routes = evaluation_routes()
    for variant, path in [("B", options.model_b), ("A", options.model_a)]:
        model = load_policy(path, resume=True)
        if getattr(model, "observation_variant", "A") != variant:
            raise ValueError(f"Wrong variant for {path}")
        model.policy.set_training_mode(False)
        print(variant, path, model.num_timesteps)
        for route, cases in routes:
            args = parser().parse_args([])
            args.port, args.route, args.seed = options.port, route, cases[0][1]
            args.schedule = [mode_for(name) for name, _ in cases]
            args.crossings, args.vary_crossings = 1, True
            args.output_dir = root / f"{variant}-{route[0]}"
            args.profile = getattr(model, "training_profile", "original")
            args.roadside = args.profile == "revised"
            args.checkpoint = str(path.resolve())
            args.training_steps = model.num_timesteps
            with (session(args) if variant == "B" else environment(args)) as env:
                for name, seed in cases:
                    result = trial(env, model, variant, name, seed, args.output_dir / f"{name}.csv")
                    results.append(result)
                    print(json.dumps(result))
                    (root / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
