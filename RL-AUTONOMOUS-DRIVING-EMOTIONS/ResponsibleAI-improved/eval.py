"""Evaluate a revised checkpoint or run an explicitly labelled scripted probe."""
import json
from pathlib import Path

from carla_env.dash_metrics import DashMetrics, CrossingTraffic
from carla_env.driving import CrossingStats
from carla_env.history import History
from config import FPS
from memory_adapter import SAVED_COLUMNS, load_columns
from ppo_baseline import BASELINE, load_policy
from run_common import environment, parser, Trace


def scripted_action(probe, step):
    if probe == "go":
        return 2
    if probe == "stop":
        return 0
    # Exercise both moving targets, a full stop and a restart.
    return (2, 1, 0, 2)[min(step // (3 * FPS), 3)]


def evaluation_args(argv=None):
    p = parser()
    p.add_argument("--town", choices=("Town01", "Town02", "Town03"), default="Town02",
                   help="CARLA map for this evaluation. Route indices are map-specific.")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--model", type=Path, help="Defaults to the roadside-aware PPO+BC policy")
    source.add_argument("--probe", choices=["speeds", "go", "stop"])
    p.add_argument("--num_episodes", type=int, default=1)
    p.add_argument("--assist", action="store_true",
                   help="Add labelled cruise, signal, lead and crossing rules to PPO")
    p.add_argument("--original_braking", action="store_true",
                   help="Use the original full brake on STOP, without red-light brake modulation")
    p.add_argument("--memory-store", type=Path,
                   help="Persist visible pedestrian encounters and supply route memory to PPO+BC")
    args = p.parse_args(argv)
    if args.original_braking and (args.assist or args.emergency_brake):
        p.error("--original_braking requires unassisted controls")
    if not args.probe and args.model is None:
        args.model = BASELINE
    if args.memory_store is not None:
        schedule = args.schedule or [args.scenario]
        if (args.probe or args.model.resolve() != BASELINE.resolve()
                or args.assist or args.emergency_brake
                or not set(schedule) <= {"occluded", "parked", "clear"}):
            p.error("--memory-store requires the unassisted PPO+BC reference and "
                    "occluded, parked or clear scenarios")
        args.history_columns = SAVED_COLUMNS
    if args.assist and not args.model:
        p.error("--assist requires --model. Scripted probes remain unassisted.")
    if args.num_episodes < 1:
        p.error("Provide at least one episode")
    args.training_method = "scripted_probe"
    model = None
    if args.model:
        args.model = args.model.resolve()
        try:
            model = load_policy(args.model)
            if args.memory_store is not None:
                load_columns(model, args.history_columns)
        except (FileNotFoundError, ValueError) as exc:
            p.error(f"{exc} Use --model PATH for a different checkpoint.")
        args.roadside = getattr(model, "roadside", False)
        args.training_method = getattr(model, "training_method", "unverified")
        if args.memory_store is not None:
            args.training_method += " + saved history columns"
        args.training_reward = getattr(model, "training_reward", "unknown")
        args.training_steps = model.num_timesteps
        print(f"{args.training_method} | trained with {args.training_reward} | "
              f"{args.training_steps:,} steps | {args.model}")
        if getattr(model.action_space, "n", None) != 3:
            p.error("Use an improved three-action checkpoint. Run the old checkpoint in the original folder.")
    return args, model


def main():
    evaluate(*evaluation_args())


def evaluate(args, model):
    records = []
    with environment(args) as env, (args.output_dir / "steps.csv").open("w", newline="") as file:
        if model and model.observation_space != env.observation_space:
            raise ValueError("Checkpoint observation space differs from baseline A")
        history = (History(args.town, env.route, env.path.distance, store_path=args.memory_store)
                   if getattr(args, "memory_store", None) is not None else None)
        trace = Trace(file)
        for episode in range(args.num_episodes):
            state, _ = env.reset(seed=args.seed + episode)
            if history is not None:
                history.reset()
                history.observe(env.traffic, env.progress_m)
            total = 0.0
            overrides = 0
            red_stops = set()
            pedestrian_stops = set()
            crossing_stats = CrossingStats()
            dashes = [DashMetrics(c) for c in env.scenario.crossings] if env.mode in ("dash", "occluded") else []
            traffic = [CrossingTraffic(c) for c in env.scenario.crossings] if args.with_traffic else []
            peak_kmh = 0.0
            for step in range(args.max_steps):
                if history is not None:
                    decision_traffic = env.traffic
                    memory = history.memory_input(decision_traffic, env.progress_m)
                    state["traffic"][-1] = memory
                if model:
                    action, _ = model.predict(state, deterministic=True)
                else:
                    action = scripted_action(args.probe, step)
                state, reward, done, truncated, info = env.step(action)
                if history is not None:
                    history.record_action(decision_traffic, action, info["brake"])
                    history.observe(env.traffic, env.progress_m)
                    info["decision_memory"] = memory
                if traffic:
                    info.update(CrossingTraffic.measure(env.ego, env.scenario.autopilot_vehicles))
                    for crossing in traffic:
                        crossing.update(info)
                trace.write(info)
                crossing_stats.update(info)
                for dash in dashes:
                    dash.update(env.ego, info, env.decision_pixels)
                overrides += int(info["override"])
                peak_kmh = max(peak_kmh, info["speed_mps"] * 3.6)
                if info["speed_mps"] < 0.2:
                    if info["light_state"] == 0 and info["light_m"] < 6:
                        red_stops.add(info["light_id"])
                    if info["pedestrian_id"] and info["pedestrian_m"] < 10:
                        pedestrian_stops.add(info["pedestrian_id"])
                total += reward
                if done or truncated:
                    break
            if history is not None:
                history.finish(env.progress_m, outcome=info["outcome"], collision_id=env.collision_id)
            row = dict(episode=env.episode, scenario=env.mode, seed=env.episode_seed, steps=env.steps,
                       training_method=args.training_method, assisted=args.assist or args.emergency_brake,
                       override_steps=overrides, peak_kmh=round(peak_kmh, 2),
                       red_stops=len(red_stops), pedestrian_stops=len(pedestrian_stops),
                       pedestrian_decisions=crossing_stats.encounters,
                       clean_finish=info["outcome"] == "success" and env.events.red_violations == 0,
                       crossing_sites_m=[round(c.position_m, 2) for c in env.scenario.crossings],
                       crossing_triggers_m=[c.trigger_distance_m for c in env.scenario.crossings],
                       walker_speeds_mps=[c.speed_mps for c in env.scenario.crossings],
                       crossing_ticks=[c.trigger_tick for c in env.scenario.crossings],
                       outcome=info["outcome"], collision_type=env.collision_type,
                       progress_m=env.progress_m, return_sum=total,
                       leads=env.events.leads, pedestrians=env.events.pedestrians,
                       lead_near_misses=env.events.near_misses,
                       red_light_violations=env.events.red_violations,
                       trigger_tick=env.scenario.trigger_tick,
                       parked_vehicles=len(env.scenario.parked), traffic_actors=len(env.scenario.actors),
                       traffic_vehicles=len(env.scenario.autopilot_vehicles),
                       walkers_spawned=len(env.scenario.crossings))
            if getattr(args, "pair_site", None):
                runner = env.scenario.crossings[-1]
                index = min(range(len(env.route)), key=lambda i: abs(env.path.distance[i] - runner.position_m))
                waypoint = env.route[index]
                point = waypoint.transform.location
                row.update(pair_site=args.pair_site, condition=args.blind_pair,
                           road_id=waypoint.road_id, lane_id=waypoint.lane_id,
                           crossing_xy_m=[round(point.x, 2), round(point.y, 2)],
                           runner_collision=info["collision_id"] == runner.walker.id)
            if traffic:
                row["crossing_traffic"] = [c.row for c in traffic]
            if dashes:
                row["dashes"] = [dash.result() for dash in dashes]
            records.append(row)
            print(row)
            file.flush()
            (args.output_dir / "results.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
