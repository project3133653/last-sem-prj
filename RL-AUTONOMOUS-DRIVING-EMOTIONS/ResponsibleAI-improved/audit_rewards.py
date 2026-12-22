"""Compare scripted, unassisted CARLA returns with matched starts and seeds."""
import json
import math

from config import PPO_PARAMS
from run_common import Trace, environment, parser

# Use the straight approaches of route 28 -> 83. Short probes end before the
# first light. Full journeys share the same cap and start with reset lights.
CASES = [
    ("go", "clear", 100), ("slow", "clear", 100), ("idle", "clear", 100),
    ("follow", "lead", 110), ("late", "lead", 110), ("rear_end", "lead", 110),
    ("yield", "crossing", 255), ("hit", "crossing", 255),
    ("obey", "clear", 2100), ("violate", "clear", 2100),
]


def scripted_action(name, traffic, holding):
    if name == "idle":
        return 0
    if name == "slow":
        return 1
    if name == "obey" and traffic.light_state != 2 and traffic.light_m <= 10:
        return 0
    if name == "yield" and traffic.pedestrian_id and traffic.pedestrian_m <= 13:
        return 0
    if name in ("follow", "late") and traffic.lead_id:
        if holding and traffic.gap_m <= 12:
            return 0
        trigger = 3.2 if name == "follow" else 0.9
        if traffic.ttc_s is not None and traffic.ttc_s < trigger:
            return 0
    return 2


def verify(results):
    r = results
    for key in ("discounted", "total"):
        for ranking in (("go", "slow", "idle"), ("follow", "late", "rear_end"),
                        ("yield", "hit"), ("obey", "violate"), ("obey", "idle")):
            values = [r[name][key] for name in ranking]
            if not all(a > b for a, b in zip(values, values[1:])):
                raise AssertionError((key, ranking, values))
    for group in (("follow", "late", "rear_end"), ("yield", "hit")):
        ticks = {r[name]["trigger_tick"] for name in group}
        if None in ticks or len(ticks) != 1:
            raise AssertionError(f"Unmatched triggers in {group}: {ticks}")
    for name in ("go", "slow", "idle", "follow", "late", "yield", "obey", "violate"):
        if r[name]["outcome"] not in ("success", "timeout"):
            raise AssertionError(r[name])
    for name in ("rear_end", "hit"):
        if r[name]["outcome"] != "collision" or r[name]["near_misses"]:
            raise AssertionError(r[name])
    if r["late"]["near_misses"] != 1 or r["follow"]["near_misses"] != 0:
        raise AssertionError("Expected exactly one near miss in the late brake case")
    if not r["yield"]["waiting_steps"] or not r["yield"]["pedestrians"] or r["yield"]["progress_m"] < 70:
        raise AssertionError("The yield case must encounter and pass the walker")
    if (r["obey"]["outcome"] != "success" or r["obey"]["red_violations"] or
            not r["obey"]["waiting_steps"] or not r["violate"]["red_violations"]):
        raise AssertionError("Check signal exposure and compliance")


def main():
    p = parser()
    p.set_defaults(route=(28, 83), crossings=3)
    args = p.parse_args()
    if args.emergency_brake or tuple(args.route) != (28, 83) or args.crossings != 3:
        p.error("The audit uses route 28 83, three crossing sites and no assistance")
    args.schedule = [s for _, s, _ in CASES]
    args.max_steps = max(n for _, _, n in CASES)
    args.audit = CASES
    args.gamma = PPO_PARAMS["gamma"]
    results = {}
    with environment(args) as env, (args.output_dir / "steps.csv").open("w", newline="") as file:
        trace = Trace(file)
        for name, _, limit in CASES:
            env.args.max_steps = limit
            env.reset(seed=args.seed)
            total = discounted = 0.0
            held = 0
            action = 2
            for tick in range(limit):
                action = scripted_action(name, env.traffic, action == 0)
                _, reward, done, truncated, info = env.step(action)
                trace.write(dict(case=name, **info))
                expected = info["base_reward"] + 0.10*info["emotional_reward"] - 0.05*info["fear_penalty"]
                if not math.isclose(expected, reward, abs_tol=1e-9) or info["override"]:
                    raise AssertionError(info)
                total += reward
                discounted += args.gamma ** tick * reward
                held += int(info["legitimate_wait"])
                if done or truncated:
                    break
            results[name] = dict(total=total, discounted=discounted, steps=env.steps,
                                 progress_m=env.progress_m, waiting_steps=held,
                                 red_violations=env.events.red_violations,
                                 pedestrians=env.events.pedestrians, near_misses=env.events.near_misses,
                                 outcome=info["outcome"], trigger_tick=env.scenario.trigger_tick)
            print(name, results[name])
            file.flush()
            (args.output_dir / "results.json").write_text(json.dumps(results, indent=2))
    verify(results)
    print("Matched reward checks passed")


if __name__ == "__main__":
    main()

