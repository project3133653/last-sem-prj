"""Shared training/evaluation reward. All velocities here are in m/s."""
from math import sqrt

from novel_reward_shaping import NovelRewardShaper, USE_NOVEL_REWARDS

REWARD_VERSION = "A3"
CRASH_COST = 120.0
RED_COST = 100.0
COMPLETION_BONUS = 50.0
COMFORT_BRAKING_MPS2 = 2.0
REACTION_S = 0.5


def stop_for_signal(traffic, speed_mps):
    if traffic.light_state == 0:
        return True
    # Yellow only calls for stopping if a firm stop is still feasible.
    return (traffic.light_state == 1 and
            traffic.light_m >= speed_mps * 0.3 + speed_mps ** 2 / (2 * 4.5))


def legitimate_wait(traffic, speed_mps):
    return speed_mps < 0.2 and (
        (stop_for_signal(traffic, speed_mps) and traffic.light_m <= 10)
        or (traffic.pedestrian_id != 0 and traffic.pedestrian_m <= 12)
        or (traffic.lead_id != 0 and traffic.gap_m <= 10
            and speed_mps - traffic.closing_mps < 0.5)
    )


def approach_excess(speed_mps, traffic):
    """Excess over a comfortable stopping profile. Never changes the action."""
    # Solve d = v * reaction_time + v^2 / (2 * deceleration).
    def excess(velocity, remaining_m):
        offset = COMFORT_BRAKING_MPS2 * REACTION_S
        limit = sqrt(offset ** 2 + 2 * COMFORT_BRAKING_MPS2 * max(0, remaining_m)) - offset
        return max(0.0, velocity - limit)

    costs = [0.0]
    if stop_for_signal(traffic, speed_mps):
        costs.append(excess(speed_mps, traffic.light_m - 2.0))
    if traffic.pedestrian_id:
        # Walker distance starts at ego centre, unlike the bumper gap.
        costs.append(excess(speed_mps, traffic.pedestrian_m - 5.0))
    if traffic.lead_id:
        costs.append(excess(traffic.closing_mps, traffic.gap_m - 3.0))
    return max(costs)


def reward_terms(progress_m, speed_mps, deviation_m, speed_change_mps, traffic,
                 crossed_red=False, outcome="running", *, decision=None, throttle=0.0):
    # Charge acceleration into an occupied crossing at decision time. This
    # remains zero for braking, safe waiting and the first clear decision.
    unsafe_throttle = (decision is not None and decision.pedestrian_id != 0
                       and decision.pedestrian_m <= 15)
    terms = dict(motion_reward=0.0, lane_cost=0.0, comfort_cost=0.0,
                 crossing_cost=throttle if unsafe_throttle else 0.0,
                 approach_cost=0.0, risk_cost=0.0,
                 signal_cost=RED_COST * crossed_red, terminal_reward=0.0)
    if outcome in ("collision", "off_route"):
        terms["terminal_reward"] = -CRASH_COST
    elif outcome == "success":
        terms["terminal_reward"] = COMPLETION_BONUS
    elif legitimate_wait(traffic, speed_mps):
        # Offset the maximum +0.10 calmness contribution. A safe wait cannot
        # accumulate positive return, and an unnecessary stop still loses reward.
        terms["motion_reward"] = -0.10
    else:
        terms.update(
            motion_reward=1.4 * progress_m - 0.12 - 0.10 * max(0, speed_mps - 7),
            lane_cost=0.12 * abs(deviation_m),
            comfort_cost=0.04 * abs(speed_change_mps),
            approach_cost=0.45 * approach_excess(speed_mps, traffic),
            risk_cost=traffic.danger ** 2 * min(1, speed_mps / 4),
        )
    return terms


def base_reward(progress_m, speed_mps, deviation_m, speed_change_mps, traffic,
                crossed_red=False, outcome="running"):
    terms = reward_terms(progress_m, speed_mps, deviation_m, speed_change_mps, traffic,
                         crossed_red, outcome)
    return combine_terms(terms)


def combine_terms(terms):
    return (terms["motion_reward"] + terms["terminal_reward"] - terms["lane_cost"]
            - terms["comfort_cost"] - terms["crossing_cost"] - terms["approach_cost"] - terms["risk_cost"]
            - terms["signal_cost"])


class Reward:
    def __init__(self):
        if not USE_NOVEL_REWARDS:
            raise ValueError("Baseline A requires emotion and fear shaping")
        self.shaper = NovelRewardShaper()

    def reset(self):
        self.shaper.reset()

    def score(self, env, base):
        traffic = env.traffic
        waiting = legitimate_wait(traffic, env.speed_mps)
        state = dict(speed=env.speed_mps * 3.6, distance_from_center=abs(env.deviation_m),
                     legitimate_wait=waiting,
                     last_ttc=traffic.ttc_s if traffic.ttc_s is not None else 1000.0,
                     tl_state=traffic.light_state, tl_dist=traffic.light_m,
                     pedestrian_ahead=bool(traffic.pedestrian_id), ped_dist=traffic.pedestrian_m,
                     throttle=env.control.throttle, steer=env.control.steer, brake=env.control.brake,
                     current_waypoint_index=env.index, total_waypoints=len(env.route),
                     step_count=env.steps, collision_detected=bool(env.collision_id))
        addon = self.shaper.compute_novel_reward_addon(state, base)
        scores = self.shaper.get_last_scores()
        return dict(base_reward=base, emotional_reward=scores["emotional_reward"],
                    fear_penalty=scores["fear_penalty"], reward=base + addon,
                    legitimate_wait=waiting, restlessness=scores["restlessness"],
                    calmness=scores["calmness"], laziness=scores["laziness"],
                    urgency=scores["urgency"])

