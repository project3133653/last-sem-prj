"""Shared baseline reward. Reward history belongs to one environment."""
from novel_reward_shaping import NovelRewardShaper, USE_NOVEL_REWARDS


def base_reward(progress_m, speed_mps, deviation_m, speed_change_mps, traffic,
                crossed_red=False, outcome="running"):
    if outcome in ("collision", "off_route"):
        return -50.0
    if outcome == "success":
        return 50.0 - 20.0 * crossed_red
    must_yield = (traffic.pedestrian_m < 15 or traffic.gap_m < 5 or
                  (traffic.light_state == 0 and traffic.light_m < 10))
    if must_yield:
        # Waiting for a blocked path should never accumulate a completion bonus.
        motion = -0.10 - 0.18 * speed_mps
    else:
        motion = 1.4 * progress_m - 0.12 - 0.10 * max(0, speed_mps - 7)
    return (motion - 0.12 * abs(deviation_m) - 0.04 * abs(speed_change_mps)
            - 0.45 * traffic.danger * min(1, speed_mps / 4) - 20.0 * crossed_red)


class Reward:
    def __init__(self):
        if not USE_NOVEL_REWARDS:
            raise ValueError("Baseline A requires emotion and fear shaping")
        self.shaper = NovelRewardShaper()

    def reset(self):
        self.shaper.reset()

    def score(self, env, base):
        traffic = env.traffic
        state = dict(speed=env.speed_mps * 3.6, distance_from_center=env.deviation_m,
                     last_ttc=traffic.ttc_s if traffic.ttc_s is not None else 1000.0,
                     tl_state=traffic.light_state, tl_dist=traffic.light_m,
                     pedestrian_ahead=bool(traffic.pedestrian_id), ped_dist=traffic.pedestrian_m,
                     throttle=env.control.throttle, steer=env.control.steer, brake=env.control.brake,
                     current_waypoint_index=env.index, total_waypoints=len(env.route),
                     step_count=env.steps, collision_detected=bool(env.collision_id))
        addon = self.shaper.compute_novel_reward_addon(state, base)
        scores = self.shaper.get_last_scores()
        return dict(base_reward=base, emotional_reward=scores["emotional_reward"],
                    fear_penalty=scores["fear_penalty"], reward=base + addon)
