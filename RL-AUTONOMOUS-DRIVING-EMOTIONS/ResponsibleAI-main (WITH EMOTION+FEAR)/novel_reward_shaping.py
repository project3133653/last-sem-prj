"""
Novel Reward Shaping Module
============================
Implements a dual reward shaping mechanism inspired by affective computing
and neuroscience, layered onto the base RL reward for autonomous driving.

Concept A — Emotional Reward Shaping:
    Four emotion scores (Restlessness, Urgency, Calmness, Laziness) computed
    from existing state variables act as intrinsic motivators.

Concept B — Fear-Based Uncertainty Penalty (FNI-RL inspired):
    A simplified "fear" signal combining estimated collision risk and
    epistemic uncertainty (reward variance), discouraging unsafe actions.

Novelty claim:
    "We introduce a dual reward shaping mechanism inspired by affective
    computing and neuroscience — an emotion-based intrinsic reward component
    and a fear-based uncertainty penalty — layered onto a base RL reward,
    enabling safer and more human-like driving behavior without architectural
    changes."
"""

import numpy as np
from collections import deque

# ═══════════════════════════════════════════════════════════════════════════════
# Global Toggle — set to False to reproduce original baseline results
# ═══════════════════════════════════════════════════════════════════════════════
USE_NOVEL_REWARDS = True


# ═══════════════════════════════════════════════════════════════════════════════
# Hyperparameters
# ═══════════════════════════════════════════════════════════════════════════════

# --- Emotional Reward Shaping ---
# Restlessness weights
RESTLESSNESS_LAMBDA = 0.3       # EMA smoothing factor
RESTLESSNESS_DELTA1 = 0.4       # weight for speed change
RESTLESSNESS_DELTA2 = 0.3       # weight for inverse lane deviation
RESTLESSNESS_DELTA3 = 0.3       # weight for inverse TTC

# Urgency weights
URGENCY_BETA1 = 0.6             # weight for inverse TTC
URGENCY_BETA2 = 0.4             # weight for relative speed change

# Calmness weights
CALMNESS_GAMMA1 = 0.4           # weight for TTC (higher = calmer)
CALMNESS_GAMMA2 = 0.3           # weight for low speed variation
CALMNESS_GAMMA3 = 0.3           # weight for lane centering

# Laziness weights
LAZINESS_ALPHA1 = 0.4           # weight for low average speed
LAZINESS_ALPHA2 = 0.3           # weight for lack of goal progress
LAZINESS_ALPHA3 = 0.3           # weight for low acceleration effort

# Emotion combination weights
W_CALMNESS = 1.0                # positive contribution
W_RESTLESSNESS = 0.8            # negative contribution
W_URGENCY = 0.6                 # negative contribution
W_LAZINESS = 0.5                # negative contribution

# --- Fear-Based Uncertainty Penalty ---
FEAR_BETA = 0.7                 # blend: cost risk vs epistemic uncertainty
REWARD_BUFFER_SIZE = 15         # rolling window for reward variance

# --- Overall addon scaling ---
LAMBDA_EMOTIONAL = 0.10         # weight for emotional reward in final addon
LAMBDA_FEAR = 0.05              # weight for fear penalty in final addon

# --- Normalization constants ---
V_MAX = 40.0                    # max expected speed (km/h)
TTC_SAFE = 100.0                # TTC value considered "safe" for normalization
D_LANE_MAX = 3.0                # max lane deviation before terminal (meters)
TTC_CLIP_MIN = 0.1              # minimum TTC to prevent division explosion


class NovelRewardShaper:
    """
    Computes emotion-based intrinsic rewards and fear-based uncertainty
    penalties from environment state variables.

    Usage:
        shaper = NovelRewardShaper()
        # Each step:
        state_dict = shaper.extract_state(env)
        addon = shaper.compute_novel_reward_addon(state_dict, base_reward)
        total_reward = base_reward + addon
    """

    def __init__(self):
        # Rolling state
        self.prev_restlessness = 0.0
        self.prev_speed = 0.0
        self.prev_steer = 0.0
        self.recent_rewards = deque(maxlen=REWARD_BUFFER_SIZE)
        self.step_count = 0

        # Last computed scores (for logging)
        self.last_scores = {
            'restlessness': 0.0,
            'urgency': 0.0,
            'calmness': 0.0,
            'laziness': 0.0,
            'emotional_reward': 0.0,
            'fear_cost': 0.0,
            'fear_uncertainty': 0.0,
            'fear_penalty': 0.0,
            'total_addon': 0.0,
            'base_reward': 0.0,
            'addon_ratio': 0.0,
        }

    def reset(self):
        """Call on episode reset to clear rolling state."""
        self.prev_restlessness = 0.0
        self.prev_speed = 0.0
        self.prev_steer = 0.0
        self.recent_rewards.clear()
        self.step_count = 0
        for key in self.last_scores:
            self.last_scores[key] = 0.0

    @staticmethod
    def extract_state(env):
        """
        Extracts a state dictionary from the CARLA environment using
        only variables already available at each timestep.
        """
        current_speed = env.vehicle.get_speed()  # km/h
        return {
            'speed': current_speed,
            'prev_speed': getattr(env, 'prev_speed', current_speed),
            'distance_from_center': getattr(env, 'distance_from_center', 0.0),
            'last_ttc': getattr(env, 'last_ttc', 1000.0),
            'tl_state': getattr(env, 'tl_state', 2),
            'tl_dist': getattr(env, 'tl_dist', 100.0),
            'pedestrian_ahead': getattr(env, 'pedestrian_ahead', False),
            'ped_dist': getattr(env, 'ped_dist', 100.0),
            'collision_detected': getattr(env, 'collision_detected', False),
            'throttle': env.vehicle.control.throttle,
            'steer': env.vehicle.control.steer,
            'brake': env.vehicle.control.brake,
            'distance_to_goal': getattr(env, 'distance_to_goal', 1.0),
            'prev_distance_to_goal': getattr(env, 'prev_distance_to_goal', 1.0),
            'step_count': getattr(env, 'step_count', 0),
            'current_waypoint_index': getattr(env, 'current_waypoint_index', 0),
            'total_waypoints': len(env.route_waypoints) if hasattr(env, 'route_waypoints') else 1,
        }

    # ───────────────────────────────────────────────────────────────────────
    # Concept A: Emotional Reward Shaping
    # ───────────────────────────────────────────────────────────────────────

    def _compute_restlessness(self, state):
        """
        Restlessness (R_t): Penalizes erratic speed changes, lane deviation,
        and proximity to obstacles. Uses exponential moving average.

        R_t = (1-λ)·R_{t-1} + λ·(δ1·ΔV_rel + δ2·(1/D_lane) + δ3·(1/TTC))
        """
        # Normalized speed change (0 to 1 range)
        delta_v = abs(state['speed'] - self.prev_speed)
        delta_v_norm = min(delta_v / V_MAX, 1.0)

        # Inverse lane deviation (higher when closer to lane edge)
        d_lane = max(state['distance_from_center'], 0.01)
        inv_d_lane = min(1.0 / d_lane, 1.0 / 0.1)  # cap at 10
        inv_d_lane_norm = min(inv_d_lane / (1.0 / 0.1), 1.0)  # normalize to 0-1

        # Inverse TTC (higher when collision is imminent)
        ttc = max(state['last_ttc'], TTC_CLIP_MIN)
        inv_ttc = 1.0 / ttc
        inv_ttc_norm = min(inv_ttc / (1.0 / TTC_CLIP_MIN), 1.0)  # normalize to 0-1

        # Raw restlessness for this step
        raw = (RESTLESSNESS_DELTA1 * delta_v_norm +
               RESTLESSNESS_DELTA2 * inv_d_lane_norm +
               RESTLESSNESS_DELTA3 * inv_ttc_norm)

        # EMA smoothing
        restlessness = ((1 - RESTLESSNESS_LAMBDA) * self.prev_restlessness +
                        RESTLESSNESS_LAMBDA * raw)

        self.prev_restlessness = restlessness
        return restlessness

    def _compute_urgency(self, state):
        """
        Urgency (U): Responds to collision proximity.

        U = β1·(1/TTC) + β2·|V_rel|
        """
        ttc = max(state['last_ttc'], TTC_CLIP_MIN)
        inv_ttc = 1.0 / ttc
        inv_ttc_norm = min(inv_ttc / (1.0 / 0.5), 1.0)  # normalize: TTC=0.5s → 1.0

        delta_v = abs(state['speed'] - self.prev_speed)
        delta_v_norm = min(delta_v / V_MAX, 1.0)

        urgency = URGENCY_BETA1 * inv_ttc_norm + URGENCY_BETA2 * delta_v_norm

        # Boost urgency if pedestrian is very close
        if state['pedestrian_ahead'] and state['ped_dist'] < 20.0:
            ped_urgency = max(0, 1.0 - state['ped_dist'] / 20.0)
            urgency = max(urgency, ped_urgency)

        return min(urgency, 1.0)

    def _compute_calmness(self, state):
        """
        Calmness (C): Rewards smooth, centered, safe driving.

        C = γ1·TTC_norm + γ2·(1 - V_rel_norm) + γ3·D_lane_quality
        """
        # High TTC = calm
        ttc = min(state['last_ttc'], TTC_SAFE)
        ttc_norm = min(ttc / 10.0, 1.0)  # saturates at TTC=10s

        # Low speed variation = calm
        delta_v = abs(state['speed'] - self.prev_speed)
        delta_v_norm = min(delta_v / V_MAX, 1.0)
        speed_stability = 1.0 - delta_v_norm

        # Good lane centering = calm
        d_lane = state['distance_from_center']
        lane_quality = max(0, 1.0 - d_lane / D_LANE_MAX)

        calmness = (CALMNESS_GAMMA1 * ttc_norm +
                    CALMNESS_GAMMA2 * speed_stability +
                    CALMNESS_GAMMA3 * lane_quality)

        return min(calmness, 1.0)

    def _compute_laziness(self, state):
        """
        Laziness (L): Penalizes slow progress toward goal.

        L = α1·(1 - V_avg/V_max) + α2·(lack_of_goal_progress) + α3·(1 - throttle)
        """
        # Low speed relative to max
        speed_ratio = min(state['speed'] / V_MAX, 1.0)
        low_speed = 1.0 - speed_ratio

        # Lack of goal progress (waypoint-based)
        total_wp = max(state['total_waypoints'], 1)
        progress = state['current_waypoint_index'] / total_wp
        # If less than expected progress given steps, laziness is higher
        expected_progress = min(state['step_count'] / 500.0, 1.0)  # expect route in ~500 steps
        lack_of_progress = max(0, expected_progress - progress)
        lack_of_progress = min(lack_of_progress, 1.0)

        # Low acceleration effort
        low_effort = 1.0 - state['throttle']

        laziness = (LAZINESS_ALPHA1 * low_speed +
                    LAZINESS_ALPHA2 * lack_of_progress +
                    LAZINESS_ALPHA3 * low_effort)

        return min(laziness, 1.0)

    def compute_emotional_reward(self, state):
        """
        Combines four emotion scores into a single emotional reward modifier.

        R_emotional = w1·C - w2·R_t - w3·U - w4·L

        Returns a value typically in [-1.5, +1.0] range.
        """
        restlessness = self._compute_restlessness(state)
        urgency = self._compute_urgency(state)
        calmness = self._compute_calmness(state)
        laziness = self._compute_laziness(state)

        emotional_reward = (W_CALMNESS * calmness -
                           W_RESTLESSNESS * restlessness -
                           W_URGENCY * urgency -
                           W_LAZINESS * laziness)

        # Store for logging
        self.last_scores['restlessness'] = restlessness
        self.last_scores['urgency'] = urgency
        self.last_scores['calmness'] = calmness
        self.last_scores['laziness'] = laziness
        self.last_scores['emotional_reward'] = emotional_reward

        return emotional_reward

    # ───────────────────────────────────────────────────────────────────────
    # Concept B: Fear-Based Uncertainty Penalty
    # ───────────────────────────────────────────────────────────────────────

    def compute_fear_penalty(self, state):
        """
        Fear score: f(s,a) = β · c_hat(s,a) + (1-β) · σ_hat(s,a)

        c_hat: estimated collision risk from TTC and pedestrian proximity
        σ_hat: epistemic uncertainty from reward variance (rolling window)

        Returns a non-negative fear value, typically in [0, 1] range.
        """
        # --- c_hat: Collision / risk estimate ---
        # From TTC
        ttc = max(state['last_ttc'], TTC_CLIP_MIN)
        if ttc < 5.0:
            ttc_risk = 1.0 - (ttc / 5.0)  # linear: TTC=0→1.0, TTC=5→0.0
        else:
            ttc_risk = 0.0

        # From pedestrian proximity
        ped_risk = 0.0
        if state['pedestrian_ahead']:
            ped_dist = max(state['ped_dist'], 0.1)
            if ped_dist < 25.0:
                ped_risk = 1.0 - (ped_dist / 25.0)

        # From red traffic light proximity
        tl_risk = 0.0
        if state['tl_state'] == 0:  # Red
            if state['tl_dist'] < 15.0:
                tl_risk = 0.5 * (1.0 - state['tl_dist'] / 15.0)

        # Combined cost: max of individual risks (worst-case)
        c_hat = max(ttc_risk, ped_risk, tl_risk)
        c_hat = min(c_hat, 1.0)

        # --- σ_hat: Epistemic uncertainty (reward variance) ---
        if len(self.recent_rewards) >= 3:
            sigma_hat = float(np.std(list(self.recent_rewards)))
            # Normalize: typical reward std might be 0-20
            sigma_hat = min(sigma_hat / 15.0, 1.0)
        else:
            sigma_hat = 0.0  # Not enough data yet

        # --- Combined fear score ---
        fear = FEAR_BETA * c_hat + (1 - FEAR_BETA) * sigma_hat

        # Store for logging
        self.last_scores['fear_cost'] = c_hat
        self.last_scores['fear_uncertainty'] = sigma_hat
        self.last_scores['fear_penalty'] = fear

        return fear

    # ───────────────────────────────────────────────────────────────────────
    # Combined Addon
    # ───────────────────────────────────────────────────────────────────────

    def compute_novel_reward_addon(self, state, base_reward):
        """
        Computes the full novel reward addon to be added to the base reward.

        addon = λ_emotional · R_emotional  -  λ_fear · f(s,a)

        Also updates internal state (prev_speed, reward buffer, step count).

        Args:
            state: dict from extract_state()
            base_reward: the base reward for this step (for logging/tracking)

        Returns:
            float: the addon value (can be positive or negative)
        """
        if not USE_NOVEL_REWARDS:
            return 0.0

        # Compute components
        emotional_reward = self.compute_emotional_reward(state)
        fear_penalty = self.compute_fear_penalty(state)

        # Combined addon
        addon = LAMBDA_EMOTIONAL * emotional_reward - LAMBDA_FEAR * fear_penalty

        # Update rolling state
        self.prev_speed = state['speed']
        self.prev_steer = state['steer']
        self.recent_rewards.append(base_reward)
        self.step_count += 1

        # Store for logging
        self.last_scores['total_addon'] = addon
        self.last_scores['base_reward'] = base_reward
        if abs(base_reward) > 0.01:
            self.last_scores['addon_ratio'] = abs(addon / base_reward)
        else:
            self.last_scores['addon_ratio'] = 0.0

        return addon

    def get_last_scores(self):
        """Returns a copy of the last computed scores for TensorBoard logging."""
        return dict(self.last_scores)


# ═══════════════════════════════════════════════════════════════════════════════
# Module-level singleton for easy integration
# ═══════════════════════════════════════════════════════════════════════════════
novel_reward_shaper = NovelRewardShaper()
