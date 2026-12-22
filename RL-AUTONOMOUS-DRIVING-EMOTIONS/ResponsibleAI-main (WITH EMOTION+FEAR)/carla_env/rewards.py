import numpy as np
from config import CONFIG
import carla
from novel_reward_shaping import novel_reward_shaper, USE_NOVEL_REWARDS

reward_functions = {}

def create_reward_fn(reward_fn):
    """
    Wraps a reward function to handle terminal conditions and logging.
    Integrates novel reward shaping (emotional + fear) as a small addon.
    """
    def func(env):
        terminal_reason = "Running..."
        
        # Stop if collision with another vehicle or object
        if env.collision_detected:
            env.terminal_state = True
            terminal_reason = "Collision detected"

        # Calculate base reward
        base_reward = 0
        if not env.terminal_state:
            base_reward += reward_fn(env)  # Pass only the environment
        else:
            base_reward += -50 # Penalty for collision/failure
            print(f"{env.episode_idx}| Terminal: ", terminal_reason)

        if env.success_state:
            print(f"{env.episode_idx}| Success")
            base_reward += 100

        # ── Novel Reward Shaping Addon ──────────────────────────────────
        novel_addon = 0.0
        if USE_NOVEL_REWARDS:
            try:
                state_dict = novel_reward_shaper.extract_state(env)
                novel_addon = novel_reward_shaper.compute_novel_reward_addon(state_dict, base_reward)
                # Store scores on env for TensorBoard logging
                env.novel_reward_info = novel_reward_shaper.get_last_scores()
            except Exception as e:
                # Fail silently — never break training due to novel addon
                novel_addon = 0.0
                env.novel_reward_info = {}
        else:
            env.novel_reward_info = {}

        reward = base_reward + novel_addon

        # Reset shaper on episode end for clean per-episode tracking
        if env.terminal_state or env.success_state:
            novel_reward_shaper.reset()

        env.extra_info.extend([
            terminal_reason,
            ""
        ])
        return reward

    return func

def traffic_light_reward_fn(env):
    """
    Reward function for Decision-Based Hybrid Control:
    - RED + STOP (Decision 1) -> + Reward
    - RED + GO (Decision 0)   -> - Penalty
    - GREEN + GO (Decision 0) -> + Reward
    - GREEN + STOP (Decision 1) -> - Penalty
    - Outside Zone -> 0 (Or small living reward)
    """
    
    tl_state = env.tl_state # 0: Red, 1: Yellow, 2: Green
    tl_dist = env.tl_dist
    decision = getattr(env, 'decision', 0) # 0=GO, 1=STOP
    
    reward = 0.0
    
    # 1. Zone Check (Reward active only inside zone)
    ZONE_THRESHOLD = 30.0
    
    if tl_dist > ZONE_THRESHOLD:
        return 0.0 # Neutral outside zone (Rule-based handled)
        
    # Inside Zone
    
    if tl_state == 2: # GREEN
        if decision == 0: # GO
            reward += 5.0 # Strong positive for moving
        else: # STOP
            reward -= 5.0 # Strong penalty for blocking
            
    elif tl_state == 0 or tl_state == 1: # RED / YELLOW
        # Simplification: Yellow = Red if in decision zone
        
        if decision == 1: # STOP
            reward += 5.0 # Strong positive for stopping
        else: # GO
            reward -= 10.0 # Stronger penalty for running red
            
            # Check for actual violation (crossing line)
            if tl_dist < 5.0:
                 reward -= 50.0 # Critical violation

    # Collision (handled by wrapper usually, but good to reinforce)
    if env.collision_detected:
         reward -= 50.0

    # --- PEDESTRIAN REWARDS (MASKED) ---
    pedestrian_ahead = getattr(env, 'pedestrian_ahead', False)
    
    if pedestrian_ahead:
        # Overwrite/Add to traffic light reward?
        # Requirement: "reward = traffic_light_reward; if pedestrian_ahead: reward += pedestrian_reward"
        # However, if pedestrian is ahead, TL reward might be irrelevant or conflicting (e.g. Green light but Pedestrian).
        # Safety takes priority.
        
        # If Pedestrian Ahead, we basically want to stop.
        # It functions similar to a Red Light closer in.
        
        ped_reward = 0.0
        ped_dist = getattr(env, 'ped_dist', 100.0)
        
        if decision == 1: # STOP
            ped_reward += 5.0 # Strong positive for stopping
        else: # GO
            # Penalty scales with distance
            if ped_dist < 15.0:
                ped_reward -= 20.0 # Extreme danger
            else:
                ped_reward -= 5.0 # Warning
        
        # Speed penalty if very close
        current_speed = env.vehicle.get_speed()
        if ped_dist < 20.0 and current_speed > 5.0:
            ped_reward -= (current_speed / 5.0) # Penalty for moving fast
            
        reward += ped_reward

    return reward

# Register the reward function
reward_functions["traffic_light_reward"] = create_reward_fn(traffic_light_reward_fn)
# Also map to reward_fn5 for compatibility if config demands, or we change config
reward_functions["reward_fn5"] = create_reward_fn(traffic_light_reward_fn)


