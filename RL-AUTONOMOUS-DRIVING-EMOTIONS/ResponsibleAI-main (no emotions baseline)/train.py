import warnings
import os
import sys
import argparse

warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import config
import time
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

config.set_config("1")

from stable_baselines3 import PPO, DDPG, SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure
from carla_env.carla_route_env import CarlaRouteEnv

from vae.utils.misc import LSIZE
from carla_env.state_commons import create_encode_state_fn, load_vae
from carla_env.rewards import reward_functions
from utils import HParamCallback, TensorboardCallback, write_json, parse_wrapper_class

from config import CONFIG

# ═════════════════════════════════════════════════════════════════════════════
# CLI Arguments
# ═════════════════════════════════════════════════════════════════════════════
cli_parser = argparse.ArgumentParser(description="Train / Evaluate Standard RL Agent (No Emotions)")
cli_parser.add_argument("--eval-only", action="store_true",
                        help="Skip training, load checkpoint, run evaluation only")
cli_parser.add_argument("--eval-episodes", type=int, default=10,
                        help="Number of evaluation episodes (default: 10)")
cli_args = cli_parser.parse_args()

# ═════════════════════════════════════════════════════════════════════════════
# Configuration
# ═════════════════════════════════════════════════════════════════════════════
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
log_dir = 'tensorboard'
os.makedirs(log_dir, exist_ok=True)
reload_model = "tensorboard/PPO_1769710707_DDPG/model_800000_steps.zip"
total_timesteps = 200000

seed = CONFIG["seed"]

RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
EVAL_PLOTS_DIR = os.path.join(RESULTS_DIR, "plots", "evaluation")
EVAL_TABLES_DIR = os.path.join(RESULTS_DIR, "tables")

# ═════════════════════════════════════════════════════════════════════════════
# Evaluation Function
# ═════════════════════════════════════════════════════════════════════════════

def run_evaluation(env, model, n_episodes=10):
    """
    Run deterministic evaluation for n_episodes.
    Tracks: total reward, episode length, collisions, avg speed, success.
    Generates plots and tables in results/.
    """
    os.makedirs(EVAL_PLOTS_DIR, exist_ok=True)
    os.makedirs(EVAL_TABLES_DIR, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"  EVALUATION — Standard RL Agent (No Emotions)")
    print(f"  Episodes: {n_episodes}")
    print(f"{'=' * 60}\n")

    episode_records = []

    for ep_idx in range(n_episodes):
        print(f"  Episode {ep_idx + 1}/{n_episodes} ...", end=" ", flush=True)

        obs = env.reset()
        # Handle tuple returns from reset
        if isinstance(obs, tuple):
            obs, info = obs
        else:
            info = {}

        done = False
        ep_reward = 0.0
        ep_steps = 0
        ep_collisions = 0
        ep_speeds = []
        ep_success = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            result = env.step(action)

            # Handle both gym and gymnasium step returns
            if len(result) == 5:
                obs, reward, done, truncated, info = result
                done = done or truncated
            else:
                obs, reward, done, info = result

            ep_reward += reward
            ep_steps += 1

            # Track speed
            try:
                current_speed = env.vehicle.get_speed()
                ep_speeds.append(current_speed)
            except Exception:
                pass

            # Track collisions
            try:
                if env.collision_detected:
                    ep_collisions += 1
            except Exception:
                pass

            # Safety: cap at 5000 steps
            if ep_steps >= 5000:
                print("[MAX STEPS] ", end="")
                break

        # Track success
        try:
            ep_success = bool(env.success_state)
        except Exception:
            ep_success = False

        avg_speed = float(np.mean(ep_speeds)) if ep_speeds else 0.0

        record = {
            "episode": ep_idx + 1,
            "total_reward": round(float(ep_reward), 2),
            "episode_length": ep_steps,
            "collisions": ep_collisions,
            "avg_speed": round(avg_speed, 2),
            "success": int(ep_success),
        }
        episode_records.append(record)

        print(f"Reward={ep_reward:.2f}  Steps={ep_steps}  "
              f"Collisions={ep_collisions}  Speed={avg_speed:.1f}  "
              f"Success={'✓' if ep_success else '✗'}")

    # ── Generate Outputs ──────────────────────────────────────────────────
    df = pd.DataFrame(episode_records)

    # ── Per-Episode Table ─────────────────────────────────────────────────
    csv_path = os.path.join(EVAL_TABLES_DIR, "eval_per_episode.csv")
    df.to_csv(csv_path, index=False)

    txt_path = os.path.join(EVAL_TABLES_DIR, "eval_per_episode.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("Evaluation Results — Per Episode\n")
        f.write("Standard RL Agent (No Emotions)\n")
        f.write("=" * 70 + "\n\n")
        f.write(df.to_string(index=False))
        f.write("\n")

    print(f"\n  ✓ Per-episode table → {csv_path}")
    print(f"  ✓ Per-episode table → {txt_path}")

    # ── Aggregate Summary ─────────────────────────────────────────────────
    agg_metrics = ["total_reward", "episode_length", "collisions", "avg_speed", "success"]
    agg_rows = []
    for metric in agg_metrics:
        vals = df[metric].values
        agg_rows.append({
            "Metric": metric,
            "Mean": round(float(np.mean(vals)), 4),
            "Std": round(float(np.std(vals)), 4),
            "Min": round(float(np.min(vals)), 4),
            "Max": round(float(np.max(vals)), 4),
        })

    agg_df = pd.DataFrame(agg_rows)

    csv_path2 = os.path.join(EVAL_TABLES_DIR, "eval_aggregate_summary.csv")
    agg_df.to_csv(csv_path2, index=False)

    txt_path2 = os.path.join(EVAL_TABLES_DIR, "eval_aggregate_summary.txt")
    with open(txt_path2, "w", encoding="utf-8") as f:
        f.write("Evaluation Results — Aggregate Summary\n")
        f.write("Standard RL Agent (No Emotions)\n")
        f.write("=" * 70 + "\n\n")
        f.write(agg_df.to_string(index=False))
        f.write("\n")

    print(f"  ✓ Aggregate summary → {csv_path2}")
    print(f"  ✓ Aggregate summary → {txt_path2}")

    # ── Plots ─────────────────────────────────────────────────────────────
    _generate_eval_plots(df, n_episodes)

    print(f"\n{'=' * 60}")
    print(f"  Evaluation Complete!")
    print(f"  Results: {RESULTS_DIR}")
    print(f"{'=' * 60}\n")

    return episode_records


def _generate_eval_plots(df, n_episodes):
    """Generate evaluation plots."""
    try:
        plt.style.use("seaborn-v0_8-darkgrid")
    except Exception:
        pass

    episodes = df["episode"].values

    # ── 1. Reward per episode ─────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(episodes, df["total_reward"], color="#2196F3", edgecolor="white", linewidth=0.8)
    ax.axhline(df["total_reward"].mean(), color="#F44336", linestyle="--", linewidth=2, label=f"Mean={df['total_reward'].mean():.1f}")
    ax.set_xlabel("Episode", fontsize=11)
    ax.set_ylabel("Total Reward", fontsize=11)
    ax.set_title("Reward per Episode — Standard RL Agent", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_xticks(episodes)
    fig.tight_layout()
    fig.savefig(os.path.join(EVAL_PLOTS_DIR, "reward_per_episode.png"), dpi=150)
    plt.close(fig)
    print(f"  ✓ Plot: reward_per_episode.png")

    # ── 2. Collisions per episode ─────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(episodes, df["collisions"], color="#F44336", edgecolor="white", linewidth=0.8)
    ax.axhline(df["collisions"].mean(), color="#2196F3", linestyle="--", linewidth=2, label=f"Mean={df['collisions'].mean():.2f}")
    ax.set_xlabel("Episode", fontsize=11)
    ax.set_ylabel("Collisions", fontsize=11)
    ax.set_title("Collisions per Episode — Standard RL Agent", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_xticks(episodes)
    fig.tight_layout()
    fig.savefig(os.path.join(EVAL_PLOTS_DIR, "collisions_per_episode.png"), dpi=150)
    plt.close(fig)
    print(f"  ✓ Plot: collisions_per_episode.png")

    # ── 3. Speed per episode ──────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(episodes, df["avg_speed"], color="#4CAF50", edgecolor="white", linewidth=0.8)
    ax.axhline(df["avg_speed"].mean(), color="#FF9800", linestyle="--", linewidth=2, label=f"Mean={df['avg_speed'].mean():.1f} km/h")
    ax.set_xlabel("Episode", fontsize=11)
    ax.set_ylabel("Avg Speed (km/h)", fontsize=11)
    ax.set_title("Average Speed per Episode — Standard RL Agent", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_xticks(episodes)
    fig.tight_layout()
    fig.savefig(os.path.join(EVAL_PLOTS_DIR, "speed_per_episode.png"), dpi=150)
    plt.close(fig)
    print(f"  ✓ Plot: speed_per_episode.png")

    # ── 4. Success per episode ────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#4CAF50" if s else "#F44336" for s in df["success"]]
    ax.bar(episodes, df["success"], color=colors, edgecolor="white", linewidth=0.8)
    ax.axhline(df["success"].mean(), color="#FF9800", linestyle="--", linewidth=2, label=f"Rate={df['success'].mean():.0%}")
    ax.set_xlabel("Episode", fontsize=11)
    ax.set_ylabel("Success (1=yes, 0=no)", fontsize=11)
    ax.set_title("Success per Episode — Standard RL Agent", fontsize=13, fontweight="bold")
    ax.set_yticks([0, 1])
    ax.legend(fontsize=10)
    ax.set_xticks(episodes)
    fig.tight_layout()
    fig.savefig(os.path.join(EVAL_PLOTS_DIR, "success_per_episode.png"), dpi=150)
    plt.close(fig)
    print(f"  ✓ Plot: success_per_episode.png")

    # ── 5. Key metrics summary bar ────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    metric_names = ["Avg\nReward", "Avg\nSpeed", "Avg\nCollisions", "Success\nRate (%)"]
    metric_vals = [
        df["total_reward"].mean(),
        df["avg_speed"].mean(),
        df["collisions"].mean(),
        df["success"].mean() * 100,
    ]
    bar_colors = ["#2196F3", "#4CAF50", "#F44336", "#FF9800"]
    bars = ax.bar(metric_names, metric_vals, color=bar_colors, edgecolor="white", linewidth=1.2)
    for bar, val in zip(bars, metric_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}", ha="center", fontweight="bold", fontsize=12)
    ax.set_title("Key Metrics Summary — Standard RL Agent", fontsize=14, fontweight="bold")
    ax.set_ylabel("Value", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(EVAL_PLOTS_DIR, "key_metrics_summary_bar.png"), dpi=150)
    plt.close(fig)
    print(f"  ✓ Plot: key_metrics_summary_bar.png")


# ═════════════════════════════════════════════════════════════════════════════
# Find Best Checkpoint
# ═════════════════════════════════════════════════════════════════════════════

def find_latest_checkpoint(log_dir):
    """Find the checkpoint with the highest step count."""
    import re
    pattern = os.path.join(log_dir, "**", "model_*_steps.zip")
    checkpoints = glob.glob(pattern, recursive=True)
    if not checkpoints:
        return None

    def extract_steps(path):
        match = re.search(r'model_(\d+)_steps\.zip', os.path.basename(path))
        return int(match.group(1)) if match else 0

    checkpoints.sort(key=extract_steps, reverse=True)
    return checkpoints[0]


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

AlgorithmRL = CONFIG["algorithm"]
vae = None
if CONFIG["vae_model"]:
    vae = load_vae(f'./vae/log_dir/{CONFIG["vae_model"]}', LSIZE)
observation_space, encode_state_fn, decode_vae_fn = create_encode_state_fn(vae, CONFIG["state"])

env = CarlaRouteEnv(obs_res=CONFIG["obs_res"], host="localhost", port=2000,
                    reward_fn=reward_functions[CONFIG["reward_fn"]],
                    observation_space=observation_space,
                    encode_state_fn=encode_state_fn, decode_vae_fn=decode_vae_fn,
                    fps=15, action_smoothing=CONFIG["action_smoothing"],
                    action_space_type='continuous', activate_spectator=False, activate_render=True) #change render

for wrapper_class_str in CONFIG["wrappers"]:
    wrap_class, wrap_params = parse_wrapper_class(wrapper_class_str)
    env = wrap_class(env, *wrap_params)


if cli_args.eval_only:
    # ── EVAL-ONLY MODE ────────────────────────────────────────────────────
    print("\n[MODE] Evaluation Only — Skipping training\n")

    # Try to load the model
    model_path = reload_model
    if not os.path.exists(model_path):
        # Fallback: find latest checkpoint
        model_path = find_latest_checkpoint(log_dir)
        if model_path is None:
            print("[ERROR] No checkpoint found! Cannot run evaluation.")
            sys.exit(1)

    print(f"Loading model: {model_path}")
    model = AlgorithmRL.load(model_path, env=env, device='cuda', seed=seed)

    run_evaluation(env, model, n_episodes=cli_args.eval_episodes)

else:
    # ── TRAINING + EVALUATION MODE ────────────────────────────────────────
    if reload_model == "":
        model = AlgorithmRL('MultiInputPolicy', env, verbose=1, seed=seed, tensorboard_log=log_dir, device='cuda',
                            **CONFIG["algorithm_params"])
        model_suffix = f"{int(time.time())}_DDPG"
    else:
        model = AlgorithmRL.load(reload_model, env=env, device='cuda', seed=seed, **CONFIG["algorithm_params"])
        model_suffix = f"{reload_model.split('/')[-2].split('_')[-1]}_finetuning"

    model_name = f'{model.__class__.__name__}_{model_suffix}'

    model_dir = os.path.join(log_dir, model_name)
    new_logger = configure(model_dir, ["stdout", "csv", "tensorboard"])
    model.set_logger(new_logger)
    write_json(CONFIG, os.path.join(model_dir, 'config.json'))

    model.learn(total_timesteps=total_timesteps,
                callback=[HParamCallback(CONFIG), TensorboardCallback(1), CheckpointCallback(
                    save_freq=total_timesteps // 10,
                    save_path=model_dir,
                    name_prefix="model")], reset_num_timesteps=False)

    # ── Auto-evaluate after training ──────────────────────────────────────
    print("\n[AUTO] Running post-training evaluation...\n")
    run_evaluation(env, model, n_episodes=cli_args.eval_episodes)

