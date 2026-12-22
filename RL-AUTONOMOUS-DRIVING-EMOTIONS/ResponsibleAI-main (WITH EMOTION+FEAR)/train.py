import warnings
import os
import sys
import argparse

warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import config
import time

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

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ═══════════════════════════════════════════════════════════════════════════════
# CLI Args
# ═══════════════════════════════════════════════════════════════════════════════

parser = argparse.ArgumentParser(description="Train or evaluate the emotion-aware RL driving agent")
parser.add_argument("--eval-only", action="store_true",
                    help="Skip training, load best checkpoint, run 10-episode evaluation")
parser.add_argument("--eval-episodes", type=int, default=10,
                    help="Number of evaluation episodes (default: 10)")
cli_args = parser.parse_args()


# ═══════════════════════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════════════════════

log_dir = 'tensorboard'
os.makedirs(log_dir, exist_ok=True)
reload_model = "tensorboard/PPO_DDPG_finetuning/model_1000000_steps.zip"
total_timesteps = 200000

seed = CONFIG["seed"]

AlgorithmRL = CONFIG["algorithm"]
vae = None
if CONFIG["vae_model"]:
    vae = load_vae(f'./vae/log_dir/{CONFIG["vae_model"]}', LSIZE)
observation_space, encode_state_fn, decode_vae_fn = create_encode_state_fn(vae, CONFIG["state"])


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def safe_div(a, b, default=0.0):
    """Safe division — returns default on zero denominator."""
    return a / b if b != 0 else default


def find_best_checkpoint(model_dir):
    """Find the latest (highest step) model checkpoint in a directory."""
    import glob
    pattern = os.path.join(model_dir, "model_*_steps.zip")
    files = glob.glob(pattern)
    if not files:
        # Search one level up
        pattern = os.path.join(os.path.dirname(model_dir), "**", "model_*_steps.zip")
        files = glob.glob(pattern, recursive=True)
    if not files:
        return None
    # Extract step numbers and pick highest
    def extract_steps(f):
        base = os.path.basename(f)
        try:
            return int(base.replace("model_", "").replace("_steps.zip", ""))
        except ValueError:
            return 0
    files.sort(key=extract_steps, reverse=True)
    return files[0]


# ═══════════════════════════════════════════════════════════════════════════════
# Evaluation Loop
# ═══════════════════════════════════════════════════════════════════════════════

def run_evaluation(env, model, n_episodes=10):
    """
    Run n_episodes with deterministic=True.
    Collect emotion-aware metrics for each episode.
    Returns a list of per-episode dicts.
    """
    print(f"\n{'='*60}")
    print(f"  EVALUATION — {n_episodes} Episodes (Emotion + Fear Aware)")
    print(f"{'='*60}\n")

    episode_results = []

    for ep_idx in range(n_episodes):
        print(f"  Episode {ep_idx + 1}/{n_episodes}...", end="", flush=True)
        state, info = env.reset()
        if isinstance(state, tuple):
            state, info = state

        done = False
        ep_reward = 0.0
        ep_steps = 0
        max_steps = 5000  # safety limit

        while not done and ep_steps < max_steps:
            # Context-gating (same as training)
            tl_dist = getattr(env, 'tl_dist', info.get('tl_dist', 100.0))
            pedestrian_ahead = getattr(env, 'pedestrian_ahead', info.get('pedestrian_ahead', False))

            in_zone = tl_dist < 30.0
            if pedestrian_ahead:
                in_zone = True

            if in_zone:
                action, _ = model.predict(state, deterministic=True)
            else:
                action = 0  # Force GO

            state, reward, done, truncated, info = env.step(action)
            ep_reward += reward
            ep_steps += 1

            if done or truncated:
                break

        # Gather per-episode metrics from env
        avg_speed = safe_div(env.speed_accum, env.step_count)
        avg_center_dev = safe_div(env.center_lane_deviation, env.step_count)

        # Fear metrics
        fear_history = getattr(env, 'fear_score_history', [])
        emotion_history = getattr(env, 'emotion_dominant_history', [])

        avg_fear = float(np.mean(fear_history)) if fear_history else 0.0
        max_fear = float(np.max(fear_history)) if fear_history else 0.0

        # Dominant emotion counts
        dominant_counts = {}
        for emo in ['Fear', 'Calmness', 'Urgency', 'Restlessness', 'Laziness']:
            dominant_counts[emo] = emotion_history.count(emo)

        total_emo_steps = len(emotion_history) if emotion_history else 1
        fear_dominant_pct = safe_div(dominant_counts.get('Fear', 0), total_emo_steps) * 100

        # Red light metrics
        rl_encountered = getattr(env, 'red_lights_encountered', 0)
        rl_stopped = getattr(env, 'red_lights_stopped', 0)
        rl_violated = getattr(env, 'red_lights_violated', 0)
        rl_compliance = safe_div(rl_stopped, rl_encountered) * 100

        # Pedestrian metrics
        ped_encountered = getattr(env, 'pedestrians_encountered', 0)
        ped_yields = getattr(env, 'pedestrian_yields', 0)
        ped_collisions = getattr(env, 'pedestrian_collisions', 0)
        ped_yield_rate = safe_div(ped_yields, ped_encountered) * 100

        ep_result = {
            'episode': ep_idx + 1,
            'total_reward': ep_reward,
            'mean_reward': safe_div(ep_reward, ep_steps),
            'episode_length': ep_steps,
            'avg_speed_kmh': avg_speed,
            'avg_center_deviation_m': avg_center_dev,
            'collision_count': 1 if env.collision_detected else 0,
            'episode_success': env.success_state,
            'avg_fear_score': avg_fear,
            'max_fear_score': max_fear,
            'fear_dominant_pct': fear_dominant_pct,
            'red_lights_encountered': rl_encountered,
            'red_lights_stopped': rl_stopped,
            'red_lights_violated': rl_violated,
            'red_light_compliance_rate': rl_compliance,
            'pedestrians_encountered': ped_encountered,
            'pedestrian_yields': ped_yields,
            'pedestrian_collisions': ped_collisions,
            'pedestrian_yield_rate': ped_yield_rate,
            'dominant_emotion_counts': dominant_counts,
        }
        episode_results.append(ep_result)

        print(f"  Reward={ep_reward:.1f}  Steps={ep_steps}  "
              f"Fear={avg_fear:.3f}  RL_Comply={rl_compliance:.0f}%  "
              f"PedYield={ped_yield_rate:.0f}%  "
              f"{'✓' if env.success_state else '✗'}")

    return episode_results


# ═══════════════════════════════════════════════════════════════════════════════
# Evaluation Plots
# ═══════════════════════════════════════════════════════════════════════════════

def generate_evaluation_plots(results, output_dir):
    """Generate all 8 evaluation plots."""
    plots_dir = os.path.join(output_dir, "plots", "evaluation")
    os.makedirs(plots_dir, exist_ok=True)

    episodes = [r['episode'] for r in results]
    n = len(episodes)

    # ── Plot 1: Total Reward per Episode ──────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 5))
    rewards = [r['total_reward'] for r in results]
    ax.plot(episodes, rewards, 'o-', color='#ff7f0e', linewidth=2, markersize=8)
    ax.axhline(np.mean(rewards), color='red', linestyle='--', alpha=0.6, label=f'Mean: {np.mean(rewards):.1f}')
    ax.set_xlabel("Episode", fontsize=12)
    ax.set_ylabel("Total Reward", fontsize=12)
    ax.set_title("Total Reward — Evaluation Episodes", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "reward_per_episode.png"), dpi=150)
    plt.close(fig)

    # ── Plot 2: Fear Score per Episode ────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 5))
    fears = [r['avg_fear_score'] for r in results]
    ax.plot(episodes, fears, 'o-', color='#d62728', linewidth=2, markersize=8)
    ax.axhline(np.mean(fears), color='red', linestyle='--', alpha=0.4, label=f'Mean: {np.mean(fears):.3f}')
    ax.set_xlabel("Episode", fontsize=12)
    ax.set_ylabel("Average Fear Score", fontsize=12)
    ax.set_title("Average Fear Score — Evaluation Episodes", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "fear_score_per_episode.png"), dpi=150)
    plt.close(fig)

    # ── Plot 3: Red Light Compliance per Episode ──────────────────────────
    fig, ax = plt.subplots(figsize=(12, 5))
    rl_comp = [r['red_light_compliance_rate'] for r in results]
    ax.plot(episodes, rl_comp, 's-', color='#2ca02c', linewidth=2, markersize=8)
    mean_rl = np.mean(rl_comp)
    ax.axhline(mean_rl, color='green', linestyle='--', alpha=0.5, label=f'Mean: {mean_rl:.1f}%')
    ax.set_xlabel("Episode", fontsize=12)
    ax.set_ylabel("Compliance Rate (%)", fontsize=12)
    ax.set_title("Red Light Compliance Rate — Evaluation Episodes", fontsize=14)
    ax.set_ylim(-5, 105)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "red_light_compliance_per_episode.png"), dpi=150)
    plt.close(fig)

    # ── Plot 4: Pedestrian Yield Rate per Episode ─────────────────────────
    fig, ax = plt.subplots(figsize=(12, 5))
    ped_yr = [r['pedestrian_yield_rate'] for r in results]
    ax.plot(episodes, ped_yr, 'D-', color='#9467bd', linewidth=2, markersize=8)
    mean_py = np.mean(ped_yr)
    ax.axhline(mean_py, color='purple', linestyle='--', alpha=0.5, label=f'Mean: {mean_py:.1f}%')
    ax.set_xlabel("Episode", fontsize=12)
    ax.set_ylabel("Yield Rate (%)", fontsize=12)
    ax.set_title("Pedestrian Yield Rate — Evaluation Episodes", fontsize=14)
    ax.set_ylim(-5, 105)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "pedestrian_yield_per_episode.png"), dpi=150)
    plt.close(fig)

    # ── Plot 5: Dominant Emotion Distribution ─────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    # Aggregate across all episodes
    total_counts = {'Fear': 0, 'Calmness': 0, 'Urgency': 0, 'Restlessness': 0, 'Laziness': 0}
    for r in results:
        for emo, cnt in r['dominant_emotion_counts'].items():
            total_counts[emo] = total_counts.get(emo, 0) + cnt
    total_steps = sum(total_counts.values())
    if total_steps == 0:
        total_steps = 1

    pct = {k: v / total_steps * 100 for k, v in total_counts.items()}
    sorted_emo = sorted(pct.items(), key=lambda x: x[1], reverse=False)
    labels = [x[0] for x in sorted_emo]
    values = [x[1] for x in sorted_emo]

    emo_colors = {'Fear': '#d62728', 'Calmness': '#2ca02c', 'Urgency': '#ff7f0e',
                  'Restlessness': '#1f77b4', 'Laziness': '#9467bd'}
    bar_colors = [emo_colors.get(l, '#888') for l in labels]

    bars = ax.barh(labels, values, color=bar_colors, edgecolor='white', linewidth=1.2)
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va='center', fontsize=11, fontweight='bold')
    ax.set_xlabel("% of Total Timesteps", fontsize=12)
    ax.set_title("Dominant Emotion Distribution — Evaluation", fontsize=14)
    ax.grid(True, alpha=0.3, axis='x')
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "dominant_emotion_distribution.png"), dpi=150)
    plt.close(fig)

    # ── Plot 6: Fear Score vs Red Light Compliance ────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    x_fear = [r['avg_fear_score'] for r in results]
    y_rl = [r['red_light_compliance_rate'] for r in results]
    ax.scatter(x_fear, y_rl, s=120, c='#d62728', edgecolors='black', linewidth=1, zorder=5)
    for i, r in enumerate(results):
        ax.annotate(f"Ep{r['episode']}", (x_fear[i], y_rl[i]),
                    textcoords="offset points", xytext=(8, 8), fontsize=9)
    ax.set_xlabel("Average Fear Score", fontsize=12)
    ax.set_ylabel("Red Light Compliance Rate (%)", fontsize=12)
    ax.set_title("Fear Score vs Red Light Compliance", fontsize=14)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "fear_vs_redlight_scatter.png"), dpi=150)
    plt.close(fig)

    # ── Plot 7: Fear Score vs Pedestrian Yield Rate ───────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    y_py = [r['pedestrian_yield_rate'] for r in results]
    ax.scatter(x_fear, y_py, s=120, c='#9467bd', edgecolors='black', linewidth=1, zorder=5)
    for i, r in enumerate(results):
        ax.annotate(f"Ep{r['episode']}", (x_fear[i], y_py[i]),
                    textcoords="offset points", xytext=(8, 8), fontsize=9)
    ax.set_xlabel("Average Fear Score", fontsize=12)
    ax.set_ylabel("Pedestrian Yield Rate (%)", fontsize=12)
    ax.set_title("Fear Score vs Pedestrian Yield Rate", fontsize=14)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "fear_vs_pedestrian_scatter.png"), dpi=150)
    plt.close(fig)

    # ── Plot 8: Key Metrics Summary Bar Chart ─────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 5))
    metric_names = ['Avg Speed\n(km/h)', 'Center Dev\n(m×10)', 'Red Light\nCompliance%',
                    'Ped Yield\nRate%', 'Fear\nDominant%']
    metric_values = [
        np.mean([r['avg_speed_kmh'] for r in results]),
        np.mean([r['avg_center_deviation_m'] for r in results]) * 10,  # scale for visibility
        np.mean([r['red_light_compliance_rate'] for r in results]),
        np.mean([r['pedestrian_yield_rate'] for r in results]),
        np.mean([r['fear_dominant_pct'] for r in results]),
    ]
    bar_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd', '#d62728']
    bars = ax.bar(metric_names, metric_values, color=bar_colors, edgecolor='white', linewidth=1.2)
    for bar, val in zip(bars, metric_values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}", ha='center', fontsize=11, fontweight='bold')
    ax.set_ylabel("Value", fontsize=12)
    ax.set_title("Evaluation Summary — Mean Metrics across Episodes", fontsize=14)
    ax.grid(True, alpha=0.3, axis='y')
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "key_metrics_summary_bar.png"), dpi=150)
    plt.close(fig)

    print(f"  ✓ 8 evaluation plots saved to {plots_dir}")
    return plots_dir


# ═══════════════════════════════════════════════════════════════════════════════
# Evaluation Tables
# ═══════════════════════════════════════════════════════════════════════════════

def generate_evaluation_tables(results, output_dir):
    """Generate all evaluation tables (CSV + TXT)."""
    tables_dir = os.path.join(output_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)

    # ── Table 1: eval_per_episode ─────────────────────────────────────────
    rows = []
    for r in results:
        rows.append({
            'Episode': r['episode'],
            'Total Reward': f"{r['total_reward']:.1f}",
            'Mean Reward': f"{r['mean_reward']:.3f}",
            'Avg Speed': f"{r['avg_speed_kmh']:.1f}",
            'Center Dev': f"{r['avg_center_deviation_m']:.3f}",
            'Collisions': r['collision_count'],
            'Red Light Compl%': f"{r['red_light_compliance_rate']:.1f}",
            'Ped Yield%': f"{r['pedestrian_yield_rate']:.1f}",
            'Avg Fear': f"{r['avg_fear_score']:.4f}",
            'Fear Dom%': f"{r['fear_dominant_pct']:.1f}",
            'Success': '✓' if r['episode_success'] else '✗',
        })

    # Summary row
    n = len(results)
    mean_std = lambda key: (np.mean([r[key] for r in results]), np.std([r[key] for r in results]))

    m_rew, s_rew = mean_std('total_reward')
    m_mr, s_mr = mean_std('mean_reward')
    m_sp, s_sp = mean_std('avg_speed_kmh')
    m_cd, s_cd = mean_std('avg_center_deviation_m')
    m_col, s_col = mean_std('collision_count')
    m_rl, s_rl = mean_std('red_light_compliance_rate')
    m_py, s_py = mean_std('pedestrian_yield_rate')
    m_fear, s_fear = mean_std('avg_fear_score')
    m_fd, s_fd = mean_std('fear_dominant_pct')
    success_rate = sum(1 for r in results if r['episode_success']) / max(n, 1) * 100

    rows.append({
        'Episode': 'MEAN±STD',
        'Total Reward': f"{m_rew:.1f}±{s_rew:.1f}",
        'Mean Reward': f"{m_mr:.3f}±{s_mr:.3f}",
        'Avg Speed': f"{m_sp:.1f}±{s_sp:.1f}",
        'Center Dev': f"{m_cd:.3f}±{s_cd:.3f}",
        'Collisions': f"{m_col:.1f}±{s_col:.1f}",
        'Red Light Compl%': f"{m_rl:.1f}±{s_rl:.1f}",
        'Ped Yield%': f"{m_py:.1f}±{s_py:.1f}",
        'Avg Fear': f"{m_fear:.4f}±{s_fear:.4f}",
        'Fear Dom%': f"{m_fd:.1f}±{s_fd:.1f}",
        'Success': f"{success_rate:.0f}%",
    })

    per_ep_df = pd.DataFrame(rows)
    per_ep_df.to_csv(os.path.join(tables_dir, "eval_per_episode.csv"), index=False)
    with open(os.path.join(tables_dir, "eval_per_episode.txt"), "w", encoding="utf-8") as f:
        f.write("=" * 130 + "\n")
        f.write("PER-EPISODE EVALUATION — Emotion + Fear Aware Agent\n")
        f.write("=" * 130 + "\n\n")
        f.write(per_ep_df.to_string(index=False))
        f.write("\n")

    # ── Table 2: eval_aggregate_summary ───────────────────────────────────
    numeric_keys = [
        ('total_reward', 'Total Reward'),
        ('mean_reward', 'Mean Reward'),
        ('episode_length', 'Episode Length'),
        ('avg_speed_kmh', 'Avg Speed (km/h)'),
        ('avg_center_deviation_m', 'Avg Center Deviation (m)'),
        ('collision_count', 'Collision Count'),
        ('avg_fear_score', 'Avg Fear Score'),
        ('max_fear_score', 'Max Fear Score'),
        ('fear_dominant_pct', 'Fear Dominant %'),
        ('red_lights_encountered', 'Red Lights Encountered'),
        ('red_lights_stopped', 'Red Lights Stopped'),
        ('red_lights_violated', 'Red Lights Violated'),
        ('red_light_compliance_rate', 'Red Light Compliance Rate'),
        ('pedestrians_encountered', 'Pedestrians Encountered'),
        ('pedestrian_yields', 'Pedestrian Yields'),
        ('pedestrian_collisions', 'Pedestrian Collisions'),
        ('pedestrian_yield_rate', 'Pedestrian Yield Rate'),
    ]

    agg_rows = []
    for key, label in numeric_keys:
        vals = [r[key] for r in results]
        agg_rows.append({
            'Metric': label,
            'Mean': round(float(np.mean(vals)), 4),
            'Std': round(float(np.std(vals)), 4),
            'Min': round(float(np.min(vals)), 4),
            'Max': round(float(np.max(vals)), 4),
        })

    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(os.path.join(tables_dir, "eval_aggregate_summary.csv"), index=False)
    with open(os.path.join(tables_dir, "eval_aggregate_summary.txt"), "w", encoding="utf-8") as f:
        f.write("=" * 90 + "\n")
        f.write("AGGREGATE EVALUATION SUMMARY — Emotion + Fear Aware Agent\n")
        f.write("=" * 90 + "\n\n")
        f.write(agg_df.to_string(index=False))
        f.write("\n")

    # ── Table 3: eval_emotion_summary ─────────────────────────────────────
    emotions = ['Fear', 'Calmness', 'Urgency', 'Restlessness', 'Laziness']
    emo_rows = []

    total_all_steps = 0
    total_dom_counts = {e: 0 for e in emotions}
    for r in results:
        for e in emotions:
            total_dom_counts[e] += r['dominant_emotion_counts'].get(e, 0)
        total_all_steps += sum(r['dominant_emotion_counts'].values())

    if total_all_steps == 0:
        total_all_steps = 1

    # For mean/max scores, we map emotion names to progress.csv-style keys
    # But in eval, we only have aggregate fear, not per-step scores for each emotion
    # Use what we have from dominant counts
    for emo in emotions:
        emo_rows.append({
            'Emotion': emo,
            'Total Steps Dominant': total_dom_counts[emo],
            '% of All Steps': round(total_dom_counts[emo] / total_all_steps * 100, 2),
            'Mean Score': '-',  # Not tracked per-step in eval
            'Max Score': '-',
        })

    # Override for Fear which we DO track
    for row in emo_rows:
        if row['Emotion'] == 'Fear':
            fear_means = [r['avg_fear_score'] for r in results]
            fear_maxes = [r['max_fear_score'] for r in results]
            row['Mean Score'] = round(float(np.mean(fear_means)), 4)
            row['Max Score'] = round(float(np.max(fear_maxes)), 4)

    emo_df = pd.DataFrame(emo_rows)
    emo_df.to_csv(os.path.join(tables_dir, "eval_emotion_summary.csv"), index=False)
    with open(os.path.join(tables_dir, "eval_emotion_summary.txt"), "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("EMOTION SUMMARY — Evaluation\n")
        f.write("=" * 80 + "\n\n")
        f.write(emo_df.to_string(index=False))
        f.write("\n")

    print(f"  ✓ Evaluation tables saved to {tables_dir}")
    return tables_dir


# ═══════════════════════════════════════════════════════════════════════════════
# Console Summary
# ═══════════════════════════════════════════════════════════════════════════════

def print_and_save_summary(results, output_dir):
    """Print clean summary to console and save to file."""
    n = len(results)
    summary_lines = []

    def p(line=""):
        summary_lines.append(line)
        print(line)

    p("=" * 70)
    p("  EVALUATION SUMMARY — Emotion + Fear Aware Driving Agent")
    p("=" * 70)
    p()

    # Key metrics
    m = lambda key: np.mean([r[key] for r in results])
    s = lambda key: np.std([r[key] for r in results])

    p(f"  Episodes:                  {n}")
    p(f"  Success Rate:              {sum(1 for r in results if r['episode_success'])}/{n} "
      f"({sum(1 for r in results if r['episode_success'])/max(n,1)*100:.0f}%)")
    p()
    p("  PERFORMANCE")
    p(f"    Avg Total Reward:        {m('total_reward'):.1f} ± {s('total_reward'):.1f}")
    p(f"    Avg Speed:               {m('avg_speed_kmh'):.1f} ± {s('avg_speed_kmh'):.1f} km/h")
    p(f"    Avg Center Deviation:    {m('avg_center_deviation_m'):.3f} ± {s('avg_center_deviation_m'):.3f} m")
    p()
    p("  SAFETY")
    p(f"    Red Light Compliance:    {m('red_light_compliance_rate'):.1f}%")
    p(f"    Pedestrian Yield Rate:   {m('pedestrian_yield_rate'):.1f}%")
    p(f"    Total Collisions:        {sum(r['collision_count'] for r in results)}")
    p(f"    Pedestrian Collisions:   {sum(r['pedestrian_collisions'] for r in results)}")
    p()
    p("  EMOTION / FEAR")
    p(f"    Avg Fear Score:          {m('avg_fear_score'):.4f} ± {s('avg_fear_score'):.4f}")
    p(f"    Max Fear Score:          {max(r['max_fear_score'] for r in results):.4f}")
    p(f"    Fear Dominant %:         {m('fear_dominant_pct'):.1f}%")
    p()

    # Dominant emotion breakdown
    total_counts = {}
    for r in results:
        for emo, cnt in r['dominant_emotion_counts'].items():
            total_counts[emo] = total_counts.get(emo, 0) + cnt
    total_steps = sum(total_counts.values())
    if total_steps > 0:
        p("  DOMINANT EMOTION DISTRIBUTION")
        for emo, cnt in sorted(total_counts.items(), key=lambda x: x[1], reverse=True):
            p(f"    {emo:20s}  {cnt:6d} steps  ({cnt/total_steps*100:.1f}%)")
    p()
    p("=" * 70)

    # Save to file
    summary_path = os.path.join(output_dir, "eval_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines))
    print(f"\n  ✓ Summary saved to {summary_path}")
    return summary_path


# ═══════════════════════════════════════════════════════════════════════════════
# Full eval pipeline
# ═══════════════════════════════════════════════════════════════════════════════

def full_evaluation(env, model, n_episodes=10):
    """Run evaluation + generate all plots, tables, summary."""
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(output_dir, exist_ok=True)

    results = run_evaluation(env, model, n_episodes=n_episodes)
    generate_evaluation_plots(results, output_dir)
    generate_evaluation_tables(results, output_dir)
    print_and_save_summary(results, output_dir)

    print(f"\n  All evaluation outputs saved to: {output_dir}")
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    env = CarlaRouteEnv(obs_res=CONFIG["obs_res"], host="localhost", port=2000,
                        reward_fn=reward_functions[CONFIG["reward_fn"]],
                        observation_space=observation_space,
                        encode_state_fn=encode_state_fn, decode_vae_fn=decode_vae_fn,
                        fps=15, action_smoothing=CONFIG["action_smoothing"],
                        action_space_type='continuous', activate_spectator=False,
                        activate_render=True,
                        eval=cli_args.eval_only)  # eval=True sets eval routes

    for wrapper_class_str in CONFIG["wrappers"]:
        wrap_class, wrap_params = parse_wrapper_class(wrapper_class_str)
        env = wrap_class(env, *wrap_params)

    if cli_args.eval_only:
        # ── Eval-only mode ────────────────────────────────────────────────
        print(f"\n[--eval-only] Loading model: {reload_model}")
        model = AlgorithmRL.load(reload_model, env=env, device='cuda', seed=seed,
                                 **CONFIG["algorithm_params"])
        full_evaluation(env, model, n_episodes=cli_args.eval_episodes)

    else:
        # ── Normal training mode ──────────────────────────────────────────
        if reload_model == "":
            model = AlgorithmRL('MultiInputPolicy', env, verbose=1, seed=seed,
                                tensorboard_log=log_dir, device='cuda',
                                **CONFIG["algorithm_params"])
            model_suffix = f"{int(time.time())}_DDPG"
        else:
            model = AlgorithmRL.load(reload_model, env=env, device='cuda', seed=seed,
                                     **CONFIG["algorithm_params"])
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

        # ── Run evaluation after training ─────────────────────────────────
        print("\n[Post-Training] Running evaluation...")
        full_evaluation(env, model, n_episodes=cli_args.eval_episodes)
