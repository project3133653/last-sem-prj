"""
Comprehensive Evaluation Script — Standard RL Agent (No Emotions)
=================================================================
Self-contained evaluation for the CARLA autonomous driving agent.
Runs N episodes, tracks safety / control / performance metrics,
computes statistics, generates plots, and writes a markdown report.

Usage:
    python eval.py --num_episodes 10
    python eval.py --model tensorboard/PPO_.../model_200000_steps.zip --num_episodes 5
"""

import os
import sys
import re
import time
import json
import argparse
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as scipy_stats

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# ── CLI ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Comprehensive evaluation of the standard RL CARLA agent")
parser.add_argument("--host",           default="localhost", type=str)
parser.add_argument("--port",           default=2000,        type=int)
parser.add_argument("--model",          default="",          type=str,  help="Path to .zip model file")
parser.add_argument("--no_render",      action="store_false",           help="Disable rendering")
parser.add_argument("--fps",            default=15,          type=int)
parser.add_argument("--no_record_video",action="store_false")
parser.add_argument("--config",         default="1",         type=str)
parser.add_argument("--num_episodes",   default=10,          type=int)
parser.add_argument("--max_steps",      default=3000,        type=int,  help="Max steps per episode before forced termination")
parser.add_argument("--output_dir",     default=".",         type=str,  help="Base dir for outputs")
args = vars(parser.parse_args())

# ── Config & imports (must come after config.set_config) ─────────────────────
import config
config.set_config(args["config"])

from stable_baselines3 import PPO, DDPG, SAC
from utils import VideoRecorder, parse_wrapper_class
from carla_env.state_commons import create_encode_state_fn, load_vae
from carla_env.rewards import reward_functions
from vae.utils.misc import LSIZE
from carla_env.wrappers import vector, get_displacement_vector
from carla_env.carla_route_env import CarlaRouteEnv
from config import CONFIG

AGENT_LABEL = "Standard RL Agent (No Emotions)"


# ═════════════════════════════════════════════════════════════════════════════
# Helpers
# ═════════════════════════════════════════════════════════════════════════════

def safe_div(a, b, default=0.0):
    return a / b if b != 0 else default


def confidence_interval(data, confidence=0.95):
    """Return (mean, ci_low, ci_high) for *data*."""
    n = len(data)
    if n < 2:
        m = np.mean(data) if n else 0.0
        return m, m, m
    m, se = np.mean(data), scipy_stats.sem(data)
    h = se * scipy_stats.t.ppf((1 + confidence) / 2, n - 1)
    return float(m), float(m - h), float(m + h)


def get_model_path_from_train():
    """Extract reload_model path from train.py in the same directory."""
    try:
        with open("train.py", "r") as f:
            match = re.search(r'reload_model\s*=\s*["\']([^"\']+)["\']', f.read())
            if match:
                return match.group(1)
    except Exception as e:
        print(f"[WARN] Could not read train.py: {e}")
    return ""


# ═════════════════════════════════════════════════════════════════════════════
# Core evaluation loop
# ═════════════════════════════════════════════════════════════════════════════

def run_eval(env, model, model_path, record_video=False, num_episodes=10, output_dir="."):
    """Run *num_episodes* evaluation episodes and persist all artefacts."""

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(output_dir, "evaluation_output")
    plots_dir = os.path.join(out, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    model_name = os.path.basename(model_path)
    model_id = model_name.replace(".zip", "")

    # Optional video recorder
    video_recorder = None
    if record_video:
        vid_path = os.path.join(out, f"{model_id}_eval.avi")
        frame = env.render(mode="rgb_array")
        print(f"Recording video → {vid_path} ({frame.shape}@{env.fps}fps)")
        video_recorder = VideoRecorder(vid_path, frame_size=frame.shape, fps=env.fps)

    # ── Storage ──────────────────────────────────────────────────────────────
    episode_records = []          # one dict per episode
    all_step_rows = []            # flat list for CSV

    csv_columns = [
        "episode", "step", "throttle", "steer", "brake",
        "speed", "reward", "distance", "center_dev",
        "tl_state", "tl_dist", "pedestrian_ahead", "ped_dist",
        "decision", "in_zone", "collision",
        "deceleration",
        "vehicle_x", "vehicle_y",
    ]

    max_steps = args["max_steps"]

    print(f"\n{'='*60}")
    print(f"  {AGENT_LABEL} — Evaluation")
    print(f"  Episodes  : {num_episodes}")
    print(f"  Max steps : {max_steps}")
    print(f"  Model     : {model_path}")
    print(f"  Output    : {out}")
    print(f"{'='*60}\n")

    for ep_idx in range(num_episodes):
        print(f"Episode {ep_idx + 1}/{num_episodes}")
        state, info = env.reset()
        if isinstance(state, tuple):
            state, info = state

        done = False
        ep_reward = 0.0
        ep_steps = 0
        prev_speed = 0.0

        # Per-episode metric accumulators
        ep = {
            # Safety
            "red_light_violations": 0,
            "red_light_compliant_steps": 0,
            "red_light_total_steps": 0,
            "ped_yield_success": 0,
            "ped_encounters": 0,
            "ped_near_miss": 0,
            "total_collisions": 0,
            "ped_collisions": 0,
            # Control
            "hazard_reaction_steps": [],      # steps from hazard detect → brake
            "decel_values": [],               # per-step deceleration
            "stopping_dist_errors": [],       # deviation from ideal stop dist
            # Performance
            "success": False,
            "total_reward": 0.0,
            "speeds": [],
            "route_waypoints_total": len(env.route_waypoints),
            "waypoints_reached": 0,
            "distance_traveled": 0.0,
        }

        # Reaction-time tracking
        hazard_detected_step = None
        ped_braked_this_encounter = False
        ped_active = False

        while not done:
            # ---- Context-gating (mirrors train / existing eval) ----
            tl_dist = info.get("tl_dist", 100.0)
            pedestrian_ahead = info.get("pedestrian_ahead", False)
            tl_state = info.get("tl_state", 2)

            in_zone = tl_dist < 30.0
            if pedestrian_ahead:
                in_zone = True

            # Action selection
            if in_zone:
                action, _ = model.predict(state, deterministic=True)
            else:
                action = 0  # Force GO

            # Step
            state, reward, done, truncated, info = env.step(action)
            env.world.get_spectator().set_transform(env.camera.get_transform())
            ep_reward += reward
            ep_steps += 1

            current_speed = env.vehicle.get_speed()
            decel = prev_speed - current_speed  # positive = slowing down
            prev_speed = current_speed

            ep["speeds"].append(current_speed)
            ep["decel_values"].append(decel)

            # ── Traffic-light safety ────────────────────────────────
            curr_tl_state = info.get("tl_state", 2)
            curr_tl_dist = info.get("tl_dist", 100.0)

            if curr_tl_state == 0:  # Red
                ep["red_light_total_steps"] += 1
                if current_speed < 1.0:
                    ep["red_light_compliant_steps"] += 1
                if curr_tl_dist < 10.0 and current_speed > 5.0:
                    ep["red_light_violations"] += 1

            # ── Pedestrian safety ───────────────────────────────────
            curr_ped = info.get("pedestrian_ahead", False)
            ped_dist = getattr(env, "ped_dist", 100.0)

            if curr_ped:
                if not ped_active:
                    # New encounter
                    ep["ped_encounters"] += 1
                    ped_active = True
                    ped_braked_this_encounter = False
                    hazard_detected_step = ep_steps

                # Near-miss: passed within 5 m without stopping
                if ped_dist < 5.0 and current_speed > 3.0:
                    ep["ped_near_miss"] += 1

                # Check braking response
                if env.vehicle.control.brake > 0.1 or action == 1:
                    if not ped_braked_this_encounter:
                        ped_braked_this_encounter = True
                        ep["ped_yield_success"] += 1
                        if hazard_detected_step is not None:
                            ep["hazard_reaction_steps"].append(ep_steps - hazard_detected_step)
            else:
                ped_active = False

            # ── Collisions ──────────────────────────────────────────
            if env.collision_detected:
                ep["total_collisions"] += 1
                if getattr(env, "obst_type", "") == "pedestrian":
                    ep["ped_collisions"] += 1

            # ── Hazard reaction (traffic-light) ─────────────────────
            if tl_state == 0 and in_zone and hazard_detected_step is None:
                hazard_detected_step = ep_steps
            if tl_state == 0 and in_zone and env.vehicle.control.brake > 0.1:
                if hazard_detected_step is not None:
                    ep["hazard_reaction_steps"].append(ep_steps - hazard_detected_step)
                    hazard_detected_step = None

            # ── Stopping distance error ─────────────────────────────
            if tl_state == 0 and curr_tl_dist < 15.0 and current_speed < 1.0:
                ideal_stop = 2.0  # metres before the line
                ep["stopping_dist_errors"].append(abs(curr_tl_dist - ideal_stop))

            # ── CSV row ─────────────────────────────────────────────
            veh_loc = env.vehicle.get_transform().location
            all_step_rows.append({
                "episode": ep_idx,
                "step": ep_steps,
                "throttle": env.vehicle.control.throttle,
                "steer": env.vehicle.control.steer,
                "brake": env.vehicle.control.brake,
                "speed": current_speed,
                "reward": reward,
                "distance": env.distance_traveled,
                "center_dev": env.distance_from_center,
                "tl_state": curr_tl_state,
                "tl_dist": curr_tl_dist,
                "pedestrian_ahead": int(curr_ped),
                "ped_dist": ped_dist,
                "decision": info.get("decision", 0),
                "in_zone": int(in_zone),
                "collision": int(env.collision_detected),
                "deceleration": decel,
                "vehicle_x": veh_loc.x,
                "vehicle_y": veh_loc.y,
            })

            if record_video and video_recorder:
                video_recorder.add_frame(env.render(mode="rgb_array"))

            if done or truncated:
                break

            # Force-terminate episodes that exceed the step limit
            if ep_steps >= max_steps:
                print(f"  [WARN] Episode exceeded {max_steps} steps — forcing termination.")
                break

        # ── End-of-episode aggregation ────────────────────────────
        ep["success"] = env.success_state
        ep["total_reward"] = ep_reward
        ep["distance_traveled"] = env.distance_traveled
        ep["waypoints_reached"] = env.current_waypoint_index
        ep["episode_steps"] = ep_steps

        # Derived
        ep["red_light_compliance_rate"] = safe_div(
            ep["red_light_compliant_steps"], ep["red_light_total_steps"])
        ep["ped_yield_rate"] = safe_div(ep["ped_yield_success"], ep["ped_encounters"])
        ep["route_completion_pct"] = safe_div(
            ep["waypoints_reached"], ep["route_waypoints_total"]) * 100
        ep["avg_speed"] = float(np.mean(ep["speeds"])) if ep["speeds"] else 0.0
        ep["avg_reaction_time"] = float(np.mean(ep["hazard_reaction_steps"])) if ep["hazard_reaction_steps"] else 0.0
        ep["braking_smoothness"] = float(np.std(ep["decel_values"])) if ep["decel_values"] else 0.0
        ep["avg_stopping_dist_error"] = float(np.mean(ep["stopping_dist_errors"])) if ep["stopping_dist_errors"] else 0.0

        episode_records.append(ep)

        print(f"  → Steps={ep_steps}  Reward={ep_reward:.2f}  "
              f"Collisions={ep['total_collisions']}  "
              f"RLV={ep['red_light_violations']}  "
              f"PedEnc={ep['ped_encounters']}  "
              f"Success={ep['success']}")

    # ── Release video ────────────────────────────────────────────────────────
    if video_recorder:
        video_recorder.release()

    # ═════════════════════════════════════════════════════════════════════════
    # Aggregate statistics
    # ═════════════════════════════════════════════════════════════════════════

    metric_keys = [
        ("red_light_compliance_rate", "Red-Light Compliance Rate"),
        ("red_light_violations",     "Red-Light Violations"),
        ("ped_yield_rate",           "Pedestrian Yield Rate"),
        ("ped_near_miss",            "Pedestrian Near-Miss Events"),
        ("total_collisions",         "Total Collisions"),
        ("avg_reaction_time",        "Reaction Time to Hazard (steps)"),
        ("braking_smoothness",       "Braking Smoothness (decel σ)"),
        ("avg_stopping_dist_error",  "Stopping Distance Error (m)"),
        ("route_completion_pct",     "Route Completion (%)"),
        ("avg_speed",                "Average Speed (km/h)"),
        ("total_reward",             "Total Reward"),
    ]

    agg = {}
    for key, label in metric_keys:
        vals = [e[key] for e in episode_records]
        m, ci_lo, ci_hi = confidence_interval(vals)
        agg[key] = {
            "label": label,
            "mean": round(m, 4),
            "std": round(float(np.std(vals)), 4),
            "ci_95_low": round(ci_lo, 4),
            "ci_95_high": round(ci_hi, 4),
            "values": [round(v, 4) for v in vals],
        }

    success_count = sum(1 for e in episode_records if e["success"])
    agg["episode_success_rate"] = {
        "label": "Episode Success Rate",
        "mean": round(safe_div(success_count, num_episodes), 4),
        "std": 0.0,
        "ci_95_low": round(safe_div(success_count, num_episodes), 4),
        "ci_95_high": round(safe_div(success_count, num_episodes), 4),
        "values": [int(e["success"]) for e in episode_records],
    }

    # ═════════════════════════════════════════════════════════════════════════
    # Save outputs
    # ═════════════════════════════════════════════════════════════════════════

    # 1. JSON
    json_path = os.path.join(out, "evaluation_results.json")
    json_payload = {
        "agent": AGENT_LABEL,
        "model": model_path,
        "num_episodes": num_episodes,
        "timestamp": ts,
        "aggregated_metrics": agg,
        "per_episode": [{k: v for k, v in e.items()
                         if k not in ("speeds", "decel_values", "hazard_reaction_steps",
                                      "stopping_dist_errors")}
                        for e in episode_records],
    }
    with open(json_path, "w") as f:
        json.dump(json_payload, f, indent=2, default=str)
    print(f"\n✓ Saved evaluation_results.json → {json_path}")

    # 2. CSV
    csv_path = os.path.join(out, "episode_metrics.csv")
    pd.DataFrame(all_step_rows).to_csv(csv_path, index=False)
    print(f"✓ Saved episode_metrics.csv     → {csv_path}")

    # ═════════════════════════════════════════════════════════════════════════
    # Plots
    # ═════════════════════════════════════════════════════════════════════════

    _generate_plots(episode_records, agg, all_step_rows, plots_dir, num_episodes)
    print(f"✓ Saved plots                   → {plots_dir}")

    # ═════════════════════════════════════════════════════════════════════════
    # Markdown report
    # ═════════════════════════════════════════════════════════════════════════

    report_path = os.path.join(out, "evaluation_report.md")
    _generate_report(agg, episode_records, num_episodes, model_path, ts,
                     plots_dir, report_path)
    print(f"✓ Saved evaluation_report.md    → {report_path}")
    print(f"\n{'='*60}")
    print("  Evaluation complete!")
    print(f"{'='*60}\n")


# ═════════════════════════════════════════════════════════════════════════════
# Plot generation
# ═════════════════════════════════════════════════════════════════════════════

def _generate_plots(episodes, agg, step_rows, plots_dir, num_episodes):
    plt.style.use("seaborn-v0_8-darkgrid")
    ep_indices = list(range(1, num_episodes + 1))
    df = pd.DataFrame(step_rows)

    # ── 1. Metric trends across episodes ─────────────────────────────────
    trend_keys = [
        ("total_reward",             "Total Reward"),
        ("avg_speed",                "Avg Speed (km/h)"),
        ("route_completion_pct",     "Route Completion (%)"),
        ("total_collisions",         "Collisions"),
        ("red_light_violations",     "Red-Light Violations"),
        ("ped_near_miss",            "Ped Near-Miss"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()
    for i, (key, title) in enumerate(trend_keys):
        vals = [e[key] for e in episodes]
        axes[i].plot(ep_indices, vals, "o-", linewidth=2, markersize=5)
        axes[i].axhline(np.mean(vals), color="red", linestyle="--", alpha=0.6, label="mean")
        axes[i].set_title(title, fontsize=11)
        axes[i].set_xlabel("Episode")
        axes[i].legend(fontsize=8)
    fig.suptitle(f"{AGENT_LABEL} — Metric Trends", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(plots_dir, "metric_trends.png"), dpi=150)
    plt.close(fig)

    # ── 2. Distributions (box-plots) ─────────────────────────────────────
    dist_keys = ["total_reward", "avg_speed", "route_completion_pct",
                 "braking_smoothness", "avg_reaction_time"]
    dist_labels = ["Total Reward", "Avg Speed", "Route %",
                   "Brake Smooth.", "Reaction (steps)"]
    dist_data = [[e[k] for e in episodes] for k in dist_keys]

    fig, ax = plt.subplots(figsize=(12, 5))
    bp = ax.boxplot(dist_data, labels=dist_labels, patch_artist=True)
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_title(f"{AGENT_LABEL} — Metric Distributions", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "metric_distributions.png"), dpi=150)
    plt.close(fig)

    # ── 3. Safety violation frequencies ──────────────────────────────────
    safety_labels = ["Red-Light\nViolations", "Ped Near-\nMisses", "Total\nCollisions", "Ped\nCollisions"]
    safety_totals = [
        sum(e["red_light_violations"] for e in episodes),
        sum(e["ped_near_miss"] for e in episodes),
        sum(e["total_collisions"] for e in episodes),
        sum(e["ped_collisions"] for e in episodes),
    ]
    fig, ax = plt.subplots(figsize=(8, 5))
    bar_colors = ["#e74c3c", "#e67e22", "#2c3e50", "#8e44ad"]
    bars = ax.bar(safety_labels, safety_totals, color=bar_colors, edgecolor="white", linewidth=1.2)
    for bar, val in zip(bars, safety_totals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                str(val), ha="center", fontweight="bold", fontsize=12)
    ax.set_ylabel("Count")
    ax.set_title(f"{AGENT_LABEL} — Safety Violations (Total across {num_episodes} episodes)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "safety_violations.png"), dpi=150)
    plt.close(fig)

    # ── 4. Performance summary radar / bar chart ─────────────────────────
    perf_labels = ["Success\nRate", "Avg Route\n%", "Avg\nReward", "Avg\nSpeed"]
    success_rate = safe_div(sum(1 for e in episodes if e["success"]), num_episodes) * 100
    perf_vals = [
        success_rate,
        np.mean([e["route_completion_pct"] for e in episodes]),
        np.mean([e["total_reward"] for e in episodes]),
        np.mean([e["avg_speed"] for e in episodes]),
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    bar_colors_p = ["#27ae60", "#2980b9", "#f39c12", "#8e44ad"]
    bars = ax.bar(perf_labels, perf_vals, color=bar_colors_p, edgecolor="white", linewidth=1.2)
    for bar, val in zip(bars, perf_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}", ha="center", fontweight="bold", fontsize=11)
    ax.set_title(f"{AGENT_LABEL} — Performance Summary", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "performance_summary.png"), dpi=150)
    plt.close(fig)

    # ── 5. Per-episode speed profile ─────────────────────────────────────
    fig, ax = plt.subplots(figsize=(14, 5))
    for ep_i in range(min(num_episodes, 5)):
        ep_df = df[df["episode"] == ep_i]
        ax.plot(ep_df["step"], ep_df["speed"], alpha=0.7, label=f"Ep {ep_i+1}")
    ax.set_xlabel("Step")
    ax.set_ylabel("Speed (km/h)")
    ax.set_title(f"{AGENT_LABEL} — Speed Profiles (first 5 episodes)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "speed_profiles.png"), dpi=150)
    plt.close(fig)

    # ── 6. Reward per step ───────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(14, 5))
    for ep_i in range(min(num_episodes, 5)):
        ep_df = df[df["episode"] == ep_i]
        ax.plot(ep_df["step"], ep_df["reward"].cumsum(), alpha=0.7, label=f"Ep {ep_i+1}")
    ax.set_xlabel("Step")
    ax.set_ylabel("Cumulative Reward")
    ax.set_title(f"{AGENT_LABEL} — Cumulative Reward", fontsize=13, fontweight="bold")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "cumulative_reward.png"), dpi=150)
    plt.close(fig)


# ═════════════════════════════════════════════════════════════════════════════
# Report generation
# ═════════════════════════════════════════════════════════════════════════════

def _generate_report(agg, episodes, num_episodes, model_path, ts, plots_dir, report_path):
    lines = []
    a = lines.append

    a(f"# Evaluation Report — {AGENT_LABEL}")
    a(f"")
    a(f"| **Model** | `{model_path}` |")
    a(f"|-----------|----------------|")
    a(f"| **Episodes** | {num_episodes} |")
    a(f"| **Timestamp** | {ts} |")
    a("")

    # ── Summary statistics table ─────────────────────────────────────────
    a("## Summary Statistics")
    a("")
    a("| Metric | Mean | Std | 95% CI Low | 95% CI High |")
    a("|--------|------|-----|------------|-------------|")
    for key in agg:
        v = agg[key]
        a(f"| {v['label']} | {v['mean']:.4f} | {v['std']:.4f} | {v['ci_95_low']:.4f} | {v['ci_95_high']:.4f} |")
    a("")

    # ── Traffic Safety ───────────────────────────────────────────────────
    a("## Traffic Safety")
    a("")
    a(f"- **Red-Light Compliance Rate (avg):** {agg['red_light_compliance_rate']['mean']:.2%}")
    a(f"- **Total Red-Light Violations:** {sum(e['red_light_violations'] for e in episodes)}")
    a(f"- **Pedestrian Yield Rate (avg):** {agg['ped_yield_rate']['mean']:.2%}")
    a(f"- **Pedestrian Near-Miss Events:** {sum(e['ped_near_miss'] for e in episodes)}")
    a(f"- **Total Collisions:** {sum(e['total_collisions'] for e in episodes)}")
    a("")

    # ── Control Quality ──────────────────────────────────────────────────
    a("## Control Quality")
    a("")
    a(f"- **Avg Reaction Time to Hazard:** {agg['avg_reaction_time']['mean']:.2f} steps")
    a(f"- **Braking Smoothness (deceleration σ):** {agg['braking_smoothness']['mean']:.4f}")
    a(f"- **Avg Stopping Distance Error:** {agg['avg_stopping_dist_error']['mean']:.2f} m")
    a("")

    # ── Performance ──────────────────────────────────────────────────────
    a("## Performance")
    a("")
    a(f"- **Episode Success Rate:** {agg['episode_success_rate']['mean']:.2%}")
    a(f"- **Route Completion (avg):** {agg['route_completion_pct']['mean']:.1f}%")
    a(f"- **Average Speed:** {agg['avg_speed']['mean']:.2f} km/h")
    a(f"- **Avg Total Reward:** {agg['total_reward']['mean']:.2f}")
    a("")

    # ── Per-episode table ────────────────────────────────────────────────
    a("## Per-Episode Breakdown")
    a("")
    a("| Ep | Reward | Speed | Route% | Collisions | RLV | PedYield | Success |")
    a("|----|--------|-------|--------|------------|-----|----------|---------|")
    for i, e in enumerate(episodes):
        a(f"| {i+1} | {e['total_reward']:.1f} | {e['avg_speed']:.1f} | "
          f"{e['route_completion_pct']:.0f}% | {e['total_collisions']} | "
          f"{e['red_light_violations']} | {e['ped_yield_rate']:.0%} | "
          f"{'✓' if e['success'] else '✗'} |")
    a("")

    # ── Plots ────────────────────────────────────────────────────────────
    a("## Visualizations")
    a("")
    for fname in sorted(os.listdir(plots_dir)):
        if fname.endswith(".png"):
            a(f"### {fname.replace('_', ' ').replace('.png', '').title()}")
            a(f"![{fname}](plots/{fname})")
            a("")

    # ── Interpretation ───────────────────────────────────────────────────
    a("## Interpretation")
    a("")
    total_col = sum(e["total_collisions"] for e in episodes)
    total_rlv = sum(e["red_light_violations"] for e in episodes)
    avg_rc = agg["route_completion_pct"]["mean"]
    sr = agg["episode_success_rate"]["mean"]

    if total_col == 0:
        a("- **Collision-free**: The agent completed all episodes without any collisions.")
    else:
        a(f"- **Collisions**: {total_col} collision(s) detected across {num_episodes} episodes. "
          f"Further investigation recommended.")

    if total_rlv == 0:
        a("- **Traffic compliance**: No red-light violations observed.")
    else:
        a(f"- **Red-light violations**: {total_rlv} violation(s) observed. "
          f"The agent may need additional training on traffic-light scenarios.")

    if sr >= 0.8:
        a(f"- **Route completion**: Strong performance with {sr:.0%} success rate "
          f"and {avg_rc:.0f}% average route completion.")
    elif sr >= 0.5:
        a(f"- **Route completion**: Moderate performance — {sr:.0%} success rate. "
          f"Average route completion is {avg_rc:.0f}%.")
    else:
        a(f"- **Route completion**: Low success rate ({sr:.0%}). "
          f"The agent may require more training or reward tuning.")
    a("")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Resolve model path
    if args["model"] == "":
        model_path = get_model_path_from_train()
        if model_path == "":
            raise ValueError("No --model provided and could not extract from train.py")
        print(f"Using model from train.py: {model_path}")
    else:
        model_path = args["model"]

    # Resolve algorithm
    val = CONFIG["algorithm"]
    if isinstance(val, str):
        algo_map = {"PPO": PPO, "DDPG": DDPG, "SAC": SAC}
        if val not in algo_map:
            raise ValueError(f"Unknown algorithm: {val}")
        AlgorithmRL = algo_map[val]
    else:
        AlgorithmRL = val

    # Load VAE
    vae = None
    if CONFIG["vae_model"]:
        vae = load_vae(f'./vae/log_dir/{CONFIG["vae_model"]}', LSIZE)

    observation_space, encode_state_fn, decode_vae_fn = create_encode_state_fn(vae, CONFIG["state"])

    # Create environment
    env = CarlaRouteEnv(
        obs_res=CONFIG["obs_res"],
        viewer_res=(1120, 560),
        host=args["host"],
        port=args["port"],
        reward_fn=reward_functions[CONFIG["reward_fn"]],
        observation_space=observation_space,
        encode_state_fn=encode_state_fn,
        decode_vae_fn=decode_vae_fn,
        fps=args["fps"],
        action_smoothing=CONFIG["action_smoothing"],
        action_space_type="continuous",
        activate_spectator=True,
        eval=True,
        activate_render=args["no_render"],
        start_carla=False,
    )

    try:
        for wrapper_class_str in CONFIG["wrappers"]:
            wrap_class, wrap_params = parse_wrapper_class(wrapper_class_str)
            env = wrap_class(env, *wrap_params)

        model = AlgorithmRL.load(model_path, env=env, device="cpu")
        run_eval(
            env, model, model_path,
            record_video=args["no_record_video"],
            num_episodes=args["num_episodes"],
            output_dir=args["output_dir"],
        )
    finally:
        env.close()
