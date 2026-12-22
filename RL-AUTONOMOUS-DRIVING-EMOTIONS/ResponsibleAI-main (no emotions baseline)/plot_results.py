"""
plot_results.py  —  Standalone Training Results Plotter
========================================================
Generates training curve plots and summary tables from
stable-baselines3 progress.csv files.

NO CARLA dependency — can be run on any machine.

Usage:
    python plot_results.py
    python plot_results.py --log-dir tensorboard
    python plot_results.py --output-dir results
"""

import os
import sys
import glob
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ─── CLI ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Plot training results from progress.csv (no CARLA required)")
parser.add_argument("--log-dir", default="tensorboard", type=str,
                    help="Root directory containing training run folders with progress.csv")
parser.add_argument("--output-dir", default="results", type=str,
                    help="Root output directory for plots, tables, and CSVs")
parser.add_argument("--smoothing-window", default=20, type=int,
                    help="Rolling window size for smoothed curves")
args = parser.parse_args()

# ─── Constants ────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(SCRIPT_DIR, args.log_dir)
OUTPUT_DIR = os.path.join(SCRIPT_DIR, args.output_dir)

CSV_DIR = os.path.join(OUTPUT_DIR, "csv")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots", "training_curves")
TABLES_DIR = os.path.join(OUTPUT_DIR, "tables")

# Metrics to plot — grouped by source
CUSTOM_METRICS = [
    "custom/total_reward",
    "custom/avg_speed",
    "custom/total_distance",
    "custom/routes_completed",
    "custom/avg_center_dev",
    "custom/mean_reward",
]

ROLLOUT_METRICS = [
    "rollout/ep_rew_mean",
    "rollout/ep_len_mean",
]

TRAIN_METRICS = [
    "train/value_loss",
    "train/entropy_loss",
    "train/policy_gradient_loss",
    "train/clip_fraction",
    "train/explained_variance",
    "train/learning_rate",
]

ALL_METRICS = CUSTOM_METRICS + ROLLOUT_METRICS + TRAIN_METRICS

# Plot styling
PLOT_STYLE = "seaborn-v0_8-darkgrid"
RAW_ALPHA = 0.15
SMOOTHED_LW = 2.0
FIG_DPI = 150
COLORS = {
    "raw": "#90CAF9",
    "smooth": "#1565C0",
}


# ═════════════════════════════════════════════════════════════════════════════
# Helpers
# ═════════════════════════════════════════════════════════════════════════════

def discover_csv_files(log_dir):
    """Find all progress.csv files under log_dir."""
    pattern = os.path.join(log_dir, "**", "progress.csv")
    files = glob.glob(pattern, recursive=True)
    return sorted(files)


def load_and_clean_csv(csv_path):
    """
    Load an SB3 progress.csv and handle its sparse format.

    SB3 logs custom metrics and train metrics on different rows,
    resulting in many NaN values. We forward-fill to create a
    continuous timeline indexed by total_timesteps.
    """
    df = pd.read_csv(csv_path)

    # Ensure we have a timestep column
    ts_col = "time/total_timesteps"
    if ts_col not in df.columns:
        print(f"  [WARN] No '{ts_col}' column in {csv_path}")
        return df

    # Forward-fill to handle the sparse logging
    df = df.sort_values(ts_col, na_position="last")

    # For rows without timesteps, try to interpolate
    df[ts_col] = df[ts_col].ffill()

    # Drop rows where timesteps is still NaN
    df = df.dropna(subset=[ts_col])
    df[ts_col] = df[ts_col].astype(int)

    # Forward-fill all metric columns so each row has the latest known value
    for col in df.columns:
        if col != ts_col:
            df[col] = df[col].ffill()

    # Remove duplicate timesteps (keep last)
    df = df.drop_duplicates(subset=[ts_col], keep="last")
    df = df.reset_index(drop=True)

    return df


def get_run_name(csv_path, log_dir):
    """Extract a human-readable run name from the CSV path."""
    rel = os.path.relpath(os.path.dirname(csv_path), log_dir)
    return rel.replace(os.sep, "_")


def safe_metric_filename(metric_name):
    """Convert metric name to safe filename."""
    return metric_name.replace("/", "_").replace(" ", "_")


# ═════════════════════════════════════════════════════════════════════════════
# Plotting
# ═════════════════════════════════════════════════════════════════════════════

def plot_single_metric(df, metric, ts_col, run_name, output_dir, window):
    """Plot a single metric: raw (alpha) + smoothed (rolling mean)."""
    if metric not in df.columns:
        return False

    series = df[metric].dropna()
    if len(series) < 2:
        return False

    timesteps = df.loc[series.index, ts_col]
    smoothed = series.rolling(window=min(window, len(series)), min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(10, 5))

    # Raw
    ax.plot(timesteps, series, color=COLORS["raw"], alpha=RAW_ALPHA, linewidth=1, label="Raw")
    # Smoothed
    ax.plot(timesteps, smoothed, color=COLORS["smooth"], linewidth=SMOOTHED_LW, label=f"Smoothed (window={min(window, len(series))})")

    ax.set_xlabel("Timesteps", fontsize=11)
    ax.set_ylabel(metric, fontsize=11)
    ax.set_title(f"{metric}\n{run_name}", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fname = f"{safe_metric_filename(metric)}.png"
    fig.savefig(os.path.join(output_dir, fname), dpi=FIG_DPI)
    plt.close(fig)
    return True


def plot_combined_overview(df, metrics, ts_col, run_name, output_dir, window):
    """Create a combined overview figure with all available metrics in a grid."""
    available = [m for m in metrics if m in df.columns and df[m].dropna().shape[0] >= 2]
    if not available:
        return

    n = len(available)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows))
    if nrows == 1 and ncols == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for i, metric in enumerate(available):
        ax = axes[i]
        series = df[metric].dropna()
        timesteps = df.loc[series.index, ts_col]
        smoothed = series.rolling(window=min(window, len(series)), min_periods=1).mean()

        ax.plot(timesteps, series, color=COLORS["raw"], alpha=RAW_ALPHA, linewidth=1)
        ax.plot(timesteps, smoothed, color=COLORS["smooth"], linewidth=SMOOTHED_LW)
        ax.set_title(metric, fontsize=10, fontweight="bold")
        ax.set_xlabel("Timesteps", fontsize=8)
        ax.grid(True, alpha=0.3)

    # Hide unused axes
    for j in range(len(available), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(f"Training Overview — {run_name}", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(output_dir, "training_overview.png"), dpi=FIG_DPI)
    plt.close(fig)


# ═════════════════════════════════════════════════════════════════════════════
# Summary Table
# ═════════════════════════════════════════════════════════════════════════════

def generate_summary_table(df, metrics, ts_col, run_name, tables_dir):
    """Generate training summary statistics table."""
    rows = []
    for metric in metrics:
        if metric not in df.columns:
            continue
        series = df[metric].dropna()
        if len(series) < 2:
            continue

        n = len(series)
        quarter = max(1, n // 4)

        peak_val = series.max()
        peak_idx = series.idxmax()
        peak_step = int(df.loc[peak_idx, ts_col]) if peak_idx in df.index else 0

        rows.append({
            "Metric": metric,
            "Peak Value": round(float(peak_val), 4),
            "Step at Peak": peak_step,
            "Mean (first 25%)": round(float(series.iloc[:quarter].mean()), 4),
            "Mean (last 25%)": round(float(series.iloc[-quarter:].mean()), 4),
            "Overall Mean": round(float(series.mean()), 4),
        })

    if not rows:
        print("  [WARN] No metrics available for summary table")
        return

    summary_df = pd.DataFrame(rows)

    # Save CSV
    csv_path = os.path.join(tables_dir, "training_summary.csv")
    summary_df.to_csv(csv_path, index=False)

    # Save TXT (formatted table)
    txt_path = os.path.join(tables_dir, "training_summary.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"Training Summary — {run_name}\n")
        f.write(f"{'=' * 80}\n\n")
        f.write(summary_df.to_string(index=False))
        f.write("\n")

    print(f"  ✓ Training summary → {csv_path}")
    print(f"  ✓ Training summary → {txt_path}")


# ═════════════════════════════════════════════════════════════════════════════
# README
# ═════════════════════════════════════════════════════════════════════════════

def generate_readme(output_dir, run_names, num_plots):
    """Generate results/README.txt."""
    readme_path = os.path.join(output_dir, "README.txt")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("  RESULTS — Standard RL Agent (No Emotions)\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("Directory Structure:\n")
        f.write("  results/\n")
        f.write("  ├── README.txt           — This file\n")
        f.write("  ├── csv/                 — Cleaned training data CSVs\n")
        f.write("  ├── plots/\n")
        f.write("  │   ├── training_curves/ — Per-metric training plots\n")
        f.write("  │   └── evaluation/      — Evaluation result plots\n")
        f.write("  └── tables/\n")
        f.write("      ├── training_summary.csv/.txt — Training statistics\n")
        f.write("      ├── eval_per_episode.csv/.txt — Per-episode eval results\n")
        f.write("      └── eval_aggregate_summary.csv/.txt — Aggregate eval stats\n")
        f.write("\n")
        f.write(f"Training Runs Processed: {len(run_names)}\n")
        for rn in run_names:
            f.write(f"  - {rn}\n")
        f.write(f"\nTotal Plots Generated: {num_plots}\n")
        f.write("\nNotes:\n")
        f.write("  - Training plots can be generated without CARLA (python plot_results.py)\n")
        f.write("  - Evaluation requires CARLA (python train.py --eval-only)\n")
        f.write("  - This is the BASELINE agent (no emotion/fear modules)\n")
    print(f"  ✓ README → {readme_path}")


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "=" * 60)
    print("  plot_results.py — Training Results Plotter")
    print("  Standard RL Agent (No Emotions)")
    print("=" * 60 + "\n")

    # Create output directories
    for d in [CSV_DIR, PLOTS_DIR, TABLES_DIR]:
        os.makedirs(d, exist_ok=True)

    # Discover CSV files
    csv_files = discover_csv_files(LOG_DIR)
    if not csv_files:
        print(f"[ERROR] No progress.csv files found under '{LOG_DIR}'")
        print("        Make sure training logs exist in the tensorboard directory.")
        sys.exit(1)

    print(f"Found {len(csv_files)} progress.csv file(s):\n")
    for f in csv_files:
        print(f"  → {f}")
    print()

    try:
        plt.style.use(PLOT_STYLE)
    except Exception:
        pass  # Style not available, use default

    total_plots = 0
    run_names = []

    for csv_path in csv_files:
        run_name = get_run_name(csv_path, LOG_DIR)
        run_names.append(run_name)

        print(f"Processing: {run_name}")
        print(f"  Source: {csv_path}")

        # Load and clean
        df = load_and_clean_csv(csv_path)
        ts_col = "time/total_timesteps"

        if ts_col not in df.columns or df.empty:
            print(f"  [SKIP] No valid data in {csv_path}")
            continue

        print(f"  Loaded {len(df)} rows, {len(df.columns)} columns")

        # Export cleaned CSV
        clean_csv_path = os.path.join(CSV_DIR, f"{run_name}_training_data.csv")
        df.to_csv(clean_csv_path, index=False)
        print(f"  ✓ Cleaned CSV → {clean_csv_path}")

        # Plot individual metrics
        for metric in ALL_METRICS:
            success = plot_single_metric(df, metric, ts_col, run_name, PLOTS_DIR, args.smoothing_window)
            if success:
                total_plots += 1
                print(f"  ✓ Plot: {safe_metric_filename(metric)}.png")

        # Combined overview
        plot_combined_overview(df, ALL_METRICS, ts_col, run_name, PLOTS_DIR, args.smoothing_window)
        total_plots += 1
        print(f"  ✓ Plot: training_overview.png")

        # Summary table
        generate_summary_table(df, ALL_METRICS, ts_col, run_name, TABLES_DIR)

    # README
    generate_readme(OUTPUT_DIR, run_names, total_plots)

    print(f"\n{'=' * 60}")
    print(f"  Complete! Generated {total_plots} plots.")
    print(f"  Output: {OUTPUT_DIR}")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()

