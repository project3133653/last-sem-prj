"""
plot_results.py — Training Results Visualization (No CARLA Required)
=====================================================================
Reads TensorBoard progress.csv files from the project, generates plots
and summary tables for the emotionally-intelligent driving agent.

Usage:
    python plot_results.py

Output:
    results/
    ├── README.txt
    ├── csv/                          (raw data exports)
    ├── plots/training_curves/        (one plot per metric)
    └── tables/                       (summary CSV + TXT)
"""

import os
import sys
import glob
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ═══════════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════════

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
CSV_DIR = os.path.join(RESULTS_DIR, "csv")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots", "training_curves")
TABLES_DIR = os.path.join(RESULTS_DIR, "tables")

PRIMARY_COLOR = "#ff7f0e"   # orange for single model
FEAR_COLOR = "#d62728"      # dark red for fear

# Emotion colors (tab10 palette)
EMOTION_COLORS = {
    "calmness": "#2ca02c",       # green
    "restlessness": "#ff7f0e",   # orange
    "urgency": "#d62728",        # red
    "laziness": "#9467bd",       # purple
    "fear_penalty": "#1f77b4",   # blue
}

# Human-readable names and units for known tags
TAG_META = {
    "novel/emotional_reward": ("Emotional Reward", ""),
    "novel/fear_penalty": ("Fear Penalty Score", ""),
    "novel/fear_cost": ("Fear Cost (Collision Risk)", ""),
    "novel/fear_uncertainty": ("Fear Uncertainty (Epistemic)", ""),
    "novel/calmness": ("Calmness Score", ""),
    "novel/restlessness": ("Restlessness Score", ""),
    "novel/urgency": ("Urgency Score", ""),
    "novel/laziness": ("Laziness Score", ""),
    "novel/total_addon": ("Novel Reward Addon", ""),
    "novel/base_reward": ("Base Reward", ""),
    "novel/addon_ratio": ("Addon / Base Reward Ratio", ""),
    "custom/total_reward": ("Total Episode Reward", ""),
    "custom/mean_reward": ("Mean Reward per Step", ""),
    "custom/total_distance": ("Total Distance", "m"),
    "custom/avg_center_dev": ("Avg Center Deviation", "m"),
    "custom/avg_speed": ("Average Speed", "km/h"),
    "custom/routes_completed": ("Routes Completed", ""),
    "rollout/ep_rew_mean": ("Episode Reward Mean (SB3)", ""),
    "rollout/ep_len_mean": ("Episode Length Mean", "steps"),
    "time/fps": ("Frames Per Second", "fps"),
    "time/iterations": ("Training Iterations", ""),
    "time/total_timesteps": ("Total Timesteps", ""),
    "time/time_elapsed": ("Time Elapsed", "s"),
    "train/entropy_loss": ("Entropy Loss", ""),
    "train/clip_fraction": ("Clip Fraction", ""),
    "train/loss": ("Total Loss", ""),
    "train/policy_gradient_loss": ("Policy Gradient Loss", ""),
    "train/explained_variance": ("Explained Variance", ""),
    "train/approx_kl": ("Approximate KL Divergence", ""),
    "train/value_loss": ("Value Loss", ""),
    "train/clip_range": ("Clip Range", ""),
    "train/n_updates": ("Number of Updates", ""),
    "train/learning_rate": ("Learning Rate", ""),
}


def safe_div(a, b, default=0.0):
    return a / b if b != 0 else default


# ═══════════════════════════════════════════════════════════════════════════════
# Section 1 — Discovery and Export
# ═══════════════════════════════════════════════════════════════════════════════

def discover_progress_csvs():
    """Dynamically search whole project for progress.csv files."""
    pattern = os.path.join(PROJECT_ROOT, "**", "progress.csv")
    found = glob.glob(pattern, recursive=True)
    # Filter to only those inside tensorboard directories
    valid = []
    for f in found:
        parent = os.path.dirname(f)
        # Must have event files or model checkpoints nearby
        valid.append(f)
    return valid


def load_and_clean_csv(csv_path):
    """Load progress.csv, handle the interleaved row format."""
    df = pd.read_csv(csv_path)

    # The progress.csv has interleaved rows — some rows have only novel/custom
    # metrics, others have only SB3 metrics. We need to forward/backward fill
    # to create a usable time series.

    # Identify the timestep column
    ts_col = "time/total_timesteps"
    if ts_col not in df.columns:
        return df, []

    # Forward fill timesteps so every row has a step value
    df[ts_col] = df[ts_col].ffill()

    # Get all tag columns (exclude time/total_timesteps itself)
    tag_cols = [c for c in df.columns if c != ts_col]

    return df, tag_cols


def extract_tag_series(df, tag_col, ts_col="time/total_timesteps"):
    """Extract non-null (step, value) pairs for a given tag, filtering out NaN steps."""
    if ts_col not in df.columns:
        return np.array([]), np.array([])
    mask = df[tag_col].notna() & df[ts_col].notna()
    if mask.sum() == 0:
        return np.array([]), np.array([])
    sub = df.loc[mask, [ts_col, tag_col]].copy()
    steps = sub[ts_col].values.astype(float)
    values = sub[tag_col].values.astype(float)
    # Final safety: remove any remaining NaN/inf
    valid = np.isfinite(steps) & np.isfinite(values)
    return steps[valid], values[valid]


def export_csvs(all_runs):
    """Export raw data to results/csv/"""
    os.makedirs(CSV_DIR, exist_ok=True)
    files_written = []

    for run_name, df, tag_cols in all_runs:
        ts_col = "time/total_timesteps"

        # Build a wide-format DataFrame with step as index
        export_rows = []
        for tag in tag_cols:
            steps, values = extract_tag_series(df, tag, ts_col)
            for s, v in zip(steps, values):
                export_rows.append({"step": s, "tag": tag, "value": v})

        if export_rows:
            export_df = pd.DataFrame(export_rows)
            # Pivot to wide format
            wide = export_df.pivot_table(index="step", columns="tag", values="value", aggfunc="first")
            wide = wide.sort_index()

            out_path = os.path.join(CSV_DIR, f"{run_name}.csv")
            wide.to_csv(out_path)
            files_written.append((out_path, f"Raw training data for {run_name}"))
            print(f"  ✓ Exported: {out_path} ({len(wide)} rows, {len(wide.columns)} tags)")

    return files_written


# ═══════════════════════════════════════════════════════════════════════════════
# Section 2 — Training Curve Plots
# ═══════════════════════════════════════════════════════════════════════════════

def smooth(values, window):
    """Rolling mean smoothing."""
    if len(values) < window:
        return values.copy()
    kernel = np.ones(window) / window
    smoothed = np.convolve(values, kernel, mode="valid")
    # Pad front with original values to maintain length
    pad = values[:len(values) - len(smoothed)]
    return np.concatenate([pad, smoothed])


def clean_tag_name(tag):
    """Convert tag like 'novel/fear_penalty' to 'Fear Penalty Score'."""
    if tag in TAG_META:
        return TAG_META[tag][0]
    # Fallback: strip prefix, replace underscores, title case
    name = tag.split("/")[-1] if "/" in tag else tag
    return name.replace("_", " ").title()


def get_ylabel(tag):
    """Get y-axis label with units if known."""
    if tag in TAG_META:
        name, units = TAG_META[tag]
        if units:
            return f"{name} ({units})"
        return name
    return clean_tag_name(tag)


def safe_filename(tag):
    """Convert tag to safe filename."""
    return tag.replace("/", "_").replace(" ", "_")


def plot_training_curve(steps, values, tag, out_path, color=PRIMARY_COLOR):
    """Generate a single training curve plot with raw + smoothed."""
    n = len(values)
    if n < 2:
        print(f"  ⚠ Skipping {tag}: only {n} data points")
        return False

    window = max(5, n // 20)
    smoothed = smooth(values, window)

    fig, ax = plt.subplots(figsize=(12, 5))

    # Raw values: thin, transparent
    ax.plot(steps, values, color=color, alpha=0.15, linewidth=0.8, label="Raw")
    # Smoothed: thick solid
    ax.plot(steps, smoothed, color=color, linewidth=2.5, label=f"Smoothed (w={window})")

    ax.set_xlabel("Training Timesteps", fontsize=12)
    ax.set_ylabel(get_ylabel(tag), fontsize=12)
    ax.set_title(clean_tag_name(tag), fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def generate_training_curves(all_runs):
    """Generate one plot per scalar tag found."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    files_written = []

    # Skip constant/uninteresting tags
    skip_tags = {"train/clip_range", "train/learning_rate", "time/time_elapsed"}

    for run_name, df, tag_cols in all_runs:
        ts_col = "time/total_timesteps"
        for tag in tag_cols:
            if tag in skip_tags or tag == ts_col:
                continue

            steps, values = extract_tag_series(df, tag, ts_col)
            if len(steps) < 2:
                continue

            fname = f"{safe_filename(tag)}.png"
            out_path = os.path.join(PLOTS_DIR, fname)

            if plot_training_curve(steps, values, tag, out_path):
                files_written.append((out_path, f"Training curve: {clean_tag_name(tag)}"))

    return files_written


# ═══════════════════════════════════════════════════════════════════════════════
# Section 3 — Emotion-Specific Plots
# ═══════════════════════════════════════════════════════════════════════════════

def generate_emotion_plots(all_runs):
    """Generate emotion-specific plots from TB/CSV data."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    files_written = []

    for run_name, df, tag_cols in all_runs:
        ts_col = "time/total_timesteps"

        # ── Plot A: Fear Score over Training ──────────────────────────────
        fear_tag = "novel/fear_penalty"
        if fear_tag in tag_cols:
            steps, values = extract_tag_series(df, fear_tag, ts_col)
            if len(steps) >= 2:
                n = len(values)
                window = max(5, n // 20)
                smoothed = smooth(values, window)

                fig, ax = plt.subplots(figsize=(12, 5))
                ax.plot(steps, values, color=FEAR_COLOR, alpha=0.15, linewidth=0.8, label="Raw")
                ax.plot(steps, smoothed, color=FEAR_COLOR, linewidth=2.5,
                        label=f"Smoothed (w={window})")
                ax.set_xlabel("Training Timesteps", fontsize=12)
                ax.set_ylabel("Fear Score", fontsize=12)
                ax.set_title("Fear Emotion Score — Training Progress", fontsize=14)
                ax.legend(fontsize=10)
                ax.grid(True, alpha=0.3)
                fig.tight_layout()
                out_path = os.path.join(PLOTS_DIR, "fear_score_training.png")
                fig.savefig(out_path, dpi=150)
                plt.close(fig)
                files_written.append((out_path, "Fear score over training"))
                print(f"  ✓ Fear score plot generated")
            else:
                print(f"  ⚠ Not enough fear data for dedicated plot")
        else:
            print(f"  ⚠ WARNING: '{fear_tag}' not found in TB logs — skipping fear plot")

        # ── Plot B: All Emotion Scores on One Plot ────────────────────────
        emotion_tags = {
            "novel/fear_penalty": "Fear",
            "novel/calmness": "Calmness",
            "novel/urgency": "Urgency",
            "novel/restlessness": "Restlessness",
            "novel/laziness": "Laziness",
        }

        available = {k: v for k, v in emotion_tags.items() if k in tag_cols}
        if len(available) >= 2:
            fig, ax = plt.subplots(figsize=(12, 5))

            color_list = ["#d62728", "#2ca02c", "#ff7f0e", "#1f77b4", "#9467bd"]
            for i, (tag, label) in enumerate(available.items()):
                steps, values = extract_tag_series(df, tag, ts_col)
                if len(steps) < 2:
                    continue
                n = len(values)
                window = max(5, n // 20)
                smoothed = smooth(values, window)
                c = color_list[i % len(color_list)]
                ax.plot(steps, values, color=c, alpha=0.10, linewidth=0.6)
                ax.plot(steps, smoothed, color=c, linewidth=2.0, label=label)

            ax.set_xlabel("Training Timesteps", fontsize=12)
            ax.set_ylabel("Emotion Score", fontsize=12)
            ax.set_title("Emotion Scores over Training", fontsize=14)
            ax.legend(fontsize=10, loc="best")
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            out_path = os.path.join(PLOTS_DIR, "emotion_scores_all.png")
            fig.savefig(out_path, dpi=150)
            plt.close(fig)
            files_written.append((out_path, "All emotion scores over training"))
            print(f"  ✓ All-emotion plot generated")
        else:
            print(f"  ⚠ WARNING: Not enough emotion tags found — skipping combined emotion plot")

        # ── Plot C: Dominant Emotion Distribution ─────────────────────────
        # Compute dominant emotion per data point
        emotion_score_tags = {
            "novel/calmness": "Calmness",
            "novel/restlessness": "Restlessness",
            "novel/urgency": "Urgency",
            "novel/laziness": "Laziness",
            "novel/fear_penalty": "Fear",
        }

        avail_score_tags = {k: v for k, v in emotion_score_tags.items() if k in tag_cols}
        if len(avail_score_tags) >= 3:
            # Build a DataFrame of emotion scores where ALL have values
            emotion_df_parts = {}
            for tag, label in avail_score_tags.items():
                steps, values = extract_tag_series(df, tag, ts_col)
                if len(steps) > 0:
                    emotion_df_parts[label] = pd.Series(values, index=steps)

            if emotion_df_parts:
                emo_df = pd.DataFrame(emotion_df_parts).dropna()
                if len(emo_df) > 0:
                    dominant = emo_df.idxmax(axis=1)
                    counts = dominant.value_counts()
                    pct = (counts / counts.sum() * 100).sort_values(ascending=True)

                    dom_colors = {
                        "Fear": "#d62728", "Calmness": "#2ca02c",
                        "Urgency": "#ff7f0e", "Restlessness": "#1f77b4",
                        "Laziness": "#9467bd"
                    }
                    bar_colors = [dom_colors.get(e, "#888888") for e in pct.index]

                    fig, ax = plt.subplots(figsize=(10, 5))
                    bars = ax.barh(pct.index, pct.values, color=bar_colors, edgecolor="white", linewidth=1.2)
                    for bar, val in zip(bars, pct.values):
                        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                                f"{val:.1f}%", va="center", fontsize=11, fontweight="bold")
                    ax.set_xlabel("% of Training Episodes", fontsize=12)
                    ax.set_title("Dominant Emotion Distribution during Training", fontsize=14)
                    ax.grid(True, alpha=0.3, axis="x")
                    fig.tight_layout()
                    out_path = os.path.join(PLOTS_DIR, "dominant_emotion_dist_training.png")
                    fig.savefig(out_path, dpi=150)
                    plt.close(fig)
                    files_written.append((out_path, "Dominant emotion distribution during training"))
                    print(f"  ✓ Dominant emotion distribution plot generated")
                else:
                    print(f"  ⚠ Not enough aligned emotion data for dominant distribution")
            else:
                print(f"  ⚠ Could not build emotion DataFrame")
        else:
            print(f"  ⚠ Not enough emotion tags for dominant distribution")

    return files_written


# ═══════════════════════════════════════════════════════════════════════════════
# Section 4 — Summary Tables
# ═══════════════════════════════════════════════════════════════════════════════

def generate_summary_tables(all_runs):
    """Generate training summary tables."""
    os.makedirs(TABLES_DIR, exist_ok=True)
    files_written = []

    for run_name, df, tag_cols in all_runs:
        ts_col = "time/total_timesteps"

        # ── Training summary table ────────────────────────────────────────
        rows = []
        for tag in tag_cols:
            if tag == ts_col:
                continue
            steps, values = extract_tag_series(df, tag, ts_col)
            if len(values) == 0:
                continue

            n = len(values)
            q25 = max(1, n // 4)  # first 25%
            q75_start = n - max(1, n // 4)  # last 25%

            peak_val = np.max(values)
            peak_idx = np.argmax(values)
            peak_step = steps[peak_idx] if peak_idx < len(steps) else 0
            peak_step = int(peak_step) if np.isfinite(peak_step) else 0

            rows.append({
                "Metric": clean_tag_name(tag),
                "Peak Value": round(float(peak_val), 6),
                "Step at Peak": peak_step,
                "Mean (first 25%)": round(float(np.nanmean(values[:q25])), 6),
                "Mean (last 25%)": round(float(np.nanmean(values[q75_start:])), 6),
                "Overall Mean": round(float(np.nanmean(values)), 6),
            })

        if rows:
            summary_df = pd.DataFrame(rows)

            # CSV
            csv_path = os.path.join(TABLES_DIR, "training_summary.csv")
            summary_df.to_csv(csv_path, index=False)
            files_written.append((csv_path, "Training summary table (CSV)"))

            # TXT (formatted)
            txt_path = os.path.join(TABLES_DIR, "training_summary.txt")
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write("=" * 120 + "\n")
                f.write("TRAINING SUMMARY — Emotionally Intelligent Driving Agent\n")
                f.write("=" * 120 + "\n\n")
                f.write(summary_df.to_string(index=False))
                f.write("\n")
            files_written.append((txt_path, "Training summary table (TXT)"))
            print(f"  ✓ Training summary: {csv_path}")

        # ── Emotion scores table ──────────────────────────────────────────
        emotion_tags = {
            "novel/calmness": "Calmness",
            "novel/restlessness": "Restlessness",
            "novel/urgency": "Urgency",
            "novel/laziness": "Laziness",
            "novel/fear_penalty": "Fear",
        }

        emo_rows = []
        for tag, label in emotion_tags.items():
            if tag not in tag_cols:
                continue
            steps, values = extract_tag_series(df, tag, ts_col)
            if len(values) == 0:
                continue

            max_val = np.max(values)
            max_idx = np.argmax(values)
            max_step = steps[max_idx] if max_idx < len(steps) else 0
            max_step = int(max_step) if np.isfinite(max_step) else 0

            emo_rows.append({
                "Emotion": label,
                "Mean Score": round(float(np.nanmean(values)), 6),
                "Std Dev": round(float(np.nanstd(values)), 6),
                "Max Score": round(float(max_val), 6),
                "Step at Max": max_step,
            })

        if emo_rows:
            emo_df = pd.DataFrame(emo_rows)

            csv_path = os.path.join(TABLES_DIR, "emotion_scores_training.csv")
            emo_df.to_csv(csv_path, index=False)
            files_written.append((csv_path, "Emotion scores training table (CSV)"))

            txt_path = os.path.join(TABLES_DIR, "emotion_scores_training.txt")
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write("=" * 80 + "\n")
                f.write("EMOTION SCORES — Training Summary\n")
                f.write("=" * 80 + "\n\n")
                f.write(emo_df.to_string(index=False))
                f.write("\n")
            files_written.append((txt_path, "Emotion scores training table (TXT)"))
            print(f"  ✓ Emotion scores table: {csv_path}")
        else:
            print(f"  ⚠ No emotion data available for emotion scores table")

    return files_written


# ═══════════════════════════════════════════════════════════════════════════════
# Section 5 — README and File Listing
# ═══════════════════════════════════════════════════════════════════════════════

def write_readme(all_files_written):
    """Write results/README.txt explaining every file."""
    readme_path = os.path.join(RESULTS_DIR, "README.txt")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("RESULTS DIRECTORY — Emotionally Intelligent Driving Agent\n")
        f.write("=" * 80 + "\n\n")
        f.write("Generated by: plot_results.py\n")
        f.write("Project: Responsible AI — Emotion-Aware Autonomous Driving with Fear\n\n")
        f.write("-" * 80 + "\n")
        f.write("FILE LISTING\n")
        f.write("-" * 80 + "\n\n")

        for filepath, description in all_files_written:
            rel = os.path.relpath(filepath, RESULTS_DIR)
            f.write(f"  {rel}\n")
            f.write(f"    → {description}\n\n")

        f.write("-" * 80 + "\n")
        f.write("DIRECTORY STRUCTURE\n")
        f.write("-" * 80 + "\n\n")
        f.write("results/\n")
        f.write("├── README.txt                          This file\n")
        f.write("├── csv/                                Raw training data exports\n")
        f.write("│   └── [run_name].csv                  One CSV per training run\n")
        f.write("├── plots/\n")
        f.write("│   └── training_curves/                Training curve plots\n")
        f.write("│       ├── [metric].png                One plot per scalar tag\n")
        f.write("│       ├── fear_score_training.png     Fear score dedicated plot\n")
        f.write("│       ├── emotion_scores_all.png      All 5 emotions combined\n")
        f.write("│       └── dominant_emotion_dist_training.png\n")
        f.write("└── tables/\n")
        f.write("    ├── training_summary.csv + .txt     Per-metric peak/mean stats\n")
        f.write("    └── emotion_scores_training.csv + .txt\n")
        f.write("\n")

    return readme_path


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("  plot_results.py — Training Results Visualization")
    print("  Emotionally Intelligent Driving Agent (Fear + 4 Emotions)")
    print("=" * 70)

    # ── Section 1: Discovery ──────────────────────────────────────────────
    print("\n[1/5] Discovering training data...")
    csv_files = discover_progress_csvs()

    if not csv_files:
        print("  ✗ ERROR: No progress.csv files found in project!")
        print(f"  Searched: {PROJECT_ROOT}")
        sys.exit(1)

    print(f"  Found {len(csv_files)} progress.csv file(s):")
    all_runs = []
    for csv_path in csv_files:
        run_name = os.path.basename(os.path.dirname(csv_path))
        print(f"    • {run_name} → {csv_path}")
        df, tag_cols = load_and_clean_csv(csv_path)
        print(f"      {len(df)} rows, {len(tag_cols)} columns/tags")
        if len(tag_cols) == 0:
            print(f"      ⚠ Skipping (no RL training tags found)")
            continue
        all_runs.append((run_name, df, tag_cols))

    if not all_runs:
        print("  ✗ ERROR: No valid RL training runs found!")
        sys.exit(1)

    # Print tag summary
    print(f"\n  Scalar tags found:")
    for run_name, df, tag_cols in all_runs:
        for tag in tag_cols:
            steps, values = extract_tag_series(df, tag)
            if len(values) > 0:
                print(f"    {tag:40s}  {len(values):4d} points  "
                      f"steps {steps[0]:.0f}–{steps[-1]:.0f}")

    # ── Export CSVs ───────────────────────────────────────────────────────
    print("\n  Exporting raw data to CSV...")
    all_files = export_csvs(all_runs)

    # ── Section 2: Training Curves ────────────────────────────────────────
    print("\n[2/5] Generating training curve plots...")
    all_files.extend(generate_training_curves(all_runs))

    # ── Section 3: Emotion Plots ──────────────────────────────────────────
    print("\n[3/5] Generating emotion-specific plots...")
    all_files.extend(generate_emotion_plots(all_runs))

    # ── Section 4: Summary Tables ─────────────────────────────────────────
    print("\n[4/5] Generating summary tables...")
    all_files.extend(generate_summary_tables(all_runs))

    # ── Section 5: README ─────────────────────────────────────────────────
    print("\n[5/5] Writing README.txt...")
    readme_path = write_readme(all_files)
    all_files.append((readme_path, "README explaining all output files"))

    # ── Final Summary ─────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  FILES WRITTEN")
    print("=" * 70)
    for filepath, desc in all_files:
        rel = os.path.relpath(filepath, PROJECT_ROOT)
        print(f"  ✓ {rel}")
        print(f"    {desc}")
    print(f"\n  Total: {len(all_files)} files written to {RESULTS_DIR}")
    print("=" * 70)
    print("  Done! All results saved to results/")
    print("=" * 70)


if __name__ == "__main__":
    main()

