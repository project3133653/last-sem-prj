============================================================
  RESULTS — Standard RL Agent (No Emotions)
============================================================

Generated: 2026-03-31 20:43:46

Directory Structure:
  results/
  ├── README.txt           — This file
  ├── csv/                 — Cleaned training data CSVs
  ├── plots/
  │   ├── training_curves/ — Per-metric training plots
  │   └── evaluation/      — Evaluation result plots
  └── tables/
      ├── training_summary.csv/.txt — Training statistics
      ├── eval_per_episode.csv/.txt — Per-episode eval results
      └── eval_aggregate_summary.csv/.txt — Aggregate eval stats

Training Runs Processed: 1
  - PPO_1769710707_DDPG

Total Plots Generated: 9

Notes:
  - Training plots can be generated without CARLA (python plot_results.py)
  - Evaluation requires CARLA (python train.py --eval-only)
  - This is the BASELINE agent (no emotion/fear modules)
