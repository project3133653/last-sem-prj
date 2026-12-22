"""Shared settings for the revised emotion + fear baseline (A)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CARLA_ROOT = ROOT.parents[1] / "CARLA_0.9.15"
ENCODER = ROOT / "vae/log_dir/vae_64/best.tar"
FPS = 15
TARGETS_KMH = (0, 12, 25)
ROUTES = ((0, 72), (28, 83), (61, 39), (48, 21))
SCENARIOS = ("clear", "lead", "lead-clear", "crossing", "crossing-clear", "dash", "dash-clear", "occluded", "parked", "traffic")
PPO_PARAMS = dict(learning_rate=3e-4, n_epochs=10, gamma=0.99,
                  gae_lambda=0.95, clip_range=0.2, ent_coef=0.05)
