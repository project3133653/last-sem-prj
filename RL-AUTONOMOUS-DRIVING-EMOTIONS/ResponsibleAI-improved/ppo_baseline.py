"""PPO+BC reference for evaluation. PPO curriculum training stays independent."""
from hashlib import sha256

from stable_baselines3 import PPO

from carla_env.rewards import REWARD_VERSION
from config import PPO_PARAMS, ROOT


PPO_REFERENCE = ROOT / "runs/curriculum-A-20261217-101058-467140/model.zip"
PPO_SHA256 = "505725f40e2e05f7ecff2dcb4384f5cbff4efce5acdc0363adddfc3181294faf"
BASELINE = ROOT / "runs/actor-fit-20261217-113051-812018/model.zip"
BASELINE_SHA256 = "6eaec1a62c05085bc68c41b9a02fabf7f1f3c4c92089f4127f1f6d5d95c2f7a3"
# Both supervised runs kept the PPO class and original timestep count.
# Detect copies even when their fit.json is missing or the zip was renamed.
CLONED_SHA256 = {
    "71c7755a892f072ff55059be831b61c9a349c79d5ae9a79f2bca418ac38e368c",
    BASELINE_SHA256,
}


def fresh_policy(env, seed, rollout, *, device="cpu"):
    model = PPO("MultiInputPolicy", env, seed=seed, device=device, n_steps=rollout,
                batch_size=min(rollout, 64), verbose=1, **PPO_PARAMS)
    model.training_method = "ppo_only"
    model.training_reward = REWARD_VERSION
    return model


def load_policy(path, *, resume=False):
    path = path.resolve(strict=True)
    digest = sha256(path.read_bytes()).hexdigest()
    cloned = digest in CLONED_SHA256
    if (cloned and resume) or (not cloned and (path.parent / "fit.json").exists()):
        raise ValueError("Behaviour-cloned checkpoint outside the approved evaluation references.")
    if path == BASELINE.resolve() and digest != BASELINE_SHA256:
        raise ValueError("The PPO+BC reference checkpoint has changed.")
    model = PPO.load(path, device="cpu")
    if cloned or digest == PPO_SHA256:
        model.training_method = "ppo_bc" if cloned else "ppo_only"
        model.training_reward = "A2"
    elif hasattr(model, "imitation_epochs") or getattr(model, "roadside", False):
        raise ValueError("Unknown supervised actor. Use the saved PPO+BC reference.")
    if resume and (getattr(model, "training_method", None) != "ppo_only"
                   or getattr(model, "training_reward", None) != REWARD_VERSION):
        raise ValueError("Resume requires a PPO-only checkpoint with the current training reward.")
    return model
