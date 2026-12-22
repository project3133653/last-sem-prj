"""Development profile for signal approaches, restarts and sudden crossings."""
from dataclasses import replace

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import CombinedExtractor

from carla_env.rewards import REWARD_VERSION
from config import PPO_PARAMS
from curriculum import ROLLOUT, STAGES

PARAMS = dict(PPO_PARAMS, ent_coef=.015, gae_lambda=.98)
SIGNALS, BRAKING, PEDESTRIANS, MIXED = STAGES
REVISED = (
    replace(SIGNALS, steps=40960),
    replace(BRAKING, steps=30720, episode_limit=1400),
    replace(PEDESTRIANS, episode_limit=1400),
    # Short approach drills end after the crossing, before most route signals.
    replace(PEDESTRIANS, name="runners", episode_limit=320,
            schedule=("dash", "dash-clear")),
    replace(SIGNALS, name="signals_review", steps=30720),
    replace(MIXED, steps=61440),
)


class SignalFeatures(CombinedExtractor):
    """Keep the original inputs. Make signal phase near the stop line explicit."""

    def __init__(self, observation_space):
        super().__init__(observation_space)
        self._features_dim += 6

    def forward(self, observations):
        raw = super().forward(observations)
        traffic = observations["traffic"]
        # One-hot red/yellow/green. Absent lights have normalized distance 1.
        near = (1 - 3 * traffic[:, 10:11]).clamp(0, 1)
        phase = traffic[:, 7:10] * near
        # Vehicle speed is normalized by 12 m/s. Emphasize the first 2 m/s.
        slow = (1 - 6 * observations["vehicle"][:, :1]).clamp(0, 1)
        return torch.cat((raw, phase, phase * slow), dim=1)


def fresh_revised_policy(env, seed, extractor=SignalFeatures):
    model = PPO("MultiInputPolicy", env, seed=seed, device="cpu", n_steps=ROLLOUT,
                batch_size=64, verbose=1, policy_kwargs=dict(features_extractor_class=extractor),
                **PARAMS)
    model.training_method = "ppo_only"
    model.training_reward = REWARD_VERSION
    model.training_profile = "revised"
    return model
