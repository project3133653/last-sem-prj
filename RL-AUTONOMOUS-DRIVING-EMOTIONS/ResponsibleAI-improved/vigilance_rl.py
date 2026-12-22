"""PPO on the frozen PPO+BC policy with an initially neutral history branch."""
from dataclasses import dataclass
import random

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from stable_baselines3.common.policies import ActorCriticPolicy

from config import FPS
from novel_reward_shaping import DefensiveVigilance


@dataclass(frozen=True)
class Encounter:
    kind: str
    seed: int
    site_m: float
    side: str
    trigger_m: float
    speed_mps: float
    gap_ticks: int
    camera_loss: bool


def training_case(seed, index):
    rng = random.Random(seed + index)
    kind = ("gap", "retreat", "gap", "intact", "gap", "gap")[index % 6]
    return Encounter(kind, seed + index, rng.uniform(30, 47), rng.choice(("right", "left")),
                     rng.uniform(5.4, 8.), rng.uniform(3.8, 5.4),
                     0 if kind == "intact" else rng.randint(7, 22), rng.random() < .5)


def evaluation_cases(seed, count):
    for i in range(count):
        for kind, ticks, blind in (("gap", 15, False), ("blackout", 15, True),
                                   ("retreat", 15, True), ("intact", 0, False)):
            yield Encounter(kind, seed + i, 53 + (i * 3) % 11, ("right", "left")[i % 2],
                            (5.8, 6.8, 7.8)[i % 3], (4.1, 4.8, 5.3)[i % 3], ticks, blind)


class HistoryLogits(nn.Module):
    """No action preferences at initialization. History can affect any of the three logits."""
    def __init__(self):
        super().__init__()
        self.delta = nn.Linear(4, 3, bias=False)
        nn.init.zeros_(self.delta.weight)

    def forward(self, inputs):
        prior, v = inputs[:, :3], inputs[:, 3:4]
        # A common temperature allows exploration despite near-deterministic BC logits.
        # It preserves every greedy choice before training.
        return prior / (1. + 40. * v) + 12. * self.delta(inputs[:, 3:] * v)


class HistoryPolicy(ActorCriticPolicy):
    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net = HistoryLogits()
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1),
                                              **self.optimizer_kwargs)


class VigilanceEnv(gym.Wrapper):
    def __init__(self, env, base, weight, seed, label):
        super().__init__(env)
        self.base = base.policy.eval()
        self.base.requires_grad_(False)
        self.weight, self.seed_value, self.label = weight, seed, label
        self.emotion = DefensiveVigilance(FPS)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (7,), np.float32)
        self.index_in_plan = 0

    @torch.inference_mode()
    def observation(self, obs):
        tensor, _ = self.base.obs_to_tensor(obs)
        logits = self.base.get_distribution(tensor).distribution.logits[0].cpu().numpy()
        v = self.emotion.unresolved
        remaining = self.emotion.remaining(self.env.progress_m)
        return np.array([*logits, v, 1., self.env.speed_mps / 7., min(1., remaining / 15.)],
                        dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        case = (options or {}).get("case") or training_case(self.seed_value, self.index_in_plan)
        self.index_in_plan += 1
        self.emotion.reset()
        self.env.trial = case
        self.env.study_variant, self.env.study_visit = self.label, self.index_in_plan
        obs, info = self.env.reset(seed=case.seed)
        return self.observation(obs), info

    def step(self, action):
        env = self.env
        v = self.emotion.unresolved
        remaining = self.emotion.remaining(env.progress_m)
        missing = env.track_missing
        if getattr(env, "viewer", None):
            env.vigilance_hud = (v, missing, env.trial.camera_loss)
        obs, original, done, truncated, info = env.step(action)
        if info["assisted"] or info["override"] or info["target_kmh"] != info["requested_kmh"]:
            raise RuntimeError("Unexpected override during vigilance experiment")
        # Score the consequence against memory available BEFORE the action.
        change = self.emotion.adjustment(env.progress_m, env.speed_mps, info["laziness"])
        reward = original + self.weight * change
        self.emotion.observe(env.traffic, env.progress_m, info["urgency"], info["fear_penalty"])
        if not (done or truncated) and env.progress_m > env.scenario.study_site_m + 5:
            done = True
            info["outcome"] = "passed"
        info.update(vigilance=v, remembered_m=remaining, next_vigilance=self.emotion.unresolved,
                    original_reward=original, vigilance_term=change, vigilance_weight=self.weight,
                    reward=reward, kind=env.trial.kind, loss=missing, camera_loss=env.trial.camera_loss,
                    site_m=env.scenario.study_site_m, gap_ticks=env.trial.gap_ticks,
                    side=env.trial.side, trigger_m=env.trial.trigger_m, walker_mps=env.trial.speed_mps)
        return self.observation(obs), reward, done, truncated, info
