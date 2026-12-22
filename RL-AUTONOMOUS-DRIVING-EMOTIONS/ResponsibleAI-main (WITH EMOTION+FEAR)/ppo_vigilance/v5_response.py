"""Observation-based hazard response and reward for the V4 continuation."""
from math import prod

import torch
from torch import nn
from stable_baselines3.common.policies import MultiInputActorCriticPolicy

from carla_env.rewards import Reward
from config import FPS


class ConflictReward(Reward):
    """Use the same recent observed crossing for reward in every variant."""

    def reset(self):
        super().reset()
        self.last_site_m = None
        self.remaining = 0

    def costs(self, traffic, progress_m, speed_mps, throttle):
        # Never consult the scenario, the hidden walker, V or location memory.
        if traffic.pedestrian_id:
            self.last_site_m = progress_m + traffic.pedestrian_m
            self.remaining = FPS
            crossing_m = traffic.pedestrian_m
        elif self.remaining:
            self.remaining -= 1
            crossing_m = self.last_site_m - progress_m
            if crossing_m <= 0:
                self.remaining = 0
        else:
            crossing_m = 0.

        # Limit the additional cost to a nearby conflict. Do not pay for
        # remaining stationary, and leave ordinary lane/signal costs intact.
        conflict = 0 < crossing_m <= 16
        risk = 0.
        if conflict:
            risk = min(1., (18 - crossing_m) / 6)
        if traffic.lead_id:
            closing = max(0., traffic.closing_mps)
            margin_m = traffic.gap_m - 3. - 2.5 * closing
            risk = max(risk, min(1., max(0., (3. - margin_m) / 3.)))
        # A waiting pedestrian warrants a slower approach, with a moving
        # target so that a clear control can still finish.
        curb = not conflict and 0 < traffic.roadside_m < 13
        return dict(conflict_cost=risk * (.38 * speed_mps + 3 * throttle),
                    curb_cost=.35 * max(0., speed_mps - 3.5) if curb else 0.,
                    retained_conflict=bool(conflict and not traffic.pedestrian_id))

    def score(self, env, base):
        terms = self.costs(env.traffic, env.progress_m, env.speed_mps, env.control.throttle)
        corrected = base - terms["conflict_cost"] - terms["curb_cost"]
        return dict(super().score(env, corrected), original_base_reward=base, **terms)


class ResponseActor(nn.Module):
    """Learn action preferences from observable risks while retaining signal skills."""

    def __init__(self, actor, output, traffic_start):
        super().__init__()
        self.prior = nn.Sequential(actor, output).requires_grad_(False)
        self.traffic_start = traffic_start
        self.response = nn.Linear(8, 3, bias=False)
        nn.init.zeros_(self.response.weight)

    def forward(self, features):
        traffic = features[:, self.traffic_start:self.traffic_start + 14]
        lead, gap, closing = traffic[:, 0], 60 * traffic[:, 1], 20 * traffic[:, 2]
        pedestrian, distance = traffic[:, 5], 60 * traffic[:, 6]
        curb = (1 - pedestrian) * ((16 - distance) / 4).clamp(0, 1)
        recent = (1 - pedestrian) * (1 - lead) * traffic[:, 12]
        close = lead * ((15 - gap) / 8).clamp(0, 1)
        approaching = lead * (closing / 2).clamp(0, 1)
        urgent = lead * ((7 + 2.5 * closing.clamp_min(0) - gap) / 4).clamp(0, 1)
        cues = torch.stack((pedestrian, pedestrian * traffic[:, 11], curb, recent,
                            recent.square(), close, approaching, urgent), dim=1)
        # Flatten confidence near hazards for PPO exploration. All actions
        # remain available and the initial deterministic choice is preserved.
        confidence = 1 - .95 * cues.amax(dim=1, keepdim=True)
        return self.prior(features) * confidence + self.response(cues * 12)


class ResponsePolicy(MultiInputActorCriticPolicy):
    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        offset = 0
        for key, space in self.observation_space.spaces.items():
            if key == "traffic":
                break
            offset += prod(space.shape)
        self.mlp_extractor.policy_net = ResponseActor(
            self.mlp_extractor.policy_net, self.action_net, offset)
        self.action_net = nn.Identity()
        self.optimizer = self.optimizer_class(
            [p for p in self.parameters() if p.requires_grad],
            lr=lr_schedule(1), **self.optimizer_kwargs)

    def transfer(self, source):
        prior = self.mlp_extractor.policy_net.prior
        prior[0].load_state_dict(source.mlp_extractor.policy_net.state_dict())
        prior[1].load_state_dict(source.action_net.state_dict())
        self.mlp_extractor.value_net.load_state_dict(source.mlp_extractor.value_net.state_dict())
        self.value_net.load_state_dict(source.value_net.state_dict())
