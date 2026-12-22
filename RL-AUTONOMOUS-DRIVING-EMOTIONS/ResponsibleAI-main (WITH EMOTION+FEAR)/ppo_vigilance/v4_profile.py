"""V4 uses only policy observations and keeps signal practice in every stage."""
import random

import torch

from revised import SignalFeatures
from v3_cases import Case, FAMILIES, SIGNAL, TRAIN, VALID, pair, suite

STAGES = ("signals", "braking", "crossings", "loss", "mixed")
FOCUS = (("lead", "lead", "walk"), ("walk", "run", "run"),
         ("gap", "blackout", "run"), ("run", "gap", "blackout"))


class ApproachFeatures(SignalFeatures):
    """Expose stopping margin, curb proximity and residual vigilance to PPO."""

    def __init__(self, observation_space):
        super().__init__(observation_space)
        self._features_dim += 6

    def forward(self, observations):
        raw = super().forward(observations)
        traffic = observations["traffic"]
        speed_mps = 12 * observations["vehicle"][:, :1]
        red = traffic[:, 7:8]
        distance_m = 60 * traffic[:, 10:11]
        # Same 2 m buffer, 0.5 s reaction and 2 m/s² deceleration as A3.
        margin_m = distance_m - (2 + .5 * speed_mps + speed_mps.square() / 4)
        urgent = red * ((4 - margin_m) / 4).clamp(0, 1)
        near_red = red * ((10 - distance_m) / 5).clamp(0, 1)
        active = traffic[:, 5:6]
        curb = (1 - active) * ((16 - 60 * traffic[:, 6:7]) / 8).clamp(0, 1)
        residual = traffic[:, -2:-1] * (1 - active) * (1 - traffic[:, :1])
        moving = (speed_mps / 6).clamp(0, 1)
        return torch.cat((raw, 2 * urgent, 2 * near_red, curb, curb * moving,
                          residual, residual * moving), dim=1)


def schedule(seed, index):
    start = 800000 + seed + index * 10000
    if index == 0:
        return [Case("signal", start + i, SIGNAL, False, 1, full=True) for i in range(40)]
    rng = random.Random(start)
    blocks = []
    for level in range(3):
        offset = start + level * 100
        route = Case("route", offset, TRAIN, False, level, full=True)
        # Six consecutive slots allow all 2,600 ticks of a long episode.
        blocks.extend([route] * 6)
        drills = []
        for i, family in enumerate(FAMILIES + ("truck",) + FOCUS[index - 1]):
            difficulty = (level + i) % 3 if i < 7 else (1 + (level + i) % 2)
            drills.extend(pair(family, offset + 10 + i, TRAIN, difficulty))
        rng.shuffle(drills)
        for i in range(4):
            blocks.extend(drills[5*i:5*i+5])
            blocks.append(Case("signal", offset + i + 1, SIGNAL, False, 1, full=True))
    return blocks


def validation_cases():
    cases = suite("validation")
    for i, family in enumerate(("run", "gap", "blackout")):
        cases.extend(pair(family, 520000 + i, VALID, 2))
    cases.extend([Case("signal", 590000, SIGNAL, False, 1, full=True),
                  Case("route", 590001, TRAIN, False, 1, full=True)])
    return cases


def eligible(rows):
    """Require clean completion of both signal routes before selecting a policy."""
    routes = [r for r in rows if r["family"] in ("signal", "route")]
    return (sorted(r["family"] for r in routes) == ["route", "signal"]
            and all(r["status"] == "pass" for r in routes)
            and not any(r["reds"] for r in rows))


def select(board):
    return max((entry for entry in board if entry["eligible"]),
               key=lambda entry: entry["rank"], default=None)
