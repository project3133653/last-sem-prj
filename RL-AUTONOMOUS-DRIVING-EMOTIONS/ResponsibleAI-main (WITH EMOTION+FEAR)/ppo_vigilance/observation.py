"""The final two traffic slots are vigilance and location memory."""
from math import isclose

import gymnasium as gym


class VigilanceObservation(gym.Wrapper):
    def __init__(self, env, history):
        super().__init__(env)
        self.history = history

    def reset(self, **kwargs):
        self.history.reset()
        obs, info = self.env.reset(**kwargs)
        obs["traffic"][-2:] = (0., 0.)
        return obs, info

    def step(self, action):
        decision_v = self.history.vigilance
        obs, reward, done, truncated, info = self.env.step(action)
        # Update exactly once after the transition, before the next decision.
        self.history.observe(self.env.traffic, self.env.progress_m)
        next_v, memory = self.history.features("B", self.env.progress_m)
        obs["traffic"][-2:] = next_v, memory
        expected = info["base_reward"] + .10 * info["emotional_reward"] - .05 * info["fear_penalty"]
        if not isclose(reward, expected, abs_tol=1e-6):
            raise RuntimeError("Unexpected reward shaping")
        if memory != 0 or not 0 <= next_v <= 1 or info["override"] or info["assisted"]:
            raise RuntimeError("Invalid Model B observation or control override")
        info.update(variant="B", vigilance=decision_v, next_vigilance=next_v, memory=memory)
        return obs, reward, done, truncated, info
