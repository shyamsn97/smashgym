"""Remote `SmashEnv` over OpenEnv WebSocket, behind the standard Gymnasium API."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
from gymnasium import spaces


class RemoteSmashEnv(gym.Env):
    """`SmashEnv` running on a SmashGym server, behind the same gym API.

    `reset(options=...)` accepts the same options as `SmashEnv`, such as
    `opponent="agent:<source>"`, `max_frames`, `stocks`, `render`, and `save`.
    """

    def __init__(self, url: str, message_timeout_s: float = 600.0):
        from smashgym.env.client import MeleeEnv

        self.client = MeleeEnv(base_url=url, message_timeout_s=message_timeout_s)
        self.client.connect()
        self.action_space = spaces.Dict({})
        self.observation_space = spaces.Dict({})

    @staticmethod
    def _unpack(result) -> tuple[dict[str, Any], dict[str, Any]]:
        observation = result.observation
        obs = {
            "frame": observation.frame,
            "me": observation.me,
            "opponent": observation.opponent,
            "winner": observation.winner,
        }
        if observation.screen:
            obs["screen"] = observation.screen
        return obs, dict(result.metadata or {})

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        return self._unpack(self.client.reset(seed=seed, **(options or {})))

    def step(self, action):
        result = self.client.step(action)
        obs, info = self._unpack(result)
        truncated = bool(result.done and info.get("reason") == "frame_limit")
        terminated = bool(result.done and not truncated)
        return obs, float(result.reward or 0.0), terminated, truncated, info

    def close(self) -> None:
        self.client.close()
