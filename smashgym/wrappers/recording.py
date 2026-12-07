"""Gym wrapper that records every decision an agent makes to JSONL."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import gymnasium as gym


def player_row(state: Any) -> dict[str, Any] | None:
    """One player's state as plain JSON-safe fields."""
    if state is None:
        return None
    vx = state.speed_air_x_self + state.speed_ground_x_self + state.speed_x_attack
    vy = state.speed_y_self + state.speed_y_attack
    return {
        "x": round(float(state.position[0]), 2),
        "y": round(float(state.position[1]), 2),
        "vx": round(float(vx), 2),
        "vy": round(float(vy), 2),
        "percent": round(float(state.percent), 1),
        "stock": int(state.stock),
        "action": getattr(state.action, "name", str(state.action)),
        "action_frame": int(state.action_frame),
        "facing": getattr(state.face_direction, "name", str(state.face_direction)),
        "on_ground": bool(state.on_ground),
        "off_stage": bool(state.off_stage),
        "hitstun": int(state.hitstun_frames_left),
        "hitlag": int(state.hitlag_left),
        "jumps": int(state.jumps_left),
        "shield": round(float(state.shield_strength), 1),
        "invulnerable": bool(state.invulnerable),
    }


def _plain(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return str(value)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


class RecordEpisode(gym.Wrapper):
    """Record each step: the frame, both players, the action, reward, and info.

    `think_ms` is the wall-clock time between the previous step returning and
    this action arriving, i.e. how long the agent took to decide; `env_ms` is
    how long the wrapped env took to play it. Text observations go in the row;
    the newest image of each step is saved as `episode_<n>/step_<k>.jpg`. Wrap
    this outside the observation wrappers so it sees what the agent saw and the
    action the agent chose.
    """

    def __init__(self, env: gym.Env, directory: str | Path | None = None):
        super().__init__(env)
        self.directory = Path(directory) if directory else None
        self.rows: list[dict[str, Any]] = []
        self.episodes = 0
        self._returned_at = time.perf_counter()

    @property
    def path(self) -> Path | None:
        """This episode's JSONL, appended to as each step happens."""
        if self.directory is None:
            return None
        return self.directory / f"episode_{self.episodes - 1:04d}.jsonl"

    def _record(self, row: dict[str, Any]) -> None:
        self.rows.append(row)
        if self.path is not None:
            with self.path.open("a") as handle:
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")

    def _row(self, obs: dict[str, Any]) -> dict[str, Any]:
        row = {
            "frame": obs.get("frame"),
            "me": player_row(obs.get("me")),
            "opponent": player_row(obs.get("opponent")),
        }
        if "text" in obs:
            row["text"] = obs["text"]
        if obs.get("images") and self.directory is not None:
            frames = self.directory / f"episode_{self.episodes - 1:04d}"
            frames.mkdir(parents=True, exist_ok=True)
            image = frames / f"step_{len(self.rows):04d}.jpg"
            image.write_bytes(obs["images"][-1])
            row["image"] = str(image.relative_to(self.directory))
        return row

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.episodes += 1
        self.rows = []
        if self.path is not None:
            self.directory.mkdir(parents=True, exist_ok=True)
            self.path.write_text("")
        self._record({"step": 0, **self._row(obs), "info": _plain(info)})
        self._returned_at = time.perf_counter()
        return obs, info

    def step(self, action):
        started = time.perf_counter()
        think_ms = (started - self._returned_at) * 1000
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._record(
            {
                "step": len(self.rows),
                "action": _plain(action),
                "think_ms": round(think_ms, 1),
                "env_ms": round((time.perf_counter() - started) * 1000, 1),
                **self._row(obs),
                "reward": float(reward),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "info": _plain(info),
            }
        )
        self._returned_at = time.perf_counter()
        return obs, reward, terminated, truncated, info
