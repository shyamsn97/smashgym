"""SmashEnv: Melee as a Gymnasium environment."""

import os
import random
import uuid
from pathlib import Path
from typing import Callable

import gymnasium as gym
import melee
import numpy as np
from gymnasium import spaces

from smashgym.env.engine import DolphinRunner, Episode, Frame, FrameDelta, OTHER
from smashgym.env.opponent import Opponent
from smashgym.env.reward import (
    BUTTONS,
    POLICY,
    WIN_REWARD,
    coerce_action,
    shaped_reward,
)
from smashgym.env.models import MAX_HOLD_FRAMES, MatchResult, MeleeState


def _player_space() -> spaces.Dict:
    return spaces.Dict(
        {
            "position": spaces.Box(-1000.0, 1000.0, shape=(2,), dtype=np.float32),
            "percent": spaces.Box(0.0, 999.0, shape=(), dtype=np.float32),
            "stock": spaces.Discrete(5),
            "on_ground": spaces.Discrete(2),
            "jumps_left": spaces.Discrete(8),
            "off_stage": spaces.Discrete(2),
        }
    )


class SmashEnv(gym.Env):
    """A Melee match behind the Gymnasium reset/step/close API.

    One action is one controller input held for `hold_frames`, because a 60 Hz
    lockstep does not survive a network round trip. The environment drives the
    frame loop internally, exactly as Atari's frameskip does.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        character: str = "FOX",
        opponent: str = "cpu9",
        opponent_character: str = "FOX",
        stage: str = "FINAL_DESTINATION",
        stocks: int | None = 4,
        max_frames: int = 3600,
        save: bool = False,
        artifact_root: Path | None = None,
        reward_fn: Callable[[FrameDelta, int], float] = shaped_reward,
        dolphin_path: str | None = None,
        iso_path: str | None = None,
        emulation_speed: float = 1.0,
        enable_ffw: bool = True,
    ):
        super().__init__()
        self.character = character
        self.opponent_spec = opponent
        self.opponent_character = opponent_character
        self.stage = stage
        self.stocks = stocks
        self.max_frames = max_frames
        self.save = save
        self.artifact_root = Path(
            artifact_root or os.getenv("ARTIFACT_DIR", "/data/matches")
        )
        self.reward_fn = reward_fn
        self.emulation_speed = emulation_speed
        self.enable_ffw = enable_ffw
        self.dolphin_path = dolphin_path or os.getenv(
            "DOLPHIN_PATH", "/opt/slippi/netplay"
        )
        self.iso_path = iso_path or os.getenv("ISO_PATH", "/data/melee.iso")

        self.action_space = spaces.Dict(
            {
                "main_x": spaces.Box(0.0, 1.0, shape=(), dtype=np.float32),
                "main_y": spaces.Box(0.0, 1.0, shape=(), dtype=np.float32),
                "c_x": spaces.Box(0.0, 1.0, shape=(), dtype=np.float32),
                "c_y": spaces.Box(0.0, 1.0, shape=(), dtype=np.float32),
                "buttons": spaces.MultiBinary(len(BUTTONS)),
                "shoulder": spaces.Box(0.0, 1.0, shape=(), dtype=np.float32),
                "hold_frames": spaces.Discrete(MAX_HOLD_FRAMES, start=1),
            }
        )
        self.observation_space = spaces.Dict(
            {
                "frame": spaces.Box(0, max_frames, shape=(), dtype=np.int32),
                "me": _player_space(),
                "opponent": _player_space(),
                "winner": spaces.Discrete(3),
            }
        )

        self._episode: Episode | None = None
        self._opponent = Opponent.parse(opponent, opponent_character)
        self._episode_id: str | None = None
        self._directory: Path | None = None
        self._result: MatchResult | None = None
        self._steps = 0
        self._total_reward = 0.0
        self._opponent_errors = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """Boot a fresh match and return its first frame.

        Boots a new emulator every time. Returning to character select instead
        would be faster, but only matters if boot turns out to dominate episode
        length; measure before optimising.

        `options` may include `episode_id`.
        """
        super().reset(seed=seed)
        self.close()

        if seed is not None:
            random.seed(seed)

        options = options or {}
        self._episode_id = options.get("episode_id") or uuid.uuid4().hex[:8]
        self._steps = 0
        self._total_reward = 0.0
        self._opponent_errors = 0
        self._result = None
        self._opponent = Opponent.parse(self.opponent_spec, self.opponent_character)

        self._directory = None
        if self.save:
            self._directory = self.artifact_root / self._episode_id
            self._directory.mkdir(parents=True, exist_ok=True)

        runner = DolphinRunner(
            dolphin_path=self.dolphin_path,
            iso_path=self.iso_path,
            stage=getattr(melee.Stage, self.stage),
            use_headless=True,
            save_replay=self.save,
            replay_dir=str(self._directory) if self._directory else None,
            stocks=self.stocks,
            emulation_speed=self.emulation_speed,
            max_frames=self.max_frames,
            enable_ffw=self.enable_ffw,
            cpu_level=self._opponent.level or 9,
        )
        self._episode = Episode(runner, self._episode_id)
        states = self._episode.start(
            self.character,
            self._opponent.character,
            names={1: "policy", 2: self.opponent_spec},
            cpu_opponent=self._opponent.cpu,
        )
        obs, info = self._observe(Frame(states, False, 0), reward=0.0)
        return obs, info

    def step(self, action):
        """Hold `action` for its `hold_frames` and return where that left us."""
        if self._episode is None:
            raise RuntimeError("call reset() before step()")
        if self._episode.done:
            raise RuntimeError("episode is over; call reset()")

        action = coerce_action(action)
        self._steps += 1
        controller = self._episode.controllers[POLICY]
        controller.apply(action)

        reward = 0.0
        held = FrameDelta()
        frame = None
        for _ in range(action.hold_frames):
            controller.flush()
            self._drive_opponent()
            frame = self._episode.advance()
            held += frame.delta
            reward += self.reward_fn(frame.delta, POLICY)
            if frame.done:
                break

        truncated = bool(frame.done and self._ended_on_time_limit())
        terminated = bool(frame.done and not truncated)
        if frame.done:
            reward += self._terminal_reward(frame.winner)
            self._finish()

        self._total_reward += reward
        obs, info = self._observe(frame, reward, held)
        return obs, reward, terminated, truncated, info

    @property
    def state(self) -> MeleeState:
        episode = self._episode
        return MeleeState(
            episode_id=self._episode_id,
            step_count=self._steps,
            job_id=self._episode_id if self.save else None,
            frames=episode.frames if episode else 0,
            character=self.character,
            opponent=self.opponent_spec,
            opponent_character=self._opponent.character,
            stage=self.stage,
            done=episode.done if episode else False,
            winner=episode.winner if episode and episode.done else None,
            total_reward=self._total_reward,
        )

    def close(self) -> None:
        """Stop the emulator, keeping whatever the episode managed to produce."""
        if self._episode is None:
            return
        try:
            if self._result is None:
                self._finish()
            else:
                self._episode.close()
        finally:
            self._episode = None

    def result(self) -> MatchResult | None:
        return self._result

    def _drive_opponent(self) -> None:
        agent = self._opponent.agent
        states = self._episode.states
        controller = self._episode.controllers.get(OTHER[POLICY])
        if agent is None or states is None or controller is None:
            return
        try:
            agent.act(states[OTHER[POLICY]], states[POLICY], controller)
        except Exception:
            self._opponent_errors += 1
        controller.flush()

    def _terminal_reward(self, winner: int) -> float:
        if winner == POLICY:
            return WIN_REWARD
        if winner == OTHER[POLICY]:
            return -WIN_REWARD
        return 0.0

    def _finish(self) -> None:
        try:
            self._result = self._episode.result()
        finally:
            self._episode.close()
        if self._directory is not None:
            from smashgym.env.artifacts import find_replay, write_artifacts

            self._result.replay_path = find_replay(self._directory)
            write_artifacts(self._directory, self._result)

    def _ended_on_time_limit(self) -> bool:
        runner = self._episode.runner
        return runner.frames_played >= runner.max_frames

    def _observe(
        self, frame: Frame, reward: float, delta: FrameDelta | None = None
    ) -> tuple[dict, dict]:
        states = frame.states or {}
        delta = delta if delta is not None else FrameDelta()
        info = {
            "episode_id": self._episode_id,
            "damage_dealt": delta.dealt(POLICY),
            "damage_taken": delta.taken(POLICY),
            "stocks_taken": delta.stocks_lost[OTHER[POLICY]],
            "stocks_lost": delta.stocks_lost[POLICY],
            "reward": reward,
        }
        if frame.done:
            info["reason"] = (
                "frame_limit" if self._ended_on_time_limit() else "match_end"
            )
            info["job_id"] = self._episode_id if self.save else None
            info["opponent_errors"] = self._opponent_errors

        obs = {
            "frame": frame.number,
            "me": states.get(POLICY),
            "opponent": states.get(OTHER[POLICY]),
            "winner": frame.winner if frame.done else None,
        }
        return obs, info
