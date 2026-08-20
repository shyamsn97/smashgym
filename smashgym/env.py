"""SmashGym as a Gymnasium environment.

The match loop lives here. OpenEnv is a thin wrapper on top so the same env can
be served over a WebSocket; training code should talk to `SmashEnv` directly.

One episode is one match, with the policy on player one. There is no second
agent in the gym API, so the opponent lives inside the environment — the same
pattern chess and OpenSpiel use.
"""

import os
import random
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import gymnasium as gym
import melee
import numpy as np
from gymnasium import spaces
from openenv.core.env_server.interfaces import Environment

from smashgym.agent import MeleeAgent, load_agent_module
from smashgym.engine import DolphinRunner, Episode, Frame, FrameDelta, OTHER
from smashgym.models import (
    MAX_HOLD_FRAMES,
    MatchResult,
    MeleeAction,
    MeleeObservation,
    MeleeState,
)

POLICY = 1
"""The policy always plays player one. Player two is the environment's opponent."""

WIN_REWARD = 1.0
DAMAGE_SCALE = 100.0
BUTTONS = ("A", "B", "X", "Y", "Z", "L", "R")


def shaped_reward(delta: FrameDelta, player: int = POLICY) -> float:
    """Percent traded, plus a full point per stock.

    Scaled so a stock is worth a point and chip damage is worth hundredths, which
    keeps the dense term from drowning out the thing that actually wins matches.
    """
    return (
        (delta.dealt(player) - delta.taken(player)) / DAMAGE_SCALE
        + delta.stocks_lost[OTHER[player]]
        - delta.stocks_lost[player]
    )


def config_from_env() -> dict:
    """Environment settings for a container, from SMASHGYM_* variables."""
    return {
        "character": os.getenv("SMASHGYM_CHARACTER", "FOX"),
        "opponent": os.getenv("SMASHGYM_OPPONENT", "cpu9"),
        "opponent_character": os.getenv("SMASHGYM_OPPONENT_CHARACTER", "FOX"),
        "stage": os.getenv("SMASHGYM_STAGE", "FINAL_DESTINATION"),
        "stocks": int(os.getenv("SMASHGYM_STOCKS", "4")),
        "max_frames": int(os.getenv("SMASHGYM_MAX_FRAMES", "3600")),
        "save": os.getenv("SMASHGYM_SAVE", "").lower() in ("1", "true", "yes"),
    }


def coerce_action(action: MeleeAction | dict[str, Any]) -> MeleeAction:
    """Accept a `MeleeAction` or a gym `action_space` sample."""
    if isinstance(action, MeleeAction):
        return action
    data = dict(action)
    buttons = data.get("buttons", [])
    if hasattr(buttons, "tolist"):
        buttons = buttons.tolist()
    if buttons and all(isinstance(button, (int, float, bool, np.integer, np.floating)) for button in buttons):
        data["buttons"] = [
            BUTTONS[index] for index, on in enumerate(buttons) if on
        ]
    if "hold_frames" in data:
        data["hold_frames"] = int(data["hold_frames"])
    for key in ("main_x", "main_y", "c_x", "c_y", "shoulder"):
        if key in data:
            data[key] = float(data[key])
    return MeleeAction(**data)


class IdleAgent(MeleeAgent):
    """A stationary target, for smoke tests and for reading rewards by hand."""

    def __init__(self, character: str = "FOX"):
        self._character = character

    @property
    def character(self) -> str:
        return self._character

    def act(self, player_state, opponent_state, controller) -> None:
        pass


@dataclass
class Opponent:
    """Who player two is."""

    agent: Optional[MeleeAgent]
    cpu: bool
    level: int
    character: str

    @classmethod
    def parse(cls, spec: str, character: str = "FOX") -> "Opponent":
        """Build an opponent from its spec string.

        `cpu1`..`cpu9` is the in-game CPU, `idle` stands still, and
        `agent:<python source>` runs a hand-written bot inside the episode loop.
        """
        if spec.startswith("agent:"):
            source = spec[len("agent:"):]
            agent = load_agent_module(source, f"opponent_{uuid.uuid4().hex[:8]}")()
            return cls(agent, False, 0, agent.character)
        if spec == "idle":
            return cls(IdleAgent(character), False, 0, character)
        if spec.startswith("cpu"):
            level = int(spec[3:] or 9)
            if not 1 <= level <= 9:
                raise ValueError(f"cpu level must be 1-9, got {level}")
            return cls(None, True, level, character)
        raise ValueError(
            f"unknown opponent {spec!r}; expected cpu<1-9>, idle, or agent:<code>"
        )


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

        # Agent code and the idle opponent both use `random`, so seeding here is
        # what makes a (seed, opponent) pair reproducible.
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
        """Stop the emulator, keeping whatever the episode managed to produce.

        A rollout normally ends because the caller ran out of step budget rather
        than because a stock ran out, and those episodes are worth saving too —
        without this the directory held a replay and nothing to read it against.
        """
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
        """The finished match's full stats and events, once the episode is over."""
        return self._result

    def _drive_opponent(self) -> None:
        """Let player two choose an input for the frame about to be played.

        The in-game CPU needs nothing from us; a scripted bot gets the same
        interface it would in a normal match, and a throw costs it the frame
        rather than the episode.
        """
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
        """Shut the emulator down and collect the episode's files if asked.

        The replay is only flushed to disk when Dolphin exits, so it cannot be
        located until after close(). The emulator is stopped first either way:
        a failure to tally up the stats must not leave one running.
        """
        try:
            self._result = self._episode.result()
        finally:
            self._episode.close()
        if self._directory is not None:
            from smashgym.api import find_replay, write_artifacts

            self._result.replay_path = find_replay(self._directory)
            write_artifacts(self._directory, self._result)

    def _ended_on_time_limit(self) -> bool:
        runner = self._episode.runner
        return runner.frames_played >= runner.max_frames

    def _observe(
        self, frame: Frame, reward: float, delta: FrameDelta | None = None
    ) -> tuple[dict, dict]:
        """Package a frame as a gym observation and info dict."""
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


class MeleeEnvironment(Environment):
    """OpenEnv adapter around `SmashEnv`.

    `step()` returns one observation with `done`/`reward` on it, because that is
    what the wire speaks. Training code should use `SmashEnv` instead.
    """

    SUPPORTS_CONCURRENT_SESSIONS = True
    REQUIRES_SINGLE_THREAD_EXECUTOR = True
    """Dolphin is a subprocess with a socket behind it; keep one thread on it."""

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
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.env = SmashEnv(
            character=character,
            opponent=opponent,
            opponent_character=opponent_character,
            stage=stage,
            stocks=stocks,
            max_frames=max_frames,
            save=save,
            artifact_root=artifact_root,
            reward_fn=reward_fn,
            dolphin_path=dolphin_path,
            iso_path=iso_path,
            emulation_speed=emulation_speed,
            enable_ffw=enable_ffw,
        )

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        **kwargs,
    ) -> MeleeObservation:
        options = dict(kwargs)
        if episode_id is not None:
            options["episode_id"] = episode_id
        obs, info = self.env.reset(seed=seed, options=options or None)
        return self._to_observation(obs, 0.0, False, False, info)

    def step(
        self, action: MeleeAction, timeout_s: Optional[float] = None, **kwargs
    ) -> MeleeObservation:
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._to_observation(obs, reward, terminated, truncated, info)

    @property
    def state(self) -> MeleeState:
        return self.env.state

    def close(self) -> None:
        self.env.close()

    def result(self) -> MatchResult | None:
        return self.env.result()

    def _to_observation(
        self,
        obs: dict,
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict,
    ) -> MeleeObservation:
        metadata = dict(info)
        done = terminated or truncated
        if done:
            metadata.setdefault("reason", "frame_limit" if truncated else "match_end")
        return MeleeObservation(
            done=done,
            reward=reward,
            metadata=metadata,
            frame=obs["frame"],
            me=obs["me"],
            opponent=obs["opponent"],
            winner=obs["winner"],
        )
