"""OpenEnv adapter around `SmashEnv`."""

from pathlib import Path
from typing import Callable, Optional

from openenv.core.env_server.interfaces import Environment

from smashgym.env.engine import FrameDelta
from smashgym.env.gym import SmashEnv
from smashgym.env.reward import shaped_reward
from smashgym.env.models import MatchResult, MeleeAction, MeleeObservation, MeleeState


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
