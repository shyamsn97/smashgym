"""Match backend adapters used by the laboratory service."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Callable, Protocol

from smashgym.env.client import MatchConfig, SmashGymClient
from smashgym.env.models import MatchResult, dump_json, dump_obj
from smashgym.lab.schemas import RunConfig


class InfrastructureError(RuntimeError):
    """The game did not reliably reach bot-controlled gameplay."""


class MatchBackend(Protocol):
    def run_game(
        self,
        agent1_code: str,
        agent2_code: str | None,
        seed: int,
        config: RunConfig,
    ) -> MatchResult:
        raise NotImplementedError

    def collect_artifacts(self, result: MatchResult, destination: Path) -> None:
        raise NotImplementedError


class ModalSmashGymBackend:
    def __init__(self, url: str, token: str | None = None, timeout: float = 600.0):
        self.client = SmashGymClient(url=url, timeout=timeout, token=token)

    def run_game(
        self,
        agent1_code: str,
        agent2_code: str | None,
        seed: int,
        config: RunConfig,
    ) -> MatchResult:
        try:
            return self.client.match_sync(
                MatchConfig(
                    agent1_code=agent1_code,
                    agent2_code=agent2_code,
                    stage=config.stage,
                    num_frames=config.frames,
                    stocks=config.stocks,
                    save=True,
                    seed=seed,
                )
            )
        except Exception as error:
            raise InfrastructureError(str(error)) from error

    def collect_artifacts(self, result: MatchResult, destination: Path) -> None:
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "result.json").write_text(dump_json(result))
        (destination / "events.json").write_text(
            json.dumps([dump_obj(event) for event in result.events], indent=2)
        )
        if not result.saved or not result.job_id:
            return
        try:
            asyncio.run(
                self.client.download(
                    result.job_id, "replay.slp", destination / "replay.slp"
                )
            )
        except Exception:
            # Structured telemetry remains useful when a truncated replay was not
            # finalized by Dolphin.
            return


class FakeMatchBackend:
    """Deterministic backend for tests and dry end-to-end runs."""

    def __init__(
        self,
        factory: Callable[[str, str | None, int, RunConfig], MatchResult] | None = None,
    ):
        self.factory = factory or self._default
        self.calls: list[tuple[str, str | None, int]] = []

    @staticmethod
    def _default(
        agent1_code: str,
        agent2_code: str | None,
        seed: int,
        config: RunConfig,
    ) -> MatchResult:
        del agent1_code, agent2_code, config
        return MatchResult(winner=1 if seed % 2 == 0 else 2, frames_played=600)

    def run_game(
        self,
        agent1_code: str,
        agent2_code: str | None,
        seed: int,
        config: RunConfig,
    ) -> MatchResult:
        self.calls.append((agent1_code, agent2_code, seed))
        return self.factory(agent1_code, agent2_code, seed, config)

    def collect_artifacts(self, result: MatchResult, destination: Path) -> None:
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "result.json").write_text(dump_json(result))
        (destination / "events.json").write_text(
            json.dumps([dump_obj(event) for event in result.events], indent=2)
        )
