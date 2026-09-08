"""Stdio MCP facade for coding agents with native tool support."""

from __future__ import annotations

import os
from pathlib import Path

from smashgym.lab.evaluator import ModalSmashGymBackend
from smashgym.lab.service import LabService
from smashgym.lab.store import RunStore
from smashgym.lab.workspace import RunPaths


def service_from_env() -> LabService:
    run_root = os.environ.get("SMASHLAB_RUN_ROOT")
    url = os.environ.get("SMASHGYM_URL")
    if not run_root or not url:
        raise RuntimeError("SMASHLAB_RUN_ROOT and SMASHGYM_URL are required")
    paths = RunPaths(Path(run_root).expanduser().resolve())
    backend = ModalSmashGymBackend(
        url,
        token=os.environ.get("SMASHGYM_MATCH_TOKEN"),
    )
    return LabService(paths, RunStore(paths), backend)


def main() -> None:
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as error:
        raise RuntimeError("install SmashGym with the 'lab' extra") from error

    service = service_from_env()
    server = FastMCP("SmashLab")

    @server.tool()
    def evaluate(
        bot: str = "bot.py",
        opponent: str = "seed",
        games: int = 1,
        label: str | None = None,
    ) -> dict:
        """Run frozen bot snapshots through controlled Melee matches."""
        return service.evaluate(bot, opponent, games, label)

    @server.tool()
    def inspect_replay(
        replay_id: str,
        detail: str = "summary",
        event_type: str | None = None,
        limit: int = 50,
    ) -> dict:
        """Inspect a compact summary or event stream for one research game."""
        return service.inspect_replay(replay_id, detail, event_type, limit)

    @server.tool()
    def get_statistics(replay_ids: list[str]) -> dict:
        """Aggregate deterministic gameplay metrics over research replays."""
        return service.get_statistics(replay_ids)

    @server.tool()
    def get_budget() -> dict:
        """Return authoritative game budget and run state."""
        return service.get_budget()

    @server.tool()
    def submit(bot: str = "bot.py") -> dict:
        """Freeze the final candidate and close research evaluation."""
        return service.submit(bot)

    server.run()


if __name__ == "__main__":
    main()
