"""Transport-neutral interfaces for autonomous research agents."""

from __future__ import annotations

from typing import Any, Protocol


class ChatClient(Protocol):
    def complete(self, messages: list[dict[str, str]]) -> str:
        raise NotImplementedError


class ResearchAgent(Protocol):
    def run(self, prompt: str) -> Any:
        raise NotImplementedError
