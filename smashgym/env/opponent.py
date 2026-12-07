"""Who player two is. OpenEnv and Gym have no second agent, so the opponent
lives inside the environment.
"""

import uuid
from dataclasses import dataclass
from typing import Optional

from smashgym.policy.base import MeleeAgent, load_agent_module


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
            source = spec[len("agent:") :]
            agent = load_agent_module(source, f"opponent_{uuid.uuid4().hex[:8]}")()
            return cls(agent, False, 0, agent.character)
        if spec == "idle":
            return cls(IdleAgent(character), False, 0, character)
        if spec == "external":
            return cls(None, False, 0, character)
        if spec.startswith("cpu"):
            level = int(spec[3:] or 9)
            if not 1 <= level <= 9:
                raise ValueError(f"cpu level must be 1-9, got {level}")
            return cls(None, True, level, character)
        raise ValueError(
            f"unknown opponent {spec!r}; expected cpu<1-9>, idle, external, or agent:<code>"
        )
