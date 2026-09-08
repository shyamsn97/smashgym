"""Turn a finished match into the record MAP-Elites stores."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from smashgym.map_elites.measure import descriptor, fitness
from smashgym.env.models import MatchResult, dump_obj


@dataclass
class Evaluation:
    """What the archive needs from one match, plus the evidence the LLM reads."""

    fitness: float
    cell: tuple[int, int]
    stats: dict[str, Any] = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)
    error: str | None = None
    frames: int = 0
    winner: int | None = None

    @property
    def failed(self) -> bool:
        return self.error is not None and self.fitness <= -100.0


class Evaluator(Protocol):
    """Run agent source and return an evaluation. Modal or in-process."""

    def __call__(self, code: str, seed: int) -> Evaluation: ...


def evaluation_from_result(result: MatchResult) -> Evaluation:
    stats = {
        "kills": result.p1.kills,
        "deaths": result.p1.deaths,
        "damage_dealt": result.p1.damage_dealt,
        "damage_taken": result.p1.damage_taken,
        "airborne_pct": result.p1.airborne_pct,
        "name": result.p1.name,
    }
    return Evaluation(
        fitness=fitness(result),
        cell=descriptor(result),
        stats=stats,
        events=[dump_obj(event) for event in result.events],
        error=result.error,
        frames=result.frames_played,
        winner=result.winner,
    )
