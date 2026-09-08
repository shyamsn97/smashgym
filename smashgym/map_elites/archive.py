"""One elite per behavior cell."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from typing import Any

from smashgym.map_elites.measure import BINS, describe_cell


@dataclass
class Elite:
    """The best agent we have seen for one playstyle."""

    code: str
    fitness: float
    cell: tuple[int, int]
    generation: int
    stats: dict[str, Any] = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"{describe_cell(self.cell)}  fit={self.fitness:+.2f}  "
            f"gen={self.generation}  "
            f"{self.stats.get('kills', 0)}K/{self.stats.get('deaths', 0)}D  "
            f"{self.stats.get('damage_dealt', 0):.0f} dmg"
        )


class Archive:
    """MAP-Elites grid. Insert replaces a cell only if fitness is strictly better."""

    def __init__(self, bins: int = BINS):
        self.bins = bins
        self.cells: dict[tuple[int, int], Elite] = {}

    def __len__(self) -> int:
        return len(self.cells)

    def insert(self, elite: Elite) -> bool:
        current = self.cells.get(elite.cell)
        if current is None or elite.fitness > current.fitness:
            self.cells[elite.cell] = elite
            return True
        return False

    def sample(self, rng: random.Random) -> Elite:
        if not self.cells:
            raise RuntimeError("archive is empty")
        return rng.choice(list(self.cells.values()))

    def to_dict(self) -> dict:
        return {
            f"{i},{j}": {**asdict(elite), "cell": list(elite.cell)}
            for (i, j), elite in sorted(self.cells.items())
        }

    def grid(self) -> str:
        """Printable map: airtime up the page, aggression to the right."""
        lines = ["air ↑  (. empty, numbers are fitness)", ""]
        for air in range(self.bins - 1, -1, -1):
            row = []
            for aggression in range(self.bins):
                elite = self.cells.get((aggression, air))
                row.append(f"{elite.fitness:+5.1f}" if elite else "    .")
            lines.append("  ".join(row))
        lines.append("pass.           → aggression           berserk")
        return "\n".join(lines)
