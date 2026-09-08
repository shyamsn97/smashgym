"""MAP-Elites: evaluate a seed, then vary elites."""

from __future__ import annotations

import random
from typing import Callable

from smashgym.map_elites.archive import Archive, Elite
from smashgym.map_elites.evaluate import Evaluation, Evaluator
from smashgym.map_elites.seeds import SEED_AGENT
from smashgym.map_elites.variation import Emitter


def run_map_elites(
    evaluate: Evaluator,
    emit: Emitter,
    generations: int = 8,
    seed_code: str = SEED_AGENT,
    rng: random.Random | None = None,
    on_step: Callable[[int, Elite | None, bool], None] | None = None,
) -> Archive:
    """Fill an archive by mutating elites and keeping improvements.

    `evaluate` runs agent source. `emit` writes a child from a parent. Neither
    belongs in this file — Modal and OpenAI plug in at the call site.
    """
    rng = rng or random.Random(0)
    archive = Archive()

    def ingest(code: str, generation: int, seed: int) -> tuple[Elite | None, bool]:
        outcome = evaluate(code, seed)
        if isinstance(outcome, dict):
            outcome = Evaluation(**outcome)
        if outcome.failed:
            if on_step:
                on_step(generation, None, False)
            return None, False
        elite = Elite(
            code=code,
            fitness=outcome.fitness,
            cell=outcome.cell,
            generation=generation,
            stats=outcome.stats,
            events=outcome.events,
        )
        kept = archive.insert(elite)
        if on_step:
            on_step(generation, elite, kept)
        return elite, kept

    ingest(seed_code, 0, 0)

    for generation in range(1, generations + 1):
        if not archive.cells:
            break
        parent = archive.sample(rng)
        ingest(emit(parent), generation, generation)

    return archive
