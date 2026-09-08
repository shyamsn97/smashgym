"""Variation operators. The LLM is one of them."""

from __future__ import annotations

import random
from typing import Protocol

from smashgym.map_elites.archive import Elite
from smashgym.map_elites.measure import describe_cell
from smashgym.map_elites.seeds import DRY_RUN_MUTANTS
from smashgym.env.models import MatchEvent


class Emitter(Protocol):
    def __call__(self, parent: Elite) -> str: ...


def event_lines(events: list, limit: int = 24) -> str:
    lines = []
    for raw in events[:limit]:
        event = raw if isinstance(raw, MatchEvent) else MatchEvent(**raw)
        lines.append(str(event))
    if len(events) > limit:
        lines.append(f"... {len(events) - limit} more")
    return "\n".join(lines) if lines else "(no events)"


def mutation_prompt(parent: Elite) -> str:
    return f"""You write Super Smash Bros. Melee bots as Python MeleeAgent subclasses.

The parent lives in MAP-Elites cell {parent.cell} ({describe_cell(parent.cell)}).
Fitness {parent.fitness:+.2f}. Stats: {parent.stats}

Parent source:
```python
{parent.code.strip()}
```

Event stream from its last match against a Level 9 CPU:
{event_lines(parent.events)}

Write a NEW MeleeAgent that either beats this parent or occupies a different
playstyle (different aggression or airtime). Keep it short and legal:

- one class, subclass MeleeAgent
- character property returns a valid Melee character name like FOX
- act(self, player_state, opponent_state, controller) is the only method
- imports only from smashgym.env.agent, smashgym.env.models, and random
- no files, no network, no subprocess

Return only a python markdown fence with the source.
"""


def extract_code(text: str) -> str:
    """Pull a python block out of an LLM reply, or return the text as-is."""
    fence = "```"
    if fence not in text:
        return text.strip()
    start = text.find(fence)
    rest = text[start + len(fence) :]
    if rest.startswith("python"):
        rest = rest[len("python") :]
    end = rest.find(fence)
    return rest[:end].strip() if end >= 0 else rest.strip()


class DryRunEmitter:
    """Canned children so the loop can be tested without an API key."""

    def __init__(self, rng: random.Random | None = None):
        self.rng = rng or random.Random(0)

    def __call__(self, parent: Elite) -> str:
        return self.rng.choice(DRY_RUN_MUTANTS)


class OpenAIEmitter:
    """Rewrite a parent from its source and event stream."""

    def __init__(self, model: str = "gpt-4o", temperature: float = 0.9):
        self.model = model
        self.temperature = temperature

    def __call__(self, parent: Elite) -> str:
        from openai import OpenAI

        client = OpenAI()
        reply = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": mutation_prompt(parent)}],
            temperature=self.temperature,
        )
        content = reply.choices[0].message.content or ""
        return extract_code(content)
