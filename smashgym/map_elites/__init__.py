"""Search algorithms over MeleeAgent source.

MAP-Elites is the first one: a grid of playstyles, an LLM as the variation
operator, and the match event stream as the thing the model actually reads.
"""

from smashgym.map_elites.archive import Archive, Elite
from smashgym.map_elites.evaluate import Evaluation, evaluation_from_result
from smashgym.map_elites.loop import run_map_elites
from smashgym.map_elites.measure import describe_cell, descriptor, fitness
from smashgym.map_elites.variation import DryRunEmitter, OpenAIEmitter, extract_code

__all__ = [
    "Archive",
    "DryRunEmitter",
    "Elite",
    "Evaluation",
    "OpenAIEmitter",
    "describe_cell",
    "descriptor",
    "evaluation_from_result",
    "extract_code",
    "fitness",
    "run_map_elites",
]
