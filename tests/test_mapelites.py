"""MAP-Elites archive, measure, and loop — no emulator required."""

from smashgym.map_elites.archive import Archive, Elite
from smashgym.map_elites.evaluate import Evaluation, evaluation_from_result
from smashgym.map_elites.loop import run_map_elites
from smashgym.map_elites.measure import describe_cell, descriptor, fitness
from smashgym.map_elites.variation import DryRunEmitter, extract_code
from smashgym.env.models import MatchResult, PlayerStats


def _result(**p1) -> MatchResult:
    return MatchResult(p1=PlayerStats(**p1))


def test_descriptor_bins_aggression_and_airtime():
    cell = descriptor(
        _result(damage_dealt=90, damage_taken=10, airborne_pct=80)
    )
    assert cell == (4, 4)
    assert describe_cell(cell) == "berserk/floaty"

    cell = descriptor(_result(damage_dealt=0, damage_taken=50, airborne_pct=0))
    assert cell == (0, 0)


def test_fitness_rewards_kills_and_punishes_errors():
    ok = _result(kills=2, deaths=1, damage_dealt=80, damage_taken=20)
    ok.winner = 1
    assert fitness(ok) == 1.0 + 2 - 1 + 0.8 - 0.2

    dead = MatchResult(error="boom")
    assert fitness(dead) == -100.0


def test_archive_keeps_the_better_occupant():
    archive = Archive()
    first = Elite(code="a", fitness=1.0, cell=(2, 2), generation=0)
    second = Elite(code="b", fitness=2.0, cell=(2, 2), generation=1)
    worse = Elite(code="c", fitness=1.5, cell=(2, 2), generation=2)

    assert archive.insert(first) is True
    assert archive.insert(second) is True
    assert archive.insert(worse) is False
    assert archive.cells[(2, 2)].code == "b"


def test_extract_code_from_a_markdown_fence():
    text = "sure\n```python\nclass X:\n    pass\n```\n"
    assert extract_code(text) == "class X:\n    pass"


def test_loop_fills_cells_with_a_dry_run_emitter():
    def evaluate(code: str, seed: int) -> Evaluation:
        return Evaluation(
            fitness=float(seed),
            cell=(seed % 5, 0),
            stats={"kills": seed, "deaths": 0, "damage_dealt": 10.0},
            events=[],
        )

    archive = run_map_elites(
        evaluate,
        DryRunEmitter(),
        generations=3,
        seed_code="seed",
    )
    assert len(archive) >= 1
    assert archive.grid()


def test_evaluation_from_result_carries_events():
    from smashgym.env.models import EventType, MatchEvent

    result = _result(kills=1, damage_dealt=12)
    result.events = [
        MatchEvent(frame=10, type=EventType.DAMAGE, player=1, damage=12)
    ]
    evaluation = evaluation_from_result(result)
    assert evaluation.cell == descriptor(result)
    assert evaluation.events[0]["type"] == "damage"
