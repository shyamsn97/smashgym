import pytest

from smashgym.env.models import MatchResult, PlayerStats
from smashgym.lab.evaluator import FakeMatchBackend, InfrastructureError
from smashgym.lab.schemas import RunConfig
from smashgym.lab.service import LabService
from smashgym.lab.store import RunStore
from smashgym.lab.workspace import create_workspace


def make_service(tmp_path, budget=6, factory=None):
    paths = create_workspace(tmp_path / "run")
    store = RunStore.create(
        paths,
        RunConfig(run_id="test", games_total=budget, concurrency=2),
    )
    return LabService(paths, store, FakeMatchBackend(factory))


def result_factory(agent1, agent2, seed, config):
    del agent1, agent2, config
    return MatchResult(
        winner=1,
        frames_played=600,
        duration_seconds=10,
        p1=PlayerStats(
            kills=2, deaths=1, damage_dealt=80, damage_taken=30, stocks_remaining=2
        ),
        p2=PlayerStats(
            kills=1, deaths=2, damage_dealt=30, damage_taken=80, stocks_remaining=1
        ),
    )


def test_evaluate_balances_ports_and_normalizes_results(tmp_path):
    service = make_service(tmp_path, factory=result_factory)
    response = service.evaluate("bot.py", "seed", games=4, label="baseline")
    assert response["games_completed"] == 4
    assert response["wins"] == 2
    assert response["losses"] == 2
    assert response["budget"]["games_remaining"] == 2

    stats = service.get_statistics(response["replay_ids"])
    assert stats["games"] == 4
    assert stats["damage_dealt_avg"] == pytest.approx(55)
    inspected = service.inspect_replay(response["replay_ids"][0], detail="events")
    assert inspected["events"] == []


def test_submission_is_idempotent_and_closes_research(tmp_path):
    service = make_service(tmp_path)
    first = service.submit("bot.py")
    second = service.submit("bot.py")
    assert first == second
    (service.paths.workspace / "bot.py").write_text("changed")
    assert service.paths.submission.read_text() != "changed"
    with pytest.raises(RuntimeError, match="evaluation is closed"):
        service.evaluate("bot.py", "seed", games=1)


def test_unknown_replay_is_rejected(tmp_path):
    service = make_service(tmp_path)
    with pytest.raises(KeyError):
        service.inspect_replay("replay_other_run")


def test_agent_failures_charge_but_infrastructure_failures_release(tmp_path):
    broken = make_service(
        tmp_path / "broken",
        budget=2,
        factory=lambda *args: MatchResult(error="candidate crashed"),
    )
    result = broken.evaluate(games=1)
    assert result["losses"] == 1
    assert result["budget"]["games_used"] == 1

    def unavailable(*args):
        raise InfrastructureError("worker unavailable")

    unavailable_service = make_service(
        tmp_path / "infra", budget=2, factory=unavailable
    )
    result = unavailable_service.evaluate(games=1)
    assert result["games_completed"] == 0
    assert result["infrastructure_failures"] == 1
    assert result["budget"]["games_remaining"] == 2
