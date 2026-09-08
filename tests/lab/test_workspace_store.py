import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from smashgym.lab.schemas import RunConfig, RunState
from smashgym.lab.store import RunStore
from smashgym.lab.workspace import (
    create_workspace,
    freeze_submission,
    resolve_workspace_file,
    snapshot_source,
)


def make_store(tmp_path, budget=5):
    paths = create_workspace(tmp_path / "run")
    store = RunStore.create(paths, RunConfig(run_id="test", games_total=budget))
    return paths, store


def test_workspace_is_seeded_and_paths_cannot_escape(tmp_path):
    paths, _ = make_store(tmp_path)
    assert "class SeedAgent" in (paths.workspace / "bot.py").read_text()
    assert resolve_workspace_file(paths.workspace, "bot.py").is_file()

    outside = tmp_path / "outside.py"
    outside.write_text("secret")
    (paths.workspace / "escape.py").symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        resolve_workspace_file(paths.workspace, "escape.py")


def test_snapshots_and_submission_are_immutable(tmp_path):
    paths, _ = make_store(tmp_path)
    _, first = snapshot_source(paths, "bot.py")
    freeze_submission(paths, first)
    (paths.workspace / "bot.py").write_text("changed")
    assert first.digest != snapshot_source(paths, "bot.py")[1].digest
    assert "class SeedAgent" in paths.submission.read_text()


def test_budget_is_durable_and_never_oversubscribes(tmp_path):
    paths, store = make_store(tmp_path, budget=3)
    store.reserve(2)
    with pytest.raises(ValueError, match="only 1 remaining"):
        store.reserve(2)
    store.settle(2, 2)

    reopened = RunStore(paths)
    assert reopened.read().budget.games_used == 2
    reopened.reserve(1)
    assert reopened.read().state == RunState.EXHAUSTED
    reopened.recover_reservations()
    assert reopened.read().budget.response()["games_remaining"] == 0
    assert json.loads(paths.state.read_text())["budget"]["games_used"] == 3


def test_concurrent_reservations_are_serialized(tmp_path):
    _, store = make_store(tmp_path, budget=3)

    def reserve():
        try:
            store.reserve(1)
            return True
        except (RuntimeError, ValueError):
            return False

    with ThreadPoolExecutor(max_workers=5) as pool:
        accepted = list(pool.map(lambda _: reserve(), range(5)))
    assert accepted.count(True) == 3
    assert store.read().budget.games_reserved == 3
