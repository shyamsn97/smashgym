"""Primitive SmashLab operations, independent of any agent transport."""

from __future__ import annotations

import ast
import multiprocessing
import queue as queue_module
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from smashgym.env.models import MatchResult, dump_obj
from smashgym.lab.evaluator import InfrastructureError, MatchBackend
from smashgym.lab.schemas import (
    EvaluationResponse,
    GameRecord,
    RunState,
    SubmissionReceipt,
)
from smashgym.lab.store import RunStore
from smashgym.lab.workspace import (
    RunPaths,
    freeze_submission,
    seed_source,
    snapshot_source,
    snapshot_text,
)


def _validation_worker(source: str, queue) -> None:
    try:
        from smashgym.env.agent import validate_agent

        queue.put(validate_agent(source))
    except ImportError:
        queue.put(None)
    except Exception as error:
        queue.put(f"validation failed: {type(error).__name__}: {error}")


def validate_source(source: str, timeout: float = 5.0) -> None:
    tree = ast.parse(source, "<candidate>", "exec")
    has_agent = any(
        isinstance(node, ast.ClassDef)
        and any(
            (isinstance(base, ast.Name) and base.id == "MeleeAgent")
            or (isinstance(base, ast.Attribute) and base.attr == "MeleeAgent")
            for base in node.bases
        )
        for node in tree.body
    )
    if not has_agent:
        raise ValueError("candidate must define a MeleeAgent subclass")
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    process = context.Process(target=_validation_worker, args=(source, queue))
    process.start()
    process.join(timeout)
    if process.is_alive():
        process.kill()
        process.join()
        raise ValueError("candidate validation timed out")
    try:
        reason = queue.get(timeout=1.0)
    except queue_module.Empty:
        reason = (
            f"validation worker exited without a result (exit code {process.exitcode})"
        )
    if reason:
        raise ValueError(reason)


class LabService:
    def __init__(self, paths: RunPaths, store: RunStore, backend: MatchBackend):
        self.paths = paths
        self.store = store
        self.backend = backend
        self._validated: set[str] = set()

    def _log_call(self, tool: str, arguments: dict[str, Any]) -> None:
        self.store.append_event("tool_called", {"tool": tool, "arguments": arguments})

    def _validate(self, source: str, digest: str) -> None:
        if digest in self._validated:
            return
        validate_source(source)
        self._validated.add(digest)

    def get_budget(self) -> dict[str, Any]:
        self._log_call("get_budget", {})
        data = self.store.read()
        return {**data.budget.response(), "run_state": data.state.value}

    def _resolve_opponent(
        self, opponent: str, candidate_source: str, candidate_snapshot
    ):
        if opponent == "self":
            return candidate_source, candidate_snapshot
        if opponent == "seed":
            source = seed_source()
            return source, snapshot_text(self.paths, source, "seed")
        if opponent.startswith("path:"):
            path = opponent.removeprefix("path:")
            return snapshot_source(self.paths, path, source_name=opponent)
        raise ValueError("opponent must be 'seed', 'self', or 'path:<file>'")

    @staticmethod
    def _normalized_winner(result: MatchResult, candidate_port: int) -> str:
        if result.error:
            return "loss"
        if result.winner not in (1, 2):
            return "draw"
        return "win" if result.winner == candidate_port else "loss"

    def evaluate(
        self,
        bot: str = "bot.py",
        opponent: str = "seed",
        games: int = 1,
        label: str | None = None,
    ) -> dict[str, Any]:
        self._log_call(
            "evaluate",
            {"bot": bot, "opponent": opponent, "games": games, "label": label},
        )
        state = self.store.read().state
        if state != RunState.ACTIVE:
            raise RuntimeError(f"run is {state.value}; evaluation is closed")
        candidate_source, candidate_snapshot = snapshot_source(self.paths, bot)
        self._validate(candidate_source, candidate_snapshot.digest)
        opponent_source, opponent_snapshot = self._resolve_opponent(
            opponent, candidate_source, candidate_snapshot
        )
        self._validate(opponent_source, opponent_snapshot.digest)

        experiment = self.store.allocate_experiment(
            bot,
            opponent,
            games,
            candidate_snapshot,
            opponent_snapshot,
            label,
        )
        config = self.store.read().config
        experiment_number = int(experiment.experiment_id.rsplit("_", 1)[1])

        specs = []
        for index in range(games):
            replay_id = self.store.allocate_replay_id()
            candidate_port = 1 if index % 2 == 0 else 2
            seed = config.seed + experiment_number * 10_000 + index
            specs.append((index, replay_id, candidate_port, seed))

        def record_result(replay_id, candidate_port, seed, result):
            destination = self.paths.replays / replay_id
            try:
                self.backend.collect_artifacts(result, destination)
            except Exception:
                destination.mkdir(parents=True, exist_ok=True)
                (destination / "result.json").write_text(
                    result.model_dump_json(indent=2)
                )
            return GameRecord(
                replay_id=replay_id,
                experiment_id=experiment.experiment_id,
                seed=seed,
                candidate_port=candidate_port,
                winner=self._normalized_winner(result, candidate_port),
                candidate_digest=candidate_snapshot.digest,
                opponent_digest=opponent_snapshot.digest,
                result_path=str(
                    (destination / "result.json").relative_to(self.paths.root)
                ),
                artifact_path=str(destination.relative_to(self.paths.root)),
                error=result.error,
            )

        def run_one(spec):
            _, replay_id, candidate_port, seed = spec
            if candidate_port == 1:
                agent1, agent2 = candidate_source, opponent_source
            else:
                agent1, agent2 = opponent_source, candidate_source
            result = self.backend.run_game(agent1, agent2, seed, config)
            return record_result(replay_id, candidate_port, seed, result)

        records: list[GameRecord] = []
        failures = 0
        with ThreadPoolExecutor(max_workers=min(games, config.concurrency)) as pool:
            futures = {pool.submit(run_one, spec): spec for spec in specs}
            for future in as_completed(futures):
                spec = futures[future]
                try:
                    records.append(future.result())
                except InfrastructureError:
                    failures += 1
                except Exception as error:
                    _, replay_id, candidate_port, seed = spec
                    result = MatchResult(
                        error=f"result processing failed: {type(error).__name__}: {error}"
                    )
                    records.append(
                        record_result(replay_id, candidate_port, seed, result)
                    )

        records.sort(key=lambda game: game.seed)
        data = self.store.finish_experiment(
            experiment.experiment_id, records, infrastructure_failures=failures
        )
        wins = sum(game.winner == "win" for game in records)
        losses = sum(game.winner == "loss" for game in records)
        draws = sum(game.winner == "draw" for game in records)
        completed = len(records)
        response = EvaluationResponse(
            experiment_id=experiment.experiment_id,
            games_requested=games,
            games_completed=completed,
            wins=wins,
            losses=losses,
            draws=draws,
            win_rate=wins / completed if completed else 0.0,
            replay_ids=[game.replay_id for game in records],
            infrastructure_failures=failures,
            budget=data.budget.response(),
        )
        return response.model_dump()

    def _game_and_result(self, replay_id: str) -> tuple[GameRecord, MatchResult]:
        data = self.store.read()
        game = next((item for item in data.games if item.replay_id == replay_id), None)
        if game is None:
            raise KeyError(f"unknown replay id: {replay_id}")
        result = MatchResult.model_validate_json(
            (self.paths.root / game.result_path).read_text()
        )
        return game, result

    def inspect_replay(
        self,
        replay_id: str,
        detail: str = "summary",
        event_type: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        self._log_call(
            "inspect_replay",
            {
                "replay_id": replay_id,
                "detail": detail,
                "event_type": event_type,
                "limit": limit,
            },
        )
        game, result = self._game_and_result(replay_id)
        if detail not in ("summary", "events"):
            raise ValueError("v0 detail must be 'summary' or 'events'")
        candidate = result.p1 if game.candidate_port == 1 else result.p2
        opponent = result.p2 if game.candidate_port == 1 else result.p1
        response: dict[str, Any] = {
            "replay_id": replay_id,
            "outcome": game.winner,
            "frames": result.frames_played,
            "duration_seconds": result.duration_seconds,
            "candidate": dump_obj(candidate),
            "opponent": dump_obj(opponent),
            "error": result.error,
        }
        if detail == "events":
            events = [dump_obj(event) for event in result.events]
            if event_type:
                events = [event for event in events if event["type"] == event_type]
            response["events"] = events[: max(0, min(limit, 200))]
            response["events_total"] = len(events)
        return response

    def get_statistics(self, replay_ids: list[str]) -> dict[str, Any]:
        self._log_call("get_statistics", {"replay_ids": replay_ids})
        if not replay_ids:
            raise ValueError("provide at least one replay id")
        games = [self._game_and_result(replay_id) for replay_id in replay_ids]
        wins = sum(game.winner == "win" for game, _ in games)
        losses = sum(game.winner == "loss" for game, _ in games)
        draws = sum(game.winner == "draw" for game, _ in games)
        candidate_stats = [
            result.p1 if game.candidate_port == 1 else result.p2
            for game, result in games
        ]
        count = len(games)
        return {
            "games": count,
            "wins": wins,
            "losses": losses,
            "draws": draws,
            "win_rate": wins / count,
            "damage_dealt_avg": sum(s.damage_dealt for s in candidate_stats) / count,
            "damage_taken_avg": sum(s.damage_taken for s in candidate_stats) / count,
            "stocks_remaining_avg": sum(s.stocks_remaining for s in candidate_stats)
            / count,
            "kills": sum(s.kills for s in candidate_stats),
            "deaths": sum(s.deaths for s in candidate_stats),
            "act_errors": sum(s.act_errors for s in candidate_stats),
            "crashes": sum(bool(result.error) for _, result in games),
            "duration_seconds_avg": sum(result.duration_seconds for _, result in games)
            / count,
        }

    def submit(self, bot: str = "bot.py") -> dict[str, Any]:
        self._log_call("submit", {"bot": bot})
        current = self.store.read()
        if current.submission:
            return current.submission.model_dump()
        source, snapshot = snapshot_source(self.paths, bot)
        self._validate(source, snapshot.digest)
        self.store.add_snapshot(snapshot)
        frozen = freeze_submission(self.paths, snapshot)
        receipt = SubmissionReceipt(
            submission_id=f"sub_{uuid.uuid4().hex[:8]}",
            source_digest=snapshot.digest,
            source_path=str(frozen.relative_to(self.paths.root)),
        )
        return self.store.submit(receipt).model_dump()

    def status(self) -> dict[str, Any]:
        data = self.store.read()
        return {
            "run_id": data.config.run_id,
            "run_state": data.state.value,
            "budget": data.budget.response(),
            "experiments": len(data.experiments),
            "games": len(data.games),
            "submission": data.submission.model_dump() if data.submission else None,
        }

    @property
    def submitted(self) -> bool:
        return self.store.read().state == RunState.SUBMITTED
