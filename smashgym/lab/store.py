"""Durable, dependency-free run state.

The v0 runner has one owner process. Mutations use an OS file lock, append an
audit event, and atomically replace the JSON state file.
"""

from __future__ import annotations

import json
import os
import threading
from contextlib import contextmanager
from typing import Callable, Iterator

from smashgym.lab.schemas import (
    Budget,
    ExperimentRecord,
    GameRecord,
    RunConfig,
    RunData,
    RunState,
    SourceSnapshot,
    SubmissionReceipt,
    utc_now,
)
from smashgym.lab.workspace import RunPaths

try:
    import fcntl
except ImportError:  # pragma: no cover - SmashLab workers target macOS/Linux
    fcntl = None


class RunStore:
    def __init__(self, paths: RunPaths):
        self.paths = paths
        self._thread_lock = threading.RLock()

    @classmethod
    def create(cls, paths: RunPaths, config: RunConfig) -> "RunStore":
        store = cls(paths)
        data = RunData(
            config=config,
            budget=Budget(games_total=config.games_total),
        )
        store._write_state(data)
        store._append_raw(data, "run_created", {"config": config.model_dump()})
        store._write_state(data)
        return store

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self.paths.root.mkdir(parents=True, exist_ok=True)
        with self._thread_lock, self.paths.lock.open("a+") as lock:
            if fcntl is not None:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def _read_state(self) -> RunData:
        if not self.paths.state.is_file():
            raise FileNotFoundError(f"no SmashLab run at {self.paths.root}")
        return RunData.model_validate_json(self.paths.state.read_text())

    def _write_state(self, data: RunData) -> None:
        data.updated_at = utc_now()
        temporary = self.paths.state.with_suffix(f".{os.getpid()}.tmp")
        with temporary.open("w") as file:
            file.write(data.model_dump_json(indent=2))
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, self.paths.state)

    def _append_raw(self, data: RunData, event: str, payload: dict) -> None:
        record = {
            "sequence": data.next_event,
            "timestamp": utc_now(),
            "event": event,
            "payload": payload,
        }
        with self.paths.events.open("a") as file:
            file.write(json.dumps(record, sort_keys=True) + "\n")
            file.flush()
            os.fsync(file.fileno())
        data.next_event += 1

    def mutate(
        self, event: str, payload: dict, update: Callable[[RunData], None]
    ) -> RunData:
        with self._locked():
            data = self._read_state()
            update(data)
            self._append_raw(data, event, payload)
            self._write_state(data)
            return data

    def read(self) -> RunData:
        with self._locked():
            return self._read_state()

    def append_event(self, event: str, payload: dict) -> RunData:
        return self.mutate(event, payload, lambda _: None)

    def add_snapshot(self, snapshot: SourceSnapshot) -> None:
        def update(data: RunData) -> None:
            data.snapshots.setdefault(snapshot.digest, snapshot)

        self.mutate(
            "source_snapshotted",
            {"digest": snapshot.digest, "source_name": snapshot.source_name},
            update,
        )

    def reserve(self, games: int) -> Budget:
        if games < 1:
            raise ValueError("games must be at least 1")

        def update(data: RunData) -> None:
            if data.state != RunState.ACTIVE:
                raise RuntimeError(f"run is {data.state.value}; evaluation is closed")
            if games > data.budget.games_remaining:
                raise ValueError(
                    f"requested {games} games with only "
                    f"{data.budget.games_remaining} remaining"
                )
            data.budget.games_reserved += games
            if data.budget.games_remaining == 0:
                data.state = RunState.EXHAUSTED

        return self.mutate("budget_reserved", {"games": games}, update).budget

    def settle(self, reserved: int, charged: int) -> Budget:
        if reserved < 0 or charged < 0 or charged > reserved:
            raise ValueError("invalid budget settlement")

        def update(data: RunData) -> None:
            if reserved > data.budget.games_reserved:
                raise RuntimeError("cannot settle more games than are reserved")
            data.budget.games_reserved -= reserved
            data.budget.games_used += charged
            if data.state != RunState.SUBMITTED:
                data.state = (
                    RunState.EXHAUSTED
                    if data.budget.games_remaining == 0
                    else RunState.ACTIVE
                )

        return self.mutate(
            "budget_settled",
            {"reserved": reserved, "charged": charged, "released": reserved - charged},
            update,
        ).budget

    def recover_reservations(self) -> Budget:
        """Charge orphaned reservations so a crash can never restore budget."""

        data = self.read()
        outstanding = data.budget.games_reserved
        if not outstanding:
            return data.budget
        return self.settle(outstanding, outstanding)

    def allocate_experiment(
        self,
        bot: str,
        opponent: str,
        games: int,
        candidate: SourceSnapshot,
        opponent_snapshot: SourceSnapshot,
        label: str | None,
    ) -> ExperimentRecord:
        holder: list[ExperimentRecord] = []

        def update(data: RunData) -> None:
            if data.state != RunState.ACTIVE:
                raise RuntimeError(f"run is {data.state.value}; evaluation is closed")
            if games < 1 or games > data.budget.games_remaining:
                raise ValueError(
                    f"requested {games} games with "
                    f"{data.budget.games_remaining} remaining"
                )
            experiment = ExperimentRecord(
                experiment_id=f"exp_{data.next_experiment:04d}",
                label=label,
                bot=bot,
                opponent=opponent,
                candidate=candidate,
                opponent_snapshot=opponent_snapshot,
                games_requested=games,
            )
            data.next_experiment += 1
            data.experiments.append(experiment)
            data.snapshots.setdefault(candidate.digest, candidate)
            data.snapshots.setdefault(opponent_snapshot.digest, opponent_snapshot)
            data.budget.games_reserved += games
            if data.budget.games_remaining == 0:
                data.state = RunState.EXHAUSTED
            holder.append(experiment)

        self.mutate(
            "experiment_started",
            {
                "bot": bot,
                "opponent": opponent,
                "games": games,
                "candidate_digest": candidate.digest,
                "opponent_digest": opponent_snapshot.digest,
            },
            update,
        )
        return holder[0]

    def finish_experiment(
        self,
        experiment_id: str,
        games: list[GameRecord],
        infrastructure_failures: int,
    ) -> RunData:
        def update(data: RunData) -> None:
            experiment = next(
                (
                    item
                    for item in data.experiments
                    if item.experiment_id == experiment_id
                ),
                None,
            )
            if experiment is None:
                raise KeyError(experiment_id)
            if experiment.completed_at is not None:
                raise RuntimeError(f"experiment {experiment_id} is already complete")
            reserved = experiment.games_requested
            if reserved > data.budget.games_reserved:
                raise RuntimeError("experiment reservation is missing")
            charged = len(games)
            if charged + infrastructure_failures != reserved:
                raise ValueError("game outcomes do not match the reservation")
            data.games.extend(games)
            experiment.replay_ids = [game.replay_id for game in games]
            experiment.infrastructure_failures = infrastructure_failures
            experiment.completed_at = utc_now()
            data.budget.games_reserved -= reserved
            data.budget.games_used += charged
            data.state = (
                RunState.EXHAUSTED
                if data.budget.games_remaining == 0
                else RunState.ACTIVE
            )

        return self.mutate(
            "experiment_finished",
            {
                "experiment_id": experiment_id,
                "charged": len(games),
                "infrastructure_failures": infrastructure_failures,
            },
            update,
        )

    def allocate_replay_id(self) -> str:
        holder: list[str] = []

        def update(data: RunData) -> None:
            holder.append(f"replay_{data.next_replay:04d}")
            data.next_replay += 1

        self.mutate("replay_allocated", {}, update)
        return holder[0]

    def submit(self, receipt: SubmissionReceipt) -> SubmissionReceipt:
        def update(data: RunData) -> None:
            if data.submission:
                if data.submission.source_digest != receipt.source_digest:
                    raise RuntimeError("a different bot has already been submitted")
                return
            if data.budget.games_reserved:
                raise RuntimeError("cannot submit while an evaluation is running")
            if data.state not in (RunState.ACTIVE, RunState.EXHAUSTED):
                raise RuntimeError(f"run is {data.state.value}; cannot submit")
            data.submission = receipt
            data.state = RunState.SUBMITTED

        data = self.mutate(
            "submission_frozen",
            {"source_digest": receipt.source_digest},
            update,
        )
        return data.submission or receipt
