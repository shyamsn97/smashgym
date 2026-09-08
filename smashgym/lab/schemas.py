"""Versioned data contracts for SmashLab runs."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field

SCHEMA_VERSION = 1


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class RunState(str, Enum):
    ACTIVE = "active"
    EXHAUSTED = "exhausted"
    SUBMITTED = "submitted"
    FAILED = "failed"


class RunConfig(BaseModel):
    run_id: str
    games_total: int = Field(100, ge=1)
    seed: int = 0
    stage: str = "FINAL_DESTINATION"
    stocks: int = Field(4, ge=1, le=4)
    frames: int = Field(1800, ge=60)
    concurrency: int = Field(4, ge=1, le=32)
    created_at: str = Field(default_factory=utc_now)
    schema_version: int = SCHEMA_VERSION


class Budget(BaseModel):
    games_total: int
    games_used: int = 0
    games_reserved: int = 0

    @property
    def games_remaining(self) -> int:
        return max(0, self.games_total - self.games_used - self.games_reserved)

    def response(self) -> dict[str, int]:
        return {
            "games_total": self.games_total,
            "games_used": self.games_used,
            "games_reserved": self.games_reserved,
            "games_remaining": self.games_remaining,
        }


class SourceSnapshot(BaseModel):
    digest: str
    path: str
    source_name: str
    created_at: str = Field(default_factory=utc_now)


class GameRecord(BaseModel):
    replay_id: str
    experiment_id: str
    seed: int
    candidate_port: int
    winner: str
    candidate_digest: str
    opponent_digest: str
    result_path: str
    artifact_path: str | None = None
    error: str | None = None
    charged: bool = True


class ExperimentRecord(BaseModel):
    experiment_id: str
    label: str | None = None
    bot: str
    opponent: str
    candidate: SourceSnapshot
    opponent_snapshot: SourceSnapshot
    games_requested: int
    created_at: str = Field(default_factory=utc_now)
    completed_at: str | None = None
    replay_ids: list[str] = Field(default_factory=list)
    infrastructure_failures: int = 0


class SubmissionReceipt(BaseModel):
    submission_id: str
    source_digest: str
    source_path: str
    submitted_at: str = Field(default_factory=utc_now)


class RunData(BaseModel):
    config: RunConfig
    state: RunState = RunState.ACTIVE
    budget: Budget
    next_event: int = 1
    next_experiment: int = 1
    next_replay: int = 1
    experiments: list[ExperimentRecord] = Field(default_factory=list)
    games: list[GameRecord] = Field(default_factory=list)
    snapshots: dict[str, SourceSnapshot] = Field(default_factory=dict)
    submission: SubmissionReceipt | None = None
    updated_at: str = Field(default_factory=utc_now)


class EvaluationResponse(BaseModel):
    experiment_id: str
    games_requested: int
    games_completed: int
    wins: int
    losses: int
    draws: int
    win_rate: float
    replay_ids: list[str]
    infrastructure_failures: int = 0
    budget: dict[str, int]
