"""Public, client-safe types for semantic Melee agents."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal


class Direction(str, Enum):
    """Directions accepted by semantic primitives."""

    TOWARD = "toward"
    AWAY = "away"
    CENTER = "center"
    LEFT = "left"
    RIGHT = "right"
    UP = "up"
    DOWN = "down"
    NEUTRAL = "neutral"


@dataclass(frozen=True)
class ControlFrame:
    """One complete controller state, internal to primitive execution."""

    main: tuple[float, float] = (0.5, 0.5)
    c_stick: tuple[float, float] = (0.5, 0.5)
    buttons: frozenset[str] = frozenset()
    left_shoulder: float = 0.0
    right_shoulder: float = 0.0


@dataclass(frozen=True)
class PrimitiveRequest:
    """A side-effect-free request constructed by ``MoveSet``."""

    name: str
    parameters: dict[str, Any] = field(default_factory=dict)


PrimitiveStatus = Literal[
    "requested",
    "running",
    "succeeded",
    "failed",
    "preempted",
    "timed_out",
]


@dataclass(frozen=True)
class PrimitiveResult:
    """Most recent externally visible primitive lifecycle result."""

    name: str
    status: PrimitiveStatus
    phase: str
    observed_action: str
    reason: str = ""


@dataclass(frozen=True)
class Affordance:
    """A bounded estimate of whether a primitive is useful from one frame."""

    legal_now: bool
    startup_frames: int
    target_in_range_now: bool
    target_in_predicted_range: bool
    target_vulnerable_on_active_frame: bool
    frame_advantage: int
    range_gap: float
    edge_risk: bool
    prediction_horizon: int
    confidence: float
    reasons: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        """Treat direct truth checks as legality checks."""
        return self.legal_now

    @property
    def in_range_now(self) -> bool:
        """Compatibility alias for target_in_range_now."""
        return self.target_in_range_now

    @property
    def in_range_soon(self) -> bool:
        """Compatibility alias for target_in_predicted_range."""
        return self.target_in_predicted_range

    @property
    def vulnerability_frames(self) -> int:
        """Compatibility alias for the estimated actionable-frame advantage."""
        return self.frame_advantage
