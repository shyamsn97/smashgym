"""Agent & bot policy interfaces, semantic observations, and gameplay primitives."""

import hashlib
from pathlib import Path

from smashgym.policy.base import (
    Controller,
    MeleeAgent,
    load_agent_module,
    validate_agent,
)
from smashgym.policy.bot import MeleeAgentV2, SemanticAgentRuntime
from smashgym.policy.frame import (
    BotFrame,
    HistoryView,
    RecoveryResources,
    RelativeView,
    SemanticPlayer,
    StageView,
)
from smashgym.policy.moves import MoveSet, PrimitiveSpec, SPECS
from smashgym.policy.types import (
    Affordance,
    ControlFrame,
    Direction,
    PrimitiveRequest,
    PrimitiveResult,
)

BOTKIT_API = "semantic-v1"
BOTKIT_VERSION = "2"


def botkit_digest() -> str:
    """Hash the installed semantic runtime source for reproducibility."""
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


__all__ = [
    "Affordance",
    "BOTKIT_API",
    "BOTKIT_VERSION",
    "BotFrame",
    "ControlFrame",
    "Controller",
    "Direction",
    "HistoryView",
    "MeleeAgent",
    "MeleeAgentV2",
    "MoveSet",
    "PrimitiveRequest",
    "PrimitiveResult",
    "PrimitiveSpec",
    "RecoveryResources",
    "RelativeView",
    "SPECS",
    "SemanticAgentRuntime",
    "SemanticPlayer",
    "StageView",
    "botkit_digest",
    "load_agent_module",
    "validate_agent",
]
