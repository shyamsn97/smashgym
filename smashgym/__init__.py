"""SmashGym: Super Smash Bros. Melee as a Gymnasium environment.

Four modular packages:
- `smashgym.env`      — core `SmashEnv`, `SmashBotEnv`, and OpenEnv server/client
- `smashgym.wrappers` — composable gym wrappers (actions, frames, text, vectors, self-play)
- `smashgym.policy`   — agent / bot classes (`MeleeAgent`, `MeleeAgentV2`, semantic primitives)
- `smashgym.rl`       — RL training loops and Prime-RL environment adapters

Exports are lazy so a client-only install does not need libmelee or Dolphin.
"""

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from smashgym.env import BotEnvironment, MeleeEnvironment, SmashBotEnv, SmashEnv  # noqa: F401
    from smashgym.env.client import MeleeEnv, SmashGymClient  # noqa: F401
    from smashgym.env.models import (  # noqa: F401
        BotAction,
        BotObservation,
        BotState,
        MeleeAction,
        MeleeObservation,
        MeleeState,
    )
    from smashgym.policy import BotFrame, MeleeAgent, MeleeAgentV2, MoveSet  # noqa: F401
    from smashgym.wrappers import (  # noqa: F401
        RecordEpisode,
        RemoteSmashEnv,
        SelfPlayDecisionMatch,
        make_env,
    )

_EXPORTS = {
    "BotAction": "smashgym.env.models",
    "BotEnvironment": "smashgym.env.openenv",
    "BotFrame": "smashgym.policy",
    "BotObservation": "smashgym.env.models",
    "BotState": "smashgym.env.models",
    "MeleeAction": "smashgym.env.models",
    "MeleeAgent": "smashgym.policy",
    "MeleeAgentV2": "smashgym.policy",
    "MeleeEnv": "smashgym.env.client",
    "MeleeEnvironment": "smashgym.env.openenv",
    "MeleeObservation": "smashgym.env.models",
    "MeleeState": "smashgym.env.models",
    "MoveSet": "smashgym.policy",
    "RecordEpisode": "smashgym.wrappers",
    "RemoteSmashEnv": "smashgym.wrappers",
    "SelfPlayDecisionMatch": "smashgym.wrappers",
    "SmashBotEnv": "smashgym.env.bot_env",
    "SmashEnv": "smashgym.env.gym",
    "SmashGymClient": "smashgym.env.client",
    "make_env": "smashgym.wrappers",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(_EXPORTS[name]), name)


def __dir__():
    return __all__
