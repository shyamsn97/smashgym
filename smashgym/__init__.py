"""SmashGym: Super Smash Bros. Melee as a Gymnasium environment.

`SmashEnv` is the env. OpenEnv (`MeleeEnvironment` / remote `MeleeEnv`) is the
wrapper that serves it over a WebSocket. Exports are lazy so a client-only
install does not need libmelee or Dolphin.
"""

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from smashgym.client import MeleeEnv, SmashGymClient  # noqa: F401
    from smashgym.env import MeleeEnvironment, SmashEnv  # noqa: F401
    from smashgym.models import (  # noqa: F401
        MeleeAction,
        MeleeObservation,
        MeleeState,
    )

_EXPORTS = {
    "MeleeAction": "smashgym.models",
    "MeleeObservation": "smashgym.models",
    "MeleeState": "smashgym.models",
    "MeleeEnv": "smashgym.client",
    "SmashGymClient": "smashgym.client",
    "MeleeEnvironment": "smashgym.env",
    "SmashEnv": "smashgym.env",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(_EXPORTS[name]), name)


def __dir__():
    return __all__
