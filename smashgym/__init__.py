"""SmashGym: Super Smash Bros. Melee as a Gymnasium environment.

`SmashEnv` is the env. MAP-Elites lives in `smashgym.map_elites`. Exports are
lazy so a client-only install does not need libmelee or Dolphin.
"""

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from smashgym.map_elites import Archive, Elite, run_map_elites  # noqa: F401
    from smashgym.env import MeleeEnvironment, SmashEnv  # noqa: F401
    from smashgym.env.client import MeleeEnv, SmashGymClient  # noqa: F401
    from smashgym.env.models import (  # noqa: F401
        MeleeAction,
        MeleeObservation,
        MeleeState,
    )

_EXPORTS = {
    "MeleeAction": "smashgym.env.models",
    "MeleeObservation": "smashgym.env.models",
    "MeleeState": "smashgym.env.models",
    "MeleeEnv": "smashgym.env.client",
    "SmashGymClient": "smashgym.env.client",
    "MeleeEnvironment": "smashgym.env",
    "SmashEnv": "smashgym.env",
    "Archive": "smashgym.map_elites",
    "Elite": "smashgym.map_elites",
    "run_map_elites": "smashgym.map_elites",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(_EXPORTS[name]), name)


def __dir__():
    return __all__
