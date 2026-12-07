"""The Melee environment, lazily imported for client-only installations."""

import importlib

_EXPORTS = {
    "BUTTONS": "smashgym.env.reward",
    "OTHER": "smashgym.env.engine",
    "POLICY": "smashgym.env.reward",
    "BotEnvironment": "smashgym.env.openenv",
    "DolphinRunner": "smashgym.env.engine",
    "Episode": "smashgym.env.engine",
    "Frame": "smashgym.env.engine",
    "FrameDelta": "smashgym.env.engine",
    "IdleAgent": "smashgym.env.opponent",
    "MeleeEnvironment": "smashgym.env.openenv",
    "Opponent": "smashgym.env.opponent",
    "SmashBotEnv": "smashgym.env.bot_env",
    "SmashEnv": "smashgym.env.gym",
    "coerce_action": "smashgym.env.reward",
    "config_from_env": "smashgym.env.reward",
    "evaluate_bot": "smashgym.env.bot_env",
    "extract_bot_source": "smashgym.env.bot_env",
    "match_quality": "smashgym.env.bot_env",
    "play_match": "smashgym.env.engine",
    "shaped_reward": "smashgym.env.reward",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(_EXPORTS[name]), name)


def __dir__():
    return __all__
