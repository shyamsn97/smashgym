"""Reward, action coercion, and container config for `SmashEnv`."""

import os
from typing import Any

import numpy as np

from smashgym.env.engine import OTHER, FrameDelta
from smashgym.env.models import MeleeAction

POLICY = 1
"""The policy always plays player one. Player two is the environment's opponent."""

WIN_REWARD = 1.0
DAMAGE_SCALE = 100.0
BUTTONS = ("A", "B", "X", "Y", "Z", "L", "R")


def shaped_reward(delta: FrameDelta, player: int = POLICY) -> float:
    """Percent traded, plus a full point per stock.

    Scaled so a stock is worth a point and chip damage is worth hundredths, which
    keeps the dense term from drowning out the thing that actually wins matches.
    """
    return (
        (delta.dealt(player) - delta.taken(player)) / DAMAGE_SCALE
        + delta.stocks_lost[OTHER[player]]
        - delta.stocks_lost[player]
    )


def config_from_env() -> dict:
    """Environment settings for a container, from SMASHGYM_* variables."""
    return {
        "character": os.getenv("SMASHGYM_CHARACTER", "FOX"),
        "opponent": os.getenv("SMASHGYM_OPPONENT", "cpu9"),
        "opponent_character": os.getenv("SMASHGYM_OPPONENT_CHARACTER", "FOX"),
        "stage": os.getenv("SMASHGYM_STAGE", "FINAL_DESTINATION"),
        "stocks": int(os.getenv("SMASHGYM_STOCKS", "4")),
        "max_frames": int(os.getenv("SMASHGYM_MAX_FRAMES", "3600")),
        "save": os.getenv("SMASHGYM_SAVE", "").lower() in ("1", "true", "yes"),
    }


def coerce_action(action: MeleeAction | dict[str, Any]) -> MeleeAction:
    """Accept a `MeleeAction` or a gym `action_space` sample."""
    if isinstance(action, MeleeAction):
        return action
    data = dict(action)
    buttons = data.get("buttons", [])
    if hasattr(buttons, "tolist"):
        buttons = buttons.tolist()
    if buttons and all(
        isinstance(button, (int, float, bool, np.integer, np.floating))
        for button in buttons
    ):
        data["buttons"] = [BUTTONS[index] for index, on in enumerate(buttons) if on]
    if "hold_frames" in data:
        data["hold_frames"] = int(data["hold_frames"])
    for key in ("main_x", "main_y", "c_x", "c_y", "shoulder"):
        if key in data:
            data[key] = float(data[key])
    if data.get("p2_action") is not None:
        data["p2_action"] = coerce_action(data["p2_action"])
    return MeleeAction(**data)
