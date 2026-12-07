"""Action-space wrappers for controller-level policies (VLMs, d1, and neural nets)."""

from __future__ import annotations

from typing import Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from smashgym.env.models import MeleeAction

STICK = {
    "neutral": (0.5, 0.5),
    "left": (0.0, 0.5),
    "right": (1.0, 0.5),
    "up": (0.5, 1.0),
    "down": (0.5, 0.0),
    "up_left": (0.0, 1.0),
    "up_right": (1.0, 1.0),
    "down_left": (0.0, 0.0),
    "down_right": (1.0, 0.0),
}
C_STICK = {name: STICK[name] for name in ("neutral", "left", "right", "up", "down")}
BUTTONS = ("none", "A", "B", "X", "Z", "L")
TAPPED = {"A", "B", "X", "Z"}

STICK_NAMES = tuple(STICK)
C_STICK_NAMES = tuple(C_STICK)
BUTTON_NAMES = BUTTONS

STICK_DESCRIPTIONS = {
    "neutral": "Center stick (stand still / neutral attack)",
    "left": "Hold left (move or aim left)",
    "right": "Hold right (move or aim right)",
    "up": "Hold up (aim up / up-attack / up-B recovery)",
    "down": "Hold down (crouch / fast-fall / down-attack)",
    "up_left": "Hold up-left (jump or recover up-left)",
    "up_right": "Hold up-right (jump or recover up-right)",
    "down_left": "Hold down-left (move or DI down-left)",
    "down_right": "Hold down-right (move or DI down-right)",
}
C_STICK_DESCRIPTIONS = {
    "neutral": "No smash attack",
    "left": "Left smash attack (or left aerial)",
    "right": "Right smash attack (or right aerial)",
    "up": "Up smash attack (or up aerial)",
    "down": "Down smash attack (or down aerial)",
}
BUTTON_DESCRIPTIONS = {
    "none": "No button",
    "A": "Attack (jab, tilt, or aerial with main stick)",
    "B": "Special move (up+B recovers back to stage)",
    "X": "Jump",
    "Z": "Grab",
    "L": "Shield",
}

CONTROL_CHOICES = {
    "stick": STICK_DESCRIPTIONS,
    "c_stick": C_STICK_DESCRIPTIONS,
    "button": BUTTON_DESCRIPTIONS,
}


class ControllerActions(gym.Wrapper):
    """Actions are `{"stick", "c_stick", "button"}`, held for `hold` frames.

    Pressing the same tapped button (A/B/X/Z) twice in a row inserts one
    released frame first, so the second press registers as a new press.
    """

    SCHEMA = {
        "type": "object",
        "properties": {
            "stick": {"type": "string", "enum": list(STICK)},
            "c_stick": {"type": "string", "enum": list(C_STICK)},
            "button": {"type": "string", "enum": list(BUTTONS)},
        },
        "required": ["stick", "c_stick", "button"],
        "additionalProperties": False,
    }

    def __init__(self, env: gym.Env, hold: int = 6):
        super().__init__(env)
        self.hold = hold
        self.action_space = spaces.Dict(
            {
                "stick": spaces.Text(16),
                "c_stick": spaces.Text(16),
                "button": spaces.Text(8),
            }
        )
        self._previous = "none"

    @property
    def action_choices(self) -> dict[str, dict[str, str]]:
        return {k: dict(v) for k, v in CONTROL_CHOICES.items()}

    def action_description(self) -> str:
        lines = [
            f"Choose GameCube controller inputs to hold for the next {self.hold} frames:",
            "- stick: " + ", ".join(STICK_NAMES) + " (moves fighter & aims attacks)",
            "- c_stick: " + ", ".join(C_STICK_NAMES) + " (instant smash attack or aerial)",
            "- button: "
            + ", ".join(f"{k} ({v})" for k, v in BUTTON_DESCRIPTIONS.items()),
        ]
        return "\n".join(lines)

    def reset(self, **kwargs):
        self._previous = "none"
        return self.env.reset(**kwargs)

    def _melee_action(self, action: dict[str, str], buttons: list[str], frames: int):
        main_x, main_y = STICK[action["stick"]]
        c_x, c_y = C_STICK[action["c_stick"]]
        return MeleeAction(
            main_x=main_x,
            main_y=main_y,
            c_x=c_x,
            c_y=c_y,
            buttons=buttons,
            hold_frames=frames,
        )

    def step(self, action: dict[str, str]):
        button = action["button"]
        buttons = [] if button == "none" else [button]
        reward = 0.0
        hold = self.hold
        if button in TAPPED and button == self._previous and hold > 1:
            obs, reward, terminated, truncated, info = self.env.step(
                self._melee_action(action, [], 1)
            )
            hold -= 1
            if terminated or truncated:
                return obs, reward, terminated, truncated, info
        self._previous = button
        obs, more, terminated, truncated, info = self.env.step(
            self._melee_action(action, buttons, hold)
        )
        return obs, reward + more, terminated, truncated, info


class MultiDiscreteActions(gym.ActionWrapper):
    """`MultiDiscrete([9, 5, 6])` action space for RL / neural-network policies.

    Wraps `ControllerActions` so integer triples `[stick_idx, c_stick_idx, button_idx]`
    get the exact same frame-hold and tapped-button release behavior.
    """

    def __init__(self, env: gym.Env, hold: int = 6):
        if not isinstance(env, ControllerActions):
            env = ControllerActions(env, hold=hold)
        super().__init__(env)
        self.action_space = spaces.MultiDiscrete(
            [len(STICK_NAMES), len(C_STICK_NAMES), len(BUTTON_NAMES)]
        )

    @staticmethod
    def decode(action: Sequence[int]) -> dict[str, str]:
        stick_idx, c_idx, button_idx = (int(action[0]), int(action[1]), int(action[2]))
        return {
            "stick": STICK_NAMES[stick_idx],
            "c_stick": C_STICK_NAMES[c_idx],
            "button": BUTTON_NAMES[button_idx],
        }

    @staticmethod
    def encode(controls: dict[str, str]) -> np.ndarray:
        return np.array(
            [
                STICK_NAMES.index(controls["stick"]),
                C_STICK_NAMES.index(controls["c_stick"]),
                BUTTON_NAMES.index(controls["button"]),
            ],
            dtype=np.int64,
        )

    def action(self, action: Sequence[int]) -> dict[str, str]:
        return self.decode(action)
