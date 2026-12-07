"""Modular Gymnasium wrappers for SmashGym policies (VLMs, d1, and neural nets).

Stack any pieces you need, or use `make_env`:

    from smashgym.wrappers import RemoteSmashEnv, make_env

    # Vision / decision model (JPEG frames + text + named controller dict):
    env = make_env(RemoteSmashEnv(url), observe=("full", "text"), actions="controller")

    # Neural network / RL (RGB tensor + normalized vector + MultiDiscrete([9, 5, 6])):
    env = make_env(RemoteSmashEnv(url), observe=("full_rgb", "vector"), actions="multidiscrete")
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Sequence

import gymnasium as gym

from smashgym.wrappers.actions import (
    BUTTON_DESCRIPTIONS,
    BUTTON_NAMES,
    BUTTONS,
    C_STICK,
    C_STICK_DESCRIPTIONS,
    C_STICK_NAMES,
    CONTROL_CHOICES,
    STICK,
    STICK_DESCRIPTIONS,
    STICK_NAMES,
    TAPPED,
    ControllerActions,
    MultiDiscreteActions,
)
from smashgym.wrappers.observations import (
    FINAL_DESTINATION_EDGE,
    OBSERVATION_MODES,
    SIMPLE_SIZE,
    VECTOR_DIM,
    FullFrames,
    History,
    SimpleFrames,
    TextState,
    VectorState,
    render_state,
    state_vector,
)
from smashgym.wrappers.decision import (
    COMPACT_CONTROLS,
    DISCRETE_CONTROLS,
    as_decision_env,
    tile_frames,
)
from smashgym.wrappers.recording import RecordEpisode, player_row, read_jsonl
from smashgym.wrappers.remote import RemoteSmashEnv
from smashgym.wrappers.selfplay import SelfPlayDecisionMatch

ACTION_MODES = ("controller", "multidiscrete")


def make_env(
    env: gym.Env,
    *,
    observe: Sequence[str] = ("simple",),
    actions: Literal["controller", "multidiscrete"] = "controller",
    hold: int = 6,
    frames: int = 4,
    record_dir: str | Path | None = None,
    flatten_vector: bool = False,
) -> gym.Env:
    """Compose a SmashGym env with action, history, observation, and recording wrappers."""
    modes = tuple(observe)
    unknown = set(modes) - set(OBSERVATION_MODES)
    if unknown:
        raise ValueError(
            f"unknown observation modes {sorted(unknown)}; use {sorted(OBSERVATION_MODES)}"
        )
    has_simple = bool({"simple", "simple_rgb"} & set(modes))
    has_full = bool({"full", "full_rgb"} & set(modes))
    if has_simple and has_full:
        raise ValueError("pick one picture source: simple/simple_rgb or full/full_rgb")
    if actions not in ACTION_MODES:
        raise ValueError(f"unknown actions mode {actions!r}; use {ACTION_MODES}")

    env = ControllerActions(env, hold=hold)
    if actions == "multidiscrete":
        env = MultiDiscreteActions(env, hold=hold)
    env = History(env, frames=frames)
    for mode in modes:
        if mode == "vector":
            env = VectorState(env, flatten=flatten_vector)
        else:
            env = OBSERVATION_MODES[mode](env)
    if record_dir is not None:
        env = RecordEpisode(env, record_dir)
    return env


TASK_DESCRIPTION = (
    "You are playing Super Smash Bros. Melee on Final Destination. "
    "Flying too far off the sides, top, or bottom of the stage loses a stock. "
    "Knock the opponent off the stage to take their stock without losing yours."
)


def describe_env(env: gym.Env) -> dict:
    """Walk the wrapper stack and return descriptions of the task, observations, and actions.

    Multimodal policies (d1, SGLang, VLMs) can pull their prompt and choice criteria
    straight from the environment instead of hardcoding what frames or controls look like.
    """
    obs_parts: list[str] = []
    action_text = ""
    choices: dict[str, dict[str, str]] = {}
    hold = 1
    current = env
    while current is not None:
        if hasattr(current, "observation_description"):
            obs_parts.append(current.observation_description())
        if hasattr(current, "action_description") and not action_text:
            action_text = current.action_description()
        if hasattr(current, "action_choices") and not choices:
            choices = current.action_choices
        if hasattr(current, "hold") and hold == 1:
            hold = int(current.hold)
        current = getattr(current, "env", None)

    # Outer wrappers were visited first; reverse so History precedes frame/text wrappers.
    obs_text = "\n".join(reversed(obs_parts))
    sections = [TASK_DESCRIPTION]
    if obs_text:
        sections.append(obs_text)
    if action_text:
        sections.append(action_text)
    return {
        "task": TASK_DESCRIPTION,
        "observation": obs_text,
        "actions": action_text,
        "choices": choices,
        "hold": hold,
        "prompt": "\n\n".join(sections),
    }


__all__ = [
    "ACTION_MODES",
    "BUTTON_DESCRIPTIONS",
    "BUTTON_NAMES",
    "BUTTONS",
    "C_STICK",
    "C_STICK_DESCRIPTIONS",
    "C_STICK_NAMES",
    "COMPACT_CONTROLS",
    "CONTROL_CHOICES",
    "ControllerActions",
    "DISCRETE_CONTROLS",
    "FINAL_DESTINATION_EDGE",
    "FullFrames",
    "History",
    "MultiDiscreteActions",
    "OBSERVATION_MODES",
    "RecordEpisode",
    "RemoteSmashEnv",
    "SelfPlayDecisionMatch",
    "SIMPLE_SIZE",
    "STICK",
    "STICK_DESCRIPTIONS",
    "STICK_NAMES",
    "SimpleFrames",
    "TAPPED",
    "TASK_DESCRIPTION",
    "TextState",
    "VECTOR_DIM",
    "VectorState",
    "as_decision_env",
    "describe_env",
    "make_env",
    "player_row",
    "read_jsonl",
    "render_state",
    "state_vector",
    "tile_frames",
]
