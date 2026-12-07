"""`decisiongym` integration: wrap any SmashGym env as a `DecisionWrapper`.

Lets `decisiongym.TransformersDecisionPolicy` (LiquidAI/d1-2B, Qwen-VL, ...),
`RemoteDecisionPolicy`, `rollout_group`, and GRPO/RLOO/SFT trainers run
directly on SmashGym with zero glue code.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import gymnasium as gym
import numpy as np

from smashgym.wrappers.observations import OBSERVATION_MODES

# Compact discrete controller menu: each entry is (description, controller_dict).
# Maps cleanly onto DecisionWrapper's Discrete(K) action space while still being
# raw controller inputs (stick + C-stick + button) held for `hold` frames.
DISCRETE_CONTROLS: tuple[tuple[str, dict[str, str]], ...] = (
    ("Wait / neutral stick", {"stick": "neutral", "c_stick": "neutral", "button": "none"}),
    ("Move left", {"stick": "left", "c_stick": "neutral", "button": "none"}),
    ("Move right", {"stick": "right", "c_stick": "neutral", "button": "none"}),
    ("Jump straight up", {"stick": "neutral", "c_stick": "neutral", "button": "X"}),
    ("Jump left", {"stick": "left", "c_stick": "neutral", "button": "X"}),
    ("Jump right", {"stick": "right", "c_stick": "neutral", "button": "X"}),
    ("Shield", {"stick": "neutral", "c_stick": "neutral", "button": "L"}),
    ("Grab", {"stick": "neutral", "c_stick": "neutral", "button": "Z"}),
    ("Neutral attack (A)", {"stick": "neutral", "c_stick": "neutral", "button": "A"}),
    ("Attack left (left + A)", {"stick": "left", "c_stick": "neutral", "button": "A"}),
    ("Attack right (right + A)", {"stick": "right", "c_stick": "neutral", "button": "A"}),
    ("Attack up (up + A)", {"stick": "up", "c_stick": "neutral", "button": "A"}),
    ("Attack down (down + A)", {"stick": "down", "c_stick": "neutral", "button": "A"}),
    ("Recover up-left (up-left + B)", {"stick": "up_left", "c_stick": "neutral", "button": "B"}),
    ("Recover up-right (up-right + B)", {"stick": "up_right", "c_stick": "neutral", "button": "B"}),
    ("Side special left (left + B)", {"stick": "left", "c_stick": "neutral", "button": "B"}),
    ("Side special right (right + B)", {"stick": "right", "c_stick": "neutral", "button": "B"}),
    ("Left smash (C-stick left)", {"stick": "neutral", "c_stick": "left", "button": "none"}),
    ("Right smash (C-stick right)", {"stick": "neutral", "c_stick": "right", "button": "none"}),
    ("Up smash (C-stick up)", {"stick": "neutral", "c_stick": "up", "button": "none"}),
    ("Down smash (C-stick down)", {"stick": "neutral", "c_stick": "down", "button": "none"}),
)

# Focused 10-action menu for faster RL exploration (ln(10) ≈ 2.30 nats vs ln(21) ≈ 3.04).
COMPACT_CONTROLS: tuple[tuple[str, dict[str, str]], ...] = (
    ("Move left", {"stick": "left", "c_stick": "neutral", "button": "none"}),
    ("Move right", {"stick": "right", "c_stick": "neutral", "button": "none"}),
    ("Jump left", {"stick": "left", "c_stick": "neutral", "button": "X"}),
    ("Jump right", {"stick": "right", "c_stick": "neutral", "button": "X"}),
    ("Neutral attack (A)", {"stick": "neutral", "c_stick": "neutral", "button": "A"}),
    ("Left smash (C-stick left)", {"stick": "neutral", "c_stick": "left", "button": "none"}),
    ("Right smash (C-stick right)", {"stick": "neutral", "c_stick": "right", "button": "none"}),
    ("Recover up-left (up-left + B)", {"stick": "up_left", "c_stick": "neutral", "button": "B"}),
    ("Recover up-right (up-right + B)", {"stick": "up_right", "c_stick": "neutral", "button": "B"}),
    ("Shield (L)", {"stick": "neutral", "c_stick": "neutral", "button": "L"}),
)


def tile_frames(pixels: np.ndarray) -> np.ndarray:
    """Tile a `(T, H, W, 3)` uint8 frame history into one RGB image (oldest -> newest)."""
    if pixels.ndim == 3:
        return np.ascontiguousarray(pixels[..., :3], dtype=np.uint8)
    count, height, width, channels = pixels.shape
    if count == 1:
        return np.ascontiguousarray(pixels[0, ..., :3], dtype=np.uint8)
    cols = math.ceil(math.sqrt(count))
    rows = math.ceil(count / cols)
    canvas = np.zeros((rows * height, cols * width, 3), dtype=np.uint8)
    for idx in range(count):
        r, c = divmod(idx, cols)
        canvas[r * height : (r + 1) * height, c * width : (c + 1) * width] = pixels[
            idx, ..., :3
        ]
    return canvas


def _rgb_modes(observe: Sequence[str]) -> tuple[str, ...]:
    """Convert `simple`/`full` to their RGB array equivalents for DecisionWrapper."""
    mapped = []
    for mode in observe:
        if mode == "simple":
            mapped.append("simple_rgb")
        elif mode == "full":
            mapped.append("full_rgb")
        elif mode in OBSERVATION_MODES:
            mapped.append(mode)
        else:
            raise ValueError(
                f"unknown observation mode {mode!r}; use {sorted(OBSERVATION_MODES)}"
            )
    return tuple(mapped)


def as_decision_env(
    env: gym.Env,
    *,
    observe: Sequence[str] = ("full",),
    hold: int = 6,
    frames: int = 4,
    controls: Sequence[tuple[str, dict[str, str]]] = DISCRETE_CONTROLS,
    image_size: tuple[int, int] | None = (336, 252),
    record_dir: str | None = None,
    instruction: str | None = None,
) -> gym.Env:
    """Wrap a SmashEnv / RemoteSmashEnv in `decisiongym.DecisionWrapper`.

    - Picture modes (`simple`, `full`, `simple_rgb`, `full_rgb`) tile the last
      `frames` screenshots into one RGB image (top-left oldest -> bottom-right
      newest) so the model sees motion in `DecisionInput.frame`.
    - `text` mode populates `DecisionInput.text` with the state table.
    - `instruction` defaults to `describe_env(base)` so the prompt always matches
      the active wrappers.
    """
    try:
        from decisiongym.wrapper import DecisionWrapper
    except ImportError as error:
        raise ImportError(
            "decisiongym is required; install with `pip install -e '.[decision]'`"
        ) from error

    from smashgym.wrappers import describe_env, make_env

    modes = _rgb_modes(observe)
    has_pixels = bool({"simple_rgb", "full_rgb"} & set(modes))
    has_text = "text" in modes

    wrapped = make_env(
        env,
        observe=modes,
        actions="controller",
        hold=hold,
        frames=frames,
        record_dir=record_dir,
    )
    spec = describe_env(wrapped)
    prompt = instruction
    if prompt is None:
        parts = [spec["task"]]
        if spec["observation"]:
            parts.append(spec["observation"])
        if has_pixels and frames > 1:
            parts.append(
                f"The image tiles the last {frames} frames from top-left (oldest) "
                f"to bottom-right (newest), {hold} game frames apart."
            )
        prompt = "\n\n".join(parts)

    actions: dict[int, str] = {idx: desc for idx, (desc, _) in enumerate(controls)}
    action_map: dict[int, dict[str, str]] = {
        idx: ctrl for idx, (_, ctrl) in enumerate(controls)
    }

    def frame_fn(_env: gym.Env, obs: Any, _info: Mapping[str, Any]) -> np.ndarray | None:
        if not has_pixels or not isinstance(obs, Mapping) or "pixels" not in obs:
            return None
        return tile_frames(obs["pixels"])

    def text_fn(obs: Any, _info: Mapping[str, Any]) -> str | None:
        if not has_text or not isinstance(obs, Mapping):
            return None
        return obs.get("text")

    return DecisionWrapper(
        wrapped,
        instruction=prompt,
        actions=actions,
        action_map=action_map,
        frame_fn=frame_fn if has_pixels else None,
        text_fn=text_fn if has_text else None,
        image_size=image_size if has_pixels else None,
        rgb_obs=has_pixels,
        require_frame=has_pixels,
    )
