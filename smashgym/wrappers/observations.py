"""Composable observation wrappers for VLMs, decision models, and neural networks.

Every wrapper reads from `History` (or falls back to the single current obs):
- `SimpleFrames`: drawn stage diagram (`format="jpeg"` -> `obs["images"]`,
  `format="rgb"` -> `obs["pixels"]` as uint8 `(T, H, W, 3)`).
- `FullFrames`: real Dolphin screenshots (`format="jpeg"` -> `obs["images"]`,
  `format="rgb"` -> `obs["pixels"]` as uint8 `(T, H, W, 3)`).
- `TextState`: formatted state table (`obs["text"]`).
- `VectorState`: normalized float32 feature array (`obs["vector"]`, shape
  `(T, 35)` or `(T * 35,)`), ready for MLPs / PPO / behavioral cloning.
"""

from __future__ import annotations

import base64
import io
import math
from collections import deque
from typing import Any, Literal

import gymnasium as gym
import numpy as np
from gymnasium import spaces

FINAL_DESTINATION_EDGE = 85.5657
SIMPLE_SIZE = (384, 224)
VECTOR_DIM = 35


class History(gym.ObservationWrapper):
    """`obs["history"]`: the last `frames` observations, oldest first."""

    def __init__(self, env: gym.Env, frames: int = 4):
        super().__init__(env)
        self.frames = frames
        self._recent: deque = deque(maxlen=frames)

    def reset(self, **kwargs):
        self._recent.clear()
        return super().reset(**kwargs)

    def observation_description(self) -> str:
        return f"Observations span the last {self.frames} steps, oldest first."

    def observation(self, obs: dict[str, Any]) -> dict[str, Any]:
        self._recent.append(obs)
        return {**obs, "history": list(self._recent)}


def _history(obs: dict[str, Any]) -> list[dict[str, Any]]:
    return obs.get("history") or [obs]


def _history_len(env: gym.Env) -> int:
    current: Any = env
    while current is not None:
        if isinstance(current, History):
            return current.frames
        current = getattr(current, "env", None)
    return 1


def _pad_sequence(items: list[Any], length: int) -> list[Any]:
    if not items or len(items) >= length:
        return items[-length:] if length > 0 else items
    return [items[0]] * (length - len(items)) + items


def render_state(
    me: Any,
    opponent: Any,
    edge: float = FINAL_DESTINATION_EDGE,
    size: tuple[int, int] = SIMPLE_SIZE,
):
    """Draw the stage and both fighters as a PIL image."""
    from PIL import Image, ImageDraw

    width, height = size
    x_span = edge + 70.0
    top, bottom = 110.0, -90.0

    def to_px(x: float, y: float) -> tuple[float, float]:
        px = (x + x_span) / (2 * x_span) * width
        py = (top - y) / (top - bottom) * height
        return min(max(px, 8.0), width - 8.0), min(max(py, 24.0), height - 2.0)

    image = Image.new("RGB", size, "#101820")
    draw = ImageDraw.Draw(image)
    left, ground = to_px(-edge, 0.0)
    right, _ = to_px(edge, 0.0)
    draw.rectangle([left, ground, right, ground + 10], fill="#8d8d8d")
    for player, color, label in ((opponent, "#e53935", "OPP"), (me, "#1e88e5", "YOU")):
        cx, cy = to_px(*player.position)
        outline = "#ffeb3b" if player.hitstun_frames_left > 0 else color
        draw.rectangle([cx - 6, cy - 18, cx + 6, cy], fill=color, outline=outline, width=2)
        facing = 1 if getattr(player.face_direction, "name", "") == "RIGHT" else -1
        nose = cx + facing * 6
        draw.polygon([(nose, cy - 13), (nose + facing * 7, cy - 9), (nose, cy - 5)], fill=color)
        draw.text((cx - 9, cy - 30), label, fill=color)
    draw.text((6, 4), f"YOU {me.percent:.0f}%  stocks {me.stock}", fill="#64b5f6")
    draw.text(
        (width - 132, 4),
        f"OPP {opponent.percent:.0f}%  stocks {opponent.stock}",
        fill="#ef9a9a",
    )
    return image


class SimpleFrames(gym.ObservationWrapper):
    """Stage diagram drawn from each observation in history.

    - `format="jpeg"`: `obs["images"]` is a `list[bytes]` of JPEGs (for VLMs / d1).
    - `format="rgb"`: `obs["pixels"]` is a fixed-shape `uint8` array `(T, H, W, 3)`
      padded with the earliest frame (for CNN / ViT policies).
    """

    def __init__(
        self,
        env: gym.Env,
        *,
        format: Literal["jpeg", "rgb"] = "jpeg",
        size: tuple[int, int] = SIMPLE_SIZE,
        edge: float = FINAL_DESTINATION_EDGE,
    ):
        super().__init__(env)
        self.format = format
        self.size = size
        self.edge = edge
        self._frames = _history_len(env)
        if format == "rgb":
            width, height = size
            self.pixel_space = spaces.Box(
                low=0, high=255, shape=(self._frames, height, width, 3), dtype=np.uint8
            )

    def observation_description(self) -> str:
        return (
            "Images show a diagram of Final Destination: YOU are the blue fighter, "
            "OPP is the red fighter, a triangle nose shows facing direction, and a "
            "yellow outline means hitstun."
        )

    def observation(self, obs: dict[str, Any]) -> dict[str, Any]:
        past_list = _history(obs)
        if self.format == "rgb":
            arrays = [
                np.asarray(
                    render_state(p["me"], p["opponent"], edge=self.edge, size=self.size),
                    dtype=np.uint8,
                )
                for p in past_list
            ]
            padded = _pad_sequence(arrays, self._frames)
            return {**obs, "pixels": np.stack(padded, axis=0)}
        images = []
        for past in past_list:
            buffer = io.BytesIO()
            render_state(past["me"], past["opponent"], edge=self.edge, size=self.size).save(
                buffer, format="JPEG", quality=85
            )
            images.append(buffer.getvalue())
        return {**obs, "images": images}


class FullFrames(gym.ObservationWrapper):
    """Real game screenshots in history. Needs `reset(options={"render": True})`.

    - `format="jpeg"`: `obs["images"]` is a `list[bytes]` of JPEGs.
    - `format="rgb"`: `obs["pixels"]` is a `uint8` array `(T, H, W, 3)` padded to `T`.
    """

    def __init__(self, env: gym.Env, *, format: Literal["jpeg", "rgb"] = "jpeg"):
        super().__init__(env)
        self.format = format
        self._frames = _history_len(env)

    def observation_description(self) -> str:
        return (
            "Images are real gameplay frames of Super Smash Bros. Melee on Final "
            "Destination. The left HUD percentage/stocks are YOU (P1); the right "
            "HUD percentage/stocks are the opponent (P2)."
        )

    def observation(self, obs: dict[str, Any]) -> dict[str, Any]:
        screens = [past["screen"] for past in _history(obs) if past.get("screen")]
        if not screens and obs.get("winner") is None:
            raise RuntimeError("full frames need an episode reset with render=True")
        raw = [base64.b64decode(screen) for screen in screens]
        if self.format == "rgb":
            from PIL import Image

            if not raw:
                return {**obs, "pixels": np.zeros((self._frames, 1, 1, 3), dtype=np.uint8)}
            pil_images = [Image.open(io.BytesIO(frame)).convert("RGB") for frame in raw]
            target_size = pil_images[-1].size
            arrays = [
                np.asarray(
                    img if img.size == target_size else img.resize(target_size),
                    dtype=np.uint8,
                )
                for img in pil_images
            ]
            padded = _pad_sequence(arrays, self._frames)
            return {**obs, "pixels": np.stack(padded, axis=0)}
        return {**obs, "images": raw}


def _state_line(label: str, frame: int, state: Any) -> str:
    vx = state.speed_air_x_self + state.speed_ground_x_self + state.speed_x_attack
    vy = state.speed_y_self + state.speed_y_attack
    facing = getattr(state.face_direction, "name", str(state.face_direction)).lower()
    hit = f"{state.hitstun_frames_left}f" if state.hitstun_frames_left > 0 else "-"
    return (
        f"{frame:>6}  {label:<3}  {state.position[0]:>6.1f}  {state.position[1]:>6.1f}  "
        f"{vx:>+5.1f}  {vy:>+5.1f}  {facing:<6}  {getattr(state.action, 'name', state.action):<18}  "
        f"{state.percent:>4.0f}%  {hit:<4}  {'yes' if state.on_ground else 'no':<6}  "
        f"{state.jumps_left}"
    )


class TextState(gym.ObservationWrapper):
    """`obs["text"]`: both players' state for each observation in history."""

    def __init__(self, env: gym.Env, edge: float = FINAL_DESTINATION_EDGE):
        super().__init__(env)
        self.edge = edge

    def observation_description(self) -> str:
        return (
            "Text table gives both fighters' position (x, y), velocity (vx, vy), "
            "facing, current action, damage %, hitstun frames, grounded state, "
            "jumps left, and stocks."
        )

    def observation(self, obs: dict[str, Any]) -> dict[str, Any]:
        lines = [
            f"Final Destination. The stage spans x = {-self.edge:.1f} to "
            f"{self.edge:.1f}; the ground is y = 0.",
            "Recent frames, oldest first:",
            "",
            " frame  who       x       y     vx     vy  facing  action               "
            "  dmg  hit   ground  jumps",
        ]
        for past in _history(obs):
            lines.append(_state_line("you", past["frame"], past["me"]))
            lines.append(_state_line("opp", past["frame"], past["opponent"]))
        me, opponent = obs["me"], obs["opponent"]
        lines.append(f"\nStocks: you {me.stock}, opp {opponent.stock}.")
        return {**obs, "text": "\n".join(lines)}


def _player_features(state: Any, edge: float) -> list[float]:
    if state is None:
        return [0.0] * 16
    vx = state.speed_air_x_self + state.speed_ground_x_self + state.speed_x_attack
    vy = state.speed_y_self + state.speed_y_attack
    facing = 1.0 if getattr(state.face_direction, "name", "") == "RIGHT" else -1.0
    action_raw = getattr(state.action, "value", state.action)
    action_id = float(action_raw) if isinstance(action_raw, (int, float)) else 0.0
    return [
        float(state.position[0]) / edge,
        float(state.position[1]) / edge,
        float(vx) / 5.0,
        float(vy) / 5.0,
        float(state.percent) / 200.0,
        float(state.stock) / 4.0,
        facing,
        1.0 if state.on_ground else 0.0,
        1.0 if state.off_stage else 0.0,
        min(float(state.hitstun_frames_left), 60.0) / 60.0,
        min(float(state.hitlag_left), 30.0) / 30.0,
        float(state.jumps_left) / 2.0,
        float(state.shield_strength) / 60.0,
        1.0 if state.invulnerable else 0.0,
        min(float(state.action_frame), 60.0) / 60.0,
        action_id / 400.0,
    ]


def state_vector(
    me: Any, opponent: Any, edge: float = FINAL_DESTINATION_EDGE
) -> np.ndarray:
    """One frame of both fighters as a 35-element normalized float32 vector."""
    if me is not None and opponent is not None:
        dx = float(opponent.position[0] - me.position[0]) / edge
        dy = float(opponent.position[1] - me.position[1]) / edge
        dist = math.hypot(dx, dy)
    else:
        dx = dy = dist = 0.0
    features = _player_features(me, edge) + _player_features(opponent, edge) + [dx, dy, dist]
    return np.asarray(features, dtype=np.float32)


class VectorState(gym.ObservationWrapper):
    """`obs["vector"]`: normalized float32 feature array over history for neural networks.

    Shape is `(frames, 35)` by default, or `(frames * 35,)` when `flatten=True`.
    Early steps with fewer than `frames` observations pad by repeating the first frame,
    so the shape is fixed from step 0.
    """

    def __init__(
        self,
        env: gym.Env,
        *,
        edge: float = FINAL_DESTINATION_EDGE,
        flatten: bool = False,
    ):
        super().__init__(env)
        self.edge = edge
        self.flatten = flatten
        self._frames = _history_len(env)
        shape = (self._frames * VECTOR_DIM,) if flatten else (self._frames, VECTOR_DIM)
        self.vector_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=shape, dtype=np.float32
        )

    def observation_description(self) -> str:
        return (
            f"Vector is a normalized float32 array of shape {self.vector_space.shape} "
            "encoding both fighters' state and relative offset."
        )

    def observation(self, obs: dict[str, Any]) -> dict[str, Any]:
        vectors = [
            state_vector(past["me"], past["opponent"], edge=self.edge)
            for past in _history(obs)
        ]
        stacked = np.stack(_pad_sequence(vectors, self._frames), axis=0)
        if self.flatten:
            stacked = stacked.reshape(-1)
        return {**obs, "vector": stacked}


OBSERVATION_MODES = {
    "simple": lambda env: SimpleFrames(env, format="jpeg"),
    "simple_rgb": lambda env: SimpleFrames(env, format="rgb"),
    "full": lambda env: FullFrames(env, format="jpeg"),
    "full_rgb": lambda env: FullFrames(env, format="rgb"),
    "text": TextState,
    "vector": VectorState,
}
