"""Two-player self-play wrapper for `decisiongym` policies on SmashGym.

Drives both P1 and P2 through one `SmashEnv` or `RemoteSmashEnv` (`opponent="external"`),
returning canonical `DecisionInput`s for both players each step:
- In `simple` mode, P2's frame swaps `(me, opponent)` so blue is always `YOU` and
  red is always `OPP` — both ports share the exact same observation distribution.
- In `full` mode, both ports receive the Dolphin frame with port-specific instructions.
- Automatically reconnects `RemoteSmashEnv` on `reset()` if a long-lived WebSocket drops.
"""

from __future__ import annotations

import base64
from collections import deque
import io
from typing import Any, Callable, Optional, Sequence
import uuid

import gymnasium as gym
import numpy as np
from PIL import Image

from smashgym.env.models import MeleeAction
from smashgym.wrappers.actions import C_STICK, STICK, TAPPED
from smashgym.wrappers.decision import COMPACT_CONTROLS, tile_frames
from smashgym.wrappers.observations import _state_line, render_state


class SelfPlayDecisionMatch:
    """Two-player SmashGym match returning canonical `DecisionInput`s for P1 and P2."""

    def __init__(
        self,
        env_factory: Callable[[], gym.Env],
        *,
        observe: Sequence[str] = ("simple",),
        controls: Sequence[tuple[str, dict[str, str]]] = COMPACT_CONTROLS,
        max_frames: int = 900,
        stocks: int = 1,
        hold: int = 6,
        history: int = 4,
        action_history: int = 4,
        image_size: tuple[int, int] | None = (336, 252),
        save: bool = False,
    ) -> None:
        from smashgym.wrappers import TASK_DESCRIPTION

        self._env_factory = env_factory
        self.env = env_factory()
        self.observe = tuple(observe)
        self.controls = tuple(controls)
        self.actions_dict = {idx: desc for idx, (desc, _) in enumerate(self.controls)}
        self.max_frames = max_frames
        self.stocks = stocks
        self.hold = hold
        self.history = history
        self.image_size = image_size
        self.save = save

        self._use_full = "full" in self.observe or "full_rgb" in self.observe
        self._use_simple = "simple" in self.observe or "simple_rgb" in self.observe
        self._use_text = "text" in self.observe

        self._p1_frames: deque[np.ndarray] = deque(maxlen=history)
        self._p2_frames: deque[np.ndarray] = deque(maxlen=history)
        self._p1_actions: deque[str] = deque(maxlen=action_history)
        self._p2_actions: deque[str] = deque(maxlen=action_history)
        self._p1_prev_btn = "none"
        self._p2_prev_btn = "none"

        base_obs_desc = (
            "Each image is a real gameplay frame of Melee on Final Destination."
            if self._use_full
            else (
                "Each image is a stage diagram of Final Destination: grey bar is the "
                "stage, blue fighter labeled YOU is you, red fighter labeled OPP is "
                "the opponent, and a yellow outline means hitstun."
            )
        )
        tile_desc = (
            f"The image tiles the last {history} frames from top-left (oldest) "
            f"to bottom-right (newest), {hold} game frames apart."
            if history > 1
            else ""
        )
        p1_note = "You are Player 1 (left HUD)." if self._use_full else ""
        p2_note = "You are Player 2 (right HUD)." if self._use_full else ""
        self._p1_instruction = "\n\n".join(
            p for p in (TASK_DESCRIPTION, base_obs_desc, tile_desc, p1_note) if p
        )
        self._p2_instruction = "\n\n".join(
            p for p in (TASK_DESCRIPTION, base_obs_desc, tile_desc, p2_note) if p
        )

    def _decode_frame(self, obs: dict[str, Any], *, swap: bool) -> np.ndarray:
        if self._use_simple:
            me, opp = (obs["opponent"], obs["me"]) if swap else (obs["me"], obs["opponent"])
            return np.asarray(render_state(me, opp).convert("RGB"), dtype=np.uint8)
        raw = base64.b64decode(obs["screen"])
        with Image.open(io.BytesIO(raw)) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)

    def _build_tiled(self, frames_buf: deque[np.ndarray]) -> np.ndarray:
        items = list(frames_buf)
        if len(items) < self.history:
            items = [items[0]] * (self.history - len(items)) + items
        target_h, target_w = items[-1].shape[:2]
        aligned = []
        for arr in items:
            if arr.shape[:2] != (target_h, target_w):
                arr = np.asarray(
                    Image.fromarray(arr).resize((target_w, target_h), Image.BILINEAR),
                    dtype=np.uint8,
                )
            aligned.append(arr)
        tiled = tile_frames(np.stack(aligned, axis=0))
        if self.image_size is not None:
            w, h = self.image_size
            if tiled.shape[1] != w or tiled.shape[0] != h:
                tiled = np.asarray(
                    Image.fromarray(tiled).resize((w, h), Image.BILINEAR),
                    dtype=np.uint8,
                )
        return tiled

    def _build_text(
        self, obs: dict[str, Any], recent_actions: deque[str], *, swap: bool
    ) -> Optional[str]:
        parts: list[str] = []
        if self._use_text:
            me, opp = (obs["opponent"], obs["me"]) if swap else (obs["me"], obs["opponent"])
            frame = obs["frame"]
            parts.append("\n".join((_state_line("you", frame, me), _state_line("opp", frame, opp))))
        if recent_actions:
            parts.append("Recent actions: " + " -> ".join(recent_actions))
        return "\n".join(parts) if parts else None

    def _make_inputs(self, obs: dict[str, Any]):
        from decisiongym.wrapper import DecisionInput

        has_pixels = self._use_simple or self._use_full
        p1_frame = None
        p2_frame = None
        if has_pixels and obs.get("me") is not None and obs.get("opponent") is not None:
            f1 = self._decode_frame(obs, swap=False)
            self._p1_frames.append(f1)
            p1_frame = self._build_tiled(self._p1_frames)

            f2 = f1 if self._use_full else self._decode_frame(obs, swap=True)
            self._p2_frames.append(f2)
            p2_frame = p1_frame if self._use_full else self._build_tiled(self._p2_frames)

        d1 = DecisionInput(
            instruction=self._p1_instruction,
            actions=self.actions_dict,
            frame=p1_frame,
            text=self._build_text(obs, self._p1_actions, swap=False),
        )
        d2 = DecisionInput(
            instruction=self._p2_instruction,
            actions=self.actions_dict,
            frame=p2_frame,
            text=self._build_text(obs, self._p2_actions, swap=True),
        )
        return d1, d2

    def _reconnect(self) -> None:
        try:
            self.env.close()
        except Exception:
            pass
        self.env = self._env_factory()

    def reset(self, seed: int):
        self._p1_frames.clear()
        self._p2_frames.clear()
        self._p1_actions.clear()
        self._p2_actions.clear()
        self._p1_prev_btn = "none"
        self._p2_prev_btn = "none"

        options = {
            "opponent": "external",
            "max_frames": self.max_frames,
            "stocks": self.stocks,
            "render": self._use_full,
            "save": self.save,
            "episode_id": uuid.uuid4().hex[:8],
        }
        try:
            obs, info = self.env.reset(seed=seed, options=options)
        except Exception:
            # Long-lived WebSockets can be recycled by Modal between episodes; reconnect once.
            self._reconnect()
            obs, info = self.env.reset(seed=seed, options=options)
        d1, d2 = self._make_inputs(obs)
        return d1, d2, info

    @staticmethod
    def _to_melee_action(
        ctrl: dict[str, str], buttons: list[str], frames: int, p2: MeleeAction | None = None
    ) -> MeleeAction:
        mx, my = STICK[ctrl["stick"]]
        cx, cy = C_STICK[ctrl["c_stick"]]
        return MeleeAction(
            main_x=mx,
            main_y=my,
            c_x=cx,
            c_y=cy,
            buttons=buttons,
            hold_frames=frames,
            p2_action=p2,
        )

    def step(self, a1_idx: int, a2_idx: int):
        desc1, c1 = self.controls[a1_idx]
        desc2, c2 = self.controls[a2_idx]
        self._p1_actions.append(desc1)
        self._p2_actions.append(desc2)

        b1, b2 = c1["button"], c2["button"]
        btns1 = [] if b1 == "none" else [b1]
        btns2 = [] if b2 == "none" else [b2]

        r1_total = 0.0
        r2_total = 0.0
        hold = self.hold

        p1_repress = b1 in TAPPED and b1 == self._p1_prev_btn
        p2_repress = b2 in TAPPED and b2 == self._p2_prev_btn
        if (p1_repress or p2_repress) and hold > 1:
            rel_p2 = self._to_melee_action(c2, [] if p2_repress else btns2, 1)
            rel_p1 = self._to_melee_action(c1, [] if p1_repress else btns1, 1, p2=rel_p2)
            obs, r1, terminated, truncated, info = self.env.step(rel_p1)
            r1_total += float(r1)
            r2_total += float(info.get("p2_reward", -r1))
            hold -= 1
            if terminated or truncated:
                self._p1_prev_btn = b1
                self._p2_prev_btn = b2
                return None, None, r1_total, r2_total, terminated, truncated, info

        self._p1_prev_btn = b1
        self._p2_prev_btn = b2

        p2_act = self._to_melee_action(c2, btns2, hold)
        p1_act = self._to_melee_action(c1, btns1, hold, p2=p2_act)
        obs, r1, terminated, truncated, info = self.env.step(p1_act)
        r1_total += float(r1)
        r2_total += float(info.get("p2_reward", -r1))
        if terminated or truncated:
            return None, None, r1_total, r2_total, terminated, truncated, info
        d1, d2 = self._make_inputs(obs)
        return d1, d2, r1_total, r2_total, terminated, truncated, info

    def close(self) -> None:
        self.env.close()
