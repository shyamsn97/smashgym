"""Semantic observation views built from SmashGym player state."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

from smashgym.policy.types import Affordance, PrimitiveRequest, PrimitiveResult

STAGE_EDGES = {
    "BATTLEFIELD": 68.4000015259,
    "FINAL_DESTINATION": 85.5656967163,
    "DREAMLAND": 77.2713012695,
    "FOUNTAIN_OF_DREAMS": 63.3475494385,
    "POKEMON_STADIUM": 87.75,
    "YOSHIS_STORY": 56.0,
}

POINT_BLANK_DISTANCE = 12.0
CLOSE_DISTANCE = 18.0
MIDRANGE_DISTANCE = 58.0

ACTIONABLE_ACTIONS = {
    "STANDING",
    "TURNING",
    "WALK_SLOW",
    "WALK_MIDDLE",
    "WALK_FAST",
    "DASHING",
    "RUNNING",
    "RUN_BRAKE",
    "CROUCH_START",
    "CROUCHING",
    "CROUCH_END",
    "LANDING",
    "EDGE_HANGING",
}


def action_name(state: Any) -> str:
    action = getattr(state, "action", None)
    return getattr(action, "name", str(action))


@dataclass(frozen=True)
class RecoveryResources:
    jumps: int
    side_special: bool
    up_special: bool


@dataclass(frozen=True)
class SemanticPlayer:
    """Raw PlayerState plus stable tactical conveniences."""

    raw: Any
    character: str
    actionable: bool
    frames_until_actionable: int | None
    attack_phase: str
    frames_until_hit: int | None
    is_grab: bool
    is_roll: bool
    action_changed: bool
    same_action_for: int

    def __getattr__(self, name: str) -> Any:
        return getattr(self.raw, name)

    @property
    def action_name(self) -> str:
        return action_name(self.raw)

    @property
    def in_hitlag(self) -> bool:
        return self.raw.hitlag_left > 0

    @property
    def in_hitstun(self) -> bool:
        return self.raw.hitstun_frames_left > 0

    @property
    def in_shield(self) -> bool:
        return self.action_name.startswith("SHIELD")

    @property
    def on_ledge(self) -> bool:
        return self.action_name in {"EDGE_CATCHING", "EDGE_HANGING"}

    @property
    def recovering(self) -> bool:
        return bool(self.raw.off_stage)

    @property
    def on_stage(self) -> bool:
        """Compatibility inverse of the canonical off_stage field."""
        return not bool(self.raw.off_stage)

    @property
    def recovery_resources(self) -> RecoveryResources:
        helpless = self.action_name == "FALLING_AERIAL"
        return RecoveryResources(
            jumps=max(0, int(self.raw.jumps_left)),
            side_special=not helpless,
            up_special=not helpless,
        )


@dataclass(frozen=True)
class RelativeView:
    horizontal_gap: float
    vertical_gap: float
    spacing_band: str
    toward: str
    away: str
    facing_each_other: bool
    opponent_behind: bool
    me_between_opponent_and_center: bool
    opponent_between_me_and_edge: bool

    @property
    def same_height(self) -> bool:
        return abs(self.vertical_gap) <= 10.0


def spacing_band(horizontal_gap: float) -> str:
    """Normalize Melee stage units into stable tactical distance bands."""
    if horizontal_gap < POINT_BLANK_DISTANCE:
        return "point_blank"
    if horizontal_gap < CLOSE_DISTANCE:
        return "close"
    if horizontal_gap < MIDRANGE_DISTANCE:
        return "midrange"
    return "far"


@dataclass(frozen=True)
class StageView:
    name: str
    edge: float
    me_x: float
    me_y: float
    toward_sign: int

    def _sign(self, direction: str) -> int:
        if direction == "toward":
            return self.toward_sign
        if direction == "away":
            return -self.toward_sign
        if direction == "center":
            return -1 if self.me_x > 0 else 1
        if direction == "left":
            return -1
        if direction == "right":
            return 1
        return 0

    def distance_to_edge(self, direction: str) -> float:
        sign = self._sign(direction)
        if sign < 0:
            return max(0.0, self.me_x + self.edge)
        if sign > 0:
            return max(0.0, self.edge - self.me_x)
        return min(self.me_x + self.edge, self.edge - self.me_x)

    @property
    def nearest_ledge(self) -> tuple[float, float]:
        return (-self.edge, 0.0) if self.me_x < 0 else (self.edge, 0.0)

    @property
    def vector_to_ledge(self) -> tuple[float, float]:
        ledge = self.nearest_ledge
        return (ledge[0] - self.me_x, ledge[1] - self.me_y)

    @property
    def above_ledge(self) -> bool:
        return self.me_y >= 0.0

    @property
    def below_ledge(self) -> bool:
        return self.me_y < 0.0

    def safe_to_dash(self, direction: str) -> bool:
        projected = self.me_x + self._sign(direction) * 12.0
        return -self.edge + 3.0 <= projected <= self.edge - 3.0

    @property
    def safe_landing_interval(self) -> tuple[float, float]:
        return (-self.edge + 5.0, self.edge - 5.0)


class HistoryView:
    """Bounded event memory owned by a semantic agent runtime."""

    def __init__(self, max_events: int = 2048):
        self._events: deque[tuple[int, str]] = deque(maxlen=max_events)
        self.frame = 0

    def advance(self, frame: int) -> None:
        self.frame = frame

    def record(self, event: str, frame: int | None = None) -> None:
        self._events.append((self.frame if frame is None else frame, event))

    def frames_since(self, event: str) -> int | None:
        for event_frame, name in reversed(self._events):
            if name == event:
                return max(0, self.frame - event_frame)
        return None

    def count(self, event: str, within: int | None = None) -> int:
        earliest = -1 if within is None else self.frame - within
        return sum(
            name == event and event_frame >= earliest
            for event_frame, name in self._events
        )


@dataclass(frozen=True)
class BotFrame:
    frame: int
    me: SemanticPlayer
    opponent: SemanticPlayer
    relative: RelativeView
    stage: StageView
    history: HistoryView
    active_primitive: str | None
    last_primitive_result: PrimitiveResult | None
    _affordance: Callable[[PrimitiveRequest], Affordance]

    @property
    def distance(self) -> float:
        return (self.relative.horizontal_gap**2 + self.relative.vertical_gap**2) ** 0.5

    def affordance(self, request: PrimitiveRequest) -> Affordance:
        return self._affordance(request)


def _player_view(
    state: Any,
    character: str,
    *,
    previous_action: str | None,
    same_action_for: int,
    frame_data: Any = None,
    melee_character: Any = None,
) -> SemanticPlayer:
    name = action_name(state)
    actionable = (
        state.hitstun_frames_left <= 0
        and state.hitlag_left <= 0
        and name in ACTIONABLE_ACTIONS
    )
    frames_until_actionable: int | None
    if state.hitstun_frames_left > 0:
        frames_until_actionable = int(state.hitstun_frames_left)
    elif actionable:
        frames_until_actionable = 0
    else:
        frames_until_actionable = None

    attack_phase = "not_attacking"
    frames_until_hit = None
    is_grab = name in {"GRAB", "GRAB_RUNNING", "GRAB_PULLING"}
    is_roll = name in {
        "SPOTDODGE",
        "ROLL_FORWARD",
        "ROLL_BACKWARD",
        "NEUTRAL_TECH",
        "FORWARD_TECH",
        "BACKWARD_TECH",
    }
    if frame_data is not None and melee_character is not None:
        try:
            attack_phase = frame_data.attack_state(
                melee_character, state.action, state.action_frame
            ).name.lower()
            first = frame_data.first_hitbox_frame(melee_character, state.action)
            if first >= 0:
                frames_until_hit = max(0, int(first - state.action_frame))
            iasa = frame_data.iasa(melee_character, state.action)
            if iasa >= 0:
                frames_until_actionable = max(0, int(iasa - state.action_frame))
            is_grab = frame_data.is_grab(melee_character, state.action)
            is_roll = frame_data.is_roll(melee_character, state.action)
        except (KeyError, TypeError, ValueError):
            attack_phase = "unknown"

    return SemanticPlayer(
        raw=state,
        character=character,
        actionable=actionable,
        frames_until_actionable=frames_until_actionable,
        attack_phase=attack_phase,
        frames_until_hit=frames_until_hit,
        is_grab=is_grab,
        is_roll=is_roll,
        action_changed=previous_action is not None and previous_action != name,
        same_action_for=same_action_for,
    )


def build_bot_frame(
    *,
    frame: int,
    me: Any,
    opponent: Any,
    character: str,
    opponent_character: str,
    stage: str,
    history: HistoryView,
    active_primitive: str | None,
    last_result: PrimitiveResult | None,
    affordance: Callable[[PrimitiveRequest], Affordance],
    previous_actions: tuple[str | None, str | None] = (None, None),
    same_action_for: tuple[int, int] = (0, 0),
    frame_data: Any = None,
    melee_characters: tuple[Any, Any] = (None, None),
) -> BotFrame:
    me_view = _player_view(
        me,
        character,
        previous_action=previous_actions[0],
        same_action_for=same_action_for[0],
        frame_data=frame_data,
        melee_character=melee_characters[0],
    )
    opponent_view = _player_view(
        opponent,
        opponent_character,
        previous_action=previous_actions[1],
        same_action_for=same_action_for[1],
        frame_data=frame_data,
        melee_character=melee_characters[1],
    )
    dx = opponent.position[0] - me.position[0]
    dy = opponent.position[1] - me.position[1]
    toward = "right" if dx >= 0 else "left"
    away = "left" if toward == "right" else "right"
    me_facing_right = getattr(me.face_direction, "name", "") == "RIGHT"
    opponent_facing_right = getattr(opponent.face_direction, "name", "") == "RIGHT"
    toward_sign = 1 if dx >= 0 else -1
    edge = STAGE_EDGES.get(stage, STAGE_EDGES["FINAL_DESTINATION"])
    relative = RelativeView(
        horizontal_gap=abs(dx),
        vertical_gap=dy,
        spacing_band=spacing_band(abs(dx)),
        toward=toward,
        away=away,
        facing_each_other=(me_facing_right == (dx >= 0))
        and (opponent_facing_right == (dx < 0)),
        opponent_behind=me_facing_right != (dx >= 0),
        me_between_opponent_and_center=abs(me.position[0]) < abs(opponent.position[0]),
        opponent_between_me_and_edge=(
            abs(opponent.position[0]) > abs(me.position[0])
            and me.position[0] * opponent.position[0] >= 0
        ),
    )
    return BotFrame(
        frame=frame,
        me=me_view,
        opponent=opponent_view,
        relative=relative,
        stage=StageView(stage, edge, me.position[0], me.position[1], toward_sign),
        history=history,
        active_primitive=active_primitive,
        last_primitive_result=last_result,
        _affordance=affordance,
    )
