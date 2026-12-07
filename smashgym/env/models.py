import json
import math
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

try:
    from pydantic import field_validator
except ImportError:
    from pydantic import validator

    def field_validator(*fields, mode="after", **kwargs):
        """Pydantic 2 spelling with a Pydantic 1 fallback."""
        return validator(
            *fields,
            pre=mode == "before",
            allow_reuse=True,
            **kwargs,
        )


try:
    from openenv.core.env_server.types import Action as OpenEnvAction
    from openenv.core.env_server.types import Observation as OpenEnvObservation
    from openenv.core.env_server.types import State as OpenEnvState
except ImportError:
    # Results and timeout helpers remain usable in lightweight installations.
    OpenEnvAction = OpenEnvObservation = OpenEnvState = BaseModel

try:
    import melee
    from melee.enums import Action

    HAS_MELEE = True
except ImportError:
    # Only PlayerState needs libmelee, and libmelee needs a Dolphin build. Results,
    # events and stats do not, so degrade instead of failing the import: that is
    # what lets the client run on a machine that will never run a match.
    melee = None
    Action = int
    HAS_MELEE = False


def dump_json(model: BaseModel, indent: int | None = 2) -> str:
    """Serialize a model, working on either pydantic version.

    Deployment images do not all carry the same pydantic major, and the two spell
    this differently.
    """
    if hasattr(model, "model_dump_json"):
        return model.model_dump_json(indent=indent)
    return model.json(indent=indent)


def dump_obj(model: BaseModel) -> dict:
    """Model as JSON-safe primitives, on either pydantic version."""
    if hasattr(model, "model_dump"):
        return model.model_dump(mode="json")
    return json.loads(model.json())


class Button(Enum):
    A = "a"
    B = "b"
    X = "x"
    Y = "y"
    Z = "z"
    L = "l"
    R = "r"


class DIRECTION(Enum):
    LEFT = "left"
    RIGHT = "right"
    UP = "up"
    DOWN = "down"
    NEUTRAL = "neutral"


class STICK(Enum):
    MAIN = "main"
    C_STICK = "c_stick"


class FACE_DIRECTION(Enum):
    LEFT = "left"
    RIGHT = "right"


def action_docstring():
    if not HAS_MELEE:
        return "Possible actions: (unavailable, libmelee is not installed)"
    return "Possible actions:\n" + ",".join(
        [f"{action.name}: {action.value}" for action in Action]
    )


def _finite(value):
    """Zero out a non-finite number, leaving everything else alone.

    Deliberately duck-typed rather than an isinstance check against float:
    libmelee reads the collision box straight out of emulator memory and hands
    back numpy scalars, which are not float instances and so slipped past the
    obvious version of this.
    """
    if value is None or isinstance(value, (bool, int, str, Enum)):
        return value
    try:
        number = float(value)
    except (TypeError, ValueError):
        return value
    return number if math.isfinite(number) else 0.0


class PlayerState(BaseModel):
    position: tuple[float, float] = Field(
        ...,
        description="The position of the player. (x, y) offset from the center of the stage.",
    )
    percent: float = Field(..., description="The percentage of the player's health.")
    shield_strength: float = Field(
        ..., description="The strength of the player's shield."
    )
    is_powershield: bool = Field(
        ..., description="Whether the player is using a powershield."
    )
    face_direction: FACE_DIRECTION = Field(
        ..., description="The direction the player is facing. Can be LEFT or RIGHT"
    )
    stock: int = Field(..., description="The number of stocks the player has left.")
    action: Action = Field(
        ..., description=f"The action the player is performing. {action_docstring()}"
    )
    action_frame: int = Field(..., description="The frame number of the action.")
    invulnerable: bool = Field(..., description="Is the player invulnerable?")
    invulnerability_left: int = Field(
        ..., description="How many frames of invulnerability are left."
    )
    hitlag_left: int = Field(..., description="How many more frames of hitlag there is")
    hitstun_frames_left: int = Field(
        ..., description="How many more frames of hitstun there is"
    )
    jumps_left: int = Field(
        ...,
        description="Number of jumps available. Including ground jump. Will be 2 for most characters on ground.",
    )
    on_ground: bool = Field(..., description="Is the character on the ground?")
    speed_air_x_self: float = Field(
        ..., description="Self-induced horizontal air speed"
    )
    speed_y_self: float = Field(..., description="Self-induced vertical speed")
    speed_x_attack: float = Field(..., description="Attack-induced horizontal speed")
    speed_y_attack: float = Field(..., description="Attack-induced vertical speed")
    speed_ground_x_self: float = Field(
        ..., description="Self-induced horizontal ground speed"
    )
    off_stage: bool = Field(
        ..., description="Helper variable to say if the character is 'off stage'."
    )
    ecb_right: tuple[float, float] = Field(
        ...,
        description="Right edge of the Environmental collision box. (x, y) offset from player's center.",
    )
    ecb_left: tuple[float, float] = Field(
        ...,
        description="Left edge of the Environmental collision box. (x, y) offset from player's center.",
    )
    ecb_top: tuple[float, float] = Field(
        ...,
        description="Top edge of the Environmental collision box. (x, y) offset from player's center.",
    )
    ecb_bottom: tuple[float, float] = Field(
        ...,
        description="Bottom edge of the Environmental collision box. (x, y) offset from player's center.",
    )

    @field_validator("*", mode="before")
    @classmethod
    def _zero_non_finite(cls, value):
        """Replace NaN and infinity with zero.

        Melee has not populated every struct on every frame — the collision box
        is read back as uninitialised memory during the countdown — and what
        arrives is NaN. Pydantic accepts that as a float but writes it to JSON as
        null, which then fails to parse back, and a NaN reaching a policy poisons
        every weight it touches. Cheaper to stop it here than anywhere later.
        """
        if isinstance(value, (tuple, list)):
            return tuple(_finite(v) for v in value)
        return _finite(value)

    @classmethod
    def docstring(cls):
        string = "PlayerState is a Pydantic model:\n"
        for field_name, field_info in cls.model_fields.items():
            string += f"{field_name} ({field_info.annotation.__name__}): {field_info.description}\n"
        return string

    def from_gamestate(gamestate: "melee.GameState", player_id: int):
        return PlayerState(
            position=(
                gamestate.players[player_id].position.x,
                gamestate.players[player_id].position.y,
            ),
            percent=gamestate.players[player_id].percent,
            shield_strength=gamestate.players[player_id].shield_strength,
            is_powershield=gamestate.players[player_id].is_powershield,
            face_direction=(
                FACE_DIRECTION.RIGHT
                if gamestate.players[player_id].facing
                else FACE_DIRECTION.LEFT
            ),
            stock=gamestate.players[player_id].stock,
            action=gamestate.players[player_id].action,
            action_frame=gamestate.players[player_id].action_frame,
            invulnerable=gamestate.players[player_id].invulnerable,
            invulnerability_left=gamestate.players[player_id].invulnerability_left,
            hitlag_left=gamestate.players[player_id].hitlag_left,
            hitstun_frames_left=gamestate.players[player_id].hitstun_frames_left,
            jumps_left=gamestate.players[player_id].jumps_left,
            on_ground=gamestate.players[player_id].on_ground,
            speed_air_x_self=gamestate.players[player_id].speed_air_x_self,
            speed_y_self=gamestate.players[player_id].speed_y_self,
            speed_x_attack=gamestate.players[player_id].speed_x_attack,
            speed_y_attack=gamestate.players[player_id].speed_y_attack,
            speed_ground_x_self=gamestate.players[player_id].speed_ground_x_self,
            off_stage=gamestate.players[player_id].off_stage,
            ecb_right=(
                gamestate.players[player_id].ecb_right[0],
                gamestate.players[player_id].ecb_right[1],
            ),
            ecb_left=(
                gamestate.players[player_id].ecb_left[0],
                gamestate.players[player_id].ecb_left[1],
            ),
            ecb_top=(
                gamestate.players[player_id].ecb_top[0],
                gamestate.players[player_id].ecb_top[1],
            ),
            ecb_bottom=(
                gamestate.players[player_id].ecb_bottom[0],
                gamestate.players[player_id].ecb_bottom[1],
            ),
        )


class InputStat(BaseModel):
    """Stats for a controller input (stick + button)."""

    input: str  # e.g. "RIGHT+A", "UP+B", "C-DOWN", "LEFT"
    count: int = 0  # times used
    pct: float = 0.0  # % of total frames
    damage: float = 0.0  # damage dealt from this input
    hits: int = 0  # times this input dealt damage

    def __str__(self) -> str:
        dmg_str = f", {self.damage:.1f}dmg/{self.hits}hits" if self.hits > 0 else ""
        return f"{self.input}: {self.pct:.1f}% ({self.count}){dmg_str}"


class ActionStat(BaseModel):
    """Stats for a game action state (what move the character is doing)."""

    action: str  # e.g. "NAIR", "FSMASH", "DASH_ATTACK"
    count: int = 0  # frames in this action
    pct: float = 0.0  # % of total frames
    damage: float = 0.0  # damage dealt while in this action
    hits: int = 0  # times damage was dealt in this action

    def __str__(self) -> str:
        dmg_str = f", {self.damage:.1f}dmg/{self.hits}hits" if self.hits > 0 else ""
        return f"{self.action}: {self.pct:.1f}% ({self.count}){dmg_str}"


class PrimitiveStat(BaseModel):
    """Lifecycle and outcome totals for one semantic primitive."""

    primitive: str
    requests: int = 0
    legal_starts: int = 0
    illegal_starts: int = 0
    completions: int = 0
    failures: int = 0
    preemptions: int = 0
    timeouts: int = 0
    hits: int = 0
    whiffs: int = 0
    damage: float = 0.0
    stocks: int = 0
    active_frames: int = 0


class PolicyEvent(BaseModel):
    """A transition in semantic primitive execution."""

    frame: int
    player: int
    primitive: str
    chosen_move: str | None = None
    status: str
    phase: str
    reason: str = ""
    parameters: dict = Field(default_factory=dict)


class EventType(str, Enum):
    """Types of match events."""

    DAMAGE = "damage"  # Player dealt damage
    KILL = "kill"  # Player took a stock
    DEATH = "death"  # Player lost a stock
    SELF_DESTRUCT = "self_destruct"  # Player SD'd (died without being hit)
    COMBO_START = "combo_start"  # Started a combo
    COMBO_END = "combo_end"  # Combo ended
    EDGEGUARD = "edgeguard"  # Hit opponent offstage


class MatchEvent(BaseModel):
    """A timestamped event during a match."""

    frame: int  # Frame number when event occurred
    type: EventType  # Type of event
    player: int  # Player who caused/experienced the event (1 or 2)
    player_name: str = ""  # Name of the player (agent class name or character)
    target: int | None = None  # Target player (for damage/kill events)
    target_name: str = ""  # Name of the target player
    damage: float | None = None  # Damage dealt (for damage events)
    total_damage: float | None = None  # Target's percent after damage
    action: str | None = None  # Action state that caused it
    input: str | None = None  # Controller input that caused it
    position: tuple[float, float] | None = None  # Position where it happened
    target_position: tuple[float, float] | None = None  # Target's position
    combo_count: int | None = None  # For combo events
    combo_damage: float | None = None  # Total combo damage (for combo_end)

    def _pname(self) -> str:
        """Get display name for player."""
        return self.player_name or f"Player {self.player}"

    def _tname(self) -> str:
        """Get display name for target."""
        return self.target_name or f"Player {self.target}"

    def __str__(self) -> str:
        time_str = f"Timestep {self.frame}"
        time_sec = f"({self.frame / 60:.2f}s)"
        pname = self._pname()
        tname = self._tname()

        if self.type == EventType.DAMAGE:
            pos_str = ""
            if self.target_position:
                pos_str = f" (x: {self.target_position[0]:.1f}, y: {self.target_position[1]:.1f})"
            action_str = f" with {self.action}" if self.action else ""
            input_str = f" [{self.input}]" if self.input else ""
            return (
                f"{time_str} {time_sec}: {pname} damaged {tname}{pos_str}"
                f"{action_str}{input_str} for {self.damage:.1f}%"
                f" (now at {self.total_damage:.1f}%)"
            )

        elif self.type == EventType.KILL:
            action_str = f" with {self.action}" if self.action else ""
            # target_position is where the victim died
            pos_str = ""
            if self.target_position:
                pos_str = f" (x: {self.target_position[0]:.1f}, y: {self.target_position[1]:.1f})"
            return f"{time_str} {time_sec}: {pname}{pos_str} KO'd {tname}{action_str}!"

        elif self.type == EventType.DEATH:
            # DEATH is now mostly internal - KILL event shows the full info
            pos_str = ""
            if self.position:
                pos_str = f" (x: {self.position[0]:.1f}, y: {self.position[1]:.1f})"
            return f"{time_str} {time_sec}: {pname}{pos_str} lost a stock"

        elif self.type == EventType.SELF_DESTRUCT:
            pos_str = ""
            if self.position:
                pos_str = f" (x: {self.position[0]:.1f}, y: {self.position[1]:.1f})"
            return f"{time_str} {time_sec}: {pname}{pos_str} SELF-DESTRUCTED!"

        elif self.type == EventType.COMBO_START:
            tpos_str = ""
            if self.target_position:
                tpos_str = f" (x: {self.target_position[0]:.1f}, y: {self.target_position[1]:.1f})"
            return (
                f"{time_str} {time_sec}: {pname} started a combo on {tname}{tpos_str}"
            )

        elif self.type == EventType.COMBO_END:
            tpos_str = ""
            if self.target_position:
                tpos_str = f" (x: {self.target_position[0]:.1f}, y: {self.target_position[1]:.1f})"
            return (
                f"{time_str} {time_sec}: {pname} combo on {tname}{tpos_str} ended - "
                f"{self.combo_count} hits for {self.combo_damage:.1f}% total damage"
            )

        elif self.type == EventType.EDGEGUARD:
            pos_str = ""
            if self.target_position:
                pos_str = f" (x: {self.target_position[0]:.1f}, y: {self.target_position[1]:.1f})"
            action_str = f" with {self.action}" if self.action else ""
            return (
                f"{time_str} {time_sec}: {pname} edgeguard on {tname}{pos_str}"
                f"{action_str} for {self.damage:.1f}%"
                f" (now at {self.total_damage:.1f}%)"
            )

        return f"{time_str} {time_sec}: {self.type.value} by {pname}"


class PlayerStats(BaseModel):
    """Detailed stats for a player in a match."""

    # Identity
    name: str = ""  # Agent class name (e.g., "RandomAgent", "CPU")
    character: str = ""  # Character used (e.g., "FOX", "MARTH")

    # Combat
    damage_dealt: float = 0.0
    damage_taken: float = 0.0
    kills: int = 0
    deaths: int = 0
    stocks_remaining: int = 0
    final_percent: float = 0.0

    # Positioning (percentages of total frames)
    airborne_pct: float = 0.0  # % of time in air
    offstage_pct: float = 0.0  # % of time off stage
    shield_pct: float = 0.0  # % of time shielding

    # State (percentages)
    hitstun_pct: float = 0.0  # % of time in hitstun (getting comboed)
    invulnerable_pct: float = 0.0  # % of time invulnerable

    # Averages
    avg_distance_to_opponent: float = 0.0
    avg_speed: float = 0.0

    # Frames where act() exceeded the per-frame budget
    slow_frames: int = 0
    slow_frame_pct: float = 0.0
    act_errors: int = 0
    primitive_errors: int = 0

    # Top damaging inputs (sorted by damage dealt)
    top_inputs: list[InputStat] = Field(default_factory=list)

    # Top action states (sorted by damage dealt)
    top_actions: list[ActionStat] = Field(default_factory=list)

    # Semantic-agent primitive lifecycle and outcomes
    primitive_stats: list[PrimitiveStat] = Field(default_factory=list)

    def __str__(self) -> str:
        lines = [
            f"  Combat: {self.damage_dealt:.1f} dealt, {self.damage_taken:.1f} taken, {self.kills}K/{self.deaths}D",
            f"  Stocks: {self.stocks_remaining} @ {self.final_percent:.1f}%",
            f"  Position: {self.airborne_pct:.1f}% air, {self.offstage_pct:.1f}% offstage, {self.shield_pct:.1f}% shield",
            f"  State: {self.hitstun_pct:.1f}% hitstun, {self.invulnerable_pct:.1f}% invuln",
            f"  Movement: {self.avg_speed:.1f} avg speed, {self.avg_distance_to_opponent:.1f} avg dist",
        ]
        if self.slow_frames or self.act_errors:
            lines.append(
                f"  Budget: {self.slow_frames} slow frames ({self.slow_frame_pct:.1f}%), "
                f"{self.act_errors} act errors"
            )
        if self.top_inputs:
            lines.append("  Top Inputs:")
            for inp in self.top_inputs:
                lines.append(f"    - {inp}")
        if self.top_actions:
            lines.append("  Top Actions:")
            for act in self.top_actions:
                lines.append(f"    - {act}")
        return "\n".join(lines)


class RuntimeManifest(BaseModel):
    """Evaluator runtime identity attached to every match result."""

    agent_api: str = "legacy-v1"
    botkit_version: str = ""
    botkit_digest: str = ""
    libmelee_version: str = ""


class MatchResult(BaseModel):
    """Summary of a completed match."""

    # Core
    remote_job_id: str | None = None
    """Server-side execution id used only to fetch remote artifacts."""
    winner: int | None = None
    frames_played: int = 0
    duration_seconds: float = 0.0
    runtime_manifest: RuntimeManifest = Field(default_factory=RuntimeManifest)

    # Player stats
    p1: PlayerStats = Field(default_factory=PlayerStats)
    p2: PlayerStats = Field(default_factory=PlayerStats)

    # Match events timeline
    events: list[MatchEvent] = Field(default_factory=list)
    policy_events: list[PolicyEvent] = Field(default_factory=list)

    replay_available: bool = False
    """Whether a finalized replay.slp exists in remote artifact storage."""

    # Error
    error: str | None = None
    traceback: str | None = None

    def __str__(self) -> str:
        p1_name = self.p1.name or "Player 1"
        p2_name = self.p2.name or "Player 2"
        winner_str = (
            p1_name if self.winner == 1 else (p2_name if self.winner == 2 else "Draw")
        )
        p1_char = f" ({self.p1.character})" if self.p1.character else ""
        p2_char = f" ({self.p2.character})" if self.p2.character else ""
        lines = [
            "=== Match Result ===",
            f"Winner: {winner_str} | {self.frames_played} frames ({self.duration_seconds:.1f}s)",
            "",
            f"{p1_name}{p1_char}:",
            str(self.p1),
            "",
            f"{p2_name}{p2_char}:",
            str(self.p2),
        ]

        # Add key events summary (kills, self-destructs, combos)
        if self.events:
            key_events = [
                e
                for e in self.events
                if e.type
                in (
                    EventType.KILL,
                    EventType.SELF_DESTRUCT,
                    EventType.COMBO_END,
                )
            ]
            if key_events:
                lines.append("")
                lines.append("=== Key Events ===")
                for event in key_events:
                    lines.append(str(event))

        if self.replay_available:
            lines.append("\nReplay: available")
        if self.error:
            lines.append(f"\nError: {self.error}")
        if self.traceback:
            lines.append(f"\nTraceback:\n{self.traceback}")
        return "\n".join(lines)

    def events_str(
        self, max_events: int | None = None, event_types: list[EventType] | None = None
    ) -> str:
        """Get a string representation of match events.

        Args:
            max_events: Maximum number of events to show (None = all)
            event_types: Filter to specific event types (None = all)
        """
        filtered = self.events
        if event_types:
            filtered = [e for e in filtered if e.type in event_types]

        if max_events:
            filtered = filtered[:max_events]

        if not filtered:
            return "No events recorded"

        lines = [f"=== Match Events ({len(filtered)} of {len(self.events)}) ==="]
        for event in filtered:
            lines.append(str(event))
        return "\n".join(lines)


# OpenEnv wire models live here with the rest of SmashGym's data models.
ButtonName = Literal["A", "B", "X", "Y", "Z", "L", "R"]
MAX_HOLD_FRAMES = 60


class MeleeAction(OpenEnvAction):
    """One controller input held for one or more game frames."""

    main_x: float = Field(0.5, ge=0.0, le=1.0)
    main_y: float = Field(0.5, ge=0.0, le=1.0)
    c_x: float = Field(0.5, ge=0.0, le=1.0)
    c_y: float = Field(0.5, ge=0.0, le=1.0)
    buttons: list[ButtonName] = Field(default_factory=list)
    shoulder: float = Field(0.0, ge=0.0, le=1.0)
    hold_frames: int = Field(1, ge=1, le=MAX_HOLD_FRAMES)
    p2_action: "MeleeAction | None" = None


MeleeAction.model_rebuild()


class MeleeObservation(OpenEnvObservation):
    """Observation returned after an action is held."""

    frame: int = 0
    me: PlayerState | None = None
    opponent: PlayerState | None = None
    winner: int | None = None
    screen: str | None = None
    """Base64 PNG of the game screen, when the episode was reset with render=True."""


class MeleeState(OpenEnvState):
    """Episode-level state outside the observation stream."""

    remote_job_id: str | None = None
    frames: int = 0
    character: str = ""
    opponent: str = ""
    opponent_character: str = ""
    stage: str = ""
    done: bool = False
    winner: int | None = None
    total_reward: float = 0.0


class BotAction(OpenEnvAction):
    """One coding bot: a Python `MeleeAgent` module as source."""

    source: str = ""


class BotObservation(OpenEnvObservation):
    """Match-level observation after a bot is submitted or an opponent is sampled."""

    opponent_digest: str = ""
    candidate_digest: str = ""
    pool_size: int = 1
    wins: int = 0
    losses: int = 0
    draws: int = 0
    kills: int = 0
    deaths: int = 0
    damage_dealt: float = 0.0
    damage_taken: float = 0.0
    act_errors: int = 0
    crashed: bool = False


class BotState(OpenEnvState):
    """Episode-level state for bot-as-action self-play."""

    episode_id: str | None = None
    step_count: int = 0
    pool_size: int = 1
    opponent_digest: str = ""
    candidate_digest: str = ""
    done: bool = False
    total_reward: float = 0.0
