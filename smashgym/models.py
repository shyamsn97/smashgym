from enum import Enum

import melee
from melee.enums import Action
from pydantic import BaseModel, Field


class Button(Enum):
    A = "a"
    B = "b"
    X = "x"
    Y = "y"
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
    return "Possible actions:\n" + ",".join(
        [f"{action.name}: {action.value}" for action in Action]
    )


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

    @classmethod
    def docstring(cls):
        string = "PlayerState is a Pydantic model:\n"
        for field_name, field_info in cls.model_fields.items():
            string += f"{field_name} ({field_info.annotation.__name__}): {field_info.description}\n"
        return string

    def from_gamestate(gamestate: melee.GameState, player_id: int):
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


class PlayerStats(BaseModel):
    """Detailed stats for a player in a match."""

    # Character
    character: str = ""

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

    # Top damaging inputs (sorted by damage dealt)
    top_inputs: list[InputStat] = Field(default_factory=list)

    # Top action states (sorted by damage dealt)
    top_actions: list[ActionStat] = Field(default_factory=list)

    def __str__(self) -> str:
        lines = [
            f"  Combat: {self.damage_dealt:.1f} dealt, {self.damage_taken:.1f} taken, {self.kills}K/{self.deaths}D",
            f"  Stocks: {self.stocks_remaining} @ {self.final_percent:.1f}%",
            f"  Position: {self.airborne_pct:.1f}% air, {self.offstage_pct:.1f}% offstage, {self.shield_pct:.1f}% shield",
            f"  State: {self.hitstun_pct:.1f}% hitstun, {self.invulnerable_pct:.1f}% invuln",
            f"  Movement: {self.avg_speed:.1f} avg speed, {self.avg_distance_to_opponent:.1f} avg dist",
        ]
        if self.top_inputs:
            lines.append("  Top Inputs:")
            for inp in self.top_inputs:
                lines.append(f"    - {inp}")
        if self.top_actions:
            lines.append("  Top Actions:")
            for act in self.top_actions:
                lines.append(f"    - {act}")
        return "\n".join(lines)


class MatchResult(BaseModel):
    """Summary of a completed match."""

    # Core
    winner: int | None = None
    frames_played: int = 0
    duration_seconds: float = 0.0

    # Player stats
    p1: PlayerStats = Field(default_factory=PlayerStats)
    p2: PlayerStats = Field(default_factory=PlayerStats)

    # Error
    error: str | None = None
    traceback: str | None = None

    def __str__(self) -> str:
        winner_str = f"P{self.winner}" if self.winner else "Draw"
        p1_char = f" ({self.p1.character})" if self.p1.character else ""
        p2_char = f" ({self.p2.character})" if self.p2.character else ""
        lines = [
            "=== Match Result ===",
            f"Winner: {winner_str} | {self.frames_played} frames ({self.duration_seconds:.1f}s)",
            "",
            f"Player 1{p1_char}:",
            str(self.p1),
            "",
            f"Player 2{p2_char}:",
            str(self.p2),
        ]
        if self.error:
            lines.append(f"\nError: {self.error}")
        return "\n".join(lines)
