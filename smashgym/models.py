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


class MatchResult(BaseModel):
    frames_played: int
    winner: int | None
    p1_damage_dealt: float
    p2_damage_dealt: float
    error: str | None = None
    traceback: str | None = None
