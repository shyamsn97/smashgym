"""Character-aware semantic move request factories and metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from smashgym.policy.types import Direction, PrimitiveRequest


@dataclass(frozen=True)
class PrimitiveSpec:
    name: str
    startup_frames: int = 1
    range: float = 0.0
    requires_ground: bool = False
    requires_air: bool = False
    attack: bool = False
    expected_actions: frozenset[str] = frozenset()
    timeout: int = 30


SPECS: dict[str, PrimitiveSpec] = {
    "wait": PrimitiveSpec("wait"),
    "stand": PrimitiveSpec("stand"),
    "walk": PrimitiveSpec("walk", requires_ground=True),
    "dash": PrimitiveSpec("dash", requires_ground=True),
    "dash_to": PrimitiveSpec("dash_to", requires_ground=True),
    "dash_dance": PrimitiveSpec("dash_dance", requires_ground=True, timeout=12),
    "crouch": PrimitiveSpec("crouch", requires_ground=True),
    "jab": PrimitiveSpec(
        "jab",
        startup_frames=2,
        range=12.0,
        requires_ground=True,
        attack=True,
        expected_actions=frozenset(
            {"NEUTRAL_ATTACK_1", "NEUTRAL_ATTACK_2", "NEUTRAL_ATTACK_3"}
        ),
    ),
    "forward_tilt": PrimitiveSpec(
        "forward_tilt",
        startup_frames=5,
        range=15.0,
        requires_ground=True,
        attack=True,
        expected_actions=frozenset(
            {"FTILT_HIGH", "FTILT_HIGH_MID", "FTILT_MID", "FTILT_LOW_MID", "FTILT_LOW"}
        ),
    ),
    "up_tilt": PrimitiveSpec(
        "up_tilt",
        startup_frames=5,
        range=13.0,
        requires_ground=True,
        attack=True,
        expected_actions=frozenset({"UPTILT"}),
    ),
    "down_tilt": PrimitiveSpec(
        "down_tilt",
        startup_frames=7,
        range=16.0,
        requires_ground=True,
        attack=True,
        expected_actions=frozenset({"DOWNTILT"}),
    ),
    "dash_attack": PrimitiveSpec(
        "dash_attack",
        startup_frames=4,
        range=18.0,
        requires_ground=True,
        attack=True,
        expected_actions=frozenset({"DASH_ATTACK"}),
    ),
    "side_smash": PrimitiveSpec(
        "side_smash",
        startup_frames=12,
        range=23.0,
        requires_ground=True,
        attack=True,
        expected_actions=frozenset(
            {
                "FSMASH_HIGH",
                "FSMASH_MID_HIGH",
                "FSMASH_MID",
                "FSMASH_MID_LOW",
                "FSMASH_LOW",
            }
        ),
        timeout=70,
    ),
    "up_smash": PrimitiveSpec(
        "up_smash",
        startup_frames=7,
        range=16.0,
        requires_ground=True,
        attack=True,
        expected_actions=frozenset({"UPSMASH"}),
        timeout=60,
    ),
    "down_smash": PrimitiveSpec(
        "down_smash",
        startup_frames=6,
        range=17.0,
        requires_ground=True,
        attack=True,
        expected_actions=frozenset({"DOWNSMASH"}),
        timeout=60,
    ),
    "grab": PrimitiveSpec(
        "grab",
        startup_frames=7,
        range=10.0,
        requires_ground=True,
        expected_actions=frozenset({"GRAB", "GRAB_RUNNING", "GRAB_PULLING"}),
        timeout=45,
    ),
    "throw": PrimitiveSpec(
        "throw",
        attack=True,
        expected_actions=frozenset(
            {"THROW_FORWARD", "THROW_BACK", "THROW_UP", "THROW_DOWN"}
        ),
        timeout=45,
    ),
    "neutral_special": PrimitiveSpec(
        "neutral_special",
        startup_frames=10,
        range=120.0,
        expected_actions=frozenset(
            {
                "LASER_GUN_PULL",
                "NEUTRAL_B_CHARGING",
                "NEUTRAL_B_ATTACKING",
                "NEUTRAL_B_CHARGING_AIR",
                "NEUTRAL_B_ATTACKING_AIR",
            }
        ),
        timeout=60,
    ),
    "side_special": PrimitiveSpec(
        "side_special",
        startup_frames=20,
        range=55.0,
        expected_actions=frozenset(
            {
                "FOX_ILLUSION_START",
                "FOX_ILLUSION",
                "FOX_ILLUSION_SHORTENED",
                "SWORD_DANCE_2_HIGH",
                "SWORD_DANCE_2_MID",
                "SWORD_DANCE_3_HIGH",
            }
        ),
        timeout=90,
    ),
    "up_special": PrimitiveSpec(
        "up_special",
        startup_frames=42,
        range=60.0,
        expected_actions=frozenset(
            {
                "FIREFOX_WAIT_GROUND",
                "FIREFOX_WAIT_AIR",
                "FIREFOX_GROUND",
                "FIREFOX_AIR",
                "UP_B_GROUND",
                "UP_B_AIR",
                "SWORD_DANCE_3_MID",
                "SWORD_DANCE_3_LOW",
                "SWORD_DANCE_4_HIGH",
                "SWORD_DANCE_4_MID",
            }
        ),
        timeout=150,
    ),
    "down_special": PrimitiveSpec(
        "down_special",
        startup_frames=1,
        range=9.0,
        attack=True,
        expected_actions=frozenset(
            {
                "DOWN_B_GROUND_START",
                "DOWN_B_GROUND",
                "DOWN_B_AIR",
                "SHINE_TURN",
                "SHINE_RELEASE_AIR",
            }
        ),
        timeout=45,
    ),
    "short_hop_aerial": PrimitiveSpec(
        "short_hop_aerial",
        startup_frames=8,
        range=18.0,
        requires_ground=True,
        attack=True,
        expected_actions=frozenset({"NAIR", "FAIR", "BAIR", "UAIR", "DAIR"}),
        timeout=90,
    ),
    "shield": PrimitiveSpec("shield", requires_ground=True, timeout=120),
    "spot_dodge": PrimitiveSpec(
        "spot_dodge",
        requires_ground=True,
        expected_actions=frozenset({"SPOTDODGE"}),
        timeout=45,
    ),
    "ledge_getup": PrimitiveSpec(
        "ledge_getup",
        expected_actions=frozenset({"EDGE_GETUP_SLOW", "EDGE_GETUP_QUICK"}),
        timeout=90,
    ),
    "directional_influence": PrimitiveSpec("directional_influence", timeout=240),
    "recover": PrimitiveSpec("recover", timeout=240),
}


def _value(value: str | Direction) -> str:
    resolved = value.value if isinstance(value, Direction) else str(value).lower()
    allowed = {direction.value for direction in Direction}
    if resolved not in allowed:
        raise ValueError(
            f"unknown semantic direction {resolved!r}; expected one of {sorted(allowed)}"
        )
    return resolved


class MoveSet:
    """Pure factories for registered semantic primitive requests."""

    def __init__(self, character: str):
        self.character = character.upper()

    def request(self, name: str, **parameters: Any) -> PrimitiveRequest:
        if name not in SPECS:
            raise ValueError(f"unknown semantic primitive: {name}")
        return PrimitiveRequest(name, parameters)

    def wait(self) -> PrimitiveRequest:
        """Yield one neutral frame without starting or logging a mechanic."""
        return self.request("wait")

    def no_op(self) -> PrimitiveRequest:
        """Compatibility spelling for wait()."""
        return self.wait()

    def stand(self) -> PrimitiveRequest:
        return self.request("stand")

    def walk(self, direction: str | Direction, speed: float = 0.35) -> PrimitiveRequest:
        return self.request("walk", direction=_value(direction), speed=float(speed))

    def dash(self, direction: str | Direction) -> PrimitiveRequest:
        return self.request("dash", direction=_value(direction))

    def dash_to(self, x: float) -> PrimitiveRequest:
        return self.request("dash_to", x=float(x))

    def dash_dance(self, pivot: float, radius: float = 10.0) -> PrimitiveRequest:
        return self.request("dash_dance", pivot=float(pivot), radius=float(radius))

    def crouch(self) -> PrimitiveRequest:
        return self.request("crouch")

    def jab(self) -> PrimitiveRequest:
        return self.request("jab")

    def forward_tilt(self, direction: str | Direction = "toward") -> PrimitiveRequest:
        return self.request("forward_tilt", direction=_value(direction))

    def up_tilt(self) -> PrimitiveRequest:
        return self.request("up_tilt")

    def down_tilt(self, direction: str | Direction = "toward") -> PrimitiveRequest:
        return self.request("down_tilt", direction=_value(direction))

    def dash_attack(self, direction: str | Direction = "toward") -> PrimitiveRequest:
        return self.request("dash_attack", direction=_value(direction))

    def side_smash(
        self, direction: str | Direction = "toward", charge_frames: int = 0
    ) -> PrimitiveRequest:
        return self.request(
            "side_smash",
            direction=_value(direction),
            charge_frames=max(0, int(charge_frames)),
        )

    def up_smash(self, charge_frames: int = 0) -> PrimitiveRequest:
        return self.request("up_smash", charge_frames=max(0, int(charge_frames)))

    def down_smash(self, charge_frames: int = 0) -> PrimitiveRequest:
        return self.request("down_smash", charge_frames=max(0, int(charge_frames)))

    def grab(self) -> PrimitiveRequest:
        return self.request("grab")

    def throw(self, direction: str | Direction = "toward") -> PrimitiveRequest:
        direction = _value(direction)
        if direction not in {"toward", "away", "left", "right", "up", "down"}:
            raise ValueError("throw direction must be horizontal, up, or down")
        return self.request("throw", direction=direction)

    def neutral_special(
        self, direction: str | Direction = "neutral"
    ) -> PrimitiveRequest:
        return self.request("neutral_special", direction=_value(direction))

    def side_special(
        self,
        direction: str | Direction = "toward",
        variant: str | None = None,
    ) -> PrimitiveRequest:
        if variant not in (None, "full"):
            raise ValueError("side-special variants are not implemented in semantic-v1")
        return self.request(
            "side_special", direction=_value(direction), variant=variant
        )

    def up_special(
        self,
        direction: str | Direction = "center",
        variant: str | None = None,
    ) -> PrimitiveRequest:
        if variant not in (None, "full"):
            raise ValueError("up-special variants are not implemented in semantic-v1")
        return self.request("up_special", direction=_value(direction), variant=variant)

    def down_special(self, direction: str | Direction = "neutral") -> PrimitiveRequest:
        return self.request("down_special", direction=_value(direction))

    def short_hop_aerial(
        self,
        aerial: str = "neutral",
        drift: str | Direction = "toward",
    ) -> PrimitiveRequest:
        aerial = aerial.lower()
        if aerial not in {"neutral", "forward", "back", "up", "down"}:
            raise ValueError(f"unknown aerial direction: {aerial}")
        return self.request("short_hop_aerial", aerial=aerial, drift=_value(drift))

    def shield(self, duration: int = 8, analog: float = 1.0) -> PrimitiveRequest:
        return self.request(
            "shield",
            duration=max(1, min(int(duration), 90)),
            analog=max(0.0, min(float(analog), 1.0)),
        )

    def spot_dodge(self) -> PrimitiveRequest:
        return self.request("spot_dodge")

    def ledge_getup(self, option: str = "normal") -> PrimitiveRequest:
        if option not in {"normal", "jump"}:
            raise ValueError("semantic-v1 ledge options are 'normal' and 'jump'")
        return self.request("ledge_getup", option=option)

    def directional_influence(
        self, direction: str | Direction = "center"
    ) -> PrimitiveRequest:
        return self.request("directional_influence", direction=_value(direction))

    def recover(self, target: str = "ledge") -> PrimitiveRequest:
        if target not in {"ledge", "stage"}:
            raise ValueError("recovery target must be 'ledge' or 'stage'")
        return self.request("recover", target=target)
