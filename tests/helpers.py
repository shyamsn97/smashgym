"""Shared fixtures for tests that need player states without an emulator."""

import melee

from smashgym.env.models import FACE_DIRECTION, PlayerState


def make_state(percent=0.0, stock=4, hitstun=0, x=0.0, y=0.0, **over) -> PlayerState:
    """A plausible player state. Override only what the assertion is about."""
    base = dict(
        position=(x, y),
        percent=percent,
        shield_strength=60.0,
        is_powershield=False,
        face_direction=FACE_DIRECTION.RIGHT,
        stock=stock,
        action=melee.enums.Action.STANDING,
        action_frame=0,
        invulnerable=False,
        invulnerability_left=0,
        hitlag_left=0,
        hitstun_frames_left=hitstun,
        jumps_left=2,
        on_ground=True,
        speed_air_x_self=0.0,
        speed_y_self=0.0,
        speed_x_attack=0.0,
        speed_y_attack=0.0,
        speed_ground_x_self=0.0,
        off_stage=False,
        ecb_right=(2.0, 0.0),
        ecb_left=(-2.0, 0.0),
        ecb_top=(0.0, 8.0),
        ecb_bottom=(0.0, 0.0),
    )
    base.update(over)
    return PlayerState(**base)
