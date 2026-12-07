"""Applying a raw action to a controller.

The button names here are libmelee's, and libmelee is a fork we pin by commit.
Getting one wrong used to surface as an AttributeError mid-match, which is why
these check the mapping itself and not just the behaviour.
"""

import pytest

pytest.importorskip("melee", reason="the controller wraps libmelee")

import melee  # noqa: E402

from smashgym.policy.base import (  # noqa: E402
    BUTTONS,
    C_STICK,
    MAIN_STICK,
    Controller,
    stick_label,
)
from smashgym.env.models import ButtonName, MeleeAction  # noqa: E402


class Recorder:
    """Stands in for melee.Controller, recording what it was told to do."""

    def __init__(self):
        self.analog = {}
        self.shoulder = {}
        self.pressed = set()
        self.released = set()
        self.flushes = 0

    def tilt_analog(self, button, x, y):
        self.analog[button] = (x, y)

    def press_shoulder(self, button, amount):
        self.shoulder[button] = amount

    def press_button(self, button):
        self.pressed.add(button)
        self.released.discard(button)

    def release_button(self, button):
        self.released.add(button)
        self.pressed.discard(button)

    def flush(self):
        self.flushes += 1


def wired() -> tuple[Controller, Recorder]:
    recorder = Recorder()
    return Controller(recorder), recorder


def test_every_button_we_name_exists_in_libmelee():
    for name, button in BUTTONS.items():
        assert isinstance(button, melee.Button), name
    assert MAIN_STICK is melee.Button.BUTTON_MAIN
    assert C_STICK is melee.Button.BUTTON_C  # not BUTTON_C_STICK


def test_the_action_button_names_all_map():
    """Anything the wire type accepts must be something we can actually press."""
    for name in ButtonName.__args__:
        assert name in BUTTONS


def test_apply_sets_both_sticks_and_the_shoulder():
    controller, recorder = wired()
    controller.apply(MeleeAction(main_x=1.0, main_y=0.25, c_x=0.0, c_y=0.5, shoulder=0.7))

    assert recorder.analog[MAIN_STICK] == (1.0, 0.25)
    assert recorder.analog[C_STICK] == (0.0, 0.5)
    assert recorder.shoulder[BUTTONS["L"]] == 0.7


def test_unlisted_buttons_are_released():
    """Otherwise a button pressed once would stay held for the rest of the match."""
    controller, recorder = wired()
    controller.apply(MeleeAction(buttons=["A", "Z"]))

    assert recorder.pressed == {BUTTONS["A"], BUTTONS["Z"]}
    assert BUTTONS["B"] in recorder.released
    assert BUTTONS["L"] in recorder.released


def test_releasing_happens_on_the_next_action():
    controller, recorder = wired()
    controller.apply(MeleeAction(buttons=["A"]))
    controller.apply(MeleeAction(buttons=["B"]))

    assert recorder.pressed == {BUTTONS["B"]}
    assert BUTTONS["A"] in recorder.released


@pytest.mark.parametrize(
    "x,y,expected",
    [
        (0.5, 0.5, "NEUTRAL"),
        (1.0, 0.5, "RIGHT"),
        (0.0, 0.5, "LEFT"),
        (0.5, 1.0, "UP"),
        (0.5, 0.0, "DOWN"),
        (1.0, 1.0, "RIGHT+UP"),
        (0.6, 0.6, "NEUTRAL"),  # inside the deadzone
    ],
)
def test_stick_labels(x, y, expected):
    assert stick_label(x, y) == expected


def test_an_attack_is_labelled_for_the_stats():
    controller, _ = wired()
    controller.apply(MeleeAction(main_x=1.0, buttons=["A"]))
    assert controller.last_attack == "RIGHT+A"


def test_a_c_stick_input_is_labelled_as_a_smash():
    controller, _ = wired()
    controller.apply(MeleeAction(c_x=0.0))
    assert controller.last_attack == "C-LEFT"


def test_moving_without_attacking_leaves_the_last_attack_alone():
    """Damage is attributed to the last attack, so movement must not clear it."""
    controller, _ = wired()
    controller.apply(MeleeAction(buttons=["A"]))
    controller.apply(MeleeAction(main_x=0.0))

    assert controller.last_input == "LEFT"
    assert controller.last_attack == "NEUTRAL+A"
