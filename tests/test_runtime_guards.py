"""M0 acceptance: agent code cannot hang or outspend its frame budget."""

import time

import pytest

from smashgym.env.engine import MatchTimeout, Watchdog

INFINITE = """
from smashgym.env.agent import MeleeAgent


class Hang(MeleeAgent):
    @property
    def character(self):
        return "FOX"

    def act(self, player_state, opponent_state, controller):
        while True:
            pass
"""

BROKEN = """
from smashgym.env.agent import MeleeAgent


class Broken(MeleeAgent):
    @property
    def character(self):
        return "FOX"

    def act(self, player_state, opponent_state, controller):
        raise ValueError("boom")
"""

FINE = """
from smashgym.env.agent import MeleeAgent
from smashgym.env.models import DIRECTION, Button


class Fine(MeleeAgent):
    @property
    def character(self):
        return "FOX"

    def act(self, player_state, opponent_state, controller):
        controller.tilt_main_stick(DIRECTION.RIGHT, DIRECTION.NEUTRAL)
"""


def test_watchdog_interrupts_an_infinite_loop():
    """Without this, one `while True:` in generated code pins a pool worker forever."""
    watchdog = Watchdog(0.25)
    watchdog.arm()
    started = time.perf_counter()
    try:
        with pytest.raises(MatchTimeout):
            while True:
                pass
    finally:
        watchdog.disarm()
    assert time.perf_counter() - started < 5.0


def test_watchdog_disarms_cleanly():
    watchdog = Watchdog(0.2)
    watchdog.arm()
    watchdog.disarm()
    time.sleep(0.4)  # would fire here if the timer were still live


def _validate():
    pytest.importorskip("melee", reason="libmelee not installed in this environment")
    from smashgym.env.agent import validate_agent

    return validate_agent


def test_validate_rejects_throwing_agents():
    validate_agent = _validate()

    assert validate_agent(FINE) is None
    assert "boom" in validate_agent(BROKEN)
    assert validate_agent("not python (") is not None
    assert validate_agent("x = 1") is not None  # no MeleeAgent subclass


def test_validate_catches_agents_that_never_act():
    lazy = FINE.replace(
        "controller.tilt_main_stick(DIRECTION.RIGHT, DIRECTION.NEUTRAL)", "pass"
    )
    assert _validate()(lazy) == "act() never touched the controller"


def test_load_agent_module_still_works():
    pytest.importorskip("melee", reason="libmelee not installed in this environment")
    from smashgym.env.agent import load_agent_module

    cls = load_agent_module(FINE, "fine_test")
    assert cls().character == "FOX"
