"""The gym env and the OpenEnv wrapper on top of it.

Dolphin is replaced with a scripted runner so these run anywhere. What they cover
is the environment's own logic — frame holding, reward accumulation, terminal
handling — not the emulator.
"""

import json

import pytest

pytest.importorskip("melee", reason="the environment needs libmelee")
pytest.importorskip("gymnasium", reason="SmashEnv is a gym.Env")
pytest.importorskip("openenv", reason="the OpenEnv wrapper subclasses openenv")

from helpers import make_state  # noqa: E402

import smashgym.env.gym as env_module  # noqa: E402
from smashgym.env import (  # noqa: E402
    MeleeEnvironment,
    Opponent,
    coerce_action,
    shaped_reward,
)
from smashgym.env.engine import FrameDelta  # noqa: E402
from smashgym.env.models import MeleeAction, MeleeObservation  # noqa: E402
from smashgym.env.opponent import IdleAgent  # noqa: E402


class FakeController:
    def __init__(self):
        self.last_attack = None
        self.applied = []
        self.flushes = 0

    def apply(self, action):
        self.applied.append(action)

    def flush(self):
        self.flushes += 1


class FakeRunner:
    """Replays a scripted list of (states, done, winner) tuples."""

    def __init__(self, script, stocks=4, max_frames=1000):
        self.script = list(script)
        self.stocks = stocks
        self.max_frames = max_frames
        self.starting_stocks = 4
        self.cpu_level = 9
        self.frames_played = 0
        self.closed = 0
        self.controllers = {}

    def reset(
        self, character1, character2, cpu_opponent=False, cpu_p1=False, cpu_p2=False
    ):
        self.characters = (character1, character2)
        if cpu_opponent:
            cpu_p2 = True
        self.cpu_opponent = cpu_p2
        self.controllers = {}
        if not cpu_p1:
            self.controllers[1] = FakeController()
        if not cpu_p2:
            self.controllers[2] = FakeController()
        return {1: make_state(), 2: make_state()}, self.controllers

    def step(self):
        if not self.script:
            return None, True, 0
        states, done, winner = self.script.pop(0)
        self.frames_played += 1
        return states, done, winner

    def determine_winner(self, p1, p2):
        if p1.stock > p2.stock:
            return 1
        return 2 if p2.stock > p1.stock else 0

    def close(self):
        self.closed += 1


def build(monkeypatch, script, **kwargs) -> tuple[MeleeEnvironment, FakeRunner]:
    runner = FakeRunner(script, max_frames=kwargs.pop("max_frames", 1000))
    monkeypatch.setattr(env_module, "DolphinRunner", lambda **_: runner)
    return MeleeEnvironment(**kwargs), runner


def quiet(n: int) -> list:
    """n frames where nothing happens."""
    return [({1: make_state(), 2: make_state()}, False, 0) for _ in range(n)]


def act(hold=1, **kwargs) -> MeleeAction:
    return MeleeAction(hold_frames=hold, **kwargs)


# --- reward ------------------------------------------------------------------


def test_reward_trades_percent_for_hundredths_of_a_point():
    delta = FrameDelta(damage_taken={1: 0.0, 2: 25.0})
    assert shaped_reward(delta) == 0.25

    delta = FrameDelta(damage_taken={1: 10.0, 2: 0.0})
    assert shaped_reward(delta) == -0.10


def test_a_stock_outweighs_a_percent():
    taking = FrameDelta(stocks_lost={1: 0, 2: 1})
    losing = FrameDelta(stocks_lost={1: 1, 2: 0})
    assert shaped_reward(taking) == 1.0
    assert shaped_reward(losing) == -1.0


# --- reset / step ------------------------------------------------------------


def test_reset_returns_a_live_first_frame(monkeypatch):
    env, runner = build(monkeypatch, quiet(5))
    obs = env.reset(seed=1, episode_id="ep1")

    assert isinstance(obs, MeleeObservation)
    assert obs.done is False and obs.reward == 0.0
    assert obs.me is not None and obs.opponent is not None
    assert env.state.episode_id == "ep1"
    assert runner.characters == ("FOX", "FOX")
    assert runner.cpu_opponent is True  # default opponent is the in-game CPU


def test_one_step_advances_hold_frames_of_melee(monkeypatch):
    env, runner = build(monkeypatch, quiet(20))
    env.reset()
    obs = env.step(act(hold=6))

    assert obs.frame == 6
    assert env.state.step_count == 1
    assert env.state.frames == 6


def test_the_action_is_applied_once_and_held(monkeypatch):
    env, runner = build(monkeypatch, quiet(20))
    env.reset()
    env.step(act(hold=4, main_x=1.0, buttons=["A"]))

    controller = runner.controllers[1]
    assert len(controller.applied) == 1
    assert controller.applied[0].main_x == 1.0
    assert controller.flushes == 4  # re-sent each frame while held


def test_damage_across_held_frames_accumulates_into_one_reward(monkeypatch):
    script = [
        ({1: make_state(), 2: make_state(percent=5.0)}, False, 0),
        ({1: make_state(), 2: make_state(percent=12.0)}, False, 0),
        ({1: make_state(percent=2.0), 2: make_state(percent=12.0)}, False, 0),
    ]
    env, _ = build(monkeypatch, script)
    env.reset()
    obs = env.step(act(hold=3))

    assert obs.reward == pytest.approx(0.10)  # 12 dealt, 2 taken
    assert env.state.total_reward == pytest.approx(0.10)

    # The deltas must cover the whole hold, not just its last frame, or the
    # reward cannot be recomputed from them.
    assert obs.metadata["damage_dealt"] == pytest.approx(12.0)
    assert obs.metadata["damage_taken"] == pytest.approx(2.0)


def test_step_before_reset_is_an_error(monkeypatch):
    env, _ = build(monkeypatch, quiet(5))
    with pytest.raises(RuntimeError, match="reset"):
        env.step(act())


# --- termination -------------------------------------------------------------


def test_winning_ends_the_episode_with_a_point(monkeypatch):
    script = quiet(2) + [(None, True, 1)]
    env, runner = build(monkeypatch, script)
    env.reset()
    env.step(act(hold=2))
    obs = env.step(act(hold=4))

    assert obs.done is True
    assert obs.winner == 1
    assert obs.reward == pytest.approx(1.0)
    assert obs.metadata["reason"] == "match_end"
    assert runner.closed >= 1


def test_losing_costs_a_point(monkeypatch):
    env, _ = build(monkeypatch, [(None, True, 2)])
    env.reset()
    obs = env.step(act())
    assert obs.reward == pytest.approx(-1.0)
    assert obs.winner == 2


def test_a_draw_is_worth_nothing(monkeypatch):
    env, _ = build(monkeypatch, [(None, True, 0)])
    env.reset()
    obs = env.step(act())
    assert obs.reward == 0.0
    assert obs.winner == 0


def test_a_frame_limit_stop_is_labelled_as_one(monkeypatch):
    """OpenEnv has no `truncated`, so the reason has to ride in metadata."""
    env, runner = build(monkeypatch, quiet(3) + [(None, True, 0)], max_frames=3)
    env.reset()
    obs = env.step(act(hold=10))

    assert obs.done is True
    assert obs.metadata["reason"] == "frame_limit"


def test_stepping_a_finished_episode_is_an_error(monkeypatch):
    env, _ = build(monkeypatch, [(None, True, 1)])
    env.reset()
    env.step(act())
    with pytest.raises(RuntimeError, match="over"):
        env.step(act())


def test_reset_starts_a_clean_episode(monkeypatch):
    env, _ = build(monkeypatch, quiet(30))
    env.reset(episode_id="first")
    env.step(act(hold=3))

    runner = FakeRunner(quiet(30))
    monkeypatch.setattr(env_module, "DolphinRunner", lambda **_: runner)
    env.reset(episode_id="second")

    assert env.state.episode_id == "second"
    assert env.state.step_count == 0
    assert env.state.frames == 0
    assert env.state.total_reward == 0.0


# --- saving ------------------------------------------------------------------


def test_closing_an_unfinished_episode_still_saves_it(tmp_path, monkeypatch):
    """A rollout usually stops on the caller's step budget, not on a lost stock.
    Those used to leave a replay on disk with no stats to read it against."""
    env, runner = build(monkeypatch, quiet(30), save=True, artifact_root=tmp_path)
    env.reset(episode_id="partial")
    env.step(act(hold=3))
    env.close()

    saved = {p.name for p in (tmp_path / "partial").iterdir()}
    assert saved == {"match.json"}
    assert runner.closed == 1
    assert env.result() is not None


def test_an_episode_is_only_finalised_once(tmp_path, monkeypatch):
    """close() runs on teardown and again from the next reset()."""
    env, runner = build(
        monkeypatch, [(None, True, 1)], save=True, artifact_root=tmp_path
    )
    env.reset(episode_id="done")
    env.step(act())
    result = env.result()

    env.close()
    env.close()

    assert env.result() is result
    assert runner.closed == 2  # once to flush the replay, once on teardown


# --- opponents ---------------------------------------------------------------


def test_a_scripted_opponent_acts_on_every_held_frame(monkeypatch):
    env, runner = build(monkeypatch, quiet(10), opponent="idle")
    env.reset()
    env.step(act(hold=5))

    assert runner.cpu_opponent is False
    assert runner.controllers[2].flushes == 5


def test_an_opponent_that_throws_does_not_end_the_episode(monkeypatch):
    class Angry(IdleAgent):
        def act(self, *args):
            raise ValueError("boom")

    env, _ = build(monkeypatch, quiet(4), opponent="idle")
    env.reset()
    env.env._opponent.agent = Angry()
    obs = env.step(act(hold=3))

    assert obs.done is False
    assert env.env._opponent_errors == 3


@pytest.mark.parametrize(
    "spec,cpu,level", [("cpu", True, 9), ("cpu1", True, 1), ("cpu7", True, 7)]
)
def test_cpu_opponent_specs(spec, cpu, level):
    opponent = Opponent.parse(spec)
    assert opponent.cpu is cpu and opponent.level == level


@pytest.mark.parametrize("spec", ["cpu0", "cpu10", "nonsense", ""])
def test_bad_opponent_specs_are_rejected(spec):
    with pytest.raises(ValueError):
        Opponent.parse(spec)


def test_an_agent_opponent_brings_its_own_character():
    code = """
from smashgym.policy import MeleeAgent

class Camper(MeleeAgent):
    @property
    def character(self):
        return "MARTH"

    def act(self, me, them, controller):
        pass
"""
    opponent = Opponent.parse(f"agent:{code}")
    assert opponent.character == "MARTH"
    assert opponent.cpu is False and opponent.agent is not None


# --- the wire ----------------------------------------------------------------


def test_an_observation_survives_a_round_trip(monkeypatch):
    """Everything the server sends must rebuild on a client, enum states included."""
    env, _ = build(monkeypatch, quiet(3))
    obs = env.reset()
    obs = env.step(act(hold=2))

    payload = json.loads(obs.model_dump_json())
    back = MeleeObservation(**payload)

    assert back.frame == obs.frame
    assert back.me.action == obs.me.action
    assert back.me.position == obs.me.position
    assert back.reward == obs.reward


def test_state_survives_a_round_trip(monkeypatch):
    env, _ = build(monkeypatch, quiet(3), opponent="cpu5")
    env.reset(episode_id="wire")
    env.step(act())

    from smashgym.env.models import MeleeState

    state = env.state
    back = MeleeState(**json.loads(state.model_dump_json()))
    assert back == state
    assert back.opponent == "cpu5"


def test_gym_reset_and_step_return_the_five_tuple(monkeypatch):
    env, _ = build(monkeypatch, quiet(20))
    gym = env.env
    obs, info = gym.reset(seed=1, options={"episode_id": "gym1"})

    assert obs["me"] is not None and obs["opponent"] is not None
    assert obs["winner"] is None
    assert info["episode_id"] == "gym1"

    obs, reward, terminated, truncated, info = gym.step(act(hold=4))
    assert obs["frame"] == 4
    assert terminated is False and truncated is False
    assert reward == 0.0


def test_gym_frame_limit_is_truncated_not_terminated(monkeypatch):
    env, _ = build(monkeypatch, quiet(3) + [(None, True, 0)], max_frames=3)
    gym = env.env
    gym.reset()
    obs, reward, terminated, truncated, info = gym.step(act(hold=10))

    assert truncated is True
    assert terminated is False
    assert info["reason"] == "frame_limit"


def test_gym_match_end_is_terminated(monkeypatch):
    env, _ = build(monkeypatch, [(None, True, 1)])
    gym = env.env
    gym.reset()
    obs, reward, terminated, truncated, info = gym.step(act())

    assert terminated is True
    assert truncated is False
    assert reward == pytest.approx(1.0)
    assert info["reason"] == "match_end"


def test_a_gym_action_sample_coerces_to_melee_action():
    import numpy as np

    action = coerce_action(
        {
            "main_x": np.float32(1.0),
            "main_y": np.float32(0.5),
            "c_x": np.float32(0.5),
            "c_y": np.float32(0.5),
            "buttons": np.array([1, 0, 0, 0, 0, 0, 0]),
            "shoulder": np.float32(0.0),
            "hold_frames": np.int64(4),
        }
    )
    assert action.main_x == 1.0
    assert action.buttons == ["A"]
    assert action.hold_frames == 4


def test_actions_are_validated_at_the_boundary():
    with pytest.raises(ValueError):
        MeleeAction(main_x=1.5)
    with pytest.raises(ValueError):
        MeleeAction(hold_frames=0)
    with pytest.raises(ValueError):
        MeleeAction(buttons=["START"])  # pausing would stall the episode
    with pytest.raises(ValueError):
        MeleeAction(nonsense=1)  # Action forbids extras
