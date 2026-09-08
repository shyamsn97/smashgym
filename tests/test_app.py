"""The environment over its real transport.

Drives an actual WebSocket session through OpenEnv's server so the marshalling is
exercised for real, with Dolphin replaced by a scripted runner. This is what
catches wire-level surprises that unit tests on the environment cannot: enum
encoding, and the fact that `done` and `reward` are hoisted out of the nested
observation.
"""

import json

import pytest

pytest.importorskip("melee", reason="the environment needs libmelee")
pytest.importorskip("openenv", reason="the environment subclasses openenv")

from fastapi.testclient import TestClient  # noqa: E402
from helpers import make_state  # noqa: E402
from openenv.core.env_server.http_server import create_app  # noqa: E402
from test_env import FakeRunner, quiet  # noqa: E402

import smashgym.env.gym as env_module  # noqa: E402
from smashgym.env import MeleeEnvironment  # noqa: E402
from smashgym.env.models import MeleeAction, MeleeObservation  # noqa: E402


@pytest.fixture
def session(monkeypatch):
    """A WebSocket session against a scripted match."""

    def connect(script=None, **kwargs):
        runner = FakeRunner(script if script is not None else quiet(200))
        monkeypatch.setattr(env_module, "DolphinRunner", lambda **_: runner)
        app = create_app(
            lambda: MeleeEnvironment(**kwargs),
            MeleeAction,
            MeleeObservation,
            env_name="smashgym",
            max_concurrent_envs=1,
        )
        return TestClient(app), runner

    return connect


def send(ws, message: dict) -> dict:
    ws.send_text(json.dumps(message))
    return json.loads(ws.receive_text())


def reset(ws, **data) -> dict:
    return send(ws, {"type": "reset", "data": data})


def step(ws, **action) -> dict:
    return send(ws, {"type": "step", "data": action})


def test_a_session_resets_steps_and_reports_state(session):
    client, _ = session()
    with client, client.websocket_connect("/ws") as ws:
        first = reset(ws, seed=7, episode_id="ws1")
        assert first["type"] == "observation"
        assert first["data"]["done"] is False

        after = step(ws, main_x=1.0, buttons=["A"], hold_frames=5)
        payload = after["data"]
        assert payload["observation"]["frame"] == 5

        state = send(ws, {"type": "state"})
        assert state["type"] == "state"
        assert state["data"]["episode_id"] == "ws1"
        assert state["data"]["step_count"] == 1
        assert state["data"]["frames"] == 5


def test_done_and_reward_are_hoisted_above_the_observation(session):
    """The server moves both out of the nested dict; a client reading the nested
    copy would see done=False forever."""
    client, _ = session(script=quiet(1) + [(None, True, 1)])
    with client, client.websocket_connect("/ws") as ws:
        reset(ws)
        payload = step(ws, hold_frames=4)["data"]

        assert payload["done"] is True
        assert payload["reward"] == pytest.approx(1.0)
        assert "done" not in payload["observation"]
        assert "reward" not in payload["observation"]


def test_player_state_crosses_the_wire_intact(session):
    client, _ = session()
    with client, client.websocket_connect("/ws") as ws:
        reset(ws)
        payload = step(ws, hold_frames=2)["data"]

        me = payload["observation"]["me"]
        assert isinstance(me["action"], int)  # the melee enum rides as its value
        assert me["face_direction"] == "right"

        rebuilt = MeleeObservation(
            done=payload["done"], reward=payload["reward"], **payload["observation"]
        )
        assert rebuilt.me.action == make_state().action
        assert rebuilt.frame == 2


def test_the_server_rejects_an_invalid_action(session):
    client, _ = session()
    with client, client.websocket_connect("/ws") as ws:
        reset(ws)
        response = step(ws, main_x=99.0)
        assert response["type"] == "error"


def test_schema_advertises_our_types(session):
    client, _ = session()
    with client:
        schema = client.get("/schema").json()
        assert "hold_frames" in json.dumps(schema)
        assert "opponent" in json.dumps(schema)


def test_each_connection_gets_its_own_match(session):
    """Sessions must not share an emulator; the id from one must not leak."""
    client, _ = session()
    with client:
        with client.websocket_connect("/ws") as first:
            reset(first, episode_id="alpha")
        with client.websocket_connect("/ws") as second:
            reset(second, episode_id="beta")
            state = send(second, {"type": "state"})
            assert state["data"]["episode_id"] == "beta"
