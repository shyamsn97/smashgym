"""The client against a real server over a real socket.

Everything else stubs the transport; this does not. It is the only test that would
catch the client and server disagreeing about the wire format.
"""

import socket
import threading
import time

import pytest

pytest.importorskip("melee", reason="the environment needs libmelee")
pytest.importorskip("openenv", reason="the environment subclasses openenv")

import uvicorn  # noqa: E402
from openenv.core.env_server.http_server import create_app  # noqa: E402
from test_env import FakeRunner, quiet  # noqa: E402

import smashgym.env.gym as env_module  # noqa: E402
from smashgym.env import MeleeEnvironment  # noqa: E402
from smashgym.env.client import MeleeEnv  # noqa: E402
from smashgym.env.models import MeleeAction, MeleeObservation  # noqa: E402


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def server(monkeypatch):
    """A real uvicorn server whose emulator is scripted."""
    monkeypatch.setattr(env_module, "DolphinRunner", lambda **_: FakeRunner(quiet(300)))
    app = create_app(
        lambda: MeleeEnvironment(),
        MeleeAction,
        MeleeObservation,
        env_name="smashgym",
        max_concurrent_envs=2,
    )
    port = free_port()
    running = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=running.run, daemon=True)
    thread.start()

    deadline = time.monotonic() + 20
    while not running.started and time.monotonic() < deadline:
        time.sleep(0.05)
    if not running.started:
        pytest.fail("server did not start")

    yield f"http://127.0.0.1:{port}"

    running.should_exit = True
    thread.join(timeout=10)


def test_a_client_can_play_an_episode(server):
    with MeleeEnv(base_url=server) as env:
        result = env.reset(seed=3, episode_id="e2e")
        assert result.done is False
        assert result.observation.me is not None

        result = env.step(MeleeAction(main_x=1.0, buttons=["A"], hold_frames=8))
        assert result.observation.frame == 8
        assert result.observation.me.action is not None
        assert result.done is False

        state = env.state()
        assert state.episode_id == "e2e"
        assert state.frames == 8
        assert state.opponent == "cpu9"


def test_the_client_reads_done_and_reward_from_the_top_level(monkeypatch):
    """Regression guard: they are hoisted out of the nested observation, and a
    client reading the nested copy sees done=False for the whole episode."""
    monkeypatch.setattr(
        env_module, "DolphinRunner", lambda **_: FakeRunner(quiet(1) + [(None, True, 1)])
    )
    app = create_app(
        lambda: MeleeEnvironment(),
        MeleeAction,
        MeleeObservation,
        env_name="smashgym",
        max_concurrent_envs=1,
    )
    port = free_port()
    running = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=running.run, daemon=True)
    thread.start()
    while not running.started:
        time.sleep(0.05)

    try:
        with MeleeEnv(base_url=f"http://127.0.0.1:{port}") as env:
            env.reset()
            result = env.step(MeleeAction(hold_frames=4))
            assert result.done is True
            assert result.reward == pytest.approx(1.0)
            assert result.observation.done is True
            assert result.observation.reward == pytest.approx(1.0)
            assert result.observation.winner == 1
            assert result.metadata["reason"] == "match_end"
    finally:
        running.should_exit = True
        thread.join(timeout=10)


def test_http_url_is_derived_for_the_artifact_routes(server):
    with MeleeEnv(base_url=server) as env:
        assert env.http_url.startswith("http://127.0.0.1:")


def test_rollout_plays_until_done_or_max_steps(server):
    with MeleeEnv(base_url=server) as env:
        result, total = env.rollout(
            lambda _: MeleeAction(hold_frames=4),
            seed=1,
            max_steps=3,
            episode_id="rollout",
        )
        assert result.observation.frame == 12
        assert result.done is False
        assert isinstance(total, float)
