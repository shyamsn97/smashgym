"""The bot-as-action gym env and its OpenEnv wrapper.

Matches are replaced with a fake backend so these cover pool sampling, reward,
and port mirroring — not Dolphin.
"""

from pathlib import Path

import pytest

pytest.importorskip("melee", reason="validate_agent needs libmelee")
pytest.importorskip("gymnasium", reason="SmashBotEnv is a gym.Env")

import gymnasium as gym
import numpy as np

from smashgym.env.bot_env import (
    SmashBotEnv,
    canonical_seed_source,
    coerce_bot_action,
    extract_bot_source,
    match_quality,
    source_digest,
)
from smashgym.env.openenv import BotEnvironment
from smashgym.env.models import BotAction, MatchResult, PlayerStats


SEED = canonical_seed_source()
MUTANT = SEED + "\n# mutant\n"
INVALID = "this is not a MeleeAgent"


def winning_result() -> MatchResult:
    return MatchResult(
        winner=1,
        frames_played=600,
        p1=PlayerStats(
            kills=2, deaths=0, damage_dealt=40, damage_taken=10, act_errors=0
        ),
        p2=PlayerStats(
            kills=0, deaths=2, damage_dealt=10, damage_taken=40, act_errors=0
        ),
    )


def make_env(tmp_path: Path, backend=None, games=2, **kwargs) -> SmashBotEnv:
    return SmashBotEnv(
        games=games,
        pool_path=tmp_path / "pool.json",
        backend=backend or (lambda a1, a2, seed: winning_result()),
        **kwargs,
    )


def test_extract_bot_source_prefers_a_python_fence():
    completion = "sure\n```python\nclass A: ...\n```\nthanks"
    assert extract_bot_source(completion) == "class A: ..."
    assert coerce_bot_action({"source": completion}) == "class A: ..."
    assert coerce_bot_action(BotAction(source=SEED)).startswith("from smashgym")


def test_reset_samples_the_seed_and_obs_matches_space(tmp_path):
    env = make_env(tmp_path)
    obs, info = env.reset(seed=0)
    assert obs["opponent_digest"] == source_digest(SEED)
    assert int(obs["pool_size"]) == 1
    assert int(obs["wins"]) == 0
    assert env.observation_space.contains(obs)
    assert info["opponent_digest"] == obs["opponent_digest"]


def test_reset_seed_is_stable_for_a_fixed_pool(tmp_path):
    env = make_env(tmp_path)
    env.pool.admit(MUTANT, valid=True)
    first, _ = env.reset(seed=3)
    second, _ = env.reset(seed=3)
    assert first["opponent_digest"] == second["opponent_digest"]
    env.close()


def test_step_port_balances_and_admits(tmp_path):
    calls = []

    def backend(agent1, agent2, seed):
        calls.append((agent1, agent2, seed))
        return winning_result()

    env = make_env(tmp_path, backend=backend)
    env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(MUTANT)
    assert terminated is True
    assert truncated is False
    assert len(calls) == 2
    assert calls[0][0] == MUTANT and calls[0][1] == SEED
    assert calls[1][0] == SEED and calls[1][1] == MUTANT
    assert calls[0][2] == 0 and calls[1][2] == 1
    assert obs["wins"] == 1 and obs["losses"] == 1
    assert pytest.approx(float(reward), abs=1e-6) == 0.0
    assert int(obs["pool_size"]) == 2
    assert env.observation_space.contains(obs)
    later, _ = env.reset(seed=1)
    assert later["opponent_digest"] in {source_digest(SEED), source_digest(MUTANT)}


def test_invalid_bot_is_a_legal_action_with_crash_reward(tmp_path):
    calls = []

    def backend(agent1, agent2, seed):
        calls.append(1)
        return winning_result()

    env = make_env(tmp_path, backend=backend)
    env.reset(seed=0)
    obs, reward, terminated, _, info = env.step(INVALID)
    assert calls == []
    assert terminated is True
    assert reward == match_quality({"invalid": True, "crashes": 1, "wins": 0, "losses": 0, "kills": 0, "deaths": 0, "damage_dealt_avg": 0, "damage_taken_avg": 0, "act_errors": 0, "games": 0})
    assert int(obs["crashed"]) == 1
    assert info["validation_error"]
    # Poison source is stored so we do not retry it as a new digest, but it is
    # not sampled as an opponent.
    assert source_digest(INVALID) in env.pool.snapshot()["bots"]
    env.reset(seed=0)
    for _ in range(8):
        obs, _ = env.reset(seed=_)
        assert obs["opponent_digest"] != source_digest(INVALID)


def test_act_errors_penalize_quality():
    clean = {
        "games": 2,
        "wins": 2,
        "losses": 0,
        "kills": 2,
        "deaths": 0,
        "damage_dealt_avg": 50,
        "damage_taken_avg": 10,
        "act_errors": 0,
        "crashes": 0,
        "invalid": False,
    }
    dirty = dict(clean, act_errors=4)
    assert match_quality(dirty) == pytest.approx(match_quality(clean) - 1.0)


def test_gym_make_registers_bot_v0(tmp_path):
    env = gym.make(
        "smashgym/Bot-v0",
        backend=lambda a1, a2, seed: winning_result(),
        pool_path=tmp_path / "pool.json",
    )
    try:
        obs, _ = env.reset(seed=0)
        assert env.observation_space.contains(obs)
        obs, reward, terminated, truncated, _ = env.step(SEED)
        assert terminated is True
        assert np.isfinite(reward)
    finally:
        env.close()


def test_openenv_wire_reset_and_step(tmp_path):
    pytest.importorskip("openenv")
    from fastapi.testclient import TestClient
    from openenv.core.env_server.http_server import create_app

    from smashgym.env.models import BotAction, BotObservation

    app = create_app(
        lambda: BotEnvironment(
            pool_path=tmp_path / "pool.json",
            backend=lambda a1, a2, seed: winning_result(),
        ),
        BotAction,
        BotObservation,
        env_name="smashgym-bots",
        max_concurrent_envs=1,
    )
    client = TestClient(app)
    with client, client.websocket_connect("/ws") as ws:
        ws.send_text('{"type": "reset", "data": {"seed": 0}}')
        first = ws.receive_json()
        assert first["type"] == "observation"
        assert first["data"]["done"] is False
        ws.send_text(
            '{"type": "step", "data": {"source": ' + _json_source(MUTANT) + "}}"
        )
        after = ws.receive_json()
        payload = after["data"]
        assert payload["done"] is True
        assert payload["observation"]["pool_size"] == 2


def test_openenv_wrapper_one_step_episode(tmp_path):
    pytest.importorskip("openenv")
    env = BotEnvironment(
        pool_path=tmp_path / "pool.json",
        backend=lambda a1, a2, seed: winning_result(),
    )
    first = env.reset(seed=0, episode_id="bot1")
    assert first.done is False
    assert first.opponent_digest == source_digest(SEED)
    after = env.step(BotAction(source=MUTANT))
    assert after.done is True
    assert after.pool_size == 2
    assert env.state.episode_id == "bot1"
    env.close()


def test_evaluate_bot_does_not_admit_to_the_pool(tmp_path):
    from smashgym.env.bot_env import evaluate_bot

    calls = []

    def backend(agent1, agent2, seed):
        calls.append((agent1, agent2, seed))
        return winning_result()

    env = make_env(tmp_path, backend=backend)
    reward, stats, info = evaluate_bot(
        MUTANT, SEED, games=2, backend=backend, seed=3
    )
    assert len(calls) == 2
    assert calls[0][2] == 300 and calls[1][2] == 301
    assert stats["wins"] == 1 and stats["losses"] == 1
    assert env.pool.size() == 1
    assert info["reason"] == "match_end"
    assert reward == pytest.approx(0.0)


def test_reset_can_pin_the_opponent(tmp_path):
    env = make_env(tmp_path)
    env.pool.admit(MUTANT, valid=True)
    obs, info = env.reset(
        seed=0, options={"opponent_source": MUTANT, "opponent_digest": source_digest(MUTANT)}
    )
    assert obs["opponent_digest"] == source_digest(MUTANT)
    assert info["opponent_digest"] == source_digest(MUTANT)
    env.close()


def _json_source(source: str) -> str:
    import json

    return json.dumps(source)
