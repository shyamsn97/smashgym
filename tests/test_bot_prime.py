"""Prime prompt/completion helpers for SmashBotEnv. No Verifiers required."""

import pytest

pytest.importorskip("melee", reason="validate_agent needs libmelee")
pytest.importorskip("gymnasium", reason="SmashBotEnv is a gym.Env")

from smashgym.env.bot_env import SmashBotEnv, canonical_seed_source, extract_bot_source, match_quality
from smashgym.env.models import MatchResult, PlayerStats
from smashgym.rl.prime import SYSTEM_PROMPT, completion_to_source, render_prompt


SEED = canonical_seed_source()


def test_render_prompt_asks_for_a_melee_agent():
    messages = render_prompt(
        {
            "opponent_digest": "abc",
            "pool_size": 3,
            "wins": 1,
            "losses": 0,
            "draws": 0,
            "crashed": False,
        },
        context="reset",
    )
    assert messages[0]["role"] == "user"
    assert "MeleeAgent" in messages[0]["content"]
    assert "abc" in messages[0]["content"]
    assert "MeleeAgent" in SYSTEM_PROMPT


def test_completion_to_source_reads_chat_and_fences():
    source = completion_to_source(
        [{"role": "assistant", "content": "ok\n```python\nclass Fox(MeleeAgent):\n    pass\n```"}]
    )
    assert source == "class Fox(MeleeAgent):\n    pass"
    assert extract_bot_source(source) == source


def test_prime_completion_scores_through_smashbotenv(tmp_path):
    def backend(agent1, agent2, seed):
        return MatchResult(
            winner=1,
            p1=PlayerStats(kills=1, deaths=0, damage_dealt=20, damage_taken=5),
            p2=PlayerStats(kills=0, deaths=1, damage_dealt=10, damage_taken=20),
        )

    env = SmashBotEnv(pool_path=tmp_path / "pool.json", backend=backend)
    env.reset(seed=0)
    source = completion_to_source(
        [{"role": "assistant", "content": f"```python\n{SEED}\n```"}]
    )
    obs, reward, terminated, _, _ = env.step(source)
    assert terminated is True
    assert reward == match_quality(
        {
            "games": 2,
            "wins": 1,
            "losses": 1,
            "kills": 1,
            "deaths": 1,
            "damage_dealt_avg": 15.0,
            "damage_taken_avg": 12.5,
            "act_errors": 0,
            "crashes": 0,
            "invalid": False,
        }
    )
    env.close()
