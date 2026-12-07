"""GRPO helpers for Modal bot training. Torch is optional."""

import pytest

from smashgym.rl.bot_grpo import grpo_advantages, train_prompt


def test_grpo_advantages_are_zero_mean_unit_scale():
    adv = grpo_advantages([1.0, 2.0, 3.0, 4.0])
    assert abs(sum(adv)) < 1e-9
    assert abs(sum(a * a for a in adv) / len(adv) - 1.0) < 1e-6


def test_grpo_advantages_are_zero_when_the_group_is_flat():
    assert grpo_advantages([0.5, 0.5, 0.5]) == [0.0, 0.0, 0.0]
    assert grpo_advantages([1.0]) == [0.0]


def test_train_prompt_is_the_prime_reset_prompt():
    messages = train_prompt(
        {
            "opponent_digest": "deadbeef",
            "pool_size": 2,
            "wins": 0,
            "losses": 0,
            "draws": 0,
            "crashed": False,
        }
    )
    assert "MeleeAgent" in messages[0]["content"]
    assert "deadbeef" in messages[0]["content"]


def test_completion_mean_logprob_ignores_the_prompt():
    torch = pytest.importorskip("torch")
    from smashgym.rl.bot_grpo import completion_mean_logprob, grpo_loss

    vocab, batch, seq = 8, 2, 5
    prompt_length = 3
    token_ids = torch.randint(0, vocab, (batch, seq))
    logits = torch.zeros(batch, seq, vocab)
    for t in range(seq - 1):
        logits[:, t, :].fill_(-10.0)
        logits[range(batch), t, token_ids[:, t + 1]] = 10.0
    logp = completion_mean_logprob(logits, token_ids, prompt_length)
    assert logp.shape == (batch,)
    assert torch.all(logp > -1.0)
    loss = grpo_loss(logp, [1.0, -1.0])
    assert torch.isfinite(loss)
