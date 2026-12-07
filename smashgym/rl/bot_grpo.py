"""GRPO-style self-play updates over coding bots.

The trainer generates MeleeAgent source, SmashBotEnv / `evaluate_bot` scores
it, and advantages weight a token-level logprob loss. Torch is optional so
unit tests can cover the math without a GPU.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from smashgym.rl.prime import render_prompt


def grpo_advantages(rewards: Sequence[float], eps: float = 1e-8) -> list[float]:
    """Group-relative advantages. A constant group is all zeros (no gradient)."""
    values = np.asarray(list(rewards), dtype=np.float64)
    if values.size == 0:
        return []
    if values.size == 1 or values.std() < eps:
        return [0.0] * int(values.size)
    scaled = (values - values.mean()) / (values.std() + eps)
    return [float(x) for x in scaled]


def train_prompt(observation: dict) -> list[dict[str, str]]:
    """Chat messages for one SmashBotEnv observation."""
    return render_prompt(observation, context="reset")


def flatten_prompt(messages: Sequence[dict[str, str]]) -> str:
    return "\n".join(f"{item['role']}: {item['content']}" for item in messages)


def completion_mean_logprob(
    logits, token_ids, prompt_length: int, pad_id: int | None = None
):
    """Mean log-prob of tokens after the prompt. `logits`/`token_ids` are [B, T, ...]."""
    import torch
    import torch.nn.functional as F

    logp = F.log_softmax(logits[:, :-1], dim=-1)
    target = token_ids[:, 1:]
    token_lp = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    positions = torch.arange(token_lp.shape[1], device=token_lp.device)
    completion = (positions >= max(0, prompt_length - 1)).expand_as(target)
    if pad_id is not None:
        completion = completion & (target != pad_id)
    denom = completion.sum(dim=1).clamp(min=1)
    return (token_lp * completion).sum(dim=1) / denom


def grpo_loss(logprobs, advantages):
    """Policy gradient: maximize logprob of better-than-group completions."""
    import torch

    logprobs = torch.as_tensor(logprobs, dtype=torch.float32)
    advantages = torch.as_tensor(
        advantages, dtype=torch.float32, device=logprobs.device
    )
    return -(advantages.detach() * logprobs).mean()
