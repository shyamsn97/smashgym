"""RL training utilities and Prime-RL environment adapters for SmashGym."""

from smashgym.rl.bot_grpo import (
    completion_mean_logprob,
    flatten_prompt,
    grpo_advantages,
    grpo_loss,
    train_prompt,
)
from smashgym.rl.prime import load_environment, render_prompt

__all__ = [
    "completion_mean_logprob",
    "flatten_prompt",
    "grpo_advantages",
    "grpo_loss",
    "load_environment",
    "render_prompt",
    "train_prompt",
]
