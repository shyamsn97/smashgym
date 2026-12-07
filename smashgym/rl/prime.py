"""Prime / Verifiers entrypoint for SmashBotEnv.

The env image runs Dolphin. This module only tells Prime how to talk to it:
render a prompt, extract a MeleeAgent from the completion, and (when Verifiers
is installed) wrap the OpenEnv server.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from smashgym.env.bot_env import coerce_bot_action, extract_bot_source

SYSTEM_PROMPT = """You write Super Smash Bros. Melee bots.

Return one complete Python module in a ```python fenced block.
The module must subclass smashgym.policy.MeleeAgent, expose a `character`
string property, and implement act(player_state, opponent_state, controller).
Only these controller methods are legal: press_button, press_with_direction,
tilt_main_stick, tilt_c_stick, shield.
"""


def render_prompt(observation, context: str = "reset", **kwargs) -> list[dict[str, str]]:
    """Turn a SmashBotEnv observation into chat messages for Prime."""
    del kwargs
    if isinstance(observation, dict):
        digest = observation.get("opponent_digest", "")
        pool_size = observation.get("pool_size", "")
        crashed = observation.get("crashed", "")
        summary = (
            f"Opponent digest: {digest}\n"
            f"Pool size: {pool_size}\n"
            f"Last match wins/losses/draws: "
            f"{observation.get('wins', 0)}/"
            f"{observation.get('losses', 0)}/"
            f"{observation.get('draws', 0)}\n"
            f"Crashed: {crashed}\n"
        )
    else:
        summary = str(observation)
    if context == "reset":
        content = (
            "Write a MeleeAgent that can win a self-play match against the "
            "opponent currently in the environment.\n\n"
            f"{summary}"
        )
    else:
        content = f"Match feedback:\n{summary}\nWrite an improved MeleeAgent."
    return [{"role": "user", "content": content}]


def completion_to_source(completion: Any) -> str:
    """Best-effort parse of a Verifiers/OpenEnv completion into bot source."""
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return extract_bot_source(str(last.get("content", "")))
        return extract_bot_source(str(last))
    return coerce_bot_action(completion)


def load_environment(
    games: int = 2,
    openenv_project: str | None = None,
    num_train_examples: int = 64,
    num_eval_examples: int = 16,
    seed: int = 0,
    max_turns: int = 1,
    **kwargs,
):
    """Verifiers `load_environment` for Prime eval / prime-rl."""
    try:
        from verifiers.envs.integrations.openenv_env import OpenEnvEnv
    except ImportError as error:
        raise ImportError(
            "prime extra is missing; pip install smashgym[prime] (and verifiers[openenv])"
        ) from error

    project = Path(openenv_project or Path(__file__).resolve().parents[2] / "environments" / "smashgym_bots" / "proj")
    return OpenEnvEnv(
        openenv_project=str(project),
        prompt_renderer=render_prompt,
        num_train_examples=num_train_examples,
        num_eval_examples=num_eval_examples,
        seed=seed,
        max_turns=max_turns,
        **kwargs,
    )
