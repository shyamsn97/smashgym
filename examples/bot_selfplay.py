#!/usr/bin/env python3
"""Prove SmashBotEnv is live self-play: admit a mutant, then sample it.

Fake backend by default (no Dolphin):

    python examples/bot_selfplay.py

Against a running bot server / local Dolphin:

    python examples/bot_selfplay.py --real --pool /tmp/smashgym-pool.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

from smashgym.env.bot_env import SmashBotEnv, canonical_seed_source, source_digest
from smashgym.env.models import MatchResult, PlayerStats


SEED = canonical_seed_source()
MUTANT = SEED.replace(
    "Compact Fox policy",
    "Slightly different Fox",
    1,
).replace("POINT_BLANK_GAP = 13.0", "POINT_BLANK_GAP = 15.0", 1)


def fake_backend(agent1: str, agent2: str, seed: int) -> MatchResult:
    del agent2
    mutant_on_p1 = "# slightly different" in agent1 or "Slightly different" in agent1
    winner = 1 if mutant_on_p1 or seed % 2 == 0 else 2
    return MatchResult(
        winner=winner,
        frames_played=120,
        p1=PlayerStats(kills=1, deaths=0, damage_dealt=30, damage_taken=10),
        p2=PlayerStats(kills=0, deaths=1, damage_dealt=10, damage_taken=30),
    )


def play(env: SmashBotEnv, source: str, seed: int, label: str) -> None:
    obs, _ = env.reset(seed=seed)
    print(
        f"{label}: vs {obs['opponent_digest'][:8]}…  pool={int(obs['pool_size'])}"
    )
    obs, reward, terminated, _, info = env.step(source)
    print(
        f"  reward={reward:.3f}  wins={int(obs['wins'])}  "
        f"losses={int(obs['losses'])}  crashed={int(obs['crashed'])}  "
        f"admitted={obs['candidate_digest'][:8]}…  done={terminated}  "
        f"reason={info.get('reason')}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="bot-selfplay-pool.json")
    parser.add_argument(
        "--real",
        action="store_true",
        help="run matches on local Dolphin or SMASHGYM_URL",
    )
    parser.add_argument("--games", type=int, default=2)
    args = parser.parse_args()

    backend = None if args.real else fake_backend
    env = SmashBotEnv(
        games=args.games,
        pool_path=Path(args.pool),
        backend=backend,
    )
    try:
        play(env, SEED, seed=0, label="seed")
        play(env, MUTANT, seed=1, label="mutant")
        obs, _ = env.reset(seed=2)
        print(
            f"later sample: {obs['opponent_digest'][:8]}…  "
            f"pool={int(obs['pool_size'])}  "
            f"mutant_in_pool={source_digest(MUTANT)[:8]}"
        )
        assert int(obs["pool_size"]) >= 2
    finally:
        env.close()


if __name__ == "__main__":
    main()
