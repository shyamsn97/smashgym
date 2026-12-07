#!/usr/bin/env python3
"""Whole-match REST client (optional).

The main interface is OpenEnv: see `examples/openenv_episode.py` and
`examples/rollout.py`. This script submits agent source to `/match`.

    modal deploy scripts/deploy_modal.py
    SMASHGYM_URL=https://<workspace>--smashgym-server.modal.run python examples/client_example.py
    python examples/client_example.py --local
"""

import asyncio
import os
import sys
import time

from smashgym.env.client import SmashGymClient, MatchConfig


RANDOM_AGENT = '''
import random
from smashgym.policy import MeleeAgent
from smashgym.env.models import DIRECTION, Button

class RandomAgent(MeleeAgent):

    @property
    def character(self) -> str:
        return "FOX"

    def act(self, player_state, opponent_state, controller):
        r = random.random()
        x_dir = random.choice([DIRECTION.LEFT, DIRECTION.RIGHT, DIRECTION.NEUTRAL])
        
        if r > 0.6:
            controller.press_with_direction(x_dir, DIRECTION.NEUTRAL, Button.A)
        elif r > 0.3:
            controller.press_with_direction(x_dir, DIRECTION.NEUTRAL, Button.B)
        else:
            controller.tilt_main_stick(x_dir, DIRECTION.NEUTRAL)
'''


AGGRESSIVE_AGENT = '''
import random
from smashgym.policy import MeleeAgent
from smashgym.env.models import DIRECTION, Button

class AggressiveAgent(MeleeAgent):

    @property
    def character(self) -> str:
        return "FALCO"

    def act(self, player_state, opponent_state, controller):
        my_x = player_state.position[0]
        opp_x = opponent_state.position[0]
        
        x_dir = DIRECTION.RIGHT if opp_x > my_x else DIRECTION.LEFT
        distance = abs(opp_x - my_x)
        
        if distance < 20:
            button = random.choice([Button.A, Button.B])
            controller.press_with_direction(x_dir, DIRECTION.NEUTRAL, button)
        else:
            controller.tilt_main_stick(x_dir, DIRECTION.NEUTRAL)
'''


async def run_single_match(client: SmashGymClient) -> None:
    """Run a single match between two agents."""
    print("\n" + "=" * 50)
    print("Running single match: RandomAgent vs AggressiveAgent")
    print("=" * 50)

    t0 = time.perf_counter()
    result = await client.run_match(
        agent1_code=RANDOM_AGENT,
        agent2_code=AGGRESSIVE_AGENT,
        num_frames=1800,
        stocks=4,
    )
    elapsed = time.perf_counter() - t0

    print(f"\nCompleted in {elapsed:.2f}s")
    print(result)


async def run_batch_matches(client: SmashGymClient, n: int = 16) -> None:
    """Run multiple matches concurrently."""
    print("\n" + "=" * 50)
    print(f"Running {n} matches concurrently")
    print("=" * 50)

    configs = [
        MatchConfig(
            agent1_code=RANDOM_AGENT,
            agent2_code=AGGRESSIVE_AGENT,
            num_frames=1800,
            stocks=4,
            save_replay=True,
            replay_dir="/data/replays/test/",
        )
        for _ in range(n)
    ]

    def on_progress(done: int, total: int):
        print(f"  {done}/{total} complete...", end="\r")

    t0 = time.perf_counter()
    results = await client.run_batch(configs, on_progress=on_progress)
    elapsed = time.perf_counter() - t0

    print(f"  {len(results)}/{n} complete" + " " * 20)
    print(f"\nAll {n} matches completed in {elapsed:.2f}s ({elapsed/n:.2f}s avg)")

    # Show results summary
    wins = {1: 0, 2: 0, None: 0}
    for r in results:
        wins[r.winner] += 1

    print(f"\nResults: P1 wins: {wins[1]}, P2 wins: {wins[2]}, Draws: {wins[None]}")

    # Show first result as example
    if results:
        print("\nExample result (Match 1):")
        print(results[0])


async def run_vs_cpu_matches(client: SmashGymClient, n: int = 4) -> None:
    """Run matches against Level 9 CPU."""
    print("\n" + "=" * 50)
    print(f"Running {n} matches vs Level 9 CPU")
    print("=" * 50)

    configs = [
        MatchConfig(
            agent1_code=RANDOM_AGENT,
            agent2_code=None,  # CPU opponent
            num_frames=1800,
            stocks=1,
            save_replay=True,
            replay_dir="/data/replays/cpu-test/",
        )
        for _ in range(n)
    ]

    def on_progress(done: int, total: int):
        print(f"  {done}/{total} complete...", end="\r")

    t0 = time.perf_counter()
    results = await client.run_batch(configs, on_progress=on_progress)
    elapsed = time.perf_counter() - t0

    print(f"  {len(results)}/{n} complete" + " " * 20)
    print(f"\nAll {n} CPU matches completed in {elapsed:.2f}s")

    # Show results
    agent_wins = sum(1 for r in results if r.winner == 1)
    cpu_wins = sum(1 for r in results if r.winner == 2)
    draws = sum(1 for r in results if r.winner is None)

    print(f"\nResults: Agent wins: {agent_wins}, CPU wins: {cpu_wins}, Draws: {draws}")

    # Show first result
    if results:
        print("\nExample result (Match 1):")
        print(results[0])


async def main():
    url = "http://localhost:8000" if "--local" in sys.argv else os.getenv("SMASHGYM_URL")
    if not url:
        raise SystemExit("set SMASHGYM_URL to your server, or pass --local")
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 16

    client = SmashGymClient(url)

    # Health check
    print(f"Connecting to {url}...")
    try:
        health = await client.health()
        print(f"Server healthy: {health}")
    except Exception as e:
        print(f"ERROR: Cannot connect to {url}: {e}")
        return

    # Run single match
    # await run_single_match(client)

    # Run batch matches
    await run_batch_matches(client, n)

    # Run vs CPU (uncomment to enable)
    # await run_vs_cpu_matches(client, n=4)

    print("\n" + "=" * 50)
    print("DONE")
    print("=" * 50)


if __name__ == "__main__":
    asyncio.run(main())
