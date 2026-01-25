#!/usr/bin/env python3
"""
Example client for the SmashGym Agent Server.

Usage:
    modal deploy scripts/deploy_modal.py
    python examples/client_example.py

    # Or locally:
    uvicorn smashgym.server:app --reload
    python examples/client_example.py --local
"""

import asyncio
import sys
import time

import httpx

SERVER_URL = "https://jesterlabs--smashgym-server.modal.run"


RANDOM_AGENT = '''
import random
from smashgym.agent import MeleeAgent
from smashgym.models import DIRECTION, Button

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
from smashgym.agent import MeleeAgent
from smashgym.models import DIRECTION, Button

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

MATCH_CONFIG = {
    "agent1_code": RANDOM_AGENT,
    "agent2_code": AGGRESSIVE_AGENT,
    "stage": "FINAL_DESTINATION",
    "num_frames": 600,
    "stocks": 1,
    "headless": True,
    "enable_ffw": True,
}


async def submit_all(client: httpx.AsyncClient, configs: list[dict]) -> list[str]:
    """Submit all, return future_ids immediately."""
    async def submit_one(config: dict) -> str:
        resp = await client.post("/submit", json=config)
        return resp.json()["future_id"]

    tasks = [submit_one(c) for c in configs]
    return await asyncio.gather(*tasks)


async def get_results(
    client: httpx.AsyncClient,
    future_ids: list[str],
    poll_interval: float = 0.5,
) -> list[dict]:
    """Poll all futures until complete."""
    results = {}
    pending = set(future_ids)

    while pending:
        tasks = {fid: client.get(f"/result/{fid}") for fid in pending}
        responses = await asyncio.gather(*tasks.values())

        for fid, resp in zip(tasks.keys(), responses):
            if resp.status_code != 200:
                print(f"\n  Error for {fid}: {resp.status_code} {resp.text}")
                results[fid] = {"status": "failed", "result": None}
                pending.discard(fid)
                continue
            future = resp.json()
            if future.get("status") in ("completed", "failed"):
                results[fid] = future
                pending.discard(fid)

        if pending:
            print(f"  {len(results)}/{len(future_ids)} complete, {len(pending)} pending...", end="\r")
            await asyncio.sleep(poll_interval)

    print(f"  {len(results)}/{len(future_ids)} complete" + " " * 20)
    return [results[fid] for fid in future_ids]


async def run_batch(url: str, n: int = 128) -> list[dict]:
    """Submit n futures, then poll for all results."""
    configs = [MATCH_CONFIG for _ in range(n)]

    async with httpx.AsyncClient(base_url=url, timeout=300.0) as client:
        # Phase 1: Submit all
        print(f"\nSubmitting {n} futures...")
        t0 = time.perf_counter()
        future_ids = await submit_all(client, configs)
        submit_time = time.perf_counter() - t0
        print(f"  Submitted {n} in {submit_time:.2f}s ({n/submit_time:.0f}/sec)")

        # Phase 2: Get results
        print(f"\nGetting results...")
        t0 = time.perf_counter()
        results = await get_results(client, future_ids)
        poll_time = time.perf_counter() - t0
        print(f"  All results in {poll_time:.2f}s")
    
    # Summary
    completed = sum(1 for r in results if r["status"] == "completed")
    failed = sum(1 for r in results if r["status"] == "failed")
    print(f"\nResults: {completed} completed, {failed} failed")
    
    return results


def format_result(data: dict) -> str:
    """Format a match result dict using MatchResult's __str__."""
    from smashgym.models import MatchResult

    result = MatchResult(**data)
    return str(result)


async def run_sync(url: str, n: int = 16) -> float:
    """Run n matches sequentially (sync), return total time."""
    print(f"\n{'='*50}")
    print(f"SYNC: Running {n} matches sequentially")
    print('='*50)

    start = time.perf_counter()
    async with httpx.AsyncClient(base_url=url, timeout=300.0) as client:
        for i in range(n):
            t0 = time.perf_counter()
            resp = await client.post("/match", json=MATCH_CONFIG)
            result = resp.json()
            elapsed = time.perf_counter() - t0
            print(f"\nMatch {i+1} ({elapsed:.2f}s):")
            print(format_result(result))

    total = time.perf_counter() - start
    print(f"\nSync total: {total:.2f}s ({total/n:.2f}s avg)")
    return total


async def run_async(url: str, n: int = 16) -> float:
    """Run n matches concurrently (async), return total time."""
    print(f"\n{'='*50}")
    print(f"ASYNC: Running {n} matches concurrently")
    print('='*50)

    start = time.perf_counter()
    results = await run_batch(url, n)
    total = time.perf_counter() - start

    for i, r in enumerate(results):
        if r.get("result"):
            print(f"\nMatch {i+1}:")
            print(format_result(r["result"]))

    print(f"\nAsync total: {total:.2f}s")
    return total


async def main():
    url = "http://localhost:8000" if "--local" in sys.argv else SERVER_URL
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 16

    # Health check
    print(f"Connecting to {url}...")
    async with httpx.AsyncClient(base_url=url, timeout=10.0) as client:
        try:
            health = (await client.get("/health")).json()
            print(f"Server healthy: {health}")
        except httpx.ConnectError:
            print(f"ERROR: Cannot connect to {url}")
            return

    # Run sync
    sync_time = await run_sync(url, n)

    # Run async
    async_time = await run_async(url, n)

    # Compare
    print(f"\n{'='*50}")
    print("COMPARISON")
    print('='*50)
    print(f"  Sync:  {sync_time:.2f}s")
    print(f"  Async: {async_time:.2f}s")
    print(f"  Speedup: {sync_time/async_time:.1f}x faster with async")


if __name__ == "__main__":
    asyncio.run(main())
