#!/usr/bin/env python3
"""
Example client for the SmashGym Agent Server.

Compares sync vs async execution for 12 matches.

Usage:
    # First deploy the server:
    modal deploy scripts/deploy_modal.py
    
    # Then run this client:
    python examples/client_example.py

    # Or run locally:
    uvicorn smashgym.server:app --reload
    python examples/client_example.py --local
"""

import asyncio
import sys
import time

import httpx
import requests

SERVER_URL = "https://jesterlabs--smashgym-server.modal.run"


RANDOM_AGENT = '''
# START-BLOCK
```python
import random
from smashgym.agent import MeleeAgent
from smashgym.models import DIRECTION, Button

class Agent(MeleeAgent):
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
```
# END-BLOCK
'''


AGGRESSIVE_AGENT = '''
# START-BLOCK
```python
import random
from smashgym.agent import MeleeAgent
from smashgym.models import DIRECTION, Button

class Agent(MeleeAgent):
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
```
# END-BLOCK
'''

MATCH_CONFIG = {
    "agent1_code": RANDOM_AGENT,
    "agent1_class_name": "Agent",
    "agent2_code": AGGRESSIVE_AGENT,
    "agent2_class_name": "Agent",
    "stage": "FINAL_DESTINATION",
    "num_frames": 600,  # Short matches for timing test
    "stocks": 1,
    "headless": True,
    "enable_ffw": True,
}


def run_sync(url: str, n: int = 16) -> float:
    """Run n matches synchronously, return total time."""
    print(f"\n{'='*50}")
    print(f"SYNC: Running {n} matches sequentially")
    print('='*50)
    
    start = time.perf_counter()
    
    for i in range(n):
        t0 = time.perf_counter()
        response = requests.post(f"{url}/match", json=MATCH_CONFIG, timeout=300)
        result = response.json()
        elapsed = time.perf_counter() - t0
        winner = result.get("winner")
        print(f"  Match {i+1:2d}: {elapsed:5.2f}s | Winner: P{winner}" if winner else f"  Match {i+1:2d}: {elapsed:5.2f}s | Draw")
    
    total = time.perf_counter() - start
    print(f"\nSync total: {total:.2f}s ({total/n:.2f}s avg)")
    return total


async def run_async(url: str, n: int = 16) -> float:
    """Run n matches asynchronously, return total time."""
    print(f"\n{'='*50}")
    print(f"ASYNC: Running {n} matches concurrently")
    print('='*50)
    
    async def run_one(client: httpx.AsyncClient, i: int) -> dict:
        t0 = time.perf_counter()
        response = await client.post("/match", json=MATCH_CONFIG, timeout=300.0)
        elapsed = time.perf_counter() - t0
        result = response.json()
        result["_match_id"] = i
        result["_elapsed"] = elapsed
        return result
    
    start = time.perf_counter()
    
    async with httpx.AsyncClient(base_url=url) as client:
        tasks = [run_one(client, i) for i in range(n)]
        results = await asyncio.gather(*tasks)
    
    total = time.perf_counter() - start
    
    for r in sorted(results, key=lambda x: x["_match_id"]):
        i = r["_match_id"]
        elapsed = r["_elapsed"]
        winner = r.get("winner")
        print(f"  Match {i+1:2d}: {elapsed:5.2f}s | Winner: P{winner}" if winner else f"  Match {i+1:2d}: {elapsed:5.2f}s | Draw")
    
    print(f"\nAsync total: {total:.2f}s (all concurrent)")
    return total


async def main():
    url = "http://localhost:8000" if "--local" in sys.argv else SERVER_URL
    n = 16
    
    # Health check
    print(f"Connecting to {url}...")
    try:
        health = requests.get(f"{url}/health", timeout=10).json()
        print(f"Server healthy: {health}")
    except requests.exceptions.ConnectionError:
        print(f"ERROR: Cannot connect to {url}")
        return

    # Run sync
    sync_time = run_sync(url, n)
    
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
