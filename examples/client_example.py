#!/usr/bin/env python3
"""
Example client for the SmashGym Agent Server.

Usage:
    # First, start the server:
    docker-compose up server
    
    # Then run this client:
    python examples/client_example.py
"""

import time

import requests

SERVER_URL = "https://jesterlabs--smashgym-server.modal.run"


RANDOM_AGENT = '''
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
'''


AGGRESSIVE_AGENT = '''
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
'''


def submit_agent(code: str = RANDOM_AGENT, character: str = "FOX", num_frames: int = 1800):
    """Submit an agent to fight against CPU."""
    response = requests.post(
        f"{SERVER_URL}/submit",
        json={
            "code": code,
            "agent_class_name": "Agent",
            "character": character,
            "opponent_character": "FOX",
            "stage": "FINAL_DESTINATION",
            "num_frames": num_frames,
            "stocks": 1,
            "save_replay": False,
        },
    )
    return response.json()


def submit_match(
    agent1_code: str = RANDOM_AGENT,
    agent2_code: str = AGGRESSIVE_AGENT,
    num_frames: int = 1800,
    stocks: int = 1,
    save_replay: bool = True,
    replay_dir: str = "/data/replays",
):
    """Submit an agent vs agent match (async with job polling)."""
    response = requests.post(
        f"{SERVER_URL}/match",
        json={
            "agent1_code": agent1_code,
            "agent1_class_name": "Agent",
            "agent2_code": agent2_code,
            "agent2_class_name": "Agent",
            "agent1_character": "FOX",
            "agent2_character": "FALCO",
            "stage": "BATTLEFIELD",
            "num_frames": num_frames,
            "stocks": stocks,
            "save_replay": save_replay,
            "replay_dir": replay_dir,
            "headless": True,
            "emulation_speed": 1.0,
            "enable_ffw": True,
        },
    )
    return response.json()


def run_match(
    agent1_code: str = RANDOM_AGENT,
    agent2_code: str = AGGRESSIVE_AGENT,
    num_frames: int = 1800,
    stocks: int = 1,
    save_replay: bool = True,
    replay_dir: str = "/data/replays",
):
    """Run a match synchronously - better for serverless (Modal)."""
    response = requests.post(
        f"{SERVER_URL}/match/sync",
        json={
            "agent1_code": agent1_code,
            "agent1_class_name": "Agent",
            "agent2_code": agent2_code,
            "agent2_class_name": "Agent",
            "agent1_character": "FOX",
            "agent2_character": "FALCO",
            "stage": "BATTLEFIELD",
            "num_frames": num_frames,
            "stocks": stocks,
            "save_replay": save_replay,
            "replay_dir": replay_dir,
            "headless": True,
            "emulation_speed": 0,  # Max speed
            "enable_ffw": True,
        },
        timeout=300,  # 5 min timeout for long matches
    )
    return response.json()


def get_job_status(job_id: str):
    """Get the status of a job."""
    response = requests.get(f"{SERVER_URL}/job/{job_id}")
    return response.json()


def wait_for_job(job_id: str, timeout: int = 300):
    """Wait for a job to complete."""
    start = time.time()
    while time.time() - start < timeout:
        status = get_job_status(job_id)
        if status["status"] in ["completed", "failed", "cancelled"]:
            return status
        print(f"Job {job_id[:8]}... status: {status['status']}")
        time.sleep(2)
    raise TimeoutError(f"Job {job_id} did not complete in {timeout}s")


def main():
    # Check server health
    print("Checking server health...")
    try:
        health = requests.get(f"{SERVER_URL}/health").json()
        print(f"Server healthy: {health['workers']} workers available")
    except requests.exceptions.ConnectionError:
        print(f"ERROR: Cannot connect to server at {SERVER_URL}")
        print("Make sure to start the server first: docker-compose up server")
        return

    print("\n" + "=" * 50)
    print("Agent vs Agent Match (sync)")
    print("=" * 50)

    print("Running match...")
    result = run_match(RANDOM_AGENT, AGGRESSIVE_AGENT, num_frames=1800)
    print(f"\nResult: {result['status']}")
    if result.get("result"):
        r = result["result"]
        print(f"  Frames played: {r.get('frames_played', 0)}")
        print(f"  Agent1 damage: {r.get('p1_damage_dealt', 0):.1f}%")
        print(f"  Agent2 damage: {r.get('p2_damage_dealt', 0):.1f}%")
        print(f"  Winner: P{r.get('winner')}" if r.get('winner') else "  Winner: Draw")
    if result.get("result", {}).get("error"):
        print(f"  Error: {result['result']['error']}")
    if result.get("result", {}).get("traceback"):
        print(f"\nTraceback:\n{result['result']['traceback']}")


if __name__ == "__main__":
    main()
