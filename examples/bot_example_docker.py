#!/usr/bin/python3
import signal
import sys
import os
import numpy as np
from smashgym.dolphin import Dolphin, AI
import melee

# This example is configured for running in Docker with EXI-AI Dolphin
# The Docker setup includes vladfi1's custom EXI-AI build optimized for fast training

# Configuration for Docker environment
DOLPHIN_PATH = os.getenv("DOLPHIN_PATH", "/opt/dolphin")
ISO_PATH = os.getenv("ISO_PATH", "/roms/Super Smash Bros. Melee (USA) (En,Ja) (v1.02).iso")
OUTPUTS_DIR = os.getenv("OUTPUTS_DIR", "/outputs")

# Set HEADLESS = True to run without graphics (for Docker/training)
HEADLESS = True
# Set BLOCKING = True for training (Dolphin waits for bot), False for real-time
BLOCKING = True
# Set FAST_FORWARD = True to run as fast as possible (for training)
FAST_FORWARD = True
# EMULATION_SPEED: 0 = unlimited, 1 = normal speed, 2 = 2x speed, etc.
EMULATION_SPEED = 0 if FAST_FORWARD else 1

# Bot agent class following the MultiShine pattern
class RandomBot:
    """
    Simple random bot agent.
    Replace the step() logic with your neural network or RL agent.
    """
    def __init__(self, port: int, controller):
        self._port = port
        self._controller = controller
    
    def step(self, gamestate):
        """Called each frame with the current gamestate"""
        if gamestate.frame < 0:
            return
        
        player = gamestate.players[self._port]
        
        # Random aggressive actions
        rand = np.random.random()
        
        if rand > 0.7:
            # Press A and move stick randomly
            x = np.random.choice([-1.0, -0.5, 0.0, 0.5, 1.0])
            y = np.random.choice([-1.0, -0.5, 0.0, 0.5, 1.0])
            self._controller.simple_press(x, y, melee.Button.BUTTON_A)
        elif rand > 0.5:
            # Press B (special moves)
            x = np.random.choice([-1.0, 0.0, 1.0])
            y = np.random.choice([-1.0, 0.0, 1.0])
            self._controller.simple_press(x, y, melee.Button.BUTTON_B)
        elif rand > 0.3:
            # Jump
            self._controller.simple_press(0.5, 0.5, melee.Button.BUTTON_Y)
        else:
            # Just move around
            x = np.random.uniform(-1.0, 1.0)
            y = np.random.uniform(-1.0, 1.0)
            self._controller.tilt_analog(melee.Button.BUTTON_MAIN, x, y)
        
        self._controller.flush()

def main():
    """Main function - required for multiprocessing on macOS"""
    
    print(f"Using Dolphin at: {DOLPHIN_PATH}")
    print(f"Using ISO at: {ISO_PATH}")
    print(f"Outputs directory: {OUTPUTS_DIR}")
    
    # Create players dict - both AI foxes
    players = {
        port: AI(melee.Character.FOX)
        for port in (1, 2)
    }
    
    # Create console (Dolphin instance) - handles everything automatically
    console = Dolphin(
        path=DOLPHIN_PATH,
        iso=ISO_PATH,
        players=players,
        stage=melee.Stage.YOSHIS_STORY,
        blocking_input=BLOCKING,
        headless=HEADLESS,
        save_replays=False,  # Don't save replays in headless training
        emulation_speed=EMULATION_SPEED,
    )
    
    # Create agent instances for each port
    agents = []
    for port in [1, 2]:
        agents.append(RandomBot(port, console.controllers[port]))
    
    # Signal handler for clean shutdown
    shutdown_count = [0]
    
    def signal_handler(sig, frame):
        shutdown_count[0] += 1
        
        if shutdown_count[0] == 1:
            print("\nShutting down cleanly... (press Ctrl+C again to force quit)")
            try:
                console.stop()
            except Exception as e:
                print(f"Error during shutdown: {e}")
            sys.exit(0)
        else:
            print("\nForce quitting!")
            os._exit(1)
    
    signal.signal(signal.SIGINT, signal_handler)
    
    print("Starting Melee with headless Dolphin...")
    print("Press Ctrl+C to stop")
    print("Dolphin will auto-navigate menus and start the match...")
    if FAST_FORWARD:
        print("Fast forward enabled - running at maximum speed!")
    
    frame_count = 0
    episode = 0
    total_frames = 0
    
    # Main loop - following run_multishine.py pattern
    while True:
        # Step to next frame
        gamestate = console.step()
        
        if gamestate is None:
            continue
        
        # Check if match ended/restarting
        if gamestate.frame < 0:
            if frame_count > 0:
                episode += 1
                print(f"\nEpisode {episode} finished after {frame_count} frames!")
                print(f"Total frames processed: {total_frames}")
            frame_count = 0
            continue
        
        # Call step() on each agent
        for agent in agents:
            agent.step(gamestate)
        
        frame_count += 1
        total_frames += 1
        
        # Print stats periodically
        if frame_count % 300 == 0:  # Every 5 seconds at 60fps
            print(f"Episode {episode}, Frame {frame_count}, Total: {total_frames}")
            for port, player in gamestate.players.items():
                print(f"  P{port}: {player.percent:.1f}% damage, action: {player.action.name}, pos: ({player.position.x:.1f}, {player.position.y:.1f})")
        
        # Optional: Stop after a certain number of frames for testing
        # if total_frames > 10000:
        #     print("\nReached frame limit, stopping...")
        #     console.stop()
        #     break

if __name__ == '__main__':
    main()
