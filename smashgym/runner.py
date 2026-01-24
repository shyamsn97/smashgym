import importlib.util
import uuid
from typing import Optional, Union

import melee

from smashgym.agent import Controller, MeleeAgent
from smashgym.dolphin import AI, Dolphin
from smashgym.models import MatchResult, PlayerState


def load_agent_module(
    code: str,
    module_name: str,
    start_tag: str = "# START-BLOCK",
    end_tag: str = "# END-BLOCK",
    language: str = "python",
) -> type:
    """
    Dynamically load agent code as a module.

    Extracts code from markdown format:
    # START-BLOCK
    ```python
    import ...
    class Agent:
        ...
    ```
    # END-BLOCK
    """
    import re

    # Extract content between start and end tags (handles whitespace/indentation)
    block_pattern = rf"^\s*{re.escape(start_tag)}\s*\n(.*?)\n\s*{re.escape(end_tag)}"
    block_match = re.search(block_pattern, code, re.DOTALL | re.MULTILINE)
    if block_match:
        code = block_match.group(1).strip()

    # Extract code from markdown code block ```python ... ```
    match = re.search(rf"```(?:{language})?\s*\n(.*?)```", code, re.DOTALL)
    if match:
        code = match.group(1)

    spec = importlib.util.spec_from_loader(module_name, loader=None)
    module = importlib.util.module_from_spec(spec)
    exec(code, module.__dict__)
    return module


class DolphinRunner:
    def __init__(
        self,
        dolphin_path: str,
        iso_path: str,
        stage: melee.Stage = melee.Stage.FINAL_DESTINATION,
        use_headless: bool = False,
        save_replay: bool = False,
        replay_dir: Optional[str] = None,
        stocks: int = 1,
        emulation_speed: float = 1,
        max_frames: int = 3600,
        enable_ffw: bool = False,
    ):
        self.dolphin_path = dolphin_path
        self.iso_path = iso_path
        self.stage = stage
        self.use_headless = use_headless
        self.save_replay = save_replay
        self.replay_dir = replay_dir
        self.stocks = stocks
        self.emulation_speed = emulation_speed
        self.max_frames = max_frames
        self.enable_ffw = enable_ffw

    def reset(
        self, character1: str, character2: str
    ) -> tuple[dict[str, PlayerState], dict[int, Controller]]:
        self._frames_played = 0
        self.starting_stocks = 0

        # Environment variables to help with macOS memory allocation issues
        env_vars = {
            "MallocNanoZone": "0",  # Disable nano malloc zone
            "DOLPHIN_JIT_REPORT_OFF": "1",  # Suppress JIT reports
        }

        # Convert character strings to melee.Character enums
        char1_enum = getattr(melee.Character, character1.upper())
        char2_enum = getattr(melee.Character, character2.upper())

        self.console = Dolphin(
            path=self.dolphin_path,
            iso=self.iso_path,
            players={1: AI(char1_enum), 2: AI(char2_enum)},
            stage=self.stage,
            headless=self.use_headless,
            blocking_input=True,
            save_replays=self.save_replay,
            replay_dir=self.replay_dir,
            emulation_speed=self.emulation_speed,
            enable_ffw=self.enable_ffw,
            env_vars=env_vars,
        )
        gamestate = self.console.step()
        player1_state = PlayerState.from_gamestate(gamestate, 1)
        player2_state = PlayerState.from_gamestate(gamestate, 2)
        self.starting_stocks = player1_state.stock
        return {1: player1_state, 2: player2_state}, {
            1: Controller(self.console.controllers[1]),
            2: Controller(self.console.controllers[2]),
        }

    def step(
        self, *args, **kwargs
    ) -> tuple[Optional[dict[str, PlayerState]], bool, int]:
        done = False
        winner = 0
        if self._frames_played >= self.max_frames:
            done = True
            return None, done, winner
        gamestate = self.console.step()
        if gamestate is None:
            done = True
            return None, done, winner
        # Skip countdown frames (negative frame numbers during "3, 2, 1, GO!")
        # but still process them - don't count toward frames_played
        if gamestate.frame < 0:
            return (
                {
                    1: PlayerState.from_gamestate(gamestate, 1),
                    2: PlayerState.from_gamestate(gamestate, 2),
                },
                False,
                0,
            )
        player1_state = PlayerState.from_gamestate(gamestate, 1)
        player2_state = PlayerState.from_gamestate(gamestate, 2)
        done, winner = self._terminate(player1_state, player2_state)
        self._frames_played += 1
        return {1: player1_state, 2: player2_state}, done, winner

    def _terminate(
        self, player1_state: PlayerState, player2_state: PlayerState
    ) -> tuple[bool, int]:
        winner = 0
        player1_win = False
        player2_win = False
        done = False
        if self.starting_stocks - player1_state.stock >= self.stocks:
            done = True
            player1_win = True
            winner = 1
        if self.starting_stocks - player2_state.stock >= self.stocks:
            done = True
            player2_win = True
            winner = 2
        if player1_win and player2_win:
            winner = 0
        return done, winner

    def run_match(
        self,
        agent1: Union[MeleeAgent, str],
        agent2: Optional[Union[MeleeAgent, str]] = None,
        agent1_class_name: str = "Agent",
        agent2_class_name: str = "Agent",
        max_frames: Optional[int] = None,
    ) -> MatchResult:
        """
        Run a full match with the given agents.

        Args:
            agent1: First agent - either a MeleeAgent instance or Python code string
            agent2: Second agent - either a MeleeAgent instance, Python code string,
                    or None for CPU opponent
            agent1_class_name: Class name to load if agent1 is a code string
            agent2_class_name: Class name to load if agent2 is a code string
            max_frames: Override max frames for this match (uses instance default if None)

        Returns:
            dict with keys: frames_played, winner, p1_damage_dealt, p2_damage_dealt
        """
        # Override max_frames if provided
        if max_frames is not None:
            self.max_frames = max_frames
        result = MatchResult(
            frames_played=0,
            winner=None,
            p1_damage_dealt=0.0,
            p2_damage_dealt=0.0,
        )

        try:
            # Load agents from code strings if needed
            job_id = str(uuid.uuid4())[:8]

            if isinstance(agent1, str):
                module1 = load_agent_module(agent1, f"agent1_{job_id}")
                Agent1Class = getattr(module1, agent1_class_name)
                agent1 = Agent1Class()

            if isinstance(agent2, str):
                module2 = load_agent_module(agent2, f"agent2_{job_id}")
                Agent2Class = getattr(module2, agent2_class_name)
                agent2 = Agent2Class()

            # Reset environment
            char2 = agent2.character if agent2 else "FOX"
            states, controllers = self.reset(agent1.character, char2)
            controller1 = controllers[1]
            controller2 = controllers[2]

            prev_damage = {1: 0.0, 2: 0.0}

            # Run match loop
            while True:
                states, done, winner = self.step()
                if done or states is None:
                    break

                result.frames_played += 1
                p1, p2 = states[1], states[2]

                # Track damage
                if p2.percent > prev_damage[2]:
                    result.p1_damage_dealt += p2.percent - prev_damage[2]
                if p1.percent > prev_damage[1]:
                    result.p2_damage_dealt += p1.percent - prev_damage[1]
                prev_damage[1], prev_damage[2] = p1.percent, p2.percent

                # Run agents
                agent1.act(p1, p2, controller1)
                if agent2 is not None:
                    agent2.act(p2, p1, controller2)
                controller1.flush()
                if agent2 is not None:
                    controller2.flush()

            result.winner = winner if winner else None

        finally:
            # Clean up Dolphin process
            if hasattr(self, "console") and self.console is not None:
                try:
                    self.console.stop()
                except Exception:
                    pass

        return result
