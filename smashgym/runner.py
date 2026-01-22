from typing import Optional

import melee

from smashgym.agent import Controller
from smashgym.dolphin import AI, Dolphin
from smashgym.models import PlayerState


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
