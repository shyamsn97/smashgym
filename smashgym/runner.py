import importlib.util
import uuid
from typing import Optional, Union

import melee

from smashgym.agent import Controller, MeleeAgent
from smashgym.dolphin import AI, Dolphin
from smashgym.models import ActionStat, InputStat, MatchResult, PlayerState


def load_agent_module(
    code: str,
    module_name: str,
    start_tag: str | None = None,
    end_tag: str | None = None,
    language: str | None = None,
) -> type[MeleeAgent]:
    """
    Dynamically load agent code and return the MeleeAgent subclass.
    """
    import inspect
    import re

    # Extract content between start and end tags (handles whitespace/indentation)
    if start_tag is not None and end_tag is not None:
        block_pattern = (
            rf"^\s*{re.escape(start_tag)}\s*\n(.*?)\n\s*{re.escape(end_tag)}"
        )
        block_match = re.search(block_pattern, code, re.DOTALL | re.MULTILINE)
        if block_match:
            code = block_match.group(1).strip()

    if language is not None:
        # Extract code from markdown code block ```python ... ```
        match = re.search(rf"```(?:{language})?\s*\n(.*?)```", code, re.DOTALL)
        if match:
            code = match.group(1)

    spec = importlib.util.spec_from_loader(module_name, loader=None)
    module = importlib.util.module_from_spec(spec)
    exec(code, module.__dict__)

    # Find the MeleeAgent subclass
    for name, obj in inspect.getmembers(module, inspect.isclass):
        if issubclass(obj, MeleeAgent) and obj is not MeleeAgent:
            return obj

    raise ValueError("No MeleeAgent subclass found in code")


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
        done = False
        p1_lost = self.starting_stocks - player1_state.stock >= self.stocks
        p2_lost = self.starting_stocks - player2_state.stock >= self.stocks

        if p1_lost or p2_lost:
            done = True
            if p1_lost and p2_lost:
                winner = 0  # Draw
            elif p1_lost:
                winner = 2  # P1 lost stocks -> P2 wins
            else:
                winner = 1  # P2 lost stocks -> P1 wins
        return done, winner

    def run_match(
        self,
        agent1: Union[MeleeAgent, str],
        agent2: Optional[Union[MeleeAgent, str]] = None,
        job_id: str | None = None,
        max_frames: Optional[int] = None,
    ) -> MatchResult:
        """
        Run a full match with the given agents.

        Args:
            agent1: First agent - either a MeleeAgent instance or Python code string
            agent2: Second agent - either a MeleeAgent instance, Python code string,
                    or None for CPU opponent
            max_frames: Override max frames for this match (uses instance default if None)

        Returns:
            MatchResult with frames_played, winner, and PlayerStats for p1/p2
        """
        import math

        # Override max_frames if provided
        if max_frames is not None:
            self.max_frames = max_frames

        from collections import defaultdict

        # Initialize stats tracking
        stats = {
            1: {
                "airborne": 0,
                "offstage": 0,
                "shield": 0,
                "hitstun": 0,
                "invuln": 0,
                "total_dist": 0.0,
                "total_speed": 0.0,
                "prev_stocks": 0,
                "kills": 0,
                "deaths": 0,
            },
            2: {
                "airborne": 0,
                "offstage": 0,
                "shield": 0,
                "hitstun": 0,
                "invuln": 0,
                "total_dist": 0.0,
                "total_speed": 0.0,
                "prev_stocks": 0,
                "kills": 0,
                "deaths": 0,
            },
        }
        prev_damage = {1: 0.0, 2: 0.0}
        damage_dealt = {1: 0.0, 2: 0.0}
        frames_counted = 0

        # Input tracking: {input_name: {"count": N, "damage": D, "hits": H}}
        input_stats = {
            1: defaultdict(lambda: {"count": 0, "damage": 0.0, "hits": 0}),
            2: defaultdict(lambda: {"count": 0, "damage": 0.0, "hits": 0}),
        }

        # Action state tracking: {action_name: {"count": N, "damage": D, "hits": H}}
        action_stats = {
            1: defaultdict(lambda: {"count": 0, "damage": 0.0, "hits": 0}),
            2: defaultdict(lambda: {"count": 0, "damage": 0.0, "hits": 0}),
        }

        result = MatchResult()

        try:
            # Load agents from code strings if needed
            if job_id is None:
                job_id = str(uuid.uuid4())[:8]

            if isinstance(agent1, str):
                Agent1Class = load_agent_module(agent1, f"agent1_{job_id}")
                agent1 = Agent1Class()

            if isinstance(agent2, str):
                Agent2Class = load_agent_module(agent2, f"agent2_{job_id}")
                agent2 = Agent2Class()

            # Reset environment
            char1 = agent1.character
            char2 = agent2.character if agent2 else "FOX"
            states, controllers = self.reset(char1, char2)
            controller1 = controllers[1]
            controller2 = controllers[2]

            # Store characters for result
            result.p1.character = char1
            result.p2.character = char2

            # Track starting stocks
            stats[1]["prev_stocks"] = states[1].stock
            stats[2]["prev_stocks"] = states[2].stock

            # Run match loop
            while True:
                states, done, winner = self.step()
                if done or states is None:
                    break

                frames_counted += 1
                p1, p2 = states[1], states[2]

                # Track attack inputs from controllers (only button presses and c-stick)
                for pid, ctrl in [(1, controller1), (2, controller2)]:
                    if ctrl.last_attack:
                        input_stats[pid][ctrl.last_attack]["count"] += 1

                # Track action states (what move the character is in)
                for pid, ps in [(1, p1), (2, p2)]:
                    action_stats[pid][ps.action.name]["count"] += 1

                # Track damage dealt and attribute to attacker's input and action
                if p2.percent > prev_damage[2]:
                    dmg = p2.percent - prev_damage[2]
                    damage_dealt[1] += dmg
                    # Attribute damage to P1's last attack input
                    if controller1.last_attack:
                        input_stats[1][controller1.last_attack]["damage"] += dmg
                        input_stats[1][controller1.last_attack]["hits"] += 1
                    # Attribute damage to P1's current action state
                    action_stats[1][p1.action.name]["damage"] += dmg
                    action_stats[1][p1.action.name]["hits"] += 1
                if p1.percent > prev_damage[1]:
                    dmg = p1.percent - prev_damage[1]
                    damage_dealt[2] += dmg
                    # Attribute damage to P2's last attack input
                    if controller2.last_attack:
                        input_stats[2][controller2.last_attack]["damage"] += dmg
                        input_stats[2][controller2.last_attack]["hits"] += 1
                    # Attribute damage to P2's current action state
                    action_stats[2][p2.action.name]["damage"] += dmg
                    action_stats[2][p2.action.name]["hits"] += 1
                prev_damage[1], prev_damage[2] = p1.percent, p2.percent

                # Track deaths/kills (stock lost = death, opponent gets kill)
                if p1.stock < stats[1]["prev_stocks"]:
                    stats[1]["deaths"] += 1
                    stats[2]["kills"] += 1
                    stats[1]["prev_stocks"] = p1.stock
                if p2.stock < stats[2]["prev_stocks"]:
                    stats[2]["deaths"] += 1
                    stats[1]["kills"] += 1
                    stats[2]["prev_stocks"] = p2.stock

                # Track positioning stats
                for pid, ps in [(1, p1), (2, p2)]:
                    if not ps.on_ground:
                        stats[pid]["airborne"] += 1
                    if ps.off_stage:
                        stats[pid]["offstage"] += 1
                    if ps.shield_strength < 60:  # Shielding (full shield = 60)
                        stats[pid]["shield"] += 1
                    if ps.hitstun_frames_left > 0:
                        stats[pid]["hitstun"] += 1
                    if ps.invulnerable:
                        stats[pid]["invuln"] += 1

                    # Speed (combine all speed components)
                    speed = math.sqrt(
                        ps.speed_air_x_self**2
                        + ps.speed_y_self**2
                        + ps.speed_ground_x_self**2
                        + ps.speed_x_attack**2
                        + ps.speed_y_attack**2
                    )
                    stats[pid]["total_speed"] += speed

                # Distance between players
                dist = math.sqrt(
                    (p1.position[0] - p2.position[0]) ** 2
                    + (p1.position[1] - p2.position[1]) ** 2
                )
                stats[1]["total_dist"] += dist
                stats[2]["total_dist"] += dist

                # Run agents
                agent1.act(p1, p2, controller1)
                if agent2 is not None:
                    agent2.act(p2, p1, controller2)
                controller1.flush()
                if agent2 is not None:
                    controller2.flush()

            # Build result
            result.winner = winner if winner else None
            result.frames_played = frames_counted
            result.duration_seconds = frames_counted / 60.0

            # Populate player stats
            for pid, pstats in [(1, result.p1), (2, result.p2)]:
                ps = states[pid] if states else None
                s = stats[pid]
                n = max(frames_counted, 1)

                pstats.damage_dealt = damage_dealt[pid]
                pstats.damage_taken = damage_dealt[3 - pid]  # Opponent's damage dealt
                pstats.kills = s["kills"]
                pstats.deaths = s["deaths"]
                # Adjust stocks to match config (game starts with 4, we use self.stocks)
                stocks_lost = self.starting_stocks - (ps.stock if ps else 0)
                pstats.stocks_remaining = max(0, self.stocks - stocks_lost)
                pstats.final_percent = ps.percent if ps else 0.0

                pstats.airborne_pct = 100 * s["airborne"] / n
                pstats.offstage_pct = 100 * s["offstage"] / n
                pstats.shield_pct = 100 * s["shield"] / n
                pstats.hitstun_pct = 100 * s["hitstun"] / n
                pstats.invulnerable_pct = 100 * s["invuln"] / n

                pstats.avg_distance_to_opponent = s["total_dist"] / n
                pstats.avg_speed = s["total_speed"] / n

                # Build top damaging inputs (only inputs that dealt damage, sorted by damage)
                damaging_inputs = [
                    (name, data)
                    for name, data in input_stats[pid].items()
                    if data["hits"] > 0
                ]
                sorted_inputs = sorted(
                    damaging_inputs, key=lambda x: x[1]["damage"], reverse=True
                )[:5]
                pstats.top_inputs = [
                    InputStat(
                        input=input_name,
                        count=data["count"],
                        pct=100 * data["count"] / n,
                        damage=data["damage"],
                        hits=data["hits"],
                    )
                    for input_name, data in sorted_inputs
                ]

                # Build top damaging actions (only actions that dealt damage, sorted by damage)
                damaging_actions = [
                    (name, data)
                    for name, data in action_stats[pid].items()
                    if data["hits"] > 0
                ]
                sorted_actions = sorted(
                    damaging_actions, key=lambda x: x[1]["damage"], reverse=True
                )[:5]
                pstats.top_actions = [
                    ActionStat(
                        action=action_name,
                        count=data["count"],
                        pct=100 * data["count"] / n,
                        damage=data["damage"],
                        hits=data["hits"],
                    )
                    for action_name, data in sorted_actions
                ]

        finally:
            # Clean up Dolphin process
            if hasattr(self, "console") and self.console is not None:
                try:
                    self.console.stop()
                except Exception:
                    pass

        return result
