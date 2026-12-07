"""Complete match engine: emulator lifecycle, tracking, limits, and results."""

import math
import os
import signal
import time
import traceback
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Optional, Union

try:
    import melee

    from smashgym.policy.base import Controller, MeleeAgent, load_agent_module
    from smashgym.env.dolphin import AI, CPU, Dolphin
except ImportError:
    # Tracking and watchdogs remain testable in client-only installations.
    melee = None
    Controller = MeleeAgent = Any
    AI = CPU = Dolphin = None

    def load_agent_module(*args, **kwargs):
        raise RuntimeError("running matches requires the smashgym[server] extra")


from smashgym.env.models import (
    ActionStat,
    EventType,
    InputStat,
    MatchEvent,
    MatchResult,
    MeleeAction,
    PlayerState,
    PolicyEvent,
    PrimitiveStat,
    RuntimeManifest,
)

PLAYERS = (1, 2)
OTHER = {1: 2, 2: 1}
SD_THRESHOLD_FRAMES = 180
FULL_SHIELD = 60.0
MIN_COMBO_HITS = 2
TOP_N = 5
MIN_FRAMES_BEFORE_BUDGET = 60


class MatchTimeout(Exception):
    """Raised when a match exceeds its wall-clock allowance."""


class Watchdog:
    """Abort a match after a fixed wall-clock budget."""

    def __init__(self, seconds: float):
        self.seconds = seconds
        self._previous = None

    def _fire(self, signum, frame):
        raise MatchTimeout(f"match exceeded {self.seconds:.0f}s of wall clock")

    def arm(self) -> None:
        if self.seconds <= 0 or not hasattr(signal, "SIGALRM"):
            return
        try:
            self._previous = signal.signal(signal.SIGALRM, self._fire)
        except ValueError:
            self._previous = None
            return
        signal.setitimer(signal.ITIMER_REAL, self.seconds)

    def disarm(self) -> None:
        if self._previous is None:
            return
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, self._previous)
        self._previous = None

    def __enter__(self) -> "Watchdog":
        self.arm()
        return self

    def __exit__(self, *exc) -> None:
        self.disarm()


@dataclass
class FrameDelta:
    """Damage and stocks changed during one frame."""

    damage_taken: dict[int, float] = field(default_factory=lambda: {1: 0.0, 2: 0.0})
    stocks_lost: dict[int, int] = field(default_factory=lambda: {1: 0, 2: 0})

    def dealt(self, player: int) -> float:
        return self.damage_taken[OTHER[player]]

    def taken(self, player: int) -> float:
        return self.damage_taken[player]

    def __iadd__(self, other: "FrameDelta") -> "FrameDelta":
        for player in PLAYERS:
            self.damage_taken[player] += other.damage_taken[player]
            self.stocks_lost[player] += other.stocks_lost[player]
        return self


class EventTracker:
    """Build the match event timeline."""

    def __init__(self, names: dict[int, str]):
        self.names = names
        self.events: list[MatchEvent] = []

    def _add(
        self,
        event_type: EventType,
        frame: int,
        player: int,
        target: int | None = None,
        **details,
    ) -> None:
        self.events.append(
            MatchEvent(
                frame=frame,
                type=event_type,
                player=player,
                player_name=self.names[player],
                target=target,
                target_name=self.names[target] if target else "",
                **details,
            )
        )

    def damage(
        self,
        frame: int,
        attacker: int,
        target: int,
        damage: float,
        total_damage: float,
        action: str,
        attacker_pos: tuple[float, float],
        target_pos: tuple[float, float],
        input_name: str | None = None,
        is_edgeguard: bool = False,
    ) -> None:
        self._add(
            EventType.EDGEGUARD if is_edgeguard else EventType.DAMAGE,
            frame,
            attacker,
            target,
            damage=damage,
            total_damage=total_damage,
            action=action,
            input=input_name,
            position=attacker_pos,
            target_position=target_pos,
        )

    def kill(
        self,
        frame: int,
        killer: int,
        victim: int,
        action: str,
        victim_pos: tuple[float, float],
    ) -> None:
        self._add(
            EventType.KILL,
            frame,
            killer,
            victim,
            action=action,
            target_position=victim_pos,
        )

    def self_destruct(
        self, frame: int, player: int, position: tuple[float, float]
    ) -> None:
        self._add(EventType.SELF_DESTRUCT, frame, player, position=position)

    def combo_start(
        self, frame: int, attacker: int, target: int, target_pos: tuple[float, float]
    ) -> None:
        self._add(
            EventType.COMBO_START,
            frame,
            attacker,
            target,
            target_position=target_pos,
        )

    def combo_end(
        self,
        frame: int,
        attacker: int,
        target: int,
        hits: int,
        damage: float,
        target_pos: tuple[float, float],
    ) -> None:
        self._add(
            EventType.COMBO_END,
            frame,
            attacker,
            target,
            combo_count=hits,
            combo_damage=damage,
            target_position=target_pos,
        )


def _counter() -> defaultdict:
    return defaultdict(lambda: {"count": 0, "damage": 0.0, "hits": 0})


class MatchTracker:
    """Turn a stream of game states into stats and events."""

    def __init__(
        self,
        names: dict[int, str],
        starting_stocks: int,
        stocks: int | None = None,
    ):
        self.names = names
        self.starting_stocks = starting_stocks
        self.stocks = stocks
        self.frames = 0
        self.events = EventTracker(names)
        self._time = {
            player: dict.fromkeys(
                ("airborne", "offstage", "shield", "hitstun", "invuln"), 0
            )
            for player in PLAYERS
        }
        self._totals = {player: {"dist": 0.0, "speed": 0.0} for player in PLAYERS}
        self._kills = {1: 0, 2: 0}
        self._deaths = {1: 0, 2: 0}
        self._stocks = {1: starting_stocks, 2: starting_stocks}
        self._percent = {1: 0.0, 2: 0.0}
        self._dealt = {1: 0.0, 2: 0.0}
        self._inputs = {1: _counter(), 2: _counter()}
        self._actions = {1: _counter(), 2: _counter()}
        self._combo = {player: self._no_combo() for player in PLAYERS}
        self._was_hitstun = {1: False, 2: False}
        self._last_hit = {
            player: {"attacker": 0, "action": "", "frame": 0} for player in PLAYERS
        }

    @staticmethod
    def _no_combo() -> dict:
        return {
            "active": False,
            "start_frame": 0,
            "hits": 0,
            "damage": 0.0,
            "target": 0,
        }

    def observe(
        self,
        states: dict[int, PlayerState],
        attacks: dict[int, str | None] | None = None,
    ) -> FrameDelta:
        self.frames += 1
        attacks = attacks or {}
        delta = FrameDelta()

        for player, name in attacks.items():
            if name:
                self._inputs[player][name]["count"] += 1
        for player, state in states.items():
            self._actions[player][state.action.name]["count"] += 1

        self._score_damage(states, attacks, delta)
        self._close_combos(states)
        self._score_stocks(states, delta)
        self._accumulate_positions(states)
        return delta

    def _score_damage(
        self,
        states: dict[int, PlayerState],
        attacks: dict[int, str | None],
        delta: FrameDelta,
    ) -> None:
        for attacker in PLAYERS:
            target = OTHER[attacker]
            hit, hurt = states[attacker], states[target]
            if hurt.percent <= self._percent[target]:
                continue

            damage = hurt.percent - self._percent[target]
            delta.damage_taken[target] += damage
            self._dealt[attacker] += damage

            input_name = attacks.get(attacker) or None
            if input_name:
                self._inputs[attacker][input_name]["damage"] += damage
                self._inputs[attacker][input_name]["hits"] += 1
            self._actions[attacker][hit.action.name]["damage"] += damage
            self._actions[attacker][hit.action.name]["hits"] += 1

            self.events.damage(
                self.frames,
                attacker,
                target,
                damage,
                hurt.percent,
                hit.action.name,
                hit.position,
                hurt.position,
                input_name,
                hurt.off_stage,
            )
            self._last_hit[target] = {
                "attacker": attacker,
                "action": hit.action.name,
                "frame": self.frames,
            }

            combo = self._combo[attacker]
            if combo["active"]:
                combo["hits"] += 1
                combo["damage"] += damage
            else:
                self._combo[attacker] = {
                    "active": True,
                    "start_frame": self.frames,
                    "hits": 1,
                    "damage": damage,
                    "target": target,
                }
                self.events.combo_start(self.frames, attacker, target, hurt.position)

        for player in PLAYERS:
            self._percent[player] = states[player].percent

    def _close_combos(self, states: dict[int, PlayerState]) -> None:
        for attacker in PLAYERS:
            target = OTHER[attacker]
            hurt = states[target]
            in_hitstun = hurt.hitstun_frames_left > 0
            if (
                self._combo[attacker]["active"]
                and self._was_hitstun[target]
                and not in_hitstun
            ):
                self._end_combo(attacker, hurt.position)
        for player in PLAYERS:
            self._was_hitstun[player] = states[player].hitstun_frames_left > 0

    def _end_combo(self, attacker: int, target_pos: tuple[float, float]) -> None:
        combo = self._combo[attacker]
        if combo["hits"] >= MIN_COMBO_HITS:
            self.events.combo_end(
                self.frames,
                attacker,
                combo["target"],
                combo["hits"],
                combo["damage"],
                target_pos,
            )
        self._combo[attacker] = self._no_combo()

    def _score_stocks(self, states: dict[int, PlayerState], delta: FrameDelta) -> None:
        for victim in PLAYERS:
            state = states[victim]
            if state.stock >= self._stocks[victim]:
                continue

            killer = OTHER[victim]
            self._deaths[victim] += 1
            self._stocks[victim] = state.stock
            self._percent[victim] = 0.0
            delta.stocks_lost[victim] += 1

            hit = self._last_hit[victim]
            if hit["attacker"] == 0 or self.frames - hit["frame"] > SD_THRESHOLD_FRAMES:
                self.events.self_destruct(self.frames, victim, state.position)
            else:
                self._kills[killer] += 1
                self.events.kill(
                    self.frames, killer, victim, hit["action"], state.position
                )
            self._last_hit[victim] = {"attacker": 0, "action": "", "frame": 0}

            combo = self._combo[killer]
            if combo["active"] and combo["target"] == victim:
                self._end_combo(killer, state.position)

    def _accumulate_positions(self, states: dict[int, PlayerState]) -> None:
        for player, state in states.items():
            counters = self._time[player]
            counters["airborne"] += not state.on_ground
            counters["offstage"] += state.off_stage
            counters["shield"] += state.shield_strength < FULL_SHIELD
            counters["hitstun"] += state.hitstun_frames_left > 0
            counters["invuln"] += state.invulnerable
            self._totals[player]["speed"] += math.sqrt(
                state.speed_air_x_self**2
                + state.speed_y_self**2
                + state.speed_ground_x_self**2
                + state.speed_x_attack**2
                + state.speed_y_attack**2
            )

        gap = math.dist(states[1].position, states[2].position)
        for player in PLAYERS:
            self._totals[player]["dist"] += gap

    def _top(self, counts: dict, kind: type, key: str) -> list:
        scoring = [(name, values) for name, values in counts.items() if values["hits"]]
        scoring.sort(key=lambda item: item[1]["damage"], reverse=True)
        frames = max(self.frames, 1)
        return [
            kind(
                **{key: name},
                count=values["count"],
                pct=100 * values["count"] / frames,
                damage=values["damage"],
                hits=values["hits"],
            )
            for name, values in scoring[:TOP_N]
        ]

    def fill(
        self,
        result: MatchResult,
        final: dict[int, PlayerState] | None,
        slow_frames: dict[int, int],
        act_errors: dict[int, int],
    ) -> MatchResult:
        result.frames_played = self.frames
        result.duration_seconds = self.frames / 60.0
        result.events = self.events.events
        frames = max(self.frames, 1)

        for player, stats in ((1, result.p1), (2, result.p2)):
            state = final[player] if final else None
            counters = self._time[player]
            stats.damage_dealt = self._dealt[player]
            stats.damage_taken = self._dealt[OTHER[player]]
            stats.kills = self._kills[player]
            stats.deaths = self._deaths[player]
            if self.stocks is not None:
                lost = self.starting_stocks - (state.stock if state else 0)
                stats.stocks_remaining = max(0, self.stocks - lost)
            else:
                stats.stocks_remaining = state.stock if state else 0
            stats.final_percent = state.percent if state else 0.0
            stats.airborne_pct = 100 * counters["airborne"] / frames
            stats.offstage_pct = 100 * counters["offstage"] / frames
            stats.shield_pct = 100 * counters["shield"] / frames
            stats.hitstun_pct = 100 * counters["hitstun"] / frames
            stats.invulnerable_pct = 100 * counters["invuln"] / frames
            stats.avg_distance_to_opponent = self._totals[player]["dist"] / frames
            stats.avg_speed = self._totals[player]["speed"] / frames
            stats.slow_frames = slow_frames.get(player, 0)
            stats.slow_frame_pct = 100 * stats.slow_frames / frames
            stats.act_errors = act_errors.get(player, 0)
            stats.top_inputs = self._top(self._inputs[player], InputStat, "input")
            stats.top_actions = self._top(self._actions[player], ActionStat, "action")
        return result


class DolphinRunner:
    """Own Dolphin and advance one configured match frame by frame."""

    def __init__(
        self,
        dolphin_path: str,
        iso_path: str,
        stage=None,
        use_headless: bool = False,
        save_replay: bool = False,
        replay_dir: Optional[str] = None,
        stocks: int | None = None,
        emulation_speed: float = 1,
        max_frames: int = 3600,
        enable_ffw: bool = False,
        frame_budget_s: float = 0.012,
        max_slow_frame_pct: float = 5.0,
        max_match_seconds: float = 300.0,
        cpu_level: int = 9,
        render: bool = False,
    ):
        self.render = render
        self.dolphin_path = dolphin_path
        self.iso_path = iso_path
        if melee is None:
            raise RuntimeError("DolphinRunner requires the smashgym[server] extra")
        self.stage = stage or melee.Stage.FINAL_DESTINATION
        self.use_headless = use_headless
        self.save_replay = save_replay
        self.replay_dir = replay_dir
        self.stocks = stocks
        self.cpu_level = cpu_level
        self.emulation_speed = emulation_speed
        self.max_frames = max_frames
        self.enable_ffw = enable_ffw
        self.frame_budget_s = frame_budget_s
        self.max_slow_frame_pct = max_slow_frame_pct
        self.max_match_seconds = max_match_seconds

    @property
    def frames_played(self) -> int:
        return getattr(self, "_frames_played", 0)

    def reset(
        self,
        character1: str,
        character2: str,
        cpu_opponent: bool = False,
        cpu_p1: bool = False,
        cpu_p2: bool = False,
    ) -> tuple[dict[int, PlayerState], dict[int, Controller]]:
        self._frames_played = 0
        self.starting_stocks = 0
        char1 = getattr(melee.Character, character1.upper())
        char2 = getattr(melee.Character, character2.upper())
        if cpu_opponent:
            cpu_p2 = True
        players = {
            1: CPU(char1, level=self.cpu_level) if cpu_p1 else AI(char1),
            2: CPU(char2, level=self.cpu_level) if cpu_p2 else AI(char2),
        }
        # Rendering draws real frames into a window on $DISPLAY, which needs a
        # windowed (non-headless) Dolphin with a real video backend.
        display = {"gfx_backend": "OGL", "disable_audio": True} if self.render else {}
        path = (
            os.getenv("SMASHGYM_RENDER_DOLPHIN_PATH", "/opt/slippi/render/netplay")
            if self.render
            else self.dolphin_path
        )
        # Slippi builds ignore `env_vars`, and the render build ships its own
        # libraries, so its library path is set only while it launches.
        library_path = os.environ.get("LD_LIBRARY_PATH")
        if self.render:
            os.environ["LD_LIBRARY_PATH"] = os.path.join(path, "lib")
        try:
            self.console = Dolphin(
                path=path,
                iso=self.iso_path,
                players=players,
                stage=self.stage,
                headless=self.use_headless and not self.render,
                blocking_input=True,
                save_replays=self.save_replay,
                replay_dir=self.replay_dir,
                emulation_speed=self.emulation_speed,
                enable_ffw=self.enable_ffw and not self.render,
                env_vars={"MallocNanoZone": "0", "DOLPHIN_JIT_REPORT_OFF": "1"},
                **display,
            )
        finally:
            if library_path is None:
                os.environ.pop("LD_LIBRARY_PATH", None)
            else:
                os.environ["LD_LIBRARY_PATH"] = library_path
        gamestate = self.console.step()
        states = {
            player: PlayerState.from_gamestate(gamestate, player) for player in PLAYERS
        }
        self.starting_stocks = states[1].stock
        controllers = {}
        if not cpu_p1:
            controllers[1] = Controller(self.console.controllers[1])
        if not cpu_p2:
            controllers[2] = Controller(self.console.controllers[2])
        return states, controllers

    def step(self) -> tuple[Optional[dict[int, PlayerState]], bool, int]:
        if self._frames_played >= self.max_frames:
            return None, True, self._last_winner()
        gamestate = self.console.step()
        if gamestate is None:
            return None, True, self._last_winner()

        states = {
            player: PlayerState.from_gamestate(gamestate, player) for player in PLAYERS
        }
        if gamestate.frame < 0:
            return states, False, 0
        self._last_p1, self._last_p2 = states[1], states[2]
        done, winner = self._terminate(states[1], states[2])
        self._frames_played += 1
        return states, done, winner

    def _last_winner(self) -> int:
        if not hasattr(self, "_last_p1") or not hasattr(self, "_last_p2"):
            return 0
        return self.determine_winner(self._last_p1, self._last_p2)

    def _terminate(
        self, player1: PlayerState, player2: PlayerState
    ) -> tuple[bool, int]:
        if self.stocks is None:
            return False, 0
        p1_lost = self.starting_stocks - player1.stock >= self.stocks
        p2_lost = self.starting_stocks - player2.stock >= self.stocks
        if not (p1_lost or p2_lost):
            return False, 0
        if p1_lost and p2_lost:
            return True, 0
        return True, 2 if p1_lost else 1

    @staticmethod
    def determine_winner(player1: PlayerState, player2: PlayerState) -> int:
        if player1.stock > player2.stock:
            return 1
        if player2.stock > player1.stock:
            return 2
        return 0

    def close(self) -> None:
        console = getattr(self, "console", None)
        if console is None:
            return
        self.console = None
        try:
            time.sleep(2.0)
            console.stop()
            time.sleep(1.0)
        except Exception:
            pass


@dataclass
class Frame:
    states: Optional[dict[int, PlayerState]]
    done: bool
    number: int
    winner: int = 0
    delta: FrameDelta = field(default_factory=FrameDelta)


class Episode:
    """A match in progress and its accumulated result."""

    def __init__(self, runner: DolphinRunner, job_id: str | None = None):
        self.runner = runner
        self.job_id = job_id or uuid.uuid4().hex[:8]
        self.tracker: MatchTracker | None = None
        self.controllers: dict[int, Controller] = {}
        self.characters: dict[int, str] = {}
        self.names: dict[int, str] = {}
        self.states: dict[int, PlayerState] | None = None
        self.done = False
        self.winner = 0

    @property
    def frames(self) -> int:
        return self.tracker.frames if self.tracker else 0

    def start(
        self,
        character1: str,
        character2: str,
        names: dict[int, str],
        cpu_opponent: bool = False,
        cpu_p1: bool = False,
        cpu_p2: bool = False,
    ) -> dict[int, PlayerState]:
        if cpu_opponent:
            cpu_p2 = True
        states, self.controllers = self.runner.reset(
            character1,
            character2,
            cpu_opponent=cpu_opponent,
            cpu_p1=cpu_p1,
            cpu_p2=cpu_p2,
        )
        self.names = names
        level = f" [CPU Lvl {self.runner.cpu_level}]"
        self.characters = {
            1: character1 + (level if cpu_p1 else ""),
            2: character2 + (level if cpu_p2 else ""),
        }
        self.tracker = MatchTracker(
            names, self.runner.starting_stocks, self.runner.stocks
        )
        self.states = states
        self.done = False
        self.winner = 0
        return states

    def advance(self) -> Frame:
        if self.done:
            return Frame(self.states, True, self.frames, self.winner)
        states, done, winner = self.runner.step()
        delta = FrameDelta()
        if states is not None:
            self.states = states
            attacks = {
                player: ctrl.last_attack for player, ctrl in self.controllers.items()
            }
            delta = self.tracker.observe(states, attacks)
        if done or states is None:
            self.done = True
            self.winner = winner or (
                self.runner.determine_winner(self.states[1], self.states[2])
                if self.states
                else 0
            )
            return Frame(self.states, True, self.frames, self.winner, delta)
        return Frame(states, False, self.tracker.frames, delta=delta)

    def result(
        self,
        slow_frames: dict[int, int] | None = None,
        act_errors: dict[int, int] | None = None,
    ) -> MatchResult:
        result = MatchResult()
        result.winner = self.winner or None
        result.p1.name, result.p2.name = self.names.get(1, ""), self.names.get(2, "")
        result.p1.character = self.characters.get(1, "")
        result.p2.character = self.characters.get(2, "")
        if self.tracker:
            self.tracker.fill(result, self.states, slow_frames or {}, act_errors or {})
        return result

    def close(self) -> None:
        self.runner.close()


def _enforce_frame_budget(
    runner: DolphinRunner, frames: int, slow_frames: dict[int, int]
) -> None:
    if runner.max_slow_frame_pct <= 0 or frames < MIN_FRAMES_BEFORE_BUDGET:
        return
    for player in PLAYERS:
        percent = 100 * slow_frames[player] / frames
        if percent > runner.max_slow_frame_pct:
            raise MatchTimeout(
                f"player {player} exceeded the {runner.frame_budget_s * 1000:.0f}ms "
                f"frame budget on {percent:.1f}% of frames"
            )


def play_match(
    runner: DolphinRunner,
    agent1: Optional[Union[MeleeAgent, str]] = None,
    agent2: Optional[Union[MeleeAgent, str]] = None,
    job_id: str | None = None,
    max_frames: Optional[int] = None,
) -> MatchResult:
    """Run a complete match and always close its emulator."""
    if max_frames is not None:
        runner.max_frames = max_frames
    job_id = job_id or uuid.uuid4().hex[:8]
    episode = Episode(runner, job_id)
    watchdog = Watchdog(runner.max_match_seconds)
    slow_frames = {1: 0, 2: 0}
    act_errors = {1: 0, 2: 0}
    semantic_runtimes = {}

    def completed_result() -> MatchResult:
        result = episode.result(slow_frames, act_errors)
        if semantic_runtimes:
            from smashgym.policy import BOTKIT_API, BOTKIT_VERSION, botkit_digest

            result.runtime_manifest = RuntimeManifest(
                agent_api=BOTKIT_API,
                botkit_version=BOTKIT_VERSION,
                botkit_digest=botkit_digest(),
                libmelee_version=str(getattr(melee, "__version__", "0.43.0")),
            )
        for player, runtime in semantic_runtimes.items():
            stats = result.p1 if player == 1 else result.p2
            stats.primitive_errors = act_errors[player]
            stats.primitive_stats = [
                PrimitiveStat(**item) for item in runtime.primitive_stats()
            ]
            result.policy_events.extend(
                PolicyEvent(**event) for event in runtime.policy_events
            )
        result.policy_events.sort(key=lambda event: (event.frame, event.player))
        return result

    try:
        from smashgym.policy.bot import MeleeAgentV2, SemanticAgentRuntime

        if isinstance(agent1, str):
            agent1 = load_agent_module(agent1, f"agent1_{job_id}")()
        if isinstance(agent2, str):
            agent2 = load_agent_module(agent2, f"agent2_{job_id}")()
        cpu_p1 = agent1 is None
        cpu_p2 = agent2 is None
        names = {
            1: "CPU" if cpu_p1 else type(agent1).__name__,
            2: "CPU" if cpu_p2 else type(agent2).__name__,
        }
        try:
            episode.start(
                agent1.character if agent1 else "FOX",
                agent2.character if agent2 else "FALCO",
                names,
                cpu_p1=cpu_p1,
                cpu_p2=cpu_p2,
            )
            stage_name = getattr(runner.stage, "name", str(runner.stage))
            semantic_players = {
                player: agent
                for player, agent in ((1, agent1), (2, agent2))
                if isinstance(agent, MeleeAgentV2)
            }
            frame_data = melee.FrameData() if semantic_players else None
            raw_characters = {
                1: agent1.character if agent1 else "FOX",
                2: agent2.character if agent2 else "FALCO",
            }
            for player, agent in semantic_players.items():
                semantic_runtimes[player] = SemanticAgentRuntime(
                    agent,
                    player=player,
                    opponent_character=raw_characters[OTHER[player]],
                    stage=stage_name,
                    frame_data=frame_data,
                    melee_module=melee,
                )
        except Exception as error:
            return MatchResult(
                job_id=job_id,
                error=f"Reset failed: {error}",
                traceback=traceback.format_exc(),
            )

        watchdog.arm()
        while True:
            frame = episode.advance()
            if frame.done:
                break
            for player, runtime in semantic_runtimes.items():
                runtime.observe_outcome(
                    frame.delta.dealt(player),
                    frame.delta.taken(player),
                    frame.delta.stocks_lost[OTHER[player]] > 0,
                )
            for player, agent in ((1, agent1), (2, agent2)):
                if agent is None:
                    continue
                controller = episode.controllers[player]
                started = time.perf_counter()
                try:
                    runtime = semantic_runtimes.get(player)
                    if runtime is not None:
                        runtime.step(
                            frame.number,
                            frame.states[player],
                            frame.states[OTHER[player]],
                            controller,
                        )
                    else:
                        agent.act(
                            frame.states[player],
                            frame.states[OTHER[player]],
                            controller,
                        )
                except MatchTimeout:
                    raise
                except Exception:
                    act_errors[player] += 1
                    if player in semantic_runtimes:
                        controller.apply(MeleeAction())
                        controller.last_attack = None
                if time.perf_counter() - started > runner.frame_budget_s:
                    slow_frames[player] += 1
                controller.flush()
            _enforce_frame_budget(runner, frame.number, slow_frames)
        return completed_result()
    except MatchTimeout as error:
        result = completed_result()
        result.error = str(error)
        result.traceback = traceback.format_exc()
        return result
    finally:
        watchdog.disarm()
        episode.close()
