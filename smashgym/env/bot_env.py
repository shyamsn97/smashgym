"""SmashBotEnv: a coding bot is one action; a self-play match is one step."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import random
import re
import string
import uuid
from contextlib import contextmanager
from importlib import resources
from pathlib import Path
from typing import Any, Callable, Iterator

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from smashgym.env.artifacts import ARTIFACT_ROOT
from smashgym.env.models import MatchResult, PlayerStats

CRASH_REWARD = -2.0
HEX_CHARSET = "0123456789abcdef"
PYTHON_CHARSET = string.printable
DIGEST_LENGTH = 64
EMPTY_DIGEST = "0" * DIGEST_LENGTH
FENCE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
MatchFn = Callable[[str, str, int], MatchResult]


def canonical_seed_source() -> str:
    return resources.files("smashgym.policy").joinpath("seed.py").read_text()


def source_digest(source: str) -> str:
    return hashlib.sha256(source.encode()).hexdigest()


def extract_bot_source(text: str) -> str:
    """Pull a fenced Python block out of a completion, else use the whole string."""
    if not isinstance(text, str):
        text = str(text)
    match = FENCE.search(text)
    if match:
        return match.group(1).strip()
    return text


def coerce_bot_action(action: Any) -> str:
    """Accept a BotAction, gym sample, dict, or raw completion string."""
    if action is None:
        return ""
    source = getattr(action, "source", None)
    if source is not None and not isinstance(action, dict):
        return extract_bot_source(source)
    if isinstance(action, dict):
        raw = action.get("source", action.get("action", ""))
        return extract_bot_source(raw if raw is not None else "")
    return extract_bot_source(action)


def match_quality(stats: dict[str, Any]) -> float:
    """QD-style match score, with a hard penalty for invalid or crashing bots."""
    if stats.get("invalid") or stats.get("crashes"):
        return CRASH_REWARD
    games = max(1, int(stats.get("games") or 0))
    outcome_margin = (stats["wins"] - stats["losses"]) / games
    stock_margin = (stats["kills"] - stats["deaths"]) / games
    damage_margin = max(
        -1.0,
        min(
            1.0,
            (stats["damage_dealt_avg"] - stats["damage_taken_avg"]) / 100.0,
        ),
    )
    quality = outcome_margin + 0.5 * stock_margin + 0.5 * damage_margin
    if stats.get("act_errors"):
        quality -= 1.0
    return float(quality)


def _text_space(max_length: int, min_length: int = 1, charset: str | None = None):
    kwargs: dict[str, Any] = {"max_length": max_length}
    parameters = spaces.Text.__init__.__code__.co_varnames
    if "min_length" in parameters:
        kwargs["min_length"] = min_length
    if charset is not None and "charset" in parameters:
        kwargs["charset"] = charset
    return spaces.Text(**kwargs)


def _count_space() -> spaces.Box:
    return spaces.Box(0, np.iinfo(np.int32).max, shape=(), dtype=np.int32)


@contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    with open(lock_path, "a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class OpponentPool:
    """Live, content-addressed self-play pool persisted as JSON."""

    def __init__(self, path: Path, seed_source: str | None = None):
        self.path = Path(path)
        self.seed_source = seed_source if seed_source is not None else canonical_seed_source()
        self.seed_digest = source_digest(self.seed_source)

    def _empty(self) -> dict[str, Any]:
        return {
            "bots": {
                self.seed_digest: {"source": self.seed_source, "valid": True},
            }
        }

    def _read(self) -> dict[str, Any]:
        if not self.path.is_file():
            return self._empty()
        try:
            payload = json.loads(self.path.read_text())
        except (OSError, json.JSONDecodeError):
            return self._empty()
        bots = payload.get("bots")
        if not isinstance(bots, dict) or not bots:
            return self._empty()
        if self.seed_digest not in bots:
            bots[self.seed_digest] = {"source": self.seed_source, "valid": True}
        return {"bots": bots}

    def _write(self, payload: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(payload, indent=2))
        os.replace(temporary, self.path)

    def snapshot(self) -> dict[str, Any]:
        with _file_lock(self.path):
            return self._read()

    def size(self) -> int:
        return len(self.snapshot()["bots"])

    def sample(self, seed: int | None) -> tuple[str, str]:
        with _file_lock(self.path):
            bots = self._read()["bots"]
        playable = [
            digest
            for digest, entry in bots.items()
            if isinstance(entry, dict) and entry.get("valid", True)
        ]
        if not playable:
            playable = [self.seed_digest]
            bots[self.seed_digest] = {"source": self.seed_source, "valid": True}
        playable.sort()
        rng = random.Random(seed)
        digest = playable[rng.randrange(len(playable))]
        return digest, bots[digest]["source"]

    def admit(self, source: str, *, valid: bool) -> str:
        digest = source_digest(source)
        with _file_lock(self.path):
            payload = self._read()
            current = payload["bots"].get(digest)
            if current is None or (valid and not current.get("valid", True)):
                payload["bots"][digest] = {"source": source, "valid": valid}
                self._write(payload)
        return digest


def empty_match_stats() -> dict[str, Any]:
    return {
        "games": 0,
        "wins": 0,
        "losses": 0,
        "draws": 0,
        "kills": 0,
        "deaths": 0,
        "damage_dealt_avg": 0.0,
        "damage_taken_avg": 0.0,
        "act_errors": 0,
        "crashes": 0,
        "invalid": False,
    }


def _candidate_stats(result: MatchResult, candidate_port: int) -> PlayerStats:
    return result.p1 if candidate_port == 1 else result.p2


def _outcome(result: MatchResult, candidate_port: int) -> str:
    if result.error:
        return "crash"
    if result.winner not in (1, 2):
        return "draw"
    return "win" if result.winner == candidate_port else "loss"


def aggregate_games(results: list[tuple[MatchResult, int]]) -> dict[str, Any]:
    stats = empty_match_stats()
    if not results:
        return stats
    candidate = [_candidate_stats(result, port) for result, port in results]
    count = len(results)
    outcomes = [_outcome(result, port) for result, port in results]
    stats["games"] = count
    stats["wins"] = sum(outcome == "win" for outcome in outcomes)
    stats["losses"] = sum(outcome == "loss" for outcome in outcomes)
    stats["draws"] = sum(outcome == "draw" for outcome in outcomes)
    stats["kills"] = sum(player.kills for player in candidate)
    stats["deaths"] = sum(player.deaths for player in candidate)
    stats["damage_dealt_avg"] = sum(player.damage_dealt for player in candidate) / count
    stats["damage_taken_avg"] = sum(player.damage_taken for player in candidate) / count
    stats["act_errors"] = sum(player.act_errors for player in candidate)
    stats["crashes"] = sum(1 for result, _ in results if result.error)
    return stats


def run_local_game(
    agent1_code: str,
    agent2_code: str,
    seed: int,
    *,
    stage: str = "FINAL_DESTINATION",
    stocks: int = 4,
    max_frames: int = 1800,
    dolphin_path: str | None = None,
    iso_path: str | None = None,
) -> MatchResult:
    """One in-process Dolphin match. Used when no backend is injected."""
    import melee

    from smashgym.env.engine import DolphinRunner, play_match

    random.seed(seed)
    try:
        np.random.seed(seed % (2**32))
    except Exception:
        pass
    runner = DolphinRunner(
        dolphin_path=dolphin_path or os.getenv("DOLPHIN_PATH", "/opt/slippi/netplay"),
        iso_path=iso_path or os.getenv("ISO_PATH", "/data/melee.iso"),
        stage=getattr(melee.Stage, stage),
        use_headless=True,
        save_replay=False,
        stocks=stocks,
        max_frames=max_frames,
        enable_ffw=True,
    )
    return play_match(
        runner,
        agent1=agent1_code,
        agent2=agent2_code,
        max_frames=max_frames,
    )


def run_remote_game(
    agent1_code: str,
    agent2_code: str,
    seed: int,
    *,
    url: str,
    stage: str = "FINAL_DESTINATION",
    stocks: int = 4,
    max_frames: int = 1800,
    token: str | None = None,
) -> MatchResult:
    from smashgym.env.client import MatchConfig, SmashGymClient

    client = SmashGymClient(url=url, token=token)
    return client.match_sync(
        MatchConfig(
            agent1_code=agent1_code,
            agent2_code=agent2_code,
            stage=stage,
            num_frames=max_frames,
            stocks=stocks,
            seed=seed,
        )
    )


def default_match_backend(
    *,
    stage: str = "FINAL_DESTINATION",
    stocks: int = 4,
    max_frames: int = 1800,
    dolphin_path: str | None = None,
    iso_path: str | None = None,
) -> MatchFn:
    url = os.getenv("SMASHGYM_URL")
    token = os.getenv("SMASHGYM_MATCH_TOKEN")
    if url:
        return lambda agent1, agent2, seed: run_remote_game(
            agent1,
            agent2,
            seed,
            url=url,
            stage=stage,
            stocks=stocks,
            max_frames=max_frames,
            token=token,
        )
    return lambda agent1, agent2, seed: run_local_game(
        agent1,
        agent2,
        seed,
        stage=stage,
        stocks=stocks,
        max_frames=max_frames,
        dolphin_path=dolphin_path,
        iso_path=iso_path,
    )


def evaluate_bot(
    source: str,
    opponent_source: str,
    *,
    games: int,
    backend: MatchFn,
    seed: int = 0,
    episode_id: str = "eval",
) -> tuple[float, dict[str, Any], dict[str, Any]]:
    """Port-balanced self-play match. Does not touch the opponent pool."""
    if games < 2 or games % 2:
        raise ValueError("games must be an even integer >= 2 for port-mirrored self-play")
    info: dict[str, Any] = {
        "episode_id": episode_id,
        "opponent_digest": source_digest(opponent_source),
        "validation_error": None,
    }
    try:
        from smashgym.policy.base import validate_agent

        validation_error = validate_agent(source, name=f"bot_{episode_id}")
    except Exception as error:
        validation_error = f"{type(error).__name__}: {error}"
    if validation_error:
        stats = empty_match_stats()
        stats["invalid"] = True
        stats["crashes"] = 1
        info["validation_error"] = validation_error
        info["reason"] = "invalid_bot"
        return match_quality(stats), stats, info

    results: list[tuple[MatchResult, int]] = []
    for index in range(games):
        candidate_port = 1 if index % 2 == 0 else 2
        match_seed = seed * 100 + index
        if candidate_port == 1:
            agent1, agent2 = source, opponent_source
        else:
            agent1, agent2 = opponent_source, source
        try:
            result = backend(agent1, agent2, match_seed)
        except Exception as error:
            result = MatchResult(error=f"{type(error).__name__}: {error}")
        results.append((result, candidate_port))
    stats = aggregate_games(results)
    info["reason"] = "crash" if stats["crashes"] else "match_end"
    info["games"] = stats["games"]
    return match_quality(stats), stats, info


class SmashBotEnv(gym.Env):
    """Self-play over coding bots. Action is source; step is a port-balanced match."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        games: int = 2,
        stage: str = "FINAL_DESTINATION",
        stocks: int = 4,
        max_frames: int = 1800,
        pool_path: str | Path | None = None,
        seed_source: str | None = None,
        backend: MatchFn | None = None,
        dolphin_path: str | None = None,
        iso_path: str | None = None,
    ):
        super().__init__()
        if games < 2 or games % 2:
            raise ValueError("games must be an even integer >= 2 for port-mirrored self-play")
        self.games = games
        self.stage = stage
        self.stocks = stocks
        self.max_frames = max_frames
        self.pool = OpponentPool(
            Path(pool_path or os.getenv("SMASHGYM_POOL_PATH") or (ARTIFACT_ROOT / "pool.json")),
            seed_source=seed_source,
        )
        self.backend = backend or default_match_backend(
            stage=stage,
            stocks=stocks,
            max_frames=max_frames,
            dolphin_path=dolphin_path,
            iso_path=iso_path,
        )
        self.action_space = _text_space(200_000, min_length=0, charset=PYTHON_CHARSET)
        self.observation_space = spaces.Dict(
            {
                "opponent_digest": _text_space(
                    DIGEST_LENGTH, min_length=DIGEST_LENGTH, charset=HEX_CHARSET
                ),
                "candidate_digest": _text_space(
                    DIGEST_LENGTH, min_length=DIGEST_LENGTH, charset=HEX_CHARSET
                ),
                "pool_size": spaces.Box(1, np.iinfo(np.int32).max, shape=(), dtype=np.int32),
                "wins": _count_space(),
                "losses": _count_space(),
                "draws": _count_space(),
                "kills": _count_space(),
                "deaths": _count_space(),
                "damage_dealt": spaces.Box(0.0, np.finfo(np.float32).max, shape=(), dtype=np.float32),
                "damage_taken": spaces.Box(0.0, np.finfo(np.float32).max, shape=(), dtype=np.float32),
                "act_errors": _count_space(),
                "crashed": spaces.Discrete(2),
            }
        )
        self._episode_id: str | None = None
        self._opponent_digest = self.pool.seed_digest
        self._opponent_source = self.pool.seed_source
        self._candidate_digest = EMPTY_DIGEST
        self._stats = empty_match_stats()
        self._steps = 0
        self._done = False
        self._total_reward = 0.0
        self._last_info: dict[str, Any] = {}
        self._match_seed_base = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        self._episode_id = options.get("episode_id") or uuid.uuid4().hex[:8]
        self._match_seed_base = 0 if seed is None else int(seed) * 100
        self._steps = 0
        self._done = False
        self._total_reward = 0.0
        self._candidate_digest = EMPTY_DIGEST
        self._stats = empty_match_stats()
        if options.get("opponent_source"):
            self._opponent_source = options["opponent_source"]
            self._opponent_digest = options.get("opponent_digest") or source_digest(
                self._opponent_source
            )
        else:
            self._opponent_digest, self._opponent_source = self.pool.sample(seed)
        obs, info = self._observe()
        return obs, info

    def step(self, action):
        if self._episode_id is None:
            raise RuntimeError("call reset() before step()")
        if self._done:
            raise RuntimeError("episode is over; call reset()")

        source = coerce_bot_action(action)
        self._steps += 1
        reward, stats, info = evaluate_bot(
            source,
            self._opponent_source,
            games=self.games,
            backend=self.backend,
            seed=0 if self._match_seed_base == 0 else self._match_seed_base // 100,
            episode_id=self._episode_id or "eval",
        )
        self._stats = stats
        self._total_reward += reward
        self._done = True
        self._candidate_digest = self.pool.admit(source, valid=not stats["invalid"])
        obs, observe_info = self._observe()
        info.update(observe_info)
        info["reward"] = reward
        self._last_info = info
        return obs, reward, True, False, info

    @property
    def state(self):
        from smashgym.env.models import BotState

        return BotState(
            episode_id=self._episode_id,
            step_count=self._steps,
            pool_size=self.pool.size(),
            opponent_digest=self._opponent_digest,
            candidate_digest=self._candidate_digest,
            done=self._done,
            total_reward=self._total_reward,
        )

    def close(self) -> None:
        self._episode_id = None
        self._done = True

    def _observe(self) -> tuple[dict[str, Any], dict[str, Any]]:
        stats = self._stats
        obs = {
            "opponent_digest": self._opponent_digest,
            "candidate_digest": self._candidate_digest,
            "pool_size": np.array(self.pool.size(), dtype=np.int32),
            "wins": np.array(stats["wins"], dtype=np.int32),
            "losses": np.array(stats["losses"], dtype=np.int32),
            "draws": np.array(stats["draws"], dtype=np.int32),
            "kills": np.array(stats["kills"], dtype=np.int32),
            "deaths": np.array(stats["deaths"], dtype=np.int32),
            "damage_dealt": np.array(stats["damage_dealt_avg"], dtype=np.float32),
            "damage_taken": np.array(stats["damage_taken_avg"], dtype=np.float32),
            "act_errors": np.array(stats["act_errors"], dtype=np.int32),
            "crashed": int(bool(stats["crashes"] or stats["invalid"])),
        }
        info = {
            "episode_id": self._episode_id,
            "opponent_digest": self._opponent_digest,
            "candidate_digest": self._candidate_digest,
            "pool_size": int(obs["pool_size"]),
            "done": self._done,
        }
        return obs, info


def bot_config_from_env() -> dict[str, Any]:
    """Container settings for SmashBotEnv, from SMASHGYM_* variables."""
    return {
        "games": int(os.getenv("SMASHGYM_BOT_GAMES", "2")),
        "stage": os.getenv("SMASHGYM_STAGE", "FINAL_DESTINATION"),
        "stocks": int(os.getenv("SMASHGYM_STOCKS", "4")),
        "max_frames": int(os.getenv("SMASHGYM_MAX_FRAMES", "1800")),
        "pool_path": os.getenv("SMASHGYM_POOL_PATH", str(ARTIFACT_ROOT / "pool.json")),
    }


def register_bot_env() -> None:
    env_id = "smashgym/Bot-v0"
    if env_id in gym.envs.registry:
        return
    gym.register(
        id=env_id,
        entry_point="smashgym.env.bot_env:SmashBotEnv",
        max_episode_steps=1,
    )


register_bot_env()
