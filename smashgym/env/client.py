"""SmashGym clients.

The main interface is OpenEnv: `MeleeEnv` plays one episode over a WebSocket
with reset / step / state. `SmashGymClient` is the older whole-match REST API.
"""

import asyncio
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import httpx
from openenv.core import EnvClient
from openenv.core.client_types import StepResult

from smashgym.env.models import (
    MatchResult,
    MeleeAction,
    MeleeObservation,
    MeleeState,
    dump_json,
)


@dataclass
class MatchConfig:
    """Configuration for a match."""

    agent1_code: str
    agent2_code: Optional[str] = None  # None = CPU opponent
    stage: str = "FINAL_DESTINATION"
    num_frames: int = 1800
    stocks: int = 4
    headless: bool = True
    enable_ffw: bool = True
    save: bool = False
    """Keep the replay, events and result on the server under this match's job id."""
    save_replay: bool = False
    replay_dir: Optional[str] = None
    seed: int = 0

    def to_dict(self) -> dict:
        return {
            "agent1_code": self.agent1_code,
            "agent2_code": self.agent2_code,
            "stage": self.stage,
            "num_frames": self.num_frames,
            "stocks": self.stocks,
            "headless": self.headless,
            "enable_ffw": self.enable_ffw,
            "save": self.save,
            "save_replay": self.save_replay,
            "replay_dir": self.replay_dir,
            "seed": self.seed,
        }


def _error_of(data: dict) -> str:
    """Pull out a failure reason. The server reports it on the result, not the envelope."""
    result = data.get("result") or {}
    detail = result.get("error") or data.get("error") or "unknown error"
    trace = result.get("traceback")
    return f"{detail}\n{trace}" if trace else detail


class SmashGymClient:
    """Client for the SmashGym server."""

    def __init__(
        self,
        url: str = "http://localhost:8000",
        timeout: float = 300.0,
        token: str | None = None,
    ):
        """
        Initialize the client.

        Args:
            url: Server URL (default: localhost:8000)
            timeout: Request timeout in seconds
        """
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.headers = {"Authorization": f"Bearer {token}"} if token else {}

    def _http(self, timeout: float | None = None) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.url,
            timeout=self.timeout if timeout is None else timeout,
            headers=self.headers,
            # Modal's ASGI proxy retries long requests with 303 + a token.
            follow_redirects=True,
        )

    async def health(self) -> dict:
        """Check server health."""
        async with self._http(10.0) as client:
            resp = await client.get("/health")
            return resp.json()

    async def submit(self, config: MatchConfig | dict) -> str:
        """
        Submit a match and return its remote_job_id immediately.

        Args:
            config: MatchConfig or dict with match configuration

        Returns:
            remote_job_id to poll for result
        """
        if isinstance(config, MatchConfig):
            config = config.to_dict()

        async with self._http() as client:
            resp = await client.post("/submit", json=config)
            resp.raise_for_status()
            return resp.json()["remote_job_id"]

    async def get_result(self, remote_job_id: str) -> dict:
        """
        Get result for a remote_job_id.

        Args:
            remote_job_id: ID returned from submit()

        Returns:
            Dict with status and result
        """
        async with self._http() as client:
            resp = await client.get(f"/result/{remote_job_id}")
            resp.raise_for_status()
            return resp.json()

    async def wait_for_result(
        self,
        remote_job_id: str,
        poll_interval: float = 0.5,
    ) -> MatchResult:
        """
        Wait for a match to complete and return the result.

        Args:
            remote_job_id: ID returned from submit()
            poll_interval: Seconds between polls

        Returns:
            MatchResult object
        """
        async with self._http() as client:
            while True:
                resp = await client.get(f"/result/{remote_job_id}")
                resp.raise_for_status()
                data = resp.json()

                if data["status"] == "completed":
                    return MatchResult(**data["result"])
                elif data["status"] == "failed":
                    raise RuntimeError(f"Match failed: {_error_of(data)}")

                await asyncio.sleep(poll_interval)

    async def run_match(
        self,
        agent1_code: str,
        agent2_code: Optional[str] = None,
        stage: str = "FINAL_DESTINATION",
        num_frames: int = 1800,
        stocks: int = 4,
        headless: bool = True,
        enable_ffw: bool = True,
        save: bool = False,
        save_replay: bool = False,
        replay_dir: Optional[str] = None,
        seed: int = 0,
    ) -> MatchResult:
        """
        Run a single match and wait for result.

        Args:
            agent1_code: Python code for agent 1
            agent2_code: Python code for agent 2 (None = CPU)
            stage: Stage name (default: FINAL_DESTINATION)
            num_frames: Max frames to run
            stocks: Number of stocks
            headless: Run without display
            enable_ffw: Enable fast-forward
            save: Keep replay, events and result on the server for later fetching
            save_replay: Save replay file
            replay_dir: Directory for replays

        Returns:
            MatchResult object
        """
        config = MatchConfig(
            agent1_code=agent1_code,
            agent2_code=agent2_code,
            stage=stage,
            num_frames=num_frames,
            stocks=stocks,
            headless=headless,
            enable_ffw=enable_ffw,
            save=save,
            save_replay=save_replay,
            replay_dir=replay_dir,
            seed=seed,
        )
        remote_job_id = await self.submit(config)
        return await self.wait_for_result(remote_job_id)

    async def match(self, config: MatchConfig | dict) -> MatchResult:
        """Run one match in a single request, without submit-then-poll.

        Prefer this for one-off matches. `submit`/`wait_for_result` track pending
        matches in the serving process's memory, so if the server is running as more
        than one replica a poll can land on a container that never saw the submit and
        answers 404. One request cannot be split that way.

        The trade-off is that the connection stays open for the whole match, so set
        the client timeout above the match length.
        """
        if isinstance(config, MatchConfig):
            config = config.to_dict()
        async with self._http() as client:
            resp = await client.post("/match", json=config)
            resp.raise_for_status()
            return MatchResult(**resp.json())

    async def run_batch(
        self,
        configs: list[MatchConfig | dict],
        concurrency: int = 32,
        on_progress: Optional[callable] = None,
        poll_interval: float = 0.5,
    ) -> list[MatchResult]:
        """Run many matches in parallel via `/match`.

        Each request stays on one replica for the whole match, so this works
        when Modal is serving more than one container. `concurrency` is how
        many matches stay in flight at once.

        `poll_interval` is unused and kept so older callers do not break.
        """
        del poll_interval
        payloads = [
            config.to_dict() if isinstance(config, MatchConfig) else config
            for config in configs
        ]
        results: list[MatchResult | None] = [None] * len(payloads)
        done = 0
        lock = asyncio.Lock()
        gate = asyncio.Semaphore(max(1, concurrency))

        async with self._http() as client:

            async def one(index: int, payload: dict) -> None:
                nonlocal done
                async with gate:
                    try:
                        resp = await client.post("/match", json=payload)
                        resp.raise_for_status()
                        result = MatchResult(**resp.json())
                    except Exception as error:
                        result = MatchResult(error=str(error))
                    results[index] = result
                    async with lock:
                        done += 1
                        if on_progress:
                            on_progress(done, len(payloads))

            await asyncio.gather(
                *(one(i, payload) for i, payload in enumerate(payloads))
            )

        return [result or MatchResult(error="missing result") for result in results]

    async def run_vs_cpu(
        self,
        agent_code: str,
        stage: str = "FINAL_DESTINATION",
        num_frames: int = 1800,
        stocks: int = 4,
        save: bool = False,
        save_replay: bool = False,
        replay_dir: Optional[str] = None,
    ) -> MatchResult:
        """
        Run a match against Level 9 CPU.

        Args:
            agent_code: Python code for the agent
            stage: Stage name
            num_frames: Max frames
            stocks: Number of stocks
            save: Keep replay, events and result on the server
            save_replay: Save replay file
            replay_dir: Directory for replays

        Returns:
            MatchResult object
        """
        return await self.run_match(
            agent1_code=agent_code,
            agent2_code=None,  # CPU opponent
            stage=stage,
            num_frames=num_frames,
            stocks=stocks,
            headless=True,
            enable_ffw=True,
            save=save,
            save_replay=save_replay,
            replay_dir=replay_dir,
        )

    # -------------------------------------------------------------------------
    # Saved matches
    # -------------------------------------------------------------------------

    async def artifacts(self, remote_job_id: str) -> dict:
        """List what the server saved for a match."""
        async with self._http() as client:
            resp = await client.get(f"/artifacts/{remote_job_id}")
            resp.raise_for_status()
            return resp.json()

    async def render(self, remote_job_id: str, force: bool = False) -> dict:
        """Ask the server to render this match's replay to video.

        Rendering is much slower than a match — it has to draw every frame — so the
        server keeps the result and returns the existing one unless `force`.
        """
        timeout = max(self.timeout, 1800.0)
        async with self._http(timeout) as client:
            resp = await client.post(
                f"/render/{remote_job_id}", params={"force": force}
            )
            resp.raise_for_status()
            return resp.json()

    async def download(
        self,
        remote_job_id: str,
        name: str,
        dest: Path,
        attempts: int = 8,
        delay: float = 2.0,
    ) -> Path:
        """Stream one saved file to a local path.

        Retries on 404 because a file the server has just written can take a moment
        to become visible to whichever replica answers this request.
        """
        dest.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(attempts):
            try:
                return await self._download_once(remote_job_id, name, dest)
            except httpx.HTTPStatusError as exc:
                last = attempt == attempts - 1
                if exc.response.status_code != 404 or last:
                    raise
                await asyncio.sleep(delay)
        raise AssertionError("unreachable")

    async def _download_once(self, remote_job_id: str, name: str, dest: Path) -> Path:
        async with self._http() as client:
            async with client.stream(
                "GET", f"/artifacts/{remote_job_id}/{name}"
            ) as resp:
                resp.raise_for_status()
                with open(dest, "wb") as f:
                    async for chunk in resp.aiter_bytes():
                        f.write(chunk)
        return dest

    async def save_match(
        self,
        result: MatchResult,
        out_dir: str | Path,
        video: bool = False,
    ) -> Path:
        """Write a match's events, stats and replay into a local directory.

        Events and stats come from the result already in hand; only the replay (and
        video, which the server has to render first) need fetching. Requires the
        match to have been run with `save=True`, since otherwise the server kept
        nothing to fetch.

        Args:
            result: The MatchResult to save
            out_dir: Local directory to write into, created if needed
            video: Also render and download an mp4

        Returns:
            The directory written to
        """
        directory = Path(out_dir)
        directory.mkdir(parents=True, exist_ok=True)

        (directory / "match.json").write_text(dump_json(result))
        (directory / "summary.txt").write_text(str(result))

        if not result.remote_job_id:
            raise ValueError(
                "this match kept no server-side files to fetch; "
                "run it with save=True to get the replay"
            )

        if result.replay_available:
            await self.download(
                result.remote_job_id, "replay.slp", directory / "replay.slp"
            )
        if video:
            await self.render(result.remote_job_id)
            await self.download(
                result.remote_job_id, "video.mp4", directory / "video.mp4"
            )

        return directory

    # -------------------------------------------------------------------------
    # Sync methods (blocking)
    # -------------------------------------------------------------------------

    def save_match_sync(
        self,
        result: MatchResult,
        out_dir: str | Path,
        video: bool = False,
    ) -> Path:
        """Sync version of save_match."""
        return asyncio.run(self.save_match(result, out_dir, video=video))

    def run_match_sync(
        self,
        agent1_code: str,
        agent2_code: Optional[str] = None,
        **kwargs,
    ) -> MatchResult:
        """Sync version of run_match. Blocks until complete."""
        return asyncio.run(self.run_match(agent1_code, agent2_code, **kwargs))

    def match_sync(self, config: MatchConfig | dict) -> MatchResult:
        """Sync version of match. Blocks until complete."""
        return asyncio.run(self.match(config))

    def run_batch_sync(
        self,
        configs: list,
        **kwargs,
    ) -> list[MatchResult]:
        """Sync version of run_batch. Blocks until all complete."""
        return asyncio.run(self.run_batch(configs, **kwargs))

    def run_vs_cpu_sync(
        self,
        agent_code: str,
        **kwargs,
    ) -> MatchResult:
        """Sync version of run_vs_cpu. Blocks until complete."""
        return asyncio.run(self.run_vs_cpu(agent_code, **kwargs))

    def health_sync(self) -> dict:
        """Sync version of health check."""
        return asyncio.run(self.health())


class MeleeEnv(EnvClient[MeleeAction, MeleeObservation, MeleeState]):
    """OpenEnv client for controlling Melee one held input at a time."""

    artifact_timeout_s = 900.0

    def __init__(
        self,
        base_url: str | None = None,
        connect_timeout_s: float = 120.0,
        message_timeout_s: float = 180.0,
        **kwargs: Any,
    ):
        super().__init__(
            base_url,
            connect_timeout_s=connect_timeout_s,
            message_timeout_s=message_timeout_s,
            **kwargs,
        )

    def _step_payload(self, action: MeleeAction) -> Dict[str, Any]:
        return action.model_dump()

    def _parse_result(self, payload: Dict[str, Any]) -> StepResult[MeleeObservation]:
        fields = dict(payload.get("observation") or {})
        done = payload.get("done", False)
        reward = payload.get("reward")
        metadata = payload.get("metadata") or fields.pop("metadata", None) or {}
        fields.pop("metadata", None)

        observation = MeleeObservation(
            done=done, reward=reward, metadata=metadata, **fields
        )
        return StepResult(
            observation=observation, reward=reward, done=done, metadata=metadata
        )

    def _parse_state(self, payload: Dict[str, Any]) -> MeleeState:
        return MeleeState(**payload)

    def rollout(
        self,
        policy,
        *,
        seed: int = 0,
        max_steps: int = 900,
        episode_id: str | None = None,
    ) -> tuple[StepResult[MeleeObservation], float]:
        """Play one episode: reset, then step until done or `max_steps`.

        `policy` takes a `MeleeObservation` and returns a `MeleeAction`.
        Returns the last step result and the undiscounted return.
        """
        result = self.reset(seed=seed, episode_id=episode_id)
        total = float(result.reward or 0.0)
        for _ in range(max_steps):
            if result.done:
                break
            result = self.step(policy(result.observation))
            total += float(result.reward or 0.0)
        return result, total

    @property
    def http_url(self) -> str:
        """The same server over plain HTTP, for artifact routes."""
        url = getattr(self, "_base_url", None) or ""
        return url.replace("wss://", "https://").replace("ws://", "http://")

    def save_episode(
        self,
        remote_job_id: str,
        out_dir: str | Path,
        video: bool = False,
        attempts: int = 8,
        delay: float = 2.0,
    ) -> Path:
        """Download a finished episode's replay, events, result, and optional video."""
        directory = Path(out_dir)
        directory.mkdir(parents=True, exist_ok=True)

        with httpx.Client(
            base_url=self.http_url, timeout=self.artifact_timeout_s
        ) as http:
            listing = self._episode_listing(http, remote_job_id, attempts, delay)
            if video:
                for attempt in range(attempts):
                    response = http.post(f"/render/{remote_job_id}")
                    if response.status_code != 404 or attempt == attempts - 1:
                        response.raise_for_status()
                        break
                    time.sleep(delay)
                listing = self._episode_listing(http, remote_job_id, attempts, delay)
            for entry in listing.get("files", []):
                name = entry["name"]
                with http.stream(
                    "GET", f"/artifacts/{remote_job_id}/{name}"
                ) as response:
                    response.raise_for_status()
                    with open(directory / name, "wb") as file:
                        for chunk in response.iter_bytes():
                            file.write(chunk)

        return directory

    @staticmethod
    def _episode_listing(
        http: httpx.Client, remote_job_id: str, attempts: int, delay: float
    ) -> Dict[str, Any]:
        for attempt in range(attempts):
            response = http.get(f"/artifacts/{remote_job_id}")
            if response.status_code != 404:
                response.raise_for_status()
                return response.json()
            if attempt < attempts - 1:
                time.sleep(delay)
        raise FileNotFoundError(
            f"no artifacts for {remote_job_id}; was the environment created with save enabled?"
        )
