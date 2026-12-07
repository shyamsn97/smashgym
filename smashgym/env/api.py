"""SmashGym HTTP/OpenEnv API, background jobs, and saved artifacts."""

import asyncio
import hmac
import inspect
import logging
import os
import random
import re
import traceback
import uuid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Dict, Optional

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from openenv.core.env_server.http_server import create_app
from pydantic import BaseModel

from smashgym.env.artifacts import (
    ARTIFACT_ROOT,
    REPLAY_NAME,
    VIDEO_NAME,
    find_replay,
    write_artifacts,
)
from smashgym.env.bot_env import bot_config_from_env
from smashgym.env.models import (
    BotAction,
    BotObservation,
    MatchResult,
    MeleeAction,
    MeleeObservation,
)
from smashgym.env.openenv import BotEnvironment, MeleeEnvironment
from smashgym.env.reward import config_from_env

logger = logging.getLogger(__name__)

_JOB_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_FILENAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$")


def require_match_token(request: Request) -> None:
    """Protect match execution when SMASHGYM_MATCH_TOKEN is configured."""
    expected = os.getenv("SMASHGYM_MATCH_TOKEN")
    if not expected:
        return
    supplied = request.headers.get("authorization", "")
    if not supplied.startswith("Bearer ") or not hmac.compare_digest(
        supplied[7:], expected
    ):
        raise HTTPException(status_code=401, detail="invalid match token")


def artifact_dir(job_id: str, root: Path = ARTIFACT_ROOT) -> Path:
    """Locate a job directory while rejecting traversal."""
    if not _JOB_ID.match(job_id):
        raise HTTPException(status_code=400, detail="invalid job id")
    return root / job_id


def artifact_path(directory: Path, name: str) -> Path:
    """Locate one artifact while rejecting traversal."""
    if not _FILENAME.match(name) or ".." in name:
        raise HTTPException(status_code=400, detail="invalid artifact name")
    return directory / name


class MatchConfig(BaseModel):
    agent1_code: str
    agent2_code: str | None = None
    stage: str = "FINAL_DESTINATION"
    num_frames: int = 1800
    stocks: int | None = 4
    save: bool = False
    save_replay: bool = False
    replay_dir: str | None = None
    headless: bool = True
    emulation_speed: float = 1.0
    enable_ffw: bool = True
    seed: int = 0
    frame_budget_s: float = 0.012
    max_slow_frame_pct: float = 5.0
    max_match_seconds: float = 300.0
    cpu_level: int = 9


class RemoteFuture(BaseModel):
    remote_job_id: str
    status: str
    result: MatchResult | None = None


def _run_match_worker(remote_job_id: str, config: dict) -> MatchResult:
    """Process-pool entrypoint for a whole match."""
    try:
        import melee

        from smashgym.env.engine import DolphinRunner, play_match

        seed = int(config.get("seed", 0))
        random.seed(seed)
        try:
            import numpy as np

            np.random.seed(seed % (2**32))
        except ImportError:
            pass

        save = config.get("save", False)
        replay_dir = config.get("replay_dir")
        save_replay = config.get("save_replay", False) or save
        if save and not replay_dir:
            replay_dir = str(ARTIFACT_ROOT)
        if save_replay and replay_dir:
            replay_dir = os.path.join(replay_dir, remote_job_id)
            os.makedirs(replay_dir, exist_ok=True)

        runner = DolphinRunner(
            dolphin_path=os.getenv("DOLPHIN_PATH", "/opt/slippi/netplay"),
            iso_path=os.getenv(
                "ISO_PATH",
                "/roms/Super Smash Bros. Melee (USA) (En,Ja) (v1.02).iso",
            ),
            stage=getattr(melee.Stage, config["stage"]),
            use_headless=config.get("headless", True),
            save_replay=save_replay,
            replay_dir=replay_dir,
            stocks=config.get("stocks", 4),
            emulation_speed=config.get("emulation_speed", 1.0),
            max_frames=config.get("num_frames", 1800),
            enable_ffw=config.get("enable_ffw", True),
            frame_budget_s=config.get("frame_budget_s", 0.012),
            max_slow_frame_pct=config.get("max_slow_frame_pct", 5.0),
            max_match_seconds=config.get("max_match_seconds", 300.0),
            cpu_level=config.get("cpu_level", 9),
        )
        result = play_match(
            runner,
            agent1=config["agent1_code"],
            agent2=config.get("agent2_code"),
            job_id=remote_job_id,
            max_frames=config.get("num_frames", 1800),
        )
        result.remote_job_id = remote_job_id
        replay_path = None
        if save_replay and replay_dir and os.path.exists(replay_dir):
            replay_path = find_replay(replay_dir)
        if save and replay_dir:
            write_artifacts(Path(replay_dir), result, replay_path)
        return result
    except Exception as error:
        logger.exception("[%s] match failed", remote_job_id)
        return MatchResult(
            remote_job_id=remote_job_id,
            error=str(error),
            traceback=traceback.format_exc(),
        )


class SmashGymServer:
    """Whole-match jobs and artifact routes."""

    def __init__(self, max_workers: int = 16, artifact_root: Path = ARTIFACT_ROOT):
        self.app = FastAPI(title="SmashGym Agent Server", version="0.1.0")
        self.futures: Dict[str, RemoteFuture] = {}
        self.executor = ProcessPoolExecutor(max_workers=max_workers)
        self.artifact_root = artifact_root
        self.renderer: Optional[Callable] = None
        self.sync_artifacts: Optional[Callable[[], None]] = None
        self.attach(self.app)

    def attach(self, app: FastAPI, health_path: str = "/health") -> FastAPI:
        protected = [Depends(require_match_token)]
        app.post("/submit", dependencies=protected)(self.submit)
        app.get("/result/{remote_job_id}", dependencies=protected)(self.get_result)
        app.post("/match", response_model=MatchResult, dependencies=protected)(
            self.run_match
        )
        app.get(health_path)(self.health)
        app.get("/artifacts/{remote_job_id}", dependencies=protected)(
            self.list_artifacts
        )
        app.get("/artifacts/{remote_job_id}/{name}", dependencies=protected)(
            self.get_artifact
        )
        app.post("/render/{remote_job_id}", dependencies=protected)(self.render)
        return app

    async def _sync(self) -> None:
        if self.sync_artifacts is None:
            return
        try:
            outcome = self.sync_artifacts()
            if inspect.isawaitable(outcome):
                await outcome
        except Exception:
            logger.warning("could not sync artifacts", exc_info=True)

    def _on_match_done(self, remote_job_id: str, future: asyncio.Future) -> None:
        try:
            result = future.result()
            if result.remote_job_id:
                asyncio.ensure_future(self._sync())
            self.futures[remote_job_id].result = result
            self.futures[remote_job_id].status = (
                "completed" if not result.error else "failed"
            )
        except Exception as error:
            self.futures[remote_job_id].status = "failed"
            self.futures[remote_job_id].result = MatchResult(
                error=str(error), traceback=traceback.format_exc()
            )

    @staticmethod
    def _config_dict(config: MatchConfig) -> dict:
        return config.model_dump() if hasattr(config, "model_dump") else config.dict()

    async def submit(self, config: MatchConfig) -> RemoteFuture:
        remote_job_id = uuid.uuid4().hex[:8]
        self.futures[remote_job_id] = RemoteFuture(
            remote_job_id=remote_job_id, status="running"
        )
        loop = asyncio.get_event_loop()
        future = loop.run_in_executor(
            self.executor, _run_match_worker, remote_job_id, self._config_dict(config)
        )
        future.add_done_callback(lambda done: self._on_match_done(remote_job_id, done))
        return self.futures[remote_job_id]

    async def get_result(self, remote_job_id: str) -> RemoteFuture:
        if remote_job_id not in self.futures:
            raise HTTPException(status_code=404, detail="Future not found")
        future = self.futures[remote_job_id]
        if future.status in ("completed", "failed"):
            del self.futures[remote_job_id]
        return future

    async def run_match(self, config: MatchConfig) -> MatchResult:
        remote_job_id = uuid.uuid4().hex[:8]
        result = await asyncio.get_event_loop().run_in_executor(
            self.executor, _run_match_worker, remote_job_id, self._config_dict(config)
        )
        if result.remote_job_id:
            await self._sync()
        return result

    async def list_artifacts(self, remote_job_id: str) -> dict:
        await self._sync()
        directory = artifact_dir(remote_job_id, self.artifact_root)
        if not directory.is_dir():
            raise HTTPException(status_code=404, detail="no saved artifacts")
        return {
            "remote_job_id": remote_job_id,
            "files": [
                {"name": path.name, "bytes": path.stat().st_size}
                for path in sorted(directory.iterdir())
                if path.is_file()
            ],
        }

    async def get_artifact(self, remote_job_id: str, name: str) -> FileResponse:
        await self._sync()
        path = artifact_path(artifact_dir(remote_job_id, self.artifact_root), name)
        if not path.is_file():
            raise HTTPException(status_code=404, detail=f"{name} not found")
        return FileResponse(path, filename=f"{remote_job_id}-{name}")

    async def render(self, remote_job_id: str, force: bool = False) -> dict:
        if self.renderer is None:
            raise HTTPException(
                status_code=501, detail="no renderer configured on this deployment"
            )
        await self._sync()
        directory = artifact_dir(remote_job_id, self.artifact_root)
        replay = directory / REPLAY_NAME
        if not replay.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"no {REPLAY_NAME}; run the match with save=True",
            )
        video = directory / VIDEO_NAME
        if video.is_file() and not force:
            return {
                "remote_job_id": remote_job_id,
                "video": VIDEO_NAME,
                "bytes": video.stat().st_size,
                "cached": True,
            }
        outcome = self.renderer(replay, video)
        if inspect.isawaitable(outcome):
            outcome = await outcome
        if isinstance(outcome, dict) and not outcome.get("ok", True):
            raise HTTPException(status_code=500, detail=outcome)
        if not video.is_file():
            raise HTTPException(status_code=500, detail="renderer produced no video")
        return {
            "remote_job_id": remote_job_id,
            "video": VIDEO_NAME,
            "bytes": video.stat().st_size,
            "cached": False,
        }

    async def health(self) -> dict:
        return {
            "status": "healthy",
            "futures_total": len(self.futures),
            "futures_pending": sum(
                future.status == "pending" for future in self.futures.values()
            ),
            "futures_running": sum(
                future.status == "running" for future in self.futures.values()
            ),
            "artifact_dir": str(self.artifact_root),
            "can_render": self.renderer is not None,
        }


MAX_SESSIONS = int(os.getenv("SMASHGYM_MAX_SESSIONS", "1"))
MATCH_WORKERS = int(os.getenv("MAX_WORKERS", "4"))


class SmashGym(MeleeEnvironment):
    """Deployed OpenEnv environment configured from environment variables."""

    def __init__(self):
        super().__init__(**config_from_env())


app = create_app(
    SmashGym,
    MeleeAction,
    MeleeObservation,
    env_name="smashgym",
    max_concurrent_envs=MAX_SESSIONS,
)
matches = SmashGymServer(max_workers=MATCH_WORKERS)
matches.attach(app, health_path="/matches/health")


class SmashBot(BotEnvironment):
    """Deployed bot-as-action environment configured from environment variables."""

    def __init__(self):
        super().__init__(**bot_config_from_env())


bot_app = create_app(
    SmashBot,
    BotAction,
    BotObservation,
    env_name="smashgym-bots",
    max_concurrent_envs=MAX_SESSIONS,
)


def main(host: str = "0.0.0.0", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run(app, host=host, port=port)


def bot_main(host: str = "0.0.0.0", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run(bot_app, host=host, port=port)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    main(host=args.host, port=args.port)
