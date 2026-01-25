"""
SmashGym Agent Server

A server that accepts Python agent code and runs matches.
"""

import asyncio
import logging
import os
import traceback
import uuid
from concurrent.futures import ProcessPoolExecutor
from typing import Dict

import melee
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from smashgym.models import MatchResult
from smashgym.runner import DolphinRunner

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MatchConfig(BaseModel):
    agent1_code: str
    agent2_code: str | None = None
    stage: str = "FINAL_DESTINATION"
    num_frames: int = 3600
    stocks: int = 1
    save_replay: bool = False
    replay_dir: str | None = None
    headless: bool = True
    emulation_speed: float = 1.0
    enable_ffw: bool = False


class RemoteFuture(BaseModel):
    future_id: str
    status: str  # "pending", "running", "completed", "failed"
    result: MatchResult | None = None


# Module-level function for multiprocessing (must be picklable)
def _run_match_worker(future_id: str, config_dict: dict) -> MatchResult:
    """Run match in separate process."""
    try:
        dolphin_path = os.getenv("DOLPHIN_PATH", "/opt/slippi/netplay")
        iso_path = os.getenv(
            "ISO_PATH", "/roms/Super Smash Bros. Melee (USA) (En,Ja) (v1.02).iso"
        )
        stage = getattr(melee.Stage, config_dict["stage"])

        runner = DolphinRunner(
            dolphin_path=dolphin_path,
            iso_path=iso_path,
            stage=stage,
            use_headless=config_dict.get("headless", True),
            save_replay=config_dict.get("save_replay", False),
            replay_dir=config_dict.get("replay_dir"),
            stocks=config_dict.get("stocks", 1),
            emulation_speed=config_dict.get("emulation_speed", 1.0),
            max_frames=config_dict.get("num_frames", 3600),
            enable_ffw=config_dict.get("enable_ffw", False),
        )

        return runner.run_match(
            agent1=config_dict["agent1_code"],
            agent2=config_dict.get("agent2_code"),
            job_id=future_id,
            max_frames=config_dict.get("num_frames", 3600),
        )

    except Exception as e:
        return MatchResult(
            frames_played=0,
            winner=None,
            error=str(e),
            traceback=traceback.format_exc(),
        )


class SmashGymServer:
    """FastAPI server for running Melee agent matches."""

    def __init__(self, max_workers: int = 16):
        self.app = FastAPI(
            title="SmashGym Agent Server",
            description="Run Melee agent matches",
            version="0.1.0",
        )
        self.futures: Dict[str, RemoteFuture] = {}
        self.executor = ProcessPoolExecutor(max_workers=max_workers)
        self._setup_routes()

    def _setup_routes(self):
        self.app.post("/submit")(self.submit)
        self.app.get("/result/{future_id}")(self.get_result)
        self.app.post("/match", response_model=MatchResult)(self.run_match)
        self.app.get("/health")(self.health)

    def _on_match_done(self, future_id: str, fut: asyncio.Future):
        """Callback when match completes."""
        try:
            result = fut.result()
            self.futures[future_id].result = result
            self.futures[future_id].status = (
                "completed" if not result.error else "failed"
            )
        except Exception as e:
            self.futures[future_id].status = "failed"
            self.futures[future_id].result = MatchResult(
                frames_played=0,
                winner=None,
                error=str(e),
                traceback=traceback.format_exc(),
            )

    async def submit(self, config: MatchConfig) -> RemoteFuture:
        """Submit and return a RemoteFuture. Poll /result/{future_id} for result."""
        future_id = str(uuid.uuid4())[:8]
        self.futures[future_id] = RemoteFuture(future_id=future_id, status="running")

        # Convert to dict for pickling
        config_dict = (
            config.model_dump() if hasattr(config, "model_dump") else config.dict()
        )

        # Submit to process pool
        loop = asyncio.get_event_loop()
        fut = loop.run_in_executor(
            self.executor, _run_match_worker, future_id, config_dict
        )
        fut.add_done_callback(lambda f: self._on_match_done(future_id, f))

        return self.futures[future_id]

    async def get_result(self, future_id: str) -> RemoteFuture:
        """Get result for a future. Deletes from memory once retrieved and complete."""
        if future_id not in self.futures:
            raise HTTPException(status_code=404, detail="Future not found")
        future = self.futures[future_id]
        # Only delete if done (completed or failed)
        if future.status in ("completed", "failed"):
            del self.futures[future_id]
        return future

    async def run_match(self, config: MatchConfig) -> MatchResult:
        """Run a match synchronously (blocks until complete)."""
        future_id = str(uuid.uuid4())[:8]
        config_dict = (
            config.model_dump() if hasattr(config, "model_dump") else config.dict()
        )

        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            self.executor, _run_match_worker, future_id, config_dict
        )
        return result

    async def health(self) -> dict:
        """Health check."""
        return {
            "status": "healthy",
            "futures_total": len(self.futures),
            "futures_pending": len(
                [f for f in self.futures.values() if f.status == "pending"]
            ),
            "futures_running": len(
                [f for f in self.futures.values() if f.status == "running"]
            ),
        }


server = SmashGymServer(max_workers=int(os.getenv("MAX_WORKERS", "16")))
app = server.app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
