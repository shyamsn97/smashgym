"""
SmashGym Agent Server

A simple server that accepts Python agent code and runs matches.
"""

import logging
import os
import traceback

import melee
from fastapi import FastAPI
from pydantic import BaseModel

from smashgym.models import MatchResult
from smashgym.runner import DolphinRunner

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MatchConfig(BaseModel):
    agent1_code: str
    agent1_class_name: str = "Agent"
    agent2_code: str | None = None
    agent2_class_name: str = "Agent"
    stage: str = "FINAL_DESTINATION"
    num_frames: int = 3600
    stocks: int = 1
    save_replay: bool = False
    replay_dir: str | None = None
    headless: bool = True
    emulation_speed: float = 1.0
    enable_ffw: bool = False


class SmashGymServer:
    """FastAPI server for running Melee agent matches."""

    def __init__(self):
        self.app = FastAPI(
            title="SmashGym Agent Server",
            description="Run Melee agent matches",
            version="0.1.0",
        )
        self._setup_routes()

    def _setup_routes(self):
        self.app.post("/match", response_model=MatchResult)(self.run_match)
        self.app.get("/health")(self.health)

    async def run_match(self, config: MatchConfig) -> MatchResult:
        """Run a match and return the result."""
        try:
            dolphin_path = os.getenv("DOLPHIN_PATH", "/opt/slippi/netplay")
            iso_path = os.getenv(
                "ISO_PATH", "/roms/Super Smash Bros. Melee (USA) (En,Ja) (v1.02).iso"
            )
            stage = getattr(melee.Stage, config.stage)

            runner = DolphinRunner(
                dolphin_path=dolphin_path,
                iso_path=iso_path,
                stage=stage,
                use_headless=config.headless,
                save_replay=config.save_replay,
                replay_dir=config.replay_dir,
                stocks=config.stocks,
                emulation_speed=config.emulation_speed,
                max_frames=config.num_frames,
                enable_ffw=config.enable_ffw,
            )

            return runner.run_match(
                agent1=config.agent1_code,
                agent2=config.agent2_code,
                agent1_class_name=config.agent1_class_name,
                agent2_class_name=config.agent2_class_name,
                max_frames=config.num_frames,
            )

        except Exception as e:
            return MatchResult(
                frames_played=0,
                winner=None,
                p1_damage_dealt=0.0,
                p2_damage_dealt=0.0,
                error=str(e),
                traceback=traceback.format_exc(),
            )

    async def health(self) -> dict:
        """Health check."""
        return {"status": "healthy"}


server = SmashGymServer()
app = server.app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
