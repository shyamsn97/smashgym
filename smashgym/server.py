"""
SmashGym Agent Server

A server that accepts Python agent code and runs matches in parallel.
"""

import asyncio
import importlib.util
import logging
import os
import traceback
import uuid
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional

import melee
from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel

from smashgym.runner import DolphinRunner

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="SmashGym Agent Server",
    description="Run Melee agent matches in parallel",
    version="0.1.0",
)


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class AgentSubmission(BaseModel):
    code: str
    agent_class_name: str = "Agent"
    character: str = "FOX"
    opponent_character: str = "FOX"
    stage: str = "FINAL_DESTINATION"
    num_frames: int = 3600
    stocks: int = 1
    save_replay: bool = False


class MatchConfig(BaseModel):
    agent1_code: str
    agent1_class_name: str = "Agent"
    agent2_code: Optional[str] = None
    agent2_class_name: str = "Agent"
    agent1_character: str = "FOX"
    agent2_character: str = "FOX"
    stage: str = "FINAL_DESTINATION"
    num_frames: int = 3600
    stocks: int = 1
    save_replay: bool = False
    replay_dir: Optional[str] = None
    headless: bool = False
    emulation_speed: float = 1.0
    enable_ffw: bool = False


class JobResult(BaseModel):
    job_id: str
    status: JobStatus
    created_at: str
    completed_at: Optional[str] = None
    config: dict
    result: Optional[dict] = None
    error: Optional[str] = None


jobs: Dict[str, JobResult] = {}
executor: Optional[ProcessPoolExecutor] = None
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "4"))


@app.on_event("startup")
async def startup():
    global executor
    executor = ProcessPoolExecutor(max_workers=MAX_WORKERS)
    logger.info(f"Started with {MAX_WORKERS} workers")


@app.on_event("shutdown")
async def shutdown():
    if executor:
        executor.shutdown(wait=True)


def load_agent_module(code: str, module_name: str):
    """Dynamically load agent code as a module."""
    spec = importlib.util.spec_from_loader(module_name, loader=None)
    module = importlib.util.module_from_spec(spec)
    exec(code, module.__dict__)
    return module


def run_match_process(job_id: str, config: dict) -> dict:
    """Run a match in a separate process."""
    result = {
        "frames_played": 0,
        "winner": None,
        "p1_damage_dealt": 0.0,
        "p2_damage_dealt": 0.0,
    }

    runner = None
    try:
        # Load agent classes
        agent1_module = load_agent_module(config["agent1_code"], f"agent1_{job_id}")
        Agent1Class = getattr(agent1_module, config["agent1_class_name"])

        Agent2Class = None
        if config.get("agent2_code"):
            agent2_module = load_agent_module(config["agent2_code"], f"agent2_{job_id}")
            Agent2Class = getattr(agent2_module, config["agent2_class_name"])

        # Create runner
        dolphin_path = os.getenv("DOLPHIN_PATH", "/opt/slippi/netplay")
        iso_path = os.getenv(
            "ISO_PATH", "/roms/Super Smash Bros. Melee (USA) (En,Ja) (v1.02).iso"
        )
        stage = getattr(melee.Stage, config["stage"])

        runner = DolphinRunner(
            dolphin_path=dolphin_path,
            iso_path=iso_path,
            stage=stage,
            use_headless=config.get("headless", False),
            save_replay=config.get("save_replay", False),
            replay_dir=config.get("replay_dir"),
            stocks=config.get("stocks", 1),
            emulation_speed=config.get("emulation_speed", 1.0),
            max_frames=config.get("num_frames", 3600),
            enable_ffw=config.get("enable_ffw", False),
        )

        # Attach controllers to agent instances
        agent1 = Agent1Class()
        agent2 = Agent2Class() if Agent2Class else None

        # Reset environment
        states, controllers = runner.reset(agent1.character, agent2.character)
        controller1 = controllers[1]
        controller2 = controllers[2]

        prev_damage = {1: 0.0, 2: 0.0}

        # Run match loop
        while True:
            states, done, winner = runner.step()
            if done or states is None:
                break

            result["frames_played"] += 1
            p1, p2 = states[1], states[2]

            # Track damage
            if p2.percent > prev_damage[2]:
                result["p1_damage_dealt"] += p2.percent - prev_damage[2]
            if p1.percent > prev_damage[1]:
                result["p2_damage_dealt"] += p1.percent - prev_damage[1]
            prev_damage[1], prev_damage[2] = p1.percent, p2.percent

            # Run agents
            agent1.act(p1, p2, controller1)
            if agent2 is not None:
                agent2.act(p2, p1, controller2)
            controller1.flush()
            if agent2 is not None:
                controller2.flush()

        result["winner"] = winner if winner else None

    except Exception as e:
        result["error"] = str(e)
        result["traceback"] = traceback.format_exc()

    finally:
        # Always clean up Dolphin process
        if (
            runner is not None
            and hasattr(runner, "console")
            and runner.console is not None
        ):
            try:
                runner.console.stop()
            except Exception:
                pass

    return result


async def run_match_async(job_id: str, config: dict):
    """Run match asynchronously using process pool."""
    jobs[job_id].status = JobStatus.RUNNING

    try:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(executor, run_match_process, job_id, config)

        jobs[job_id].result = result
        jobs[job_id].status = (
            JobStatus.COMPLETED if not result.get("error") else JobStatus.FAILED
        )
        jobs[job_id].error = result.get("error")

    except Exception as e:
        jobs[job_id].status = JobStatus.FAILED
        jobs[job_id].error = str(e)

    jobs[job_id].completed_at = datetime.now().isoformat()


@app.post("/submit", response_model=JobResult)
async def submit_agent(submission: AgentSubmission, background_tasks: BackgroundTasks):
    """Submit an agent to run against CPU."""
    job_id = str(uuid.uuid4())

    config = {
        "agent1_code": submission.code,
        "agent1_class_name": submission.agent_class_name,
        "agent2_code": None,
        "agent1_character": submission.character.upper(),
        "agent2_character": submission.opponent_character.upper(),
        "stage": submission.stage.upper(),
        "num_frames": submission.num_frames,
        "stocks": submission.stocks,
        "save_replay": submission.save_replay,
        "headless": True,
        "emulation_speed": 1.0,
    }

    job = JobResult(
        job_id=job_id,
        status=JobStatus.PENDING,
        created_at=datetime.now().isoformat(),
        config=config,
    )
    jobs[job_id] = job
    background_tasks.add_task(run_match_async, job_id, config)

    return job


@app.post("/match", response_model=JobResult)
async def submit_match(config: MatchConfig, background_tasks: BackgroundTasks):
    """Submit a full match configuration (async with job polling)."""
    job_id = str(uuid.uuid4())
    config_dict = config.dict() if hasattr(config, "dict") else config.model_dump()

    job = JobResult(
        job_id=job_id,
        status=JobStatus.PENDING,
        created_at=datetime.now().isoformat(),
        config=config_dict,
    )
    jobs[job_id] = job
    background_tasks.add_task(run_match_async, job_id, config_dict)

    return job


@app.post("/match/sync")
def run_match_sync(config: MatchConfig):
    """Run a match synchronously and return result directly. Better for serverless."""
    job_id = str(uuid.uuid4())
    config_dict = config.dict() if hasattr(config, "dict") else config.model_dump()
    result = run_match_process(job_id, config_dict)
    return {
        "job_id": job_id,
        "status": "failed" if result.get("error") else "completed",
        "result": result,
    }


@app.get("/job/{job_id}", response_model=JobResult)
async def get_job(job_id: str):
    """Get job status and result."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return jobs[job_id]


@app.get("/jobs", response_model=List[JobResult])
async def list_jobs(status: Optional[JobStatus] = None, limit: int = 100):
    """List jobs, optionally filtered by status."""
    result = list(jobs.values())
    if status:
        result = [j for j in result if j.status == status]
    return result[-limit:]


@app.delete("/job/{job_id}")
async def cancel_job(job_id: str):
    """Cancel a pending job."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = jobs[job_id]
    if job.status == JobStatus.PENDING:
        job.status = JobStatus.CANCELLED
        return {"message": "Job cancelled"}
    raise HTTPException(
        status_code=400, detail=f"Cannot cancel job with status {job.status}"
    )


@app.get("/health")
async def health():
    """Health check."""
    return {
        "status": "healthy",
        "workers": MAX_WORKERS,
        "jobs_total": len(jobs),
        "jobs_running": len(
            [j for j in jobs.values() if j.status == JobStatus.RUNNING]
        ),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
