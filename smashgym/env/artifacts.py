"""Replay, events, and result files for a finished episode."""

import glob
import json
import os
from pathlib import Path

from smashgym.env.models import MatchResult, dump_json, dump_obj

REPLAY_NAME = "replay.slp"
EVENTS_NAME = "events.json"
RESULT_NAME = "result.json"
VIDEO_NAME = "video.mp4"
ARTIFACT_ROOT = Path(os.getenv("ARTIFACT_DIR", "/data/matches"))


def find_replay(directory: str | Path) -> str | None:
    """Return the newest Slippi replay in a directory."""
    replays = glob.glob(os.path.join(str(directory), "*.slp"))
    if not replays:
        return None
    return max(replays, key=os.path.getmtime)


def write_artifacts(directory: Path, result: MatchResult) -> None:
    """Save one match's replay, events, and result under fixed names."""
    directory.mkdir(parents=True, exist_ok=True)
    if result.replay_path:
        source = Path(result.replay_path)
        target = directory / REPLAY_NAME
        if source.exists() and source != target:
            source.replace(target)
            result.replay_path = str(target)
    result.saved = True
    (directory / EVENTS_NAME).write_text(
        json.dumps([dump_obj(event) for event in result.events], indent=2)
    )
    (directory / RESULT_NAME).write_text(dump_json(result))
