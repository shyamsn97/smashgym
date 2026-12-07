"""Canonical files for a finished remote match."""

import glob
import os
from pathlib import Path

from smashgym.env.models import MatchResult, dump_json

REPLAY_NAME = "replay.slp"
MATCH_NAME = "match.json"
VIDEO_NAME = "video.mp4"
ARTIFACT_ROOT = Path(os.getenv("ARTIFACT_DIR", "/data/matches"))


def find_replay(directory: str | Path) -> str | None:
    """Return the newest Slippi replay in a directory."""
    replays = glob.glob(os.path.join(str(directory), "*.slp"))
    if not replays:
        return None
    return max(replays, key=os.path.getmtime)


def write_artifacts(
    directory: Path,
    result: MatchResult,
    replay_path: str | Path | None = None,
) -> None:
    """Save one match and its optional replay under fixed names."""
    directory.mkdir(parents=True, exist_ok=True)
    if replay_path:
        source = Path(replay_path)
        target = directory / REPLAY_NAME
        if source.exists() and source != target:
            source.replace(target)
    result.replay_available = (directory / REPLAY_NAME).is_file()
    (directory / MATCH_NAME).write_text(dump_json(result))
