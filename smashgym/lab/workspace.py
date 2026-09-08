"""Workspace creation and immutable source snapshots."""

from __future__ import annotations

import hashlib
import os
import shutil
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from smashgym.lab.schemas import SourceSnapshot

WORKSPACE_README = """# SmashLab workspace

`bot.py` is your current candidate. It must contain one `MeleeAgent` subclass.

Use the injected `lab` object:

- `lab.evaluate("bot.py", opponent="seed", games=5)`
- `lab.inspect_replay("replay_0001")`
- `lab.get_statistics(["replay_0001"])`
- `lab.get_budget()`
- `lab.submit("bot.py")`

You may create any local notes, scripts, and alternate candidate files you need.
All Melee games must be requested through `lab`.
"""


@dataclass(frozen=True)
class RunPaths:
    root: Path

    @property
    def workspace(self) -> Path:
        return self.root / "workspace"

    @property
    def versions(self) -> Path:
        return self.root / "versions"

    @property
    def replays(self) -> Path:
        return self.root / "replays"

    @property
    def state(self) -> Path:
        return self.root / "state.json"

    @property
    def events(self) -> Path:
        return self.root / "events.jsonl"

    @property
    def transcript(self) -> Path:
        return self.root / "transcript.jsonl"

    @property
    def lock(self) -> Path:
        return self.root / "run.lock"

    @property
    def submission(self) -> Path:
        return self.root / "final_submission.py"


def seed_source() -> str:
    return resources.files("smashgym.lab.seed").joinpath("bot.py").read_text()


def create_workspace(run_root: str | Path) -> RunPaths:
    paths = RunPaths(Path(run_root).expanduser().resolve())
    paths.root.mkdir(parents=True, exist_ok=False)
    paths.workspace.mkdir()
    paths.versions.mkdir()
    paths.replays.mkdir()
    (paths.workspace / "experiments").mkdir()
    (paths.workspace / "analysis").mkdir()
    (paths.workspace / "versions").mkdir()
    source = seed_source()
    (paths.workspace / "bot.py").write_text(source)
    (paths.workspace / "README.md").write_text(WORKSPACE_README)
    (paths.workspace / "notes.md").write_text("# Research notes\n")
    (paths.workspace / "versions" / "v000_seed.py").write_text(source)
    return paths


def resolve_workspace_file(workspace: Path, relative_path: str) -> Path:
    if not relative_path or Path(relative_path).is_absolute():
        raise ValueError("candidate path must be workspace-relative")
    root = workspace.resolve()
    candidate = (root / relative_path).resolve(strict=True)
    if not candidate.is_relative_to(root):
        raise ValueError("candidate path escapes the workspace")
    if not candidate.is_file():
        raise ValueError(f"candidate is not a file: {relative_path}")
    return candidate


def source_digest(source: str) -> str:
    return hashlib.sha256(source.encode()).hexdigest()


def snapshot_source(
    paths: RunPaths, relative_path: str, *, source_name: str | None = None
) -> tuple[str, SourceSnapshot]:
    source_path = resolve_workspace_file(paths.workspace, relative_path)
    source = source_path.read_text()
    digest = source_digest(source)
    destination = paths.versions / f"{digest}.py"
    if not destination.exists():
        temporary = destination.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_text(source)
        os.replace(temporary, destination)
    snapshot = SourceSnapshot(
        digest=digest,
        path=str(destination.relative_to(paths.root)),
        source_name=source_name or relative_path,
    )
    return source, snapshot


def snapshot_text(paths: RunPaths, source: str, source_name: str) -> SourceSnapshot:
    digest = source_digest(source)
    destination = paths.versions / f"{digest}.py"
    if not destination.exists():
        temporary = destination.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_text(source)
        os.replace(temporary, destination)
    return SourceSnapshot(
        digest=digest,
        path=str(destination.relative_to(paths.root)),
        source_name=source_name,
    )


def freeze_submission(paths: RunPaths, snapshot: SourceSnapshot) -> Path:
    source = paths.root / snapshot.path
    if paths.submission.exists():
        if source_digest(paths.submission.read_text()) != snapshot.digest:
            raise RuntimeError("a different submission is already frozen")
        return paths.submission
    temporary = paths.submission.with_suffix(f".{os.getpid()}.tmp")
    shutil.copyfile(source, temporary)
    os.replace(temporary, paths.submission)
    return paths.submission
