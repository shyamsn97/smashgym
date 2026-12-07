"""Saving a match: server-side collection, path safety, and the client save call."""

import json
from pathlib import Path

import pytest

pytest.importorskip("melee", reason="smashgym.env.models needs libmelee")

from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from smashgym.env.api import SmashGymServer  # noqa: E402
from smashgym.env.api import (  # noqa: E402
    REPLAY_NAME,
    artifact_dir,
    artifact_path,
    write_artifacts,
)
from smashgym.env.artifacts import MATCH_NAME  # noqa: E402
from smashgym.env.models import EventType, MatchEvent, MatchResult  # noqa: E402


def make_result(remote_job_id="abc123") -> MatchResult:
    return MatchResult(
        remote_job_id=remote_job_id,
        winner=1,
        frames_played=1800,
        events=[
            MatchEvent(type=EventType.KILL, frame=120, player=1),
            MatchEvent(type=EventType.SELF_DESTRUCT, frame=900, player=2),
        ],
    )


def test_write_artifacts_collects_everything(tmp_path):
    directory = tmp_path / "abc123"
    directory.mkdir()
    slp = directory / "Game_20260101T000000.slp"
    slp.write_bytes(b"fake replay")

    result = make_result()
    write_artifacts(directory, result, slp)

    assert (directory / REPLAY_NAME).read_bytes() == b"fake replay"
    assert not slp.exists(), "the timestamped original should have been renamed"
    assert result.replay_available is True
    match = json.loads((directory / MATCH_NAME).read_text())
    assert [event["frame"] for event in match["events"]] == [120, 900]
    assert match["winner"] == 1
    assert {path.name for path in directory.iterdir()} == {MATCH_NAME, REPLAY_NAME}


def test_write_artifacts_without_a_replay(tmp_path):
    """A failed match still has events worth keeping."""
    directory = tmp_path / "job"
    write_artifacts(directory, make_result())
    assert (directory / MATCH_NAME).is_file()
    assert not (directory / REPLAY_NAME).exists()


@pytest.mark.parametrize("job_id", ["../etc", "a/b", "..", "", "x" * 65, "a b", "."])
def test_artifact_dir_rejects_traversal(tmp_path, job_id):
    with pytest.raises(HTTPException):
        artifact_dir(job_id, tmp_path)


def test_artifact_dir_accepts_real_ids(tmp_path):
    assert artifact_dir("2f4a9c1b", tmp_path) == tmp_path / "2f4a9c1b"


def test_artifact_dir_keeps_the_path_as_mounted(tmp_path):
    """Resolving would rewrite a Modal volume path into a container-private one."""
    root = tmp_path / "link"
    root.symlink_to(tmp_path / "real", target_is_directory=True)
    (tmp_path / "real").mkdir()
    assert artifact_dir("job", root) == root / "job"


@pytest.mark.parametrize("name", ["../secret", "a/b", "..", ".hidden", "", "a" * 200])
def test_artifact_path_rejects_traversal(tmp_path, name):
    with pytest.raises(HTTPException):
        artifact_path(tmp_path, name)


def test_artifact_path_accepts_real_names(tmp_path):
    assert artifact_path(tmp_path, "video.mp4") == tmp_path / "video.mp4"


@pytest.mark.asyncio
async def test_endpoints_serve_saved_files(tmp_path):
    server = SmashGymServer(max_workers=1, artifact_root=tmp_path)
    directory = tmp_path / "job1"
    directory.mkdir()
    (directory / REPLAY_NAME).write_bytes(b"slp bytes")
    (directory / MATCH_NAME).write_text("{}")

    listing = await server.list_artifacts("job1")
    assert {f["name"] for f in listing["files"]} == {REPLAY_NAME, MATCH_NAME}

    response = await server.get_artifact("job1", REPLAY_NAME)
    assert Path(response.path) == directory / REPLAY_NAME

    with pytest.raises(HTTPException):
        await server.list_artifacts("missing")
    with pytest.raises(HTTPException):
        await server.get_artifact("job1", "nope.mp4")


@pytest.mark.asyncio
async def test_render_requires_a_configured_renderer(tmp_path):
    server = SmashGymServer(max_workers=1, artifact_root=tmp_path)
    directory = tmp_path / "job1"
    directory.mkdir()
    (directory / REPLAY_NAME).write_bytes(b"slp")

    with pytest.raises(HTTPException) as caught:
        await server.render("job1")
    assert caught.value.status_code == 501


@pytest.mark.asyncio
async def test_render_reuses_an_existing_video(tmp_path):
    server = SmashGymServer(max_workers=1, artifact_root=tmp_path)
    directory = tmp_path / "job1"
    directory.mkdir()
    (directory / REPLAY_NAME).write_bytes(b"slp")
    (directory / "video.mp4").write_bytes(b"mp4")

    calls = []
    server.renderer = lambda slp, mp4: calls.append((slp, mp4))

    assert (await server.render("job1"))["cached"] is True
    assert not calls, "rendering is expensive; a cached video must not re-render"

    (await server.render("job1", force=True))
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_render_needs_a_saved_replay(tmp_path):
    server = SmashGymServer(max_workers=1, artifact_root=tmp_path)
    (tmp_path / "job1").mkdir()
    server.renderer = lambda slp, mp4: None

    with pytest.raises(HTTPException) as caught:
        await server.render("job1")
    assert caught.value.status_code == 404


def test_match_artifacts_support_optional_bearer_auth(tmp_path, monkeypatch):
    monkeypatch.setenv("SMASHGYM_MATCH_TOKEN", "secret")
    server = SmashGymServer(max_workers=1, artifact_root=tmp_path)
    directory = tmp_path / "job1"
    directory.mkdir()
    (directory / MATCH_NAME).write_text("{}")

    with TestClient(server.app) as client:
        assert client.get("/artifacts/job1").status_code == 401
        response = client.get(
            "/artifacts/job1", headers={"Authorization": "Bearer secret"}
        )
        assert response.status_code == 200
