"""SmashGym on Modal.

Upload the ISO once:

    modal volume put smashgym-data /path/to/melee.iso melee.iso

Run episodes on Modal. No `modal deploy` — `modal run` builds and executes.

    modal run scripts/deploy_modal.py::main --n 8 --steps 200

That fans each episode out to its own container. Deploy the OpenEnv HTTP/WS
server only if you want a laptop client to `reset`/`step` against it:

    modal deploy scripts/deploy_modal.py
    python examples/rollout.py --n 8

Videos (saves .slp, renders on Modal, downloads mp4s):

    modal run scripts/deploy_modal.py::main --n 2 --steps 100 --video --out videos
    make videos N=2 STEPS=100

MAP-Elites (LLM rewrites MeleeAgents, evaluated vs CPU):

    modal run scripts/deploy_modal.py::mapelites --gens 8
    make mapelites GENS=8
"""

import os
import pathlib

import modal

# Config
SLIPPI_URL = "https://github.com/vladfi1/slippi-Ishiiruka/releases/download/exi-ai-0.2.0/Slippi_Online-x86_64-ExiAI.AppImage"
PLAYBACK_URL = "https://github.com/project-slippi/Ishiiruka-Playback/releases/download/v3.5.2/playback-3.5.2-Linux.zip"
LIBMELEE = "git+https://github.com/vladfi1/libmelee.git@v0.43.0"

# Shared by both images: Dolphin links these regardless of backend.
DOLPHIN_APT = [
    "libfuse2", "libasound2", "libpulse0", "libgl1", "libegl1",
    "libx11-6", "libxext6", "libxrandr2", "libxi6", "libxcursor1",
    "libxinerama1", "libevdev2", "libudev1", "libusb-1.0-0",
    "libglib2.0-0", "libgtk-3-0", "libvulkan1", "libdrm2", "libgbm1",
    "libatk-bridge2.0-0", "libatk1.0-0", "libpango-1.0-0", "libcairo2",
]

# Build image with Dolphin EXI-AI (needs Ubuntu 22.04+ for glibc 2.35)
image = (
    modal.Image.from_registry("ubuntu:22.04", add_python="3.11")
    .apt_install(
        "wget", "git", "squashfs-tools", "xvfb", "build-essential", "clang",
        *DOLPHIN_APT,
    )
    .run_commands(
        # Download and extract AppImage
        f"wget -q {SLIPPI_URL} -O /tmp/slippi.AppImage",
        "cd /tmp && offset=$(grep -aob 'hsqs' slippi.AppImage | awk -F: '$1>100000{print $1;exit}')"
        " && tail -c +$((offset+1)) slippi.AppImage > sq.img && unsquashfs -d ex sq.img",
        # Install to /opt/slippi/netplay (libmelee expects 'netplay' in path)
        "mkdir -p /opt/slippi/netplay",
        "cp /tmp/ex/usr/bin/dolphin-emu /opt/slippi/netplay/",
        "cp -r /tmp/ex/usr/bin/Sys /opt/slippi/netplay/ 2>/dev/null || true",
        "cp -r /tmp/ex/usr/lib /opt/slippi/netplay/ 2>/dev/null || true",
        "ln -s dolphin-emu /opt/slippi/netplay/Slippi_Online-x86_64.AppImage",
        "rm -rf /tmp/slippi.AppImage /tmp/sq.img /tmp/ex",
    )
    .pip_install(
        "numpy", "gymnasium", "fastapi", "uvicorn[standard]", "fancyflags",
        "portpicker", "openenv>=0.4.1", LIBMELEE,
    )
    .env(
        {
            "DOLPHIN_PATH": "/opt/slippi/netplay",
            "LD_LIBRARY_PATH": "/opt/slippi/netplay/lib",
            "DISPLAY": ":99",
        }
    )
)
# Local files have to come last in an image build, so the test variant branches off
# before they are added.
test_image = (
    image.pip_install("pytest", "pytest-asyncio")
    .add_local_python_source("smashgym")
    .add_local_dir("tests", "/root/tests")
)
image = image.add_local_python_source("smashgym")

# Rendering image: Slippi playback build + ffmpeg + a software OpenGL rasterizer.
# The playback build is what understands the comm-file protocol used to drive a
# replay; the netplay build above does not.
render_image = (
    modal.Image.from_registry("ubuntu:22.04", add_python="3.11")
    .apt_install(
        "wget", "unzip", "squashfs-tools", "xvfb", "ffmpeg",
        # llvmpipe. Frame dumping needs frames to actually be drawn, and there is
        # no GPU here, so Mesa rasterizes on the CPU.
        "libgl1-mesa-dri", "libgl1-mesa-glx", "libglu1-mesa", "mesa-utils",
        "libxkbcommon0", "libsm6", "libxrender1", "libfontconfig1",
        *DOLPHIN_APT,
    )
    .run_commands(
        f"wget -q {PLAYBACK_URL} -O /tmp/pb.zip",
        "cd /tmp && unzip -q pb.zip -d pb",
        # --appimage-extract avoids needing FUSE, which containers do not have.
        "cd /tmp/pb && chmod +x Slippi_Playback-x86_64.AppImage"
        " && ./Slippi_Playback-x86_64.AppImage --appimage-extract > /dev/null",
        "mkdir -p /opt/slippi/playback",
        "cp /tmp/pb/squashfs-root/usr/bin/dolphin-emu /opt/slippi/playback/",
        "cp -r /tmp/pb/squashfs-root/usr/lib /opt/slippi/playback/ 2>/dev/null || true",
        # Sys ships beside the AppImage in the zip; Dolphin looks for it next to
        # the binary and under /usr/share.
        "cp -r /tmp/pb/Sys /opt/slippi/playback/",
        "mkdir -p /usr/share/dolphin-emu && ln -s /opt/slippi/playback/Sys /usr/share/dolphin-emu/sys",
        "mkdir -p /opt/slippi/playback/User/Config",
        "mkdir -p /opt/slippi/playback/User/Dump/Frames /opt/slippi/playback/User/Dump/Audio",
        "chmod +x /opt/slippi/playback/dolphin-emu",
        "rm -rf /tmp/pb.zip /tmp/pb",
    )
    .env(
        {
            "LD_LIBRARY_PATH": "/opt/slippi/playback/lib",
            "DISPLAY": ":99",
            "LIBGL_ALWAYS_SOFTWARE": "1",
            "MESA_LOADER_DRIVER_OVERRIDE": "llvmpipe",
            # There is no audio device here; Dolphin must not try to open one.
            "SDL_AUDIODRIVER": "dummy",
        }
    )
    .add_local_python_source("smashgym")
)

app = modal.App("smashgym")
volume = modal.Volume.from_name("smashgym-data", create_if_missing=True)
server_secrets = (
    [
        modal.Secret.from_dict(
            {"SMASHGYM_MATCH_TOKEN": os.environ["SMASHGYM_MATCH_TOKEN"]}
        )
    ]
    if os.getenv("SMASHGYM_MATCH_TOKEN")
    else []
)


@app.function(
    image=image,
    volumes={"/data": volume},
    secrets=server_secrets,
    cpu=32,
    memory=8192,
    timeout=3600,
)
@modal.concurrent(  # how many requests can one replica handle? tune carefully!
    max_inputs=128
)
@modal.asgi_app()
def server():
    """The OpenEnv session endpoints and the match API, from one app."""
    import subprocess

    volume.reload()
    subprocess.Popen(
        ["Xvfb", ":99", "-screen", "0", "1024x768x24"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    # Set before importing the app: it reads these when the environment factory
    # and the process pool are built at import time.
    os.environ.update({
        "ISO_PATH": "/data/melee.iso",
        "DOLPHIN_PATH": "/opt/slippi/netplay",
        "ARTIFACT_DIR": "/data/matches",
        "SMASHGYM_SAVE": "1",
        "SMASHGYM_MAX_SESSIONS": os.environ.get("SMASHGYM_MAX_SESSIONS", "8"),
    })

    from smashgym.env.api import app, matches

    async def _sync_artifacts():
        """Push our writes and pull everyone else's."""
        await volume.commit.aio()
        await volume.reload.aio()

    async def _render(slp, mp4):
        """Hand rendering to the render image, which has the playback build."""
        await volume.commit.aio()  # the match container just wrote the .slp
        result = await render.remote.aio(str(slp), str(mp4))
        await volume.reload.aio()  # pick up the mp4 the render container wrote
        return result

    matches.renderer = _render
    matches.sync_artifacts = _sync_artifacts
    matches.artifact_root = pathlib.Path("/data/matches")
    return app


def _start_xvfb(display: str = ":99", size: str = "1920x1080x24") -> None:
    """Frame dumping needs a real drawable, so the Null backend will not do."""
    import subprocess
    import time

    subprocess.Popen(
        ["Xvfb", display, "-screen", "0", size, "-nolisten", "tcp"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(50):  # wait for the socket rather than sleeping blindly
        if os.path.exists(f"/tmp/.X11-unix/X{display.lstrip(':')}"):
            return
        time.sleep(0.1)


@app.function(
    image=render_image,
    volumes={"/data": volume},
    cpu=8,  # llvmpipe is CPU-bound; this is the render budget
    memory=8192,
    timeout=3600,
)
def render(
    slp_path: str,
    out_path: str | None = None,
    resolution: tuple[int, int] = (1280, 720),
    internal_scale: int = 1,
    timeout_seconds: float = 1800,
) -> dict:
    """Render one .slp on the volume to an .mp4 on the volume.

    `slp_path` is relative to the volume root or absolute under /data.
    Returns the output path and timing so the cost per replay is visible.
    """
    import time
    import traceback
    from pathlib import Path

    volume.reload()
    _start_xvfb()

    slp = Path(slp_path if slp_path.startswith("/data") else f"/data/{slp_path}")
    if not slp.exists():
        return {"slp": str(slp), "ok": False, "error": "replay not found"}

    if out_path is None:
        # matches/rollout-0/replay.slp would otherwise all collide on replay.mp4
        name = slp.parent.name if slp.stem == "replay" else slp.stem
        out = Path("/data/videos") / f"{name}.mp4"
    else:
        out = Path(out_path if out_path.startswith("/data") else f"/data/{out_path}")
    out.parent.mkdir(parents=True, exist_ok=True)

    from smashgym.env.viewer import SlpToMp4

    started = time.time()
    try:
        converter = SlpToMp4(
            dolphin_dir="/opt/slippi/playback",
            iso_path="/data/melee.iso",
            user_dir="/opt/slippi/playback/User",
            resolution=resolution,
            internal_scale=internal_scale,
        )
        converter.convert(str(slp), str(out), timeout_seconds=timeout_seconds)
    except Exception as e:
        return {
            "slp": str(slp),
            "ok": False,
            "error": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc(),
            "seconds": round(time.time() - started, 1),
        }

    volume.commit()
    size = out.stat().st_size if out.exists() else 0
    return {
        "slp": str(slp),
        "mp4": str(out),
        "ok": size > 0,
        "mb": round(size / 1e6, 2),
        "seconds": round(time.time() - started, 1),
    }


@app.function(image=render_image, volumes={"/data": volume}, timeout=3600)
def render_many(slp_paths: list[str], **kwargs) -> list[dict]:
    """Fan out across containers, one replay each."""
    return list(render.map(slp_paths, kwargs=kwargs))


@app.local_entrypoint()
def render_cli(slp: str = "", limit: int = 1, internal_scale: int = 1):
    """Render replays: `modal run scripts/deploy_modal.py::render_cli --slp replays/foo.slp`."""
    if slp:
        targets = [slp]
    else:
        targets = [p for p in _list_replays.remote()][:limit]
        if not targets:
            print("no .slp files found on the volume")
            return

    print(f"rendering {len(targets)} replay(s) at {internal_scale}x internal")
    for result in render.map(targets, kwargs={"internal_scale": internal_scale}):
        if result["ok"]:
            print(f"  ok   {result['mp4']}  {result['mb']} MB in {result['seconds']}s")
        else:
            print(f"  FAIL {result['slp']}: {result['error']}")
            if "traceback" in result:
                print(result["traceback"])


@app.function(image=render_image, volumes={"/data": volume})
def _list_replays() -> list[str]:
    from pathlib import Path

    volume.reload()
    found = list(Path("/data/replays").rglob("*.slp"))
    found += list(Path("/data/matches").rglob("*.slp"))
    return sorted(str(p) for p in found)


@app.function(image=test_image)
def test() -> int:
    """Run the suite where libmelee exists. `modal run scripts/deploy_modal.py::test`"""
    import subprocess

    return subprocess.run(["python", "-m", "pytest", "-q", "/root/tests"]).returncode


def _boot_runtime() -> None:
    """Xvfb + ISO paths. Shared by every in-process Dolphin function."""
    import subprocess

    volume.reload()
    subprocess.Popen(
        ["Xvfb", ":99", "-screen", "0", "1024x768x24"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    os.environ.update({
        "ISO_PATH": "/data/melee.iso",
        "DOLPHIN_PATH": "/opt/slippi/netplay",
        "ARTIFACT_DIR": "/data/matches",
    })


def _rush(observation, hold_frames: int = 4):
    """Run at the opponent and mash. Enough to drive a rollout."""
    import random

    from smashgym.env.models import MeleeAction

    me = observation["me"] if isinstance(observation, dict) else observation.me
    opponent = (
        observation["opponent"] if isinstance(observation, dict) else observation.opponent
    )
    if me is None or opponent is None:
        return MeleeAction(hold_frames=hold_frames)
    toward = 1.0 if opponent.position[0] > me.position[0] else 0.0
    close = abs(opponent.position[0] - me.position[0]) < 20
    return MeleeAction(
        main_x=toward,
        buttons=["A"] if close and random.random() < 0.4 else [],
        hold_frames=hold_frames,
    )


@app.function(image=image, volumes={"/data": volume}, cpu=8, memory=8192, timeout=1800)
def episode(
    seed: int = 0,
    max_steps: int = 200,
    hold_frames: int = 4,
    opponent: str = "cpu9",
    save: bool = False,
) -> dict:
    """One gym episode against real Dolphin. `episode.map` fans these out."""
    import time

    from smashgym.env import SmashEnv

    _boot_runtime()
    env = SmashEnv(
        opponent=opponent,
        max_frames=max_steps * hold_frames + 120,
        save=save,
    )
    started = time.perf_counter()
    try:
        obs, info = env.reset(seed=seed, options={"episode_id": f"rollout-{seed}"})
        total = 0.0
        terminated = truncated = False
        for _ in range(max_steps):
            obs, reward, terminated, truncated, info = env.step(_rush(obs, hold_frames))
            total += float(reward or 0.0)
            if terminated or truncated:
                break
        # The .slp is only flushed when Dolphin exits, so close before we look.
        job_id = env.state.job_id if save else None
        env.close()
        replay = None
        events: list = []
        if job_id:
            import json

            directory = pathlib.Path("/data/matches") / job_id
            named = directory / "replay.slp"
            slps = sorted(directory.glob("*.slp")) if directory.exists() else []
            replay = str(named if named.exists() else slps[0]) if slps else None
            events_path = directory / "events.json"
            if events_path.exists():
                events = json.loads(events_path.read_text())
        if save:
            volume.commit()
        return {
            "seed": seed,
            "winner": obs["winner"],
            "frames": obs["frame"],
            "return": round(total, 3),
            "done": terminated or truncated,
            "reason": info.get("reason"),
            "job_id": job_id,
            "replay": replay,
            "events": events,
            "seconds": round(time.perf_counter() - started, 1),
            "error": None,
        }
    except Exception as error:
        return {"seed": seed, "error": f"{type(error).__name__}: {error}"}
    finally:
        env.close()


ARTIFACT_NAMES = ("events.json", "result.json", "replay.slp")


def _download(remote: str, dest: pathlib.Path) -> None:
    """Pull one file off the volume onto this machine."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(b"".join(volume.read_file(remote)))


def _pull_episode(job_id: str, dest: pathlib.Path) -> list[pathlib.Path]:
    """Download the saved match folder (events, result, replay)."""
    got = []
    for name in ARTIFACT_NAMES:
        remote = f"matches/{job_id}/{name}"
        try:
            _download(remote, dest / name)
            got.append(dest / name)
        except Exception as error:
            print(f"  missing {remote}: {error}")
    return got


def _print_events(events: list) -> None:
    from smashgym.env.models import MatchEvent

    print(f"  {len(events)} events")
    for raw in events:
        print(f"    {MatchEvent(**raw)}")


@app.local_entrypoint()
def main(
    n: int = 8,
    steps: int = 200,
    hold_frames: int = 4,
    opponent: str = "cpu9",
    save: bool = False,
    video: bool = False,
    out: str = "episodes",
):
    """Run N gym episodes on Modal. `--save` pulls events; `--video` also renders."""
    save = save or video
    print(f"rolling out {n} episodes on Modal ({steps} steps, {opponent})")
    results = list(
        episode.map(
            range(n),
            kwargs={
                "max_steps": steps,
                "hold_frames": hold_frames,
                "opponent": opponent,
                "save": save,
            },
        )
    )
    ok = [r for r in results if not r.get("error")]
    failed = [r for r in results if r.get("error")]
    wins = {1: 0, 2: 0, None: 0}
    for result in ok:
        wins[result["winner"] if result["winner"] in (1, 2) else None] += 1
    print(f"{len(ok)} finished, {len(failed)} failed")
    print(f"  policy wins: {wins[1]}  opponent wins: {wins[2]}  draws: {wins[None]}")
    if ok:
        returns = sum(r["return"] for r in ok) / len(ok)
        frames = sum(r["frames"] for r in ok) / len(ok)
        wall = max(r["seconds"] for r in ok)
        print(f"  avg return  {returns:+.2f}")
        print(f"  avg frames  {frames:.0f} ({frames / 60:.1f}s of Melee)")
        print(f"  longest     {wall:.1f}s")
        print(f"  events      {sum(len(r.get('events') or []) for r in ok)}")
    for result in failed[:3]:
        print(f"  FAIL seed {result['seed']}: {result['error']}")

    dest = pathlib.Path(out)
    if save:
        for result in ok:
            job_id = result.get("job_id")
            if not job_id:
                continue
            folder = dest / job_id
            print(f"\n{job_id}")
            _pull_episode(job_id, folder)
            _print_events(result.get("events") or [])

    if video:
        slps = [r["replay"] for r in ok if r.get("replay")]
        if not slps:
            print("no replays to render; did the episodes finish before Dolphin flushed?")
            return results
        print(f"\nrendering {len(slps)} replay(s)")
        by_slp = {r["replay"]: r.get("job_id") for r in ok if r.get("replay")}
        for rendered in render.map(slps):
            if not rendered.get("ok"):
                print(f"  FAIL {rendered.get('slp')}: {rendered.get('error')}")
                continue
            job_id = by_slp.get(rendered["slp"]) or pathlib.Path(rendered["mp4"]).stem
            remote = rendered["mp4"].removeprefix("/data/")
            local = dest / job_id / "video.mp4"
            _download(remote, local)
            print(f"  {local}  {rendered['mb']} MB in {rendered['seconds']}s")

    return results


@app.function(image=image, volumes={"/data": volume}, cpu=8, memory=8192, timeout=1800)
def bench(steps: int = 60, hold_frames: int = 4, opponent: str = "cpu9") -> dict:
    """Play an episode against real Dolphin, in-process, and time it.

    Answers the question the wire cannot: what does a reset cost against a step?
    `modal run scripts/deploy_modal.py::bench`
    """
    import time

    _boot_runtime()

    from smashgym.env import SmashEnv
    from smashgym.env.models import MeleeAction

    env = SmashEnv(opponent=opponent, max_frames=steps * hold_frames + 120)
    timings, done_at, frames = [], None, 0
    try:
        started = time.perf_counter()
        obs, _ = env.reset(seed=0, options={"episode_id": "bench"})
        boot_s = time.perf_counter() - started

        action = MeleeAction(main_x=1.0, buttons=["A"], hold_frames=hold_frames)
        for i in range(steps):
            started = time.perf_counter()
            obs, reward, terminated, truncated, info = env.step(action)
            timings.append(time.perf_counter() - started)
            frames = obs["frame"]
            if terminated or truncated:
                done_at = i
                break
    finally:
        env.close()

    played = sum(timings)
    report = {
        "boot_s": round(boot_s, 2),
        "steps": len(timings),
        "hold_frames": hold_frames,
        "frames_played": frames,
        "step_ms_mean": round(1000 * played / max(len(timings), 1), 2),
        "step_ms_max": round(1000 * max(timings, default=0), 2),
        "play_s": round(played, 2),
        "boot_share_pct": round(100 * boot_s / (boot_s + played), 1),
        "realtime_x": round(frames / 60 / played, 2) if played else 0,
        "done_at_step": done_at,
    }
    for key, value in report.items():
        print(f"  {key}: {value}")
    return report


@app.function(image=image, volumes={"/data": volume}, cpu=8, memory=8192, timeout=1800)
def evaluate_agent(
    code: str = "",
    seed: int = 0,
    frames: int = 1800,
    stocks: int = 4,
    save: bool = False,
    opponent_code: str | None = None,
    cpu_vs_cpu: bool = False,
) -> dict:
    """Play agent source vs CPU 9, vs `opponent_code`, or CPU vs CPU."""
    import melee

    from smashgym.env.artifacts import find_replay, write_artifacts
    from smashgym.env.engine import DolphinRunner, play_match
    from smashgym.map_elites.evaluate import evaluation_from_result

    _boot_runtime()
    job_id = f"{'cpucpu' if cpu_vs_cpu else 'cpu' if opponent_code is None else 'vs'}-{seed}"
    replay_dir = f"/data/matches/{job_id}" if save else None
    if save:
        pathlib.Path(replay_dir).mkdir(parents=True, exist_ok=True)
    runner = DolphinRunner(
        dolphin_path="/opt/slippi/netplay",
        iso_path="/data/melee.iso",
        stage=melee.Stage.FINAL_DESTINATION,
        use_headless=True,
        stocks=stocks,
        max_frames=frames,
        enable_ffw=True,
        cpu_level=9,
        save_replay=save,
        replay_dir=replay_dir,
        max_match_seconds=600.0,
    )
    if cpu_vs_cpu:
        result = play_match(runner, None, None, job_id=job_id, max_frames=frames)
    else:
        result = play_match(
            runner, code, opponent_code, job_id=job_id, max_frames=frames
        )
    if save:
        result.replay_path = find_replay(replay_dir)
        write_artifacts(pathlib.Path(replay_dir), result)
        volume.commit()
    evaluation = evaluation_from_result(result)
    return {
        "job_id": job_id if save else None,
        "replay": result.replay_path,
        "fitness": evaluation.fitness,
        "cell": evaluation.cell,
        "stats": evaluation.stats,
        "events": evaluation.events,
        "error": evaluation.error,
        "frames": evaluation.frames,
        "winner": evaluation.winner,
        "p1_damage_dealt": result.p1.damage_dealt,
        "p1_damage_taken": result.p1.damage_taken,
        "p2_damage_dealt": result.p2.damage_dealt,
        "p2_damage_taken": result.p2.damage_taken,
        "p2_name": result.p2.name,
        "p2_character": result.p2.character,
    }


@app.local_entrypoint()
def cpu_match(
    code: str = "episodes/cpu-test/gpt5_bot_runnable.py",
    frames: int = 720,
    stocks: int = 1,
    seed: int = 0,
    video: bool = True,
    vs_cpu: bool = True,
    cpu_vs_cpu: bool = False,
    out: str = "episodes/cpu-test",
):
    """Play one agent file vs CPU 9, vs the seed, or CPU vs CPU."""
    from pathlib import Path

    from smashgym.env.models import MatchEvent
    from smashgym.lab.workspace import seed_source

    if cpu_vs_cpu:
        source = ""
        opponent = None
        label = "CPU 9 vs CPU 9"
        print(f"playing {label} ({frames} frames, {stocks} stock)")
        result = evaluate_agent.remote(
            source,
            seed=seed,
            frames=frames,
            stocks=stocks,
            save=True,
            cpu_vs_cpu=True,
        )
    else:
        source = Path(code).read_text()
        opponent = None if vs_cpu else seed_source()
        label = "CPU 9" if vs_cpu else "seed bot"
        print(f"playing {code} vs {label} ({frames} frames, {stocks} stock)")
        result = evaluate_agent.remote(
            source,
            seed=seed,
            frames=frames,
            stocks=stocks,
            save=True,
            opponent_code=opponent,
        )
    print(f"  error={result.get('error')}")
    print(f"  winner={result.get('winner')} frames={result.get('frames')}")
    print(
        f"  p1 dealt {result.get('p1_damage_dealt')} taken {result.get('p1_damage_taken')}"
    )
    print(
        f"  p2 ({result.get('p2_name')} {result.get('p2_character')}) "
        f"dealt {result.get('p2_damage_dealt')} taken {result.get('p2_damage_taken')}"
    )
    events = result.get("events") or []
    print(f"  {len(events)} events")
    for raw in events[:40]:
        print(f"    {MatchEvent(**raw)}")

    dest = Path(out) / (result.get("job_id") or f"cpu-{seed}")
    dest.mkdir(parents=True, exist_ok=True)
    if result.get("job_id"):
        _pull_episode(result["job_id"], dest)

    if video and result.get("replay"):
        print("rendering replay...")
        rendered = render.remote(result["replay"])
        if not rendered.get("ok"):
            print(f"  render failed: {rendered}")
            return result
        remote = rendered["mp4"].removeprefix("/data/")
        local = dest / "video.mp4"
        _download(remote, local)
        print(f"  {local}  {rendered.get('mb')} MB in {rendered.get('seconds')}s")
    return result


@app.local_entrypoint()
def mapelites(
    gens: int = 8,
    frames: int = 1800,
    dry_run: bool = False,
    model: str = "gpt-4o",
    out: str = "archives/mapelites.json",
):
    """Evolve MeleeAgents with MAP-Elites. `make mapelites GENS=8`"""
    import json
    from pathlib import Path

    from smashgym.map_elites import DryRunEmitter, OpenAIEmitter, run_map_elites

    def evaluate(code: str, seed: int) -> dict:
        return evaluate_agent.remote(code, seed, frames=frames)

    def on_step(generation, elite, kept):
        if elite is None:
            print(f"  gen {generation}  skipped (eval failed)")
            return
        mark = "KEPT" if kept else "discard"
        prefix = "seed" if generation == 0 else f"gen {generation}"
        print(f"  {prefix}  {mark}  {elite.summary()}")

    archive = run_map_elites(
        evaluate,
        DryRunEmitter() if dry_run else OpenAIEmitter(model=model),
        generations=gens,
        on_step=on_step,
    )
    print()
    print(archive.grid())
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(archive.to_dict(), indent=2))
    print(f"\nwrote {path}  ({len(archive)} elites)")
    return archive.to_dict()
