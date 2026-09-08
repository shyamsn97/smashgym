"""
Convert .slp replay files to .mp4 videos using Slippi Dolphin.

Requires:
    - Slippi Dolphin playback build (download from slippi.gg)
    - ffmpeg (brew install ffmpeg)
    - Melee ISO (v1.02 NTSC)
"""

import configparser
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Optional


class SlpToMp4:
    """Convert .slp replay files to .mp4 videos using Slippi Dolphin frame dumping."""

    MELEE_FPS = 60

    def __init__(
        self,
        dolphin_dir: str,
        iso_path: str,
        user_dir: Optional[str] = None,
        resolution: tuple[int, int] = (1920, 1080),
        bitrateKbps: int = 15000,
        gfx_backend: str = "OGL",
        internal_scale: int = 2,
        unthrottle: bool = False,
    ):
        """
        Initialize the converter.

        Args:
            dolphin_dir: Path to Slippi Dolphin installation
            iso_path: Path to Melee ISO (v1.02 NTSC)
            user_dir: Optional path to Dolphin User directory
            resolution: Output video resolution (width, height)
            bitrateKbps: Video bitrate in Kbps
            gfx_backend: Dolphin video backend. Must draw real frames, so "Null"
                will silently produce no dump.
            internal_scale: Render multiplier over Melee's native 640x528. The
                dominant cost when rasterizing on the CPU.
            unthrottle: Let emulation run ahead of the frame encoder. Off by
                default because the encoder then loses frames it never catches up
                on, and the audio dump (which is cheap) completes anyway, so the
                result is a short video glued to full-length audio.
        """
        self.dolphin_dir = Path(dolphin_dir)
        self.iso_path = Path(iso_path)
        self.resolution = resolution
        self.bitrateKbps = bitrateKbps
        self.gfx_backend = gfx_backend
        self.internal_scale = internal_scale
        self.unthrottle = unthrottle

        if not self.iso_path.exists():
            raise FileNotFoundError(f"ISO not found: {self.iso_path}")

        # Find dolphin executable
        self.dolphin_bin = self._find_dolphin_executable()

        # Find User directory
        if user_dir:
            self.base_user_dir = Path(user_dir)
        else:
            self.base_user_dir = self._find_user_dir()

        if not self.base_user_dir.exists():
            raise FileNotFoundError(f"User directory not found: {self.base_user_dir}")

    def _find_dolphin_executable(self) -> Path:
        """Find the Dolphin executable based on platform."""
        if sys.platform == "darwin":
            app_path = self.dolphin_dir / "Slippi Dolphin.app"
            if app_path.exists():
                return app_path / "Contents/MacOS/Slippi Dolphin"
            app_path = self.dolphin_dir / "Dolphin.app"
            if app_path.exists():
                return app_path / "Contents/MacOS/Dolphin"
        elif sys.platform == "win32":
            for name in ["Slippi Dolphin.exe", "Dolphin.exe"]:
                exe = self.dolphin_dir / name
                if exe.exists():
                    return exe
        else:
            for name in ["dolphin-emu", "dolphin-emu-nogui"]:
                exe = self.dolphin_dir / name
                if exe.exists():
                    return exe

        exe = self.dolphin_dir / "dolphin-emu"
        if exe.exists():
            return exe

        raise FileNotFoundError(
            f"Could not find Dolphin executable in {self.dolphin_dir}"
        )

    def _find_user_dir(self) -> Path:
        """Find the Dolphin User directory based on platform."""
        if sys.platform == "darwin":
            candidates = [
                Path.home()
                / "Library/Application Support/com.project-slippi.dolphin/playback",
                Path.home() / "Library/Application Support/Slippi Dolphin",
                Path.home() / "Library/Application Support/Dolphin",
            ]
        elif sys.platform == "win32":
            appdata = Path(os.environ.get("APPDATA", ""))
            candidates = [
                appdata / "Slippi Launcher/playback/User",
                self.dolphin_dir / "User",
            ]
        else:
            candidates = [
                Path.home() / ".config/SlippiPlayback",
                Path.home() / ".config/slippi-dolphin",
                Path.home() / ".local/share/dolphin-emu",
                self.dolphin_dir / "User",
            ]

        for candidate in candidates:
            if candidate.exists():
                return candidate

        return self.dolphin_dir / "User"

    # Melee replays begin 123 frames before the "GO!" frame.
    PRE_GO_FRAMES = 123

    def expected_frames(self, slp_path: Path) -> Optional[int]:
        """Frame count from the replay's own metadata, or None if unfinalized.

        This is the only real ground truth for "is the render complete"; file size
        settling and process exit are proxies that can both fire while Dolphin is
        still working.

        Read directly rather than through a parser library because Slippi only
        backfills the raw length and metadata footer when a game ends cleanly. A
        replay whose recording was killed has neither, and a full parser just
        raises on it instead of telling us that.
        """
        try:
            data = slp_path.read_bytes()
        except OSError:
            return None

        start = data.rfind(b"metadata")
        if start < 0:
            return None
        key = data.find(b"lastFrame", start)
        if key < 0:
            return None

        widths = {b"i": 1, b"U": 1, b"I": 2, b"l": 4, b"L": 8}
        pos = key + len(b"lastFrame")
        width = widths.get(data[pos : pos + 1])
        if width is None:
            return None
        raw = data[pos + 1 : pos + 1 + width]
        if len(raw) < width:
            return None
        signed = data[pos : pos + 1] != b"U"
        return int.from_bytes(raw, "big", signed=signed) + self.PRE_GO_FRAMES

    @staticmethod
    def is_finalized(slp_path: Path) -> bool:
        """Whether Slippi closed this replay out properly.

        An unfinalized replay still plays back, because Dolphin reads the event
        stream tolerantly, but it has no metadata and stats tools will reject it.
        """
        try:
            with open(slp_path, "rb") as f:
                head = f.read(64)
        except OSError:
            return False
        marker = b"raw[$U#l"
        i = head.find(marker)
        if i < 0:
            return False
        length = int.from_bytes(head[i + len(marker) : i + len(marker) + 4], "big")
        return length > 0

    def probe_duration(self, path: Path, stream: str = "v:0") -> Optional[float]:
        """Stream duration in seconds via ffprobe, or None if unreadable."""
        result = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-select_streams", stream,
                "-show_entries", "stream=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
        )
        try:
            return float(result.stdout.strip().splitlines()[0])
        except (ValueError, IndexError):
            return None

    def convert(
        self,
        slp_path: str,
        output_path: Optional[str] = None,
        timeout_seconds: float = 600,
        poll_interval: float = 1.0,
        min_completeness: float = 0.95,
    ) -> str:
        """
        Convert an .slp replay file to .mp4 video.

        NOTE: You must enable frame dumping in Dolphin first:
        1. Open Slippi Dolphin
        2. Graphics Settings > Advanced
        3. Check "Dump Frames" and "Dump Audio"

        Args:
            slp_path: Path to the .slp file
            output_path: Output .mp4 path
            timeout_seconds: Maximum time to wait for Dolphin
            poll_interval: How often to check if done
            min_completeness: Fail if the dumped video covers less than this
                fraction of the replay. Guards against returning a truncated video,
                which otherwise looks like success.

        Returns:
            Path to the output .mp4 file
        """
        slp_path = Path(slp_path).resolve()
        if not slp_path.exists():
            raise FileNotFoundError(f"Replay file not found: {slp_path}")

        wanted_frames = self.expected_frames(slp_path)
        if wanted_frames:
            print(f"Replay is {wanted_frames} frames ({wanted_frames / self.MELEE_FPS:.1f}s)")
        else:
            print(
                "Replay has no metadata footer (recording was not finalized), so "
                "the expected length is unknown and the completeness check is off."
            )

        output_path = (
            Path(output_path).resolve() if output_path else slp_path.with_suffix(".mp4")
        )
        job_id = str(uuid.uuid4())

        print(f"Converting: {slp_path}")
        print(f"Output: {output_path}")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            user_dir = tmpdir / f"User-{job_id[:8]}"
            comm_file = tmpdir / f"comm-{job_id[:8]}.json"

            # Copy User directory
            print(f"Copying user directory from {self.base_user_dir}...")
            shutil.copytree(self.base_user_dir, user_dir, dirs_exist_ok=True)

            # Create dump directories
            frames_dir = user_dir / "Dump" / "Frames"
            audio_dir = user_dir / "Dump" / "Audio"
            frames_dir.mkdir(parents=True, exist_ok=True)
            audio_dir.mkdir(parents=True, exist_ok=True)

            # Also ensure dump dirs exist in base user dir
            orig_frames_dir = self.base_user_dir / "Dump" / "Frames"
            orig_audio_dir = self.base_user_dir / "Dump" / "Audio"
            orig_frames_dir.mkdir(parents=True, exist_ok=True)
            orig_audio_dir.mkdir(parents=True, exist_ok=True)

            # Clear any old dumps. Stale segments from a previous run would
            # otherwise be concatenated into this one.
            for stale_dir in (orig_frames_dir, frames_dir):
                for old_dump in stale_dir.glob("framedump*.avi"):
                    old_dump.unlink()
            for stale_dir in (orig_audio_dir, audio_dir):
                for old_audio in stale_dir.glob("*.wav"):
                    old_audio.unlink()

            # Configure INI files for frame dumping
            self._setup_ini_files(user_dir)
            self._setup_ini_files(self.base_user_dir)

            # Create comm file for Slippi playback
            comm_data = {
                "mode": "normal",
                "replay": str(slp_path),
                "isRealTimeMode": False,
                "commandId": job_id,
            }
            comm_file.write_text(json.dumps(comm_data))

            # Build Dolphin command
            cmd = [
                str(self.dolphin_bin),
                "-i",
                str(comm_file),
                "-b",
                "-e",
                str(self.iso_path),
                "-u",
                str(user_dir),
            ]
            print("Running Dolphin...")

            # Start Dolphin
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )

            # Wait for frame dump
            video_files = self._wait_for_dump(
                process,
                [frames_dir, orig_frames_dir],
                timeout_seconds,
                poll_interval,
                wanted_frames,
            )

            # Find audio file
            audio_file = None
            for adir in [audio_dir, orig_audio_dir]:
                for f in adir.glob("*.wav"):
                    audio_file = f
                    break
                if audio_file:
                    break

            # Encode to MP4
            print("Encoding video...")
            self._encode_video(video_files, audio_file, output_path)

            self._check_completeness(output_path, wanted_frames, min_completeness)

        print(f"Done! Output: {output_path}")
        return str(output_path)

    def _check_completeness(
        self,
        output_path: Path,
        wanted_frames: Optional[int],
        min_completeness: float,
    ) -> None:
        """Refuse to pass off a truncated render as a finished one."""
        got = self.probe_duration(output_path)
        if got is None:
            return
        # Empty dumps fail. Short matches (a 30-step rollout is ~2s) must not.
        if got < 0.4:
            raise RuntimeError(f"video is only {got:.1f}s long; the frame dump failed")
        if not wanted_frames or min_completeness <= 0:
            return
        wanted = wanted_frames / self.MELEE_FPS
        if got < wanted * min_completeness:
            raise RuntimeError(
                f"video is {got:.1f}s but the replay is {wanted:.1f}s "
                f"({got / wanted:.0%} complete). The frame dump was cut short: "
                f"raise timeout_seconds, or lower internal_scale so the renderer "
                f"can keep up."
            )

    def _wait_for_dump(
        self,
        process: subprocess.Popen,
        frames_dirs: list[Path],
        timeout_seconds: float,
        poll_interval: float,
        wanted_frames: Optional[int] = None,
        stable_polls: int = 15,
    ) -> list[Path]:
        """Wait for Dolphin to finish dumping frames.

        Dolphin in batch mode exits on its own at the end of a replay, so process
        exit is the signal to trust. Size stability is only a fallback for when it
        hangs instead, and it needs a generous window: the encoder writes in bursts
        and a short window mistakes a pause for completion, silently truncating.
        """
        start_time = time.time()
        last_size = 0
        stable_count = 0
        wanted_seconds = wanted_frames / self.MELEE_FPS if wanted_frames else None

        print("Waiting for frame dump...")

        while time.time() - start_time < timeout_seconds:
            # Check if process exited
            if process.poll() is not None:
                print(f"Dolphin exited with code {process.returncode}")
                break

            segments = self._find_segments(frames_dirs)
            current_size = sum(s.stat().st_size for s in segments)
            if current_size > 0:
                if current_size == last_size:
                    stable_count += 1
                    if stable_count >= stable_polls:
                        print(
                            f"Frame dump idle for {stable_polls * poll_interval:.0f}s "
                            f"({current_size / 1024 / 1024:.1f} MB), assuming complete"
                        )
                        break
                else:
                    stable_count = 0
                    elapsed = time.time() - start_time
                    got = sum(self.probe_duration(s) or 0 for s in segments)
                    progress = f" in {len(segments)} segment(s)"
                    if got and wanted_seconds:
                        progress += (
                            f" | {got:.0f}/{wanted_seconds:.0f}s "
                            f"({got / wanted_seconds:.0%}) at {got / max(elapsed, 1):.1f}x"
                        )
                    print(
                        f"  Dumping {current_size / 1024 / 1024:.1f} MB{progress}",
                        flush=True,
                    )
                last_size = current_size

            time.sleep(poll_interval)
        else:
            print(f"Timeout reached ({timeout_seconds}s)")

        # Terminate Dolphin
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

        segments = self._find_segments(frames_dirs)
        if not segments:
            raise FileNotFoundError(
                "No frame dump found.\n\n"
                "Make sure frame dumping is enabled in Dolphin:\n"
                "1. Open Slippi Dolphin manually\n"
                "2. Go to Graphics Settings > Advanced\n"
                "3. Check 'Dump Frames' and 'Dump Audio'\n"
                "4. Try again"
            )

        print(f"Frame dump: {len(segments)} segment(s)")
        for s in segments:
            print(f"  {s.name}  {s.stat().st_size / 1024 / 1024:.1f} MB  {self.probe_duration(s)}s")
        return segments

    def _audio_offset(self, video_files: list[Path], audio_file: Path) -> float:
        """How much longer the audio dump is than the video, i.e. the lead to cut."""
        video_total = sum(self.probe_duration(v) or 0 for v in video_files)
        audio_total = self.probe_duration(audio_file, stream="a:0")
        if not video_total or not audio_total:
            return 0.0
        return max(0.0, audio_total - video_total)

    @staticmethod
    def _find_segments(frames_dirs: list[Path]) -> list[Path]:
        """All framedump segments, in order.

        Dolphin closes the current dump and opens `framedump<n+1>.avi` whenever the
        video format changes mid-recording, which Melee does between the menu and
        the match. Taking only `framedump0.avi` silently keeps a few seconds of
        footage and drops the game.
        """
        for frames_dir in frames_dirs:
            found = sorted(
                (p for p in frames_dir.glob("framedump*.avi") if p.stat().st_size > 0),
                key=lambda p: int("".join(c for c in p.stem if c.isdigit()) or 0),
            )
            if found:
                return found
        return []

    def _encode_video(
        self,
        video_files: list[Path],
        audio_file: Optional[Path],
        output_path: Path,
    ):
        """Concatenate the dump segments and mux with audio.

        Uses the concat filter rather than the concat demuxer because segments can
        differ in dimensions — that format change is often why Dolphin split them —
        and the demuxer requires identical streams. Scaling first makes them match.
        """
        width, height = self.resolution if self.resolution != (0, 0) else (1280, 720)
        has_audio = bool(audio_file and audio_file.exists())

        cmd = ["ffmpeg", "-y"]
        for f in video_files:
            cmd.extend(["-i", str(f)])
        if has_audio:
            # Audio dumps from console boot while video starts at the replay, so the
            # wav leads by however long booting and menuing took. Both dumps stop
            # together, so aligning the tails puts them back in sync.
            offset = self._audio_offset(video_files, audio_file)
            if offset > 0.1:
                print(f"Trimming {offset:.1f}s of pre-replay audio")
                cmd.extend(["-ss", f"{offset:.3f}"])
            cmd.extend(["-i", str(audio_file)])

        scaled = "".join(
            f"[{i}:v]scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:-1:-1,setsar=1[v{i}];"
            for i in range(len(video_files))
        )
        joined = "".join(f"[v{i}]" for i in range(len(video_files)))
        filter_complex = f"{scaled}{joined}concat=n={len(video_files)}:v=1:a=0[v]"

        cmd.extend(["-filter_complex", filter_complex, "-map", "[v]"])
        if has_audio:
            cmd.extend(
                ["-map", f"{len(video_files)}:a", "-c:a", "aac", "-b:a", "192k", "-shortest"]
            )

        cmd.extend(
            [
                "-c:v", "libx264",
                "-preset", "medium",
                "-crf", "18",
                "-pix_fmt", "yuv420p",
                str(output_path),
            ]
        )

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"ffmpeg error: {result.stderr[-2000:]}")
            raise RuntimeError(f"ffmpeg failed with code {result.returncode}")

    def _setup_ini_files(self, user_dir: Path):
        """Configure Dolphin INI files for frame dumping."""
        config_dir = user_dir / "Config"
        config_dir.mkdir(parents=True, exist_ok=True)

        dolphin_ini = config_dir / "Dolphin.ini"
        gfx_ini = config_dir / "GFX.ini"

        core = [
            ("GFXBackend", self.gfx_backend),
            # Without a device this must be the null backend, or Dolphin can hang
            # trying to open one. Audio still reaches the mixer, so the dump works.
            ("DSPHLE", "True"),
        ]
        if self.unthrottle:
            core.append(("EmulationSpeed", "0"))

        # Dolphin.ini
        dp = configparser.ConfigParser()
        dp.optionxform = str
        if dolphin_ini.exists():
            dp.read(dolphin_ini)

        for section, opts in {
            "Core": core,
            "Movie": [("DumpFrames", "True"), ("DumpFramesSilent", "True")],
            "DSP": [
                ("DumpAudio", "True"),
                ("DumpAudioSilent", "True"),
                ("Backend", "No audio output"),
            ],
            "Display": [("Fullscreen", "False"), ("RenderToMain", "False")],
        }.items():
            if not dp.has_section(section):
                dp.add_section(section)
            for k, v in opts:
                dp.set(section, k, v)

        with open(dolphin_ini, "w") as f:
            dp.write(f)

        # GFX.ini
        gp = configparser.ConfigParser()
        gp.optionxform = str
        if gfx_ini.exists():
            gp.read(gfx_ini)

        if not gp.has_section("Settings"):
            gp.add_section("Settings")
        gp.set("Settings", "DumpFrames", "True")
        gp.set("Settings", "DumpFramesSilent", "True")
        gp.set("Settings", "BitrateKbps", str(self.bitrateKbps))
        # Dolphin renamed this key between the 5.0 era and later builds, and which
        # one Ishiiruka honours depends on the build. Writing both is harmless:
        # the unrecognised key is ignored. EFBScale used an enum where 2 was 1x.
        gp.set("Settings", "InternalResolution", str(self.internal_scale))
        gp.set("Settings", "EFBScale", str(2 * self.internal_scale))

        with open(gfx_ini, "w") as f:
            gp.write(f)
