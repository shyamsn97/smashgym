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
    ):
        """
        Initialize the converter.

        Args:
            dolphin_dir: Path to Slippi Dolphin installation
            iso_path: Path to Melee ISO (v1.02 NTSC)
            user_dir: Optional path to Dolphin User directory
            resolution: Output video resolution (width, height)
            bitrateKbps: Video bitrate in Kbps
        """
        self.dolphin_dir = Path(dolphin_dir)
        self.iso_path = Path(iso_path)
        self.resolution = resolution
        self.bitrateKbps = bitrateKbps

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

    def convert(
        self,
        slp_path: str,
        output_path: Optional[str] = None,
        timeout_seconds: float = 600,
        poll_interval: float = 1.0,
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

        Returns:
            Path to the output .mp4 file
        """
        slp_path = Path(slp_path).resolve()
        if not slp_path.exists():
            raise FileNotFoundError(f"Replay file not found: {slp_path}")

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

            # Clear any old dumps
            for old_dump in orig_frames_dir.glob("framedump*.avi"):
                old_dump.unlink()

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
            video_file = self._wait_for_dump(
                process,
                [frames_dir, orig_frames_dir],
                timeout_seconds,
                poll_interval,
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
            self._encode_video(video_file, audio_file, output_path)

        print(f"Done! Output: {output_path}")
        return str(output_path)

    def _wait_for_dump(
        self,
        process: subprocess.Popen,
        frames_dirs: list[Path],
        timeout_seconds: float,
        poll_interval: float,
    ) -> Path:
        """Wait for Dolphin to finish dumping frames."""
        start_time = time.time()
        last_size = 0
        stable_count = 0
        video_file = None

        print("Waiting for frame dump...")

        while time.time() - start_time < timeout_seconds:
            # Check if process exited
            if process.poll() is not None:
                print(f"Dolphin exited with code {process.returncode}")
                break

            # Look for video file
            for frames_dir in frames_dirs:
                for name in ["framedump0.avi", "framedump1.avi"]:
                    candidate = frames_dir / name
                    if candidate.exists():
                        video_file = candidate
                        break
                if video_file:
                    break

            if video_file and video_file.exists():
                current_size = video_file.stat().st_size
                if current_size > 0:
                    if current_size == last_size:
                        stable_count += 1
                        if stable_count >= 3:
                            print(
                                f"Frame dump complete ({current_size / 1024 / 1024:.1f} MB)"
                            )
                            break
                    else:
                        stable_count = 0
                        print(
                            f"  Dumping... {current_size / 1024 / 1024:.1f} MB",
                            end="\r",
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

        # Find video file if not found yet
        if video_file is None or not video_file.exists():
            for frames_dir in frames_dirs:
                for name in ["framedump0.avi", "framedump1.avi"]:
                    candidate = frames_dir / name
                    if candidate.exists():
                        video_file = candidate
                        break
                if video_file:
                    break

        if video_file is None or not video_file.exists():
            raise FileNotFoundError(
                "No frame dump found.\n\n"
                "Make sure frame dumping is enabled in Dolphin:\n"
                "1. Open Slippi Dolphin manually\n"
                "2. Go to Graphics Settings > Advanced\n"
                "3. Check 'Dump Frames' and 'Dump Audio'\n"
                "4. Try again"
            )

        return video_file

    def _encode_video(
        self,
        video_file: Path,
        audio_file: Optional[Path],
        output_path: Path,
    ):
        """Combine video and audio with ffmpeg."""
        cmd = ["ffmpeg", "-y", "-i", str(video_file)]

        if audio_file and audio_file.exists():
            cmd.extend(["-i", str(audio_file)])

        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
            ]
        )

        if self.resolution != (0, 0):
            cmd.extend(["-vf", f"scale={self.resolution[0]}:{self.resolution[1]}"])

        if audio_file and audio_file.exists():
            cmd.extend(["-c:a", "aac", "-b:a", "192k"])

        cmd.append(str(output_path))

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"ffmpeg error: {result.stderr}")
            raise RuntimeError(f"ffmpeg failed with code {result.returncode}")

    def _setup_ini_files(self, user_dir: Path):
        """Configure Dolphin INI files for frame dumping."""
        config_dir = user_dir / "Config"
        config_dir.mkdir(parents=True, exist_ok=True)

        dolphin_ini = config_dir / "Dolphin.ini"
        gfx_ini = config_dir / "GFX.ini"

        # Dolphin.ini
        dp = configparser.ConfigParser()
        dp.optionxform = str
        if dolphin_ini.exists():
            dp.read(dolphin_ini)

        for section, opts in {
            "Movie": [("DumpFrames", "True"), ("DumpFramesSilent", "True")],
            "DSP": [("DumpAudio", "True"), ("DumpAudioSilent", "True")],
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

        with open(gfx_ini, "w") as f:
            gp.write(f)
