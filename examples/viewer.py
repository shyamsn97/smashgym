"""
Convert a Slippi replay (.slp) to video (.mp4) using Dolphin.

Requirements:
    - Slippi Dolphin playback build (from slippi.gg)
    - ffmpeg (brew install ffmpeg)
    - Melee ISO (v1.02 NTSC)

IMPORTANT: Enable frame dumping in Dolphin first:
    1. Open Slippi Dolphin manually
    2. Go to Graphics Settings > Advanced
    3. Check "Dump Frames" and "Dump Audio"

Usage:
    python examples/viewer.py /path/to/replay.slp [output.mp4]
"""

import os
import sys
from pathlib import Path


def main():
    DOLPHIN_DIR = os.path.expanduser(
        os.environ.get("DOLPHIN_DIR", "~/Library/Application Support/Slippi Launcher/playback")
    )
    ISO_PATH = os.environ.get("ISO_PATH")
    if not ISO_PATH:
        raise SystemExit("set ISO_PATH to your Melee v1.02 ISO")

    args = sys.argv[1:]

    if not args:
        raise SystemExit(__doc__)
    slp_path = args[0]

    if len(args) > 1:
        output_path = args[1]
    else:
        output_path = Path(slp_path).with_suffix(".mp4")

    from smashgym.env.viewer import SlpToMp4

    converter = SlpToMp4(
        dolphin_dir=DOLPHIN_DIR,
        iso_path=ISO_PATH,
        resolution=(1920, 1080),
    )

    try:
        result = converter.convert(slp_path, str(output_path))
        print(f"\nSuccess! Saved to: {result}")
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
