"""
SmashGym Modal Deployment

Deploy:  modal deploy scripts/deploy_modal.py
Upload:  modal run scripts/deploy_modal.py --action upload

Then call from anywhere: python examples/client_example.py

Uses vladfi1's EXI-AI Slippi build for headless fast-forward mode.
https://github.com/vladfi1/libmelee
"""

import modal
from pathlib import Path

# Config
SLIPPI_URL = "https://github.com/vladfi1/slippi-Ishiiruka/releases/download/exi-ai-0.2.0/Slippi_Online-x86_64-ExiAI.AppImage"
LIBMELEE = "git+https://github.com/vladfi1/libmelee.git@v0.43.0"
ISO_PATH = "/Users/shyam/roms/Super Smash Bros. Melee (USA) (En,Ja) (v1.02).iso"

# Build image with Dolphin EXI-AI (needs Ubuntu 22.04+ for glibc 2.35)
image = (
    modal.Image.from_registry("ubuntu:22.04", add_python="3.11")
    .apt_install(
        "wget", "git", "squashfs-tools", "xvfb", "build-essential", "clang",
        # Dolphin deps
        "libfuse2", "libasound2", "libpulse0", "libgl1", "libegl1",
        "libx11-6", "libxext6", "libxrandr2", "libxi6", "libxcursor1",
        "libxinerama1", "libevdev2", "libudev1", "libusb-1.0-0",
        "libglib2.0-0", "libgtk-3-0", "libvulkan1", "libdrm2", "libgbm1",
        "libatk-bridge2.0-0", "libatk1.0-0", "libpango-1.0-0", "libcairo2",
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
    .pip_install("numpy", "fastapi", "uvicorn[standard]", "fancyflags", "portpicker", LIBMELEE)
    .env(
        {
            "DOLPHIN_PATH": "/opt/slippi/netplay",
            "LD_LIBRARY_PATH": "/opt/slippi/netplay/lib",
            "DISPLAY": ":99",
        }
    )
)
image = image.add_local_python_source("smashgym")

app = modal.App("smashgym")
volume = modal.Volume.from_name("smashgym-data", create_if_missing=True)


@app.function(image=image, volumes={"/data": volume}, cpu=16, memory=8192, timeout=3600)
@modal.asgi_app()
def server():
    """FastAPI server for running Melee matches."""
    import os, subprocess
    volume.reload()  # Pick up any new files uploaded to volume
    subprocess.Popen(["Xvfb", ":99", "-screen", "0", "1024x768x24"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.environ.update({"ISO_PATH": "/data/melee.iso", "DOLPHIN_PATH": "/opt/slippi/netplay"})
    from smashgym.server import app as fastapi_app
    return fastapi_app

# @app.local_entrypoint()
# def main(action: str = "help", iso_url: str = ""):
#     """CLI: upload ISO to Modal volume"""
#     else:
#         print("Deploy:  modal deploy scripts/deploy_modal.py")
#         print("Upload:  modal volume put smashgym-data /path/to/melee.iso melee.iso")
#         print("   or:   modal run scripts/deploy_modal.py --action upload --iso-url 'https://...'")
#         print("")
#         print("Then call from anywhere: python examples/client_example.py")
