# SmashGym bot-as-action server (SmashBotEnv).
#
# Build from the SmashGym repository root:
#   docker build -f environments/smashgym_bots/proj/Dockerfile -t smashgym-bots .
#
# Mount a Melee ISO and a pool volume at runtime:
#   docker run -p 8000:8000 \
#     -v $ISO_PATH:/data/melee.iso \
#     -v smashgym-pool:/data/matches \
#     smashgym-bots
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    DOLPHIN_PATH=/opt/slippi/netplay \
    ISO_PATH=/data/melee.iso \
    ARTIFACT_DIR=/data/matches \
    SMASHGYM_POOL_PATH=/data/matches/pool.json \
    LD_LIBRARY_PATH=/opt/slippi/netplay/lib \
    DISPLAY=:99

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3-pip git wget squashfs-tools xvfb \
        build-essential clang ca-certificates \
        libfuse2 libasound2 libpulse0 libgl1 libegl1 \
        libx11-6 libxext6 libxrandr2 libxi6 libxcursor1 \
        libxinerama1 libevdev2 libudev1 libusb-1.0-0 \
        libglib2.0-0 libgtk-3-0 libvulkan1 libdrm2 libgbm1 \
        libatk-bridge2.0-0 libatk1.0-0 libpango-1.0-0 libcairo2 \
    && rm -rf /var/lib/apt/lists/*

ARG SLIPPI_URL=https://github.com/vladfi1/slippi-Ishiiruka/releases/download/exi-ai-0.2.0/Slippi_Online-x86_64-ExiAI.AppImage
RUN wget -q "$SLIPPI_URL" -O /tmp/slippi.AppImage \
    && cd /tmp \
    && offset=$(grep -aob 'hsqs' slippi.AppImage | awk -F: '$1>100000{print $1;exit}') \
    && tail -c +$((offset+1)) slippi.AppImage > sq.img \
    && unsquashfs -d ex sq.img \
    && mkdir -p /opt/slippi/netplay \
    && cp /tmp/ex/usr/bin/dolphin-emu /opt/slippi/netplay/ \
    && cp -r /tmp/ex/usr/bin/Sys /opt/slippi/netplay/ 2>/dev/null || true \
    && cp -r /tmp/ex/usr/lib /opt/slippi/netplay/ 2>/dev/null || true \
    && ln -s dolphin-emu /opt/slippi/netplay/Slippi_Online-x86_64.AppImage \
    && rm -rf /tmp/slippi.AppImage /tmp/sq.img /tmp/ex

WORKDIR /app

COPY pyproject.toml README.md ./
RUN python3.11 -m pip install --no-cache-dir --upgrade pip \
    && mkdir -p smashgym \
    && touch smashgym/__init__.py \
    && python3.11 -m pip install --no-cache-dir ".[server]"

COPY smashgym ./smashgym

EXPOSE 8000

CMD ["sh", "-c", "Xvfb :99 -screen 0 1024x768x24 >/dev/null 2>&1 & exec smashgym-bot-server"]
