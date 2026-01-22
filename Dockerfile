# Dolphin EXI-AI Docker Image for Melee Bot Training
# Works on any platform via Docker (uses QEMU emulation on ARM64)

FROM --platform=linux/amd64 ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

# Install dependencies (including Python 3.11 from deadsnakes PPA)
RUN apt-get update && apt-get install -y \
    wget \
    git \
    build-essential \
    software-properties-common \
    squashfs-tools \
    libfuse2 \
    # Libraries needed by Dolphin
    libasound2 \
    libpulse0 \
    libgl1 \
    libegl1 \
    libgles2 \
    libx11-6 \
    libxext6 \
    libxrandr2 \
    libxi6 \
    libxcursor1 \
    libxinerama1 \
    libxxf86vm1 \
    libevdev2 \
    libudev1 \
    libusb-1.0-0 \
    libglib2.0-0 \
    libgtk-3-0 \
    libvulkan1 \
    libdrm2 \
    libgbm1 \
    # Virtual framebuffer for headless display
    xvfb \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update \
    && apt-get install -y python3.11 python3.11-venv python3.11-dev \
    && rm -rf /var/lib/apt/lists/*

# Download and extract Slippi EXI-AI AppImage
# Extract SquashFS manually (can't execute AppImage under QEMU)
WORKDIR /opt
RUN wget -q https://github.com/vladfi1/slippi-Ishiiruka/releases/download/exi-ai-0.2.0/Slippi_Online-x86_64-ExiAI.AppImage -O slippi.AppImage && \
    # Find the REAL SquashFS offset (skip false positives in metadata)
    offset=$(LC_ALL=C grep -aob 'hsqs' slippi.AppImage | awk -F: '$1 > 100000 {print $1; exit}') && \
    echo "Found SquashFS at offset: $offset" && \
    # Extract SquashFS portion
    tail -c +$((offset + 1)) slippi.AppImage > squashfs.img && \
    # Decompress to temp directory
    unsquashfs -d appimage_extract squashfs.img && \
    # Reorganize: libmelee expects "netplay" in path with specific structure
    mkdir -p /opt/slippi/netplay && \
    cp appimage_extract/usr/bin/dolphin-emu /opt/slippi/netplay/ && \
    cp -r appimage_extract/usr/bin/Sys /opt/slippi/netplay/ && \
    cp -r appimage_extract/usr/lib /opt/slippi/netplay/ && \
    # Create symlink that libmelee expects
    ln -s /opt/slippi/netplay/dolphin-emu /opt/slippi/netplay/Slippi_Online-x86_64.AppImage && \
    # Cleanup
    rm -rf slippi.AppImage squashfs.img appimage_extract

# Pre-create config in all locations during build
RUN mkdir -p /root/.config/SlippiOnline/Config \
             /root/.config/dolphin-emu/Config \
             /root/.local/share/dolphin-emu/Config \
             /opt/slippi/netplay/User/Config && \
    CONFIG="[Core]\nCPUCore = 0\nCPUThread = False\nFastmem = False\nMMU = False\nGFXBackend = Null\n[Display]\nFullscreen = False\nRenderToMain = False\n" && \
    echo -e "$CONFIG" > /root/.config/SlippiOnline/Config/Dolphin.ini && \
    echo -e "$CONFIG" > /root/.config/dolphin-emu/Config/Dolphin.ini && \
    echo -e "$CONFIG" > /root/.local/share/dolphin-emu/Config/Dolphin.ini && \
    echo -e "$CONFIG" > /opt/slippi/netplay/User/Config/Dolphin.ini && \
    touch /opt/slippi/netplay/portable.txt

# Create wrapper script that forces interpreter mode before each Dolphin launch
RUN mv /opt/slippi/netplay/dolphin-emu /opt/slippi/netplay/dolphin-emu-real && \
    printf '#!/bin/bash\n\
# Set XDG paths to ensure config is found\n\
export XDG_CONFIG_HOME=/root/.config\n\
export XDG_DATA_HOME=/root/.local/share\n\
export HOME=/root\n\
\n\
# Force write config right before launch\n\
CONFIG="[Core]\nCPUCore = 0\nCPUThread = False\nFastmem = False\nMMU = False\nGFXBackend = Null\n[Display]\nFullscreen = False\nRenderToMain = False"\n\
\n\
for dir in /root/.config/SlippiOnline/Config /root/.config/dolphin-emu/Config /root/.local/share/dolphin-emu/Config /opt/slippi/netplay/User/Config; do\n\
    mkdir -p "$dir"\n\
    echo -e "$CONFIG" > "$dir/Dolphin.ini"\n\
done\n\
\n\
# Pass -u flag to use user directory if supported\n\
exec /opt/slippi/netplay/dolphin-emu-real -u /opt/slippi/netplay/User "$@"\n' > /opt/slippi/netplay/dolphin-emu && \
    chmod +x /opt/slippi/netplay/dolphin-emu

# Also wrap the AppImage symlink
RUN rm /opt/slippi/netplay/Slippi_Online-x86_64.AppImage && \
    ln -s /opt/slippi/netplay/dolphin-emu /opt/slippi/netplay/Slippi_Online-x86_64.AppImage

# Set up Python virtual environment with libmelee
RUN python3.11 -m venv /opt/meleeenv && \
    . /opt/meleeenv/bin/activate && \
    pip install --upgrade pip && \
    pip install numpy && \
    pip install git+https://github.com/vladfi1/libmelee.git@v0.43.0

# Environment variables
ENV VIRTUAL_ENV=/opt/meleeenv
ENV PATH="$VIRTUAL_ENV/bin:/opt/slippi/netplay:$PATH"
ENV DOLPHIN_PATH="/opt/slippi/netplay"
ENV LD_LIBRARY_PATH="/opt/slippi/netplay/lib:$LD_LIBRARY_PATH"
ENV DISPLAY=:99

# Install smashgym - copy all files first, then install
WORKDIR /workspace
COPY . /workspace/
RUN . /opt/meleeenv/bin/activate && pip install -e .

# Entrypoint just starts Xvfb - config is handled by the wrapper script
RUN printf '#!/bin/bash\n\
Xvfb :99 -screen 0 1024x768x24 &\n\
sleep 1\n\
exec "$@"\n' > /entrypoint.sh && chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]

# Default command - can be overridden
CMD ["/bin/bash"]
