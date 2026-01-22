#!/bin/bash
# Build vladfi1's EXI-AI Dolphin on macOS
# This gives you headless + fast-forward support for training

set -e

echo "=== Building EXI-AI Dolphin for macOS ==="

# Check for Homebrew
if ! command -v brew &> /dev/null; then
    echo "Installing Homebrew..."
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
fi

# Install dependencies
echo "Installing dependencies..."
brew install cmake pkg-config libpng sdl2 wxwidgets ffmpeg

# Install Rust if not present
if [ ! -f "$HOME/.cargo/bin/rustc" ]; then
    echo "Installing Rust..."
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
fi

# Source cargo environment
export PATH="$HOME/.cargo/bin:$PATH"
source "$HOME/.cargo/env" 2>/dev/null || true

# Verify Rust is available
if ! command -v rustc &> /dev/null; then
    echo "ERROR: Rust not found. Please run: source ~/.cargo/env"
    exit 1
fi
echo "Rust version: $(rustc --version)"

# Clone repo if not exists
DOLPHIN_DIR="$HOME/slippi-dolphin-exi"
if [ ! -d "$DOLPHIN_DIR" ]; then
    echo "Cloning vladfi1/slippi-Ishiiruka..."
    git clone --branch exi-ai-rebase https://github.com/vladfi1/slippi-Ishiiruka.git "$DOLPHIN_DIR"
fi

cd "$DOLPHIN_DIR"

# Update submodules
echo "Updating submodules..."
git submodule update --init --recursive

# Build using the repo's own build script
echo "Building (this may take 10-20 minutes)..."

# Clear any problematic env vars
unset CC CXX CFLAGS CXXFLAGS LDFLAGS

# Make sure Rust is in PATH
export PATH="$HOME/.cargo/bin:$PATH"

# Use the repo's build script
if [ -f "build-mac.sh" ]; then
    echo "Using repo's build-mac.sh..."
    chmod +x build-mac.sh
    ./build-mac.sh
else
    # Fallback to manual build
    echo "Manual build..."
    rm -rf build
    mkdir -p build
    cd build
    cmake .. -DCMAKE_BUILD_TYPE=Release
    make -j$(sysctl -n hw.ncpu)
fi

echo ""
echo "=== Build complete! ==="
echo "Dolphin binary: $DOLPHIN_DIR/build/Binaries/Dolphin.app"
echo ""
echo "To use with smashgym, set:"
echo "  export DOLPHIN_PATH=$DOLPHIN_DIR/build/Binaries"
echo ""
echo "Or add to your shell profile (~/.zshrc):"
echo "  echo 'export DOLPHIN_PATH=$DOLPHIN_DIR/build/Binaries' >> ~/.zshrc"
