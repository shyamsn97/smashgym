#!/bin/bash
# Run the SmashGym bot server locally

set -e

# Paths
export DOLPHIN_PATH="$HOME/Library/Application Support/Slippi Launcher/netplay"
export ISO_PATH="/Users/shyam/roms/Super Smash Bros. Melee (USA) (En,Ja) (v1.02).iso"
export MAX_WORKERS=1

# Check if Dolphin exists
if [ ! -e "$DOLPHIN_PATH" ]; then
    echo "ERROR: Dolphin not found at: $DOLPHIN_PATH"
    exit 1
fi

# Check if ISO exists
if [ ! -f "$ISO_PATH" ]; then
    echo "ERROR: ISO not found at: $ISO_PATH"
    exit 1
fi

# Aggressively find and disable panic handlers in ALL possible Dolphin config locations
echo "Configuring Dolphin to suppress panic dialogs..."

POSSIBLE_CONFIGS=(
    "$DOLPHIN_PATH/Slippi Dolphin.app/Contents/Resources/User/Config/Dolphin.ini"
    "$DOLPHIN_PATH/User/Config/Dolphin.ini"
    "$HOME/Library/Application Support/Slippi Dolphin/Config/Dolphin.ini"
    "$HOME/Library/Application Support/Dolphin/Config/Dolphin.ini"
)

FOUND_CONFIG=0
for DOLPHIN_CONFIG in "${POSSIBLE_CONFIGS[@]}"; do
    if [ -f "$DOLPHIN_CONFIG" ]; then
        FOUND_CONFIG=1
        echo "  Updating: $DOLPHIN_CONFIG"
        
        # Backup
        cp "$DOLPHIN_CONFIG" "$DOLPHIN_CONFIG.bak" 2>/dev/null || true
        
        # Remove existing UsePanicHandlers and OnScreenDisplayMessages lines
        sed -i '' '/^UsePanicHandlers/d' "$DOLPHIN_CONFIG"
        sed -i '' '/^OnScreenDisplayMessages/d' "$DOLPHIN_CONFIG"
        
        # Add settings after [Interface] section
        if grep -q "^\[Interface\]" "$DOLPHIN_CONFIG"; then
            sed -i '' '/^\[Interface\]/a\
UsePanicHandlers = False\
OnScreenDisplayMessages = False
' "$DOLPHIN_CONFIG"
        else
            echo -e "\n[Interface]\nUsePanicHandlers = False\nOnScreenDisplayMessages = False" >> "$DOLPHIN_CONFIG"
        fi
    fi
done

# If no config found, create one in the most likely location
if [ $FOUND_CONFIG -eq 0 ]; then
    CONFIG_DIR="$DOLPHIN_PATH/Slippi Dolphin.app/Contents/Resources/User/Config"
    if [ -d "$DOLPHIN_PATH/Slippi Dolphin.app" ]; then
        mkdir -p "$CONFIG_DIR"
        echo "[Interface]
UsePanicHandlers = False
OnScreenDisplayMessages = False" > "$CONFIG_DIR/Dolphin.ini"
        echo "  Created: $CONFIG_DIR/Dolphin.ini"
    fi
fi

echo ""
echo "Using Dolphin: $DOLPHIN_PATH"
echo "Using ISO: $ISO_PATH"
echo ""
echo "NOTE: The '2GB boundary' warning may still appear but should not block execution."
echo "If it blocks, enable Rosetta: Right-click Slippi Dolphin.app > Get Info > Open using Rosetta"
echo ""
echo "Starting server on http://localhost:8000"
echo "Press Ctrl+C to stop"
echo ""

cd "$(dirname "$0")/.."
python -m uvicorn smashgym.server:app --host 0.0.0.0 --port 8000
