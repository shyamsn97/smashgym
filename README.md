# SmashGym

A Python framework for building Super Smash Bros. Melee AI bots. Run matches via a REST API and train agents using reinforcement learning.

## Quick Start (Docker)

Docker is the easiest way to run SmashGym, especially on macOS where native Dolphin has issues.

### Prerequisites

- Docker Desktop
- Melee ISO (v1.02 NTSC)

### Setup

1. **Set your ISO path:**

```bash
export ISO_PATH="/path/to/your/melee.iso"
```

2. **Build and start the server:**

```bash
docker-compose up server --build
```

3. **Submit a bot (from another terminal):**

```bash
python examples/client_example.py
```

### Example Bot

Bots inherit from `MeleeAgent` and implement the `act` method:

```python
from smashgym.agent import MeleeAgent
from smashgym.models import DIRECTION, Button

class MyBot(MeleeAgent):
    def act(self, player_state, opponent_state):
        # Chase opponent
        if opponent_state.position[0] > player_state.position[0]:
            x_dir = DIRECTION.RIGHT
        else:
            x_dir = DIRECTION.LEFT
        
        # Attack if close
        distance = abs(opponent_state.position[0] - player_state.position[0])
        if distance < 20:
            self.controller.press_with_direction(x_dir, DIRECTION.NEUTRAL, Button.A)
        else:
            self.controller.tilt_main_stick(x_dir, DIRECTION.NEUTRAL)
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/submit` | POST | Submit a bot to fight CPU |
| `/match` | POST | Submit bot vs bot match |
| `/job/{id}` | GET | Get job status/result |
| `/jobs` | GET | List all jobs |
| `/health` | GET | Health check |

### Submit a Match

```python
import requests

bot_code = '''
from smashgym.agent import MeleeAgent
from smashgym.models import DIRECTION, Button

class Bot(MeleeAgent):
    def act(self, player_state, opponent_state):
        self.controller.press_button(Button.A)
'''

response = requests.post("http://localhost:8000/match", json={
    "bot1_code": bot_code,
    "bot2_code": bot_code,
    "bot1_character": "FOX",
    "bot2_character": "FALCO",
    "stage": "FINAL_DESTINATION",
    "num_frames": 3600,
    "stocks": 1,
})

job_id = response.json()["job_id"]
```

## Player State

Your bot receives `PlayerState` objects with:

- `position` - (x, y) tuple
- `percent` - damage percentage
- `stock` - lives remaining
- `action` - current animation/action
- `on_ground` - boolean
- `jumps_left` - available jumps
- And more...

## Controller Actions

```python
# Press a button
self.controller.press_button(Button.A)

# Press with direction
self.controller.press_with_direction(DIRECTION.LEFT, DIRECTION.UP, Button.B)

# Tilt stick
self.controller.tilt_main_stick(DIRECTION.RIGHT, DIRECTION.NEUTRAL)
self.controller.tilt_c_stick(DIRECTION.DOWN, DIRECTION.NEUTRAL)
```

## Running Locally (Linux only)

If you're on Linux with Slippi installed:

```bash
export DOLPHIN_PATH="$HOME/.config/Slippi Launcher/netplay"
export ISO_PATH="/path/to/melee.iso"
python -m uvicorn smashgym.server:app --host 0.0.0.0 --port 8000
```

## Notes

- **macOS**: Use Docker. Native Dolphin has memory allocation issues.
- **Windows**: Use Docker or WSL2.
- **Linux**: Can run natively with Slippi Launcher's Dolphin.

## Credits

- [libmelee](https://github.com/vladfi1/libmelee) - Python API for Melee
- [Slippi](https://slippi.gg) - Melee rollback netcode
