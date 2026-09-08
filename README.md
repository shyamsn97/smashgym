# SmashGym

Super Smash Bros. Melee as a [Gymnasium](https://gymnasium.farama.org) environment. OpenEnv is the optional remote wrapper: a policy can `reset`/`step` locally, or over a WebSocket when the emulator lives in a container.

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

3. **Play an episode (from another terminal):**

```bash
python examples/openenv_episode.py --url http://localhost:8000
python examples/rollout.py --local --n 8
```

### Policy loop

`SmashEnv` is a Gymnasium env. One action is a controller input held for a few frames (frameskip), because a 60 Hz lockstep does not survive a network round trip. OpenEnv is only the remote wrapper around that.

```python
from smashgym import MeleeAction, SmashEnv

env = SmashEnv(opponent="cpu9")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(
    MeleeAction(main_x=1.0, buttons=["A"], hold_frames=4)
)
```

Remote, over a WebSocket:

```python
from smashgym import MeleeAction, MeleeEnv

def policy(observation) -> MeleeAction:
    toward = 1.0 if observation.opponent.position[0] > observation.me.position[0] else 0.0
    return MeleeAction(main_x=toward, buttons=["A"], hold_frames=4)

with MeleeEnv(base_url="http://localhost:8000") as env:
    result, total = env.rollout(policy, seed=0)
```

The opponent lives inside the environment (`cpu9` by default). Gym and OpenEnv both treat this as a single-agent env.

## Parallel rollouts (Modal)

Each `MeleeEnv` is one WebSocket session. Open as many as `SMASHGYM_MAX_SESSIONS` allows (8 on the default Modal deploy).

```bash
modal deploy scripts/deploy_modal.py
python examples/rollout.py --n 16
python examples/rollout.py --n 8 --save --out episodes
```

## OpenEnv endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/ws` | WebSocket | reset / step / state |
| `/reset` | POST | Start an episode |
| `/step` | POST | Hold one action |
| `/state` | GET | Episode metadata |
| `/schema` | GET | Action and observation schema |
| `/artifacts/{job_id}` | GET | List a saved episode's files |
| `/artifacts/{job_id}/{name}` | GET | Download one saved file |
| `/render/{job_id}` | POST | Render a saved replay to mp4 |
| `/health` | GET | Health check |

## Match API (optional)

Whole-match REST is still there if you want to submit agent source and let the server drive both players. Prefer OpenEnv for training and rollouts.

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/match` | POST | Run a match, blocking until it finishes |
| `/submit` | POST | Queue a match, returns a `future_id` |
| `/result/{future_id}` | GET | Poll a queued match |

Queued matches are tracked in the serving process's memory, so when the server runs as more than one replica a poll can land on a container that never saw the submit. See `examples/client_example.py`.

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
python -m uvicorn smashgym.env.api:app --host 0.0.0.0 --port 8000
```

## Saving Episodes

Start the environment with `SMASHGYM_SAVE=1` (the Modal deploy already does).
After an episode, `env.state().job_id` is the artifact key.

```python
from smashgym import MeleeEnv

with MeleeEnv(base_url="https://you--smashgym-server.modal.run") as env:
    result, total = env.rollout(policy, seed=0)
    env.save_episode(env.state().job_id, f"episodes/{env.state().job_id}", video=True)
```

That writes `replay.slp`, `events.json`, `result.json` and, with `video=True`,
`video.mp4`. See `examples/openenv_episode.py`.

Without save enabled the server has nothing to hand back.

## Rendering Replays to MP4

Rendering happens on Modal, next to the replays and the ISO, so only the finished
mp4 crosses the network. `POST /render/{job_id}` covers a single saved match and
keeps the result, so asking twice is cheap. For replays already on the volume, the
batch script gives each one its own container, so many take about as long as one.

```bash
modal deploy scripts/deploy_modal.py

python scripts/render_replays.py                        # newest 5 replays
python scripts/render_replays.py replays/foo.slp --get   # one, then download it
python scripts/render_replays.py --all --scale 2         # everything, sharper
```

Videos land in `videos/` on the volume; `--get` copies them locally, or use
`modal volume get smashgym-data videos/foo.mp4 .`

This uses a second image from the one that plays matches. Matches run the EXI-AI
build with the Null video backend, which draws nothing so it can fast-forward.
Frame dumping needs the opposite — the Slippi playback build actually rendering,
which here means Xvfb and Mesa rasterizing on the CPU. `--scale 1` renders at
Melee's native 640x528 and runs at roughly realtime; each step up multiplies the
pixel count and the wall time. Because the two live in different images, the server
delegates `/render` to the render container rather than doing it inline.

## SmashLab v0

SmashLab runs an autonomous coding researcher against the whole-match API. The
initial generic agent talks to any OpenAI-chat-compatible endpoint and performs
work through persistent Python `repl` blocks. MAP-Elites remains a separate
experiment under `smashgym.map_elites`.

```bash
python -m pip install -e '.[lab]'

export SMASHGYM_URL="https://your-smashgym-server.modal.run"
export SMASHGYM_MATCH_TOKEN="choose-a-secret"
export OPENAI_API_KEY="..."

# Pass the same token while deploying to protect match and artifact routes.
SMASHGYM_MATCH_TOKEN="$SMASHGYM_MATCH_TOKEN" modal deploy scripts/deploy_modal.py

smashlab run --run-id model-a --model your-model
smashlab status model-a
smashlab final-eval model-a --games 20
```

Run a second model with another run ID, then compare only the frozen
submissions:

```bash
smashlab run --run-id model-b --model another-model
smashlab compare model-a model-b --games 20
```

Each run is stored under `runs/<run-id>/`. `state.json` is atomically replaced,
`events.jsonl` and `transcript.jsonl` preserve the trajectory, `versions/`
contains content-addressed evaluated sources, and `final_submission.py` is the
immutable submitted bot. Research budget state is owned by the harness, not by
the agent workspace.

Coding agents with native MCP support can launch `smashlab-mcp` over stdio with
`SMASHLAB_RUN_ROOT`, `SMASHGYM_URL`, and the optional
`SMASHGYM_MATCH_TOKEN` in the server environment.

Use `smashlab smoke --fake` for a no-emulator wiring check, or
`smashlab smoke --smashgym-url "$SMASHGYM_URL"` for the opt-in real Modal
vertical slice. See [SMASHLAB.md](SMASHLAB.md) for the architecture and
benchmark boundary.

## Notes

- **macOS**: Use Docker. Native Dolphin has memory allocation issues.
- **Replays are not finalized**: matches killed at `max_frames` leave `.slp` files
  without a length header or metadata footer. They play back and render fine, but
  stats parsers will reject them.
- **Windows**: Use Docker or WSL2.
- **Linux**: Can run natively with Slippi Launcher's Dolphin.

## Credits

- [libmelee](https://github.com/vladfi1/libmelee) - Python API for Melee
- [Slippi](https://slippi.gg) - Melee rollback netcode
