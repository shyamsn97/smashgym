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

SmashGym has two Gymnasium envs:

- **`SmashEnv`** — one action is a controller input held for a few frames (frameskip).
- **`SmashBotEnv`** (`smashgym/Bot-v0`) — one action is a Python `MeleeAgent`; one step is a port-balanced self-play match against a live opponent pool.

OpenEnv is the remote wrapper around either env.

```python
from smashgym import MeleeAction, SmashEnv

env = SmashEnv(opponent="cpu9")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(
    MeleeAction(main_x=1.0, buttons=["A"], hold_frames=4)
)
```

Bot-as-action self-play (no stick-level RL):

```python
from smashgym import SmashBotEnv

env = SmashBotEnv()  # or gym.make("smashgym/Bot-v0")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(open("bot.py").read())
```

```bash
python examples/bot_selfplay.py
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

The opponent lives inside the environment (`cpu9` by default for `SmashEnv`; a sampled pool bot for `SmashBotEnv`). Gym and OpenEnv both treat this as a single-agent env.

### Bot self-play (Docker + Prime)

The SmashBotEnv image is the existing Slippi stack with a bot-match OpenEnv contract. The ISO is a runtime mount; the opponent pool is a volume:

```bash
docker build -f environments/smashgym_bots/proj/Dockerfile -t smashgym-bots .
docker run -p 8000:8000 \
  -v "$ISO_PATH":/data/melee.iso \
  -v smashgym-pool:/data/matches \
  smashgym-bots
```

```bash
python -m pip install -e '.[prime]'
prime eval run smashgym-bots -m <model> -n 4
uv run prime-rl configs/prime-rl/smashgym.toml
```

See [environments/smashgym_bots/README.md](environments/smashgym_bots/README.md).

### Bot self-play training on Modal

Matches stay on the Dolphin CPU image. The policy update runs on a GPU function. One GRPO group shares an opponent sampled from the live pool on `smashgym-data`; scored bots are admitted back onto that volume.

```bash
# ISO already on the volume:
#   modal volume put smashgym-data /path/to/melee.iso melee.iso

modal run scripts/deploy_modal.py::train --steps 10 --group-size 4
# or: make train STEPS=10
```

Checkpoints land in `smashgym-data` under `train/<run-id>/`. `modal deploy` also exposes `bot_server`, the SmashBotEnv OpenEnv app, if you want Prime to score against the same pool.

## Parallel rollouts (Modal)

Each `MeleeEnv` is one WebSocket session. Open as many as `SMASHGYM_MAX_SESSIONS` allows (8 on the default Modal deploy).

```bash
modal deploy scripts/deploy_modal.py
export SMASHGYM_URL=https://<workspace>--smashgym-server.modal.run
python examples/rollout.py --n 16
python examples/rollout.py --n 8 --save --out episodes
```

## Wrappers

SmashGym is organized into four modular packages:

- `smashgym.env` — `SmashEnv`, `SmashBotEnv`, and the OpenEnv WebSocket/HTTP server & client
- `smashgym.wrappers` — composable Gym wrappers for actions, frame history, observations, recording, and 2-player self-play
- `smashgym.policy` — agent & bot classes (`MeleeAgent`, `MeleeAgentV2`, `MoveSet`, `BotFrame`, `SeedAgent`)
- `smashgym.rl` — RL training utilities (`bot_grpo`, `prime`)

Standard Gymnasium `reset`/`step` is the policy interface — any neural network, RL trainer,
decision model, or SGLang endpoint plugs straight into `make_env` (or individual wrappers):

```python
from smashgym.wrappers import RemoteSmashEnv, make_env

# Vision / decision model (JPEG frames + text table + named controller dict):
env = make_env(
    RemoteSmashEnv(url),                # or SmashEnv() on a Dolphin box
    observe=("full", "text"),
    actions="controller",               # {"stick", "c_stick", "button"}
    hold=6,
    frames=4,
    record_dir="recordings/",           # JSONL + step frames per episode
)
obs, info = env.reset(options={"opponent": "cpu9", "render": True})
obs, reward, terminated, truncated, info = env.step(
    {"stick": "right", "c_stick": "neutral", "button": "A"}
)

# Neural network / RL (RGB tensor + normalized float32 vector + MultiDiscrete([9, 5, 6])):
rl_env = make_env(
    RemoteSmashEnv(url),
    observe=("simple_rgb", "vector"),
    actions="multidiscrete",
    hold=6,
    frames=4,
)
obs, info = rl_env.reset(options={"opponent": "cpu9"})
# obs["pixels"]: uint8 (4, 224, 384, 3), obs["vector"]: float32 (4, 35)
obs, reward, terminated, truncated, info = rl_env.step(rl_env.action_space.sample())
```

| Mode | `obs` key | Format | Notes |
|---|---|---|---|
| `simple` | `images` | `list[bytes]` (JPEG) | Drawn stage + fighters diagram; no emulator rendering |
| `simple_rgb` | `pixels` | `uint8 (T, 224, 384, 3)` | Fixed-shape RGB tensor for CNN / ViT policies |
| `full` | `images` | `list[bytes]` (JPEG) | Real Dolphin screens (224 px wide); reset with `render=True` |
| `full_rgb` | `pixels` | `uint8 (T, H, W, 3)` | Fixed-shape real RGB tensor; reset with `render=True` |
| `text` | `text` | `str` | Table of positions, speeds, actions, damage, hitstun, jumps, stocks |
| `vector` | `vector` | `float32 (T, 35)` | Normalized state + relative features (`flatten_vector=True` -> `(T*35,)`) |

Modes combine freely (e.g. `full+text`, `simple_rgb+vector`), except mixing `simple*` and `full*`.
`RecordEpisode` streams one JSONL row per step (action, both players, `think_ms`, `env_ms`, reward)
and saves the newest frame of each step. `MultiDiscreteActions.encode` / `decode` convert between
recorded controller dicts and integer triples for behavioral cloning.

### DecisionGym (`d1`, VLMs, and GRPO/RLOO)

`as_decision_env` wraps any `SmashEnv` / `RemoteSmashEnv` in
[`decisiongym.DecisionWrapper`](https://github.com/shyamsn97/jevgym) with tiled multi-frame RGB
observations, discrete controller actions, and auto-generated instructions from `describe_env`:

```python
from decisiongym import TransformersDecisionPolicy
from smashgym.wrappers import RemoteSmashEnv, as_decision_env

env = as_decision_env(RemoteSmashEnv(url), observe=("full",), hold=6, frames=4)
policy = TransformersDecisionPolicy("LiquidAI/d1-2B")
_, info = env.reset(options={"opponent": "cpu9", "render": True})
action = policy.act([info["decision"]]).actions[0]
obs, reward, terminated, truncated, info = env.step(action)
```

Runnable examples live in `examples/`:

```bash
pip install -e '.[decision]'

# Local / GPU via Transformers (`LiquidAI/d1-2B`, `Qwen3-VL`, or `--policy-url` for /v1/systemone):
python examples/play_d1.py --model LiquidAI/d1-2B --mode full --opponent cpu9

# Or on a Modal H100:
modal run examples/play_d1_modal.py --mode full --opponent cpu9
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
After an episode, `env.state().remote_job_id` is the artifact key.

```python
from smashgym import MeleeEnv

with MeleeEnv(base_url="https://you--smashgym-server.modal.run") as env:
    result, total = env.rollout(policy, seed=0)
    remote_job_id = env.state().remote_job_id
    env.save_episode(remote_job_id, f"episodes/{remote_job_id}", video=True)
```

That writes one `match.json`, optional `replay.slp`, and, with `video=True`,
optional `video.mp4`. See `examples/openenv_episode.py`.

Without save enabled the server has nothing to hand back.

## Rendering Replays to MP4

Rendering happens on Modal, next to the replays and the ISO, so only the finished
mp4 crosses the network. `POST /render/{remote_job_id}` covers a single saved match and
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
