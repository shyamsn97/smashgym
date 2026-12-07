# smashgym-bots

Prime / Verifiers environment for SmashGym **bot-as-action** self-play.

The action is a Python `MeleeAgent`. One `step` is a port-balanced match against a live opponent pool. Matches run inside the SmashGym Docker image (Slippi Dolphin). The Melee ISO is **not** in the image.

## Install

```bash
pip install smashgym[server]
# Hub: prime env install <owner>/smashgym-bots
```

## Image

Build from the SmashGym repository root:

```bash
docker build -f environments/smashgym_bots/proj/Dockerfile -t smashgym-bots .
docker run -p 8000:8000 \
  -v "$ISO_PATH":/data/melee.iso \
  -v smashgym-pool:/data/matches \
  smashgym-bots
```

The pool file is `/data/matches/pool.json`. Keep that directory on a volume so sandboxes share self-play.

## Eval / train

On Modal (GPU trainer, Dolphin workers, live pool on `smashgym-data`):

```bash
modal run scripts/deploy_modal.py::train --steps 10 --group-size 4
```

Prime-rl against a local or Hub image remains:

```bash
prime eval run smashgym-bots -m <model> -n 4
uv run prime-rl configs/prime-rl/smashgym.toml
```

`load_environment()` lives in this package and in `smashgym.rl.prime`.
