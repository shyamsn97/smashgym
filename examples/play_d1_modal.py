"""Play SmashGym with `decisiongym` + `LiquidAI/d1-2B` on a Modal GPU.

    pip install -e '.[decision]' modal
    export SMASHGYM_URL=https://<workspace>--smashgym-server.modal.run
    modal run examples/play_d1_modal.py --mode full --opponent cpu9
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

import modal

MODEL = "LiquidAI/d1-2B"
app = modal.App("smashgym-d1-example")
cache = modal.Volume.from_name("byom-hf-cache", create_if_missing=True)
_PARENTS = Path(__file__).resolve().parents
JEVGYM_DIR = _PARENTS[2] / "jevgym" if len(_PARENTS) > 2 else None
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_pip_install(
        "transformers>=5.19",
        "torch",
        "torchvision",
        "pillow",
        "numpy",
        "gymnasium",
    )
    .env({"HF_HOME": "/cache"})
)
if JEVGYM_DIR is not None and JEVGYM_DIR.is_dir():
    image = image.add_local_dir(
        str(JEVGYM_DIR),
        "/opt/jevgym",
        copy=True,
        ignore=[".git", "runs", "**/__pycache__", ".pytest_cache", ".venv"],
    ).uv_pip_install("/opt/jevgym")
else:
    image = image.uv_pip_install("decisiongym @ git+https://github.com/shyamsn97/jevgym.git")


@app.cls(image=image, gpu="H100", volumes={"/cache": cache}, scaledown_window=300)
class ModalDecisionPolicy:
    @modal.enter()
    def load(self) -> None:
        from decisiongym import TransformersDecisionPolicy

        self.policy = TransformersDecisionPolicy(MODEL)
        cache.commit()

    @modal.method()
    def act(self, decision_input, temperature: float = 1.0, greedy: bool = False) -> int:
        out = self.policy.act([decision_input], temperature=temperature, greedy=greedy)
        return int(out.actions[0])


@app.local_entrypoint()
def main(
    mode: str = "full",
    opponent: str = "cpu9",
    frames: int = 4800,
    stocks: int = 1,
    hold: int = 6,
    history: int = 4,
    temperature: float = 1.0,
    greedy: bool = False,
    seed: int = 0,
    url: str = "",
    out: str = "runs/d1-modal",
    video: bool = True,
) -> None:
    from smashgym.wrappers import RemoteSmashEnv, as_decision_env

    server_url = url or os.getenv("SMASHGYM_URL")
    if not server_url:
        raise SystemExit("set SMASHGYM_URL or pass --url")

    observe = tuple(mode.split("+"))
    directory = Path(out) / mode
    policy = ModalDecisionPolicy()
    remote = RemoteSmashEnv(server_url)
    try:
        env = as_decision_env(
            remote,
            observe=observe,
            hold=hold,
            frames=history,
            record_dir=str(directory),
        )
        _, info = env.reset(
            seed=seed,
            options={
                "opponent": opponent,
                "max_frames": frames,
                "stocks": stocks,
                "render": "full" in observe,
                "save": True,
                "episode_id": uuid.uuid4().hex[:8],
            },
        )
        total_reward, steps = 0.0, 0
        while True:
            action = policy.act.remote(
                info["decision"], temperature=temperature, greedy=greedy
            )
            _, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            steps += 1
            if terminated or truncated:
                break
        job_id = info.get("remote_job_id")
        if job_id:
            remote.client.save_episode(job_id, directory / "episode_0000", video=video)
        print(
            json.dumps(
                {
                    "mode": mode,
                    "steps": steps,
                    "return": round(total_reward, 3),
                    "reason": info.get("reason"),
                    "remote_job_id": job_id,
                }
            )
        )
    finally:
        remote.close()
