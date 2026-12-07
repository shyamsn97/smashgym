"""Play SmashGym with `decisiongym` (LiquidAI/d1-2B, Qwen-VL, or a remote /v1/systemone server).

    pip install -e '.[decision]' 'transformers>=5.19' torch torchvision
    export SMASHGYM_URL=https://<workspace>--smashgym-server.modal.run

    # Local / GPU in-process via Transformers:
    python examples/play_d1.py --model LiquidAI/d1-2B --mode full --opponent cpu9

    # Or against any remote /v1/systemone server (SGLang, llama-server, Jev):
    python examples/play_d1.py --policy-url http://127.0.0.1:8080 --model LiquidAI/d1-2B
"""

from __future__ import annotations

import argparse
import json
import os
import uuid
from pathlib import Path

from decisiongym import RemoteDecisionPolicy, TransformersDecisionPolicy

from smashgym.wrappers import RemoteSmashEnv, as_decision_env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="LiquidAI/d1-2B")
    parser.add_argument("--policy-url", default="", help="optional /v1/systemone server URL")
    parser.add_argument("--mode", default="full", help="e.g. simple, full, text, full+text")
    parser.add_argument("--opponent", default="cpu9")
    parser.add_argument("--frames", type=int, default=4800)
    parser.add_argument("--stocks", type=int, default=1)
    parser.add_argument("--hold", type=int, default=6)
    parser.add_argument("--history", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--url", default=os.getenv("SMASHGYM_URL"))
    parser.add_argument("--out", default="runs/d1")
    args = parser.parse_args()
    if not args.url:
        raise SystemExit("set SMASHGYM_URL or pass --url")

    policy = (
        RemoteDecisionPolicy(args.policy_url, model=args.model)
        if args.policy_url
        else TransformersDecisionPolicy(args.model)
    )
    observe = tuple(args.mode.split("+"))
    remote = RemoteSmashEnv(args.url)
    try:
        env = as_decision_env(
            remote,
            observe=observe,
            hold=args.hold,
            frames=args.history,
            record_dir=str(Path(args.out) / args.mode),
        )
        _, info = env.reset(
            seed=args.seed,
            options={
                "opponent": args.opponent,
                "max_frames": args.frames,
                "stocks": args.stocks,
                "render": "full" in observe,
                "save": True,
                "episode_id": uuid.uuid4().hex[:8],
            },
        )
        total_reward, steps = 0.0, 0
        while True:
            decision = policy.act(
                [info["decision"]], temperature=args.temperature, greedy=args.greedy
            )
            _, reward, terminated, truncated, info = env.step(decision.actions[0])
            total_reward += float(reward)
            steps += 1
            if terminated or truncated:
                break
        print(
            json.dumps(
                {
                    "mode": args.mode,
                    "steps": steps,
                    "return": round(total_reward, 3),
                    "reason": info.get("reason"),
                    "remote_job_id": info.get("remote_job_id"),
                }
            )
        )
    finally:
        remote.close()


if __name__ == "__main__":
    main()
