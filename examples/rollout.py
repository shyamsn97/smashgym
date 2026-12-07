#!/usr/bin/env python3
"""Roll out many OpenEnv episodes in parallel.

Run on Modal (no deploy — this is the usual path):

    modal run scripts/deploy_modal.py::main --n 8 --steps 200

Hit a deployed OpenEnv server from your laptop:

    modal deploy scripts/deploy_modal.py
    export SMASHGYM_URL=https://<workspace>--smashgym-server.modal.run
    python examples/rollout.py --n 8
    python examples/rollout.py --local --n 4
"""

import argparse
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from smashgym.env.client import MeleeEnv
from smashgym.env.models import MeleeAction

HOLD_FRAMES = 4


def rush(observation) -> MeleeAction:
    """Run at the opponent and mash. Enough to drive the loop, not to win."""
    if observation.me is None or observation.opponent is None:
        return MeleeAction(hold_frames=HOLD_FRAMES)

    mine, theirs = observation.me.position[0], observation.opponent.position[0]
    toward = 1.0 if theirs > mine else 0.0
    close = abs(theirs - mine) < 20

    return MeleeAction(
        main_x=toward,
        buttons=["A"] if close and random.random() < 0.4 else [],
        hold_frames=HOLD_FRAMES,
    )


def play(url: str, seed: int, max_steps: int, save: bool, out: str) -> dict:
    with MeleeEnv(base_url=url) as env:
        result, total = env.rollout(
            rush,
            seed=seed,
            max_steps=max_steps,
            episode_id=f"rollout-{seed}",
        )
        job_id = None
        if save:
            state = env.state()
            job_id = state.remote_job_id
            if job_id:
                env.save_episode(job_id, Path(out) / job_id)
        return {
            "seed": seed,
            "winner": result.observation.winner,
            "frames": result.observation.frame,
            "return": total,
            "done": result.done,
            "reason": (result.metadata or {}).get("reason"),
            "job_id": job_id,
        }


def summarize(results: list[dict]) -> None:
    ok = [r for r in results if not r.get("error")]
    failed = [r for r in results if r.get("error")]
    wins = {1: 0, 2: 0, None: 0}
    for result in ok:
        wins[result["winner"] if result["winner"] in (1, 2) else None] += 1

    print(f"\n{len(ok)} finished, {len(failed)} failed")
    print(f"  policy wins: {wins[1]}  opponent wins: {wins[2]}  draws: {wins[None]}")
    if ok:
        returns = sum(r["return"] for r in ok) / len(ok)
        frames = sum(r["frames"] for r in ok) / len(ok)
        print(f"  avg return  {returns:+.2f}")
        print(f"  avg frames  {frames:.0f} ({frames / 60:.1f}s of Melee)")
        print("\nExample:")
        print(ok[0])
    for result in failed[:3]:
        print(f"\nFailed seed {result['seed']}: {result['error']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.getenv("SMASHGYM_URL"),
                        help="server URL (default: $SMASHGYM_URL)")
    parser.add_argument("--local", action="store_true", help="use localhost:8000")
    parser.add_argument("--n", type=int, default=16, help="number of episodes")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="parallel MeleeEnv sessions (keep at or below SMASHGYM_MAX_SESSIONS)",
    )
    parser.add_argument("--steps", type=int, default=900, help="max decisions per episode")
    parser.add_argument("--save", action="store_true", help="download artifacts after each episode")
    parser.add_argument("--out", default="episodes")
    args = parser.parse_args()

    url = "http://localhost:8000" if args.local else args.url
    if not url:
        parser.error("set SMASHGYM_URL, or pass --url or --local")
    print(f"Rolling out {args.n} OpenEnv episodes on {url}")
    print(f"  concurrency={args.concurrency}  max_steps={args.steps}")

    started = time.perf_counter()
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {
            pool.submit(play, url, seed, args.steps, args.save, args.out): seed
            for seed in range(args.n)
        }
        for future in as_completed(futures):
            seed = futures[future]
            try:
                results.append(future.result())
            except Exception as error:
                results.append({"seed": seed, "error": str(error)})
            print(f"  {len(results)}/{args.n} complete", end="\r")

    elapsed = time.perf_counter() - started
    print(f"  {len(results)}/{args.n} complete")
    print(f"Wall clock: {elapsed:.1f}s  ({elapsed / max(args.n, 1):.2f}s per episode)")
    summarize(results)


if __name__ == "__main__":
    main()
