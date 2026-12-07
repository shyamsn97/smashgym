"""Play one episode through the OpenEnv interface, then watch it back.

    python examples/openenv_episode.py --url https://your-deployment.modal.run

For many episodes at once, use `examples/rollout.py`. Needs neither libmelee
nor a Dolphin build locally: the emulator lives in the environment container,
and this only sends controller inputs over a WebSocket.
"""

import argparse
import random
import time
from pathlib import Path

from smashgym.env.client import MeleeEnv
from smashgym.env.models import MeleeAction

HOLD_FRAMES = 4
"""Frames per decision. Melee runs at 60 Hz, so 4 is 15 decisions a second, and
one round trip per decision is something a network can actually keep up with."""


def rush(observation) -> MeleeAction:
    """A deliberately dumb policy: run at the opponent and mash.

    Here to prove the loop works end to end, not to win anything.
    """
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--out", default="episodes")
    parser.add_argument("--video", action="store_true", help="also render an mp4")
    args = parser.parse_args()

    with MeleeEnv(base_url=args.url) as env:
        print("booting the emulator...")
        started = time.perf_counter()
        result = env.reset(seed=0)
        print(f"  ready in {time.perf_counter() - started:.1f}s")

        total = 0.0
        started = time.perf_counter()
        for step in range(args.steps):
            result = env.step(rush(result.observation))
            total += result.reward or 0.0
            if step % 50 == 0:
                me, them = result.observation.me, result.observation.opponent
                print(
                    f"  frame {result.observation.frame:>5}  "
                    f"me {me.percent:5.1f}% x{me.stock}   "
                    f"them {them.percent:5.1f}% x{them.stock}   "
                    f"return {total:+.2f}"
                )
            if result.done:
                break

        elapsed = time.perf_counter() - started
        frames = result.observation.frame
        winner = {1: "we won", 2: "we lost", 0: "draw"}.get(
            result.observation.winner, "unfinished"
        )
        print(
            f"\n{winner} after {frames} frames ({frames / 60:.0f}s of Melee) "
            f"in {elapsed:.0f}s wall clock, return {total:+.2f}"
        )
        print(f"ended because: {result.metadata.get('reason')}")

        state = env.state()
        if not state.remote_job_id:
            print("\nnothing saved; start the environment with SMASHGYM_SAVE=1")
            return

        out = Path(args.out) / state.remote_job_id
        print(f"\nfetching artifacts into {out} ...")
        env.save_episode(state.remote_job_id, out, video=args.video)
        for path in sorted(out.iterdir()):
            print(f"  {path.name:<14} {path.stat().st_size / 1024:>8.0f} KB")


if __name__ == "__main__":
    main()
