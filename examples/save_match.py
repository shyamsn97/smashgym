"""Run a match, then save its events, replay and video into a directory.

    python examples/save_match.py --url https://you--smashgym-server.modal.run

The match must be run with `save=True`; that is what tells the server to keep the
replay and events under the job id instead of discarding them.
"""

import argparse
from pathlib import Path

from smashgym.env.client import MatchConfig, SmashGymClient

AGENT = '''
from smashgym.policy import MeleeAgent
from smashgym.env.models import DIRECTION, Button


class Aggressive(MeleeAgent):
    """Close the distance and attack."""

    @property
    def character(self) -> str:
        return "FOX"

    def act(self, player_state, opponent_state, controller):
        my_x = player_state.position[0]
        opp_x = opponent_state.position[0]
        toward = DIRECTION.RIGHT if opp_x > my_x else DIRECTION.LEFT

        if abs(opp_x - my_x) < 20:
            controller.press_with_direction(toward, DIRECTION.NEUTRAL, Button.A)
        else:
            controller.tilt_main_stick(toward, DIRECTION.NEUTRAL)
'''


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--out", default="matches")
    p.add_argument("--frames", type=int, default=1800)
    p.add_argument("--video", action="store_true", help="also render an mp4")
    args = p.parse_args()

    client = SmashGymClient(args.url, timeout=1800.0)

    print("running match...")
    result = client.match_sync(
        MatchConfig(
            agent1_code=AGENT,
            agent2_code=None,  # level 9 CPU
            num_frames=args.frames,
            save=True,
        )
    )
    if result.error:
        raise SystemExit(f"match failed: {result.error}\n{result.traceback or ''}")
    print(result)

    out = Path(args.out) / (result.remote_job_id or "match")
    if args.video:
        print("\nrendering video (this draws every frame, so it takes a while)...")
    directory = client.save_match_sync(result, out, video=args.video)

    print(f"\nsaved to {directory}")
    for path in sorted(directory.iterdir()):
        print(f"  {path.name:<14} {path.stat().st_size / 1024:>10.1f} KB")


if __name__ == "__main__":
    main()
