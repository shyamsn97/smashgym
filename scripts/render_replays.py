"""Render replays on Modal and optionally download the mp4s.

    python scripts/render_replays.py                          # newest 5 replays
    python scripts/render_replays.py replays/foo.slp --get    # one, then download
    python scripts/render_replays.py --all --scale 2           # everything, 2x internal

Rendering happens where the replays already live, so nothing but the finished mp4
crosses the network. Each replay gets its own container, so N replays take about as
long as one.
"""

import argparse
import subprocess
import sys

VOLUME = "smashgym-data"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("slp", nargs="*", help="replay paths on the volume")
    p.add_argument("--all", action="store_true", help="render every replay found")
    p.add_argument("-n", "--limit", type=int, default=5)
    p.add_argument(
        "--scale",
        type=int,
        default=1,
        help="internal render multiplier. 1 is roughly realtime on CPU; "
        "each step up costs proportionally more wall time",
    )
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--get", action="store_true", help="download the mp4s when done")
    p.add_argument("--out", default=".", help="local directory for --get")
    args = p.parse_args()

    import modal

    render = modal.Function.from_name("smashgym", "render")
    listing = modal.Function.from_name("smashgym", "_list_replays")

    targets = args.slp or listing.remote()
    if not args.slp and not args.all:
        targets = targets[-args.limit :]
    if not targets:
        print("no replays found on the volume")
        return 1

    print(f"rendering {len(targets)} replay(s) at {args.scale}x internal")
    kwargs = {
        "internal_scale": args.scale,
        "resolution": (args.width, args.height),
    }

    failures = 0
    rendered = []
    for result in render.map(targets, kwargs=kwargs, order_outputs=True):
        if result.get("ok"):
            print(f"  ok   {result['mp4']}  {result['mb']} MB in {result['seconds']}s")
            rendered.append(result["mp4"])
        else:
            failures += 1
            print(f"  FAIL {result['slp']}: {result.get('error')}")

    if args.get and rendered:
        print(f"\ndownloading {len(rendered)} file(s) to {args.out}")
        for path in rendered:
            remote = path.removeprefix("/data/")
            subprocess.run(
                ["modal", "volume", "get", VOLUME, remote, args.out],
                check=False,
            )

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
