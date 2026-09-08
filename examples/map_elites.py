"""MAP-Elites over MeleeAgent source.

    make mapelites GENS=8
    make mapelites GENS=4 DRY=1          # no API key; canned mutants

Each generation: pick an elite, let an LLM (or a dry-run stand-in) rewrite it
from the event stream, play the child vs CPU 9, keep it if it is the best bot
we have seen for that playstyle. The grid is aggression × airtime.

The loop is `smashgym.map_elites`. This file only wires Modal evaluation and
the emitter, then prints the archive.
"""

from __future__ import annotations

import json
from pathlib import Path

from smashgym.map_elites import DryRunEmitter, OpenAIEmitter, run_map_elites
from smashgym.map_elites.archive import Elite


def _print_step(generation: int, elite: Elite | None, kept: bool) -> None:
    if elite is None:
        print(f"  gen {generation}  skipped (eval failed)")
        return
    mark = "KEPT" if kept else "discard"
    prefix = "seed" if generation == 0 else f"gen {generation}"
    print(f"  {prefix}  {mark}  {elite.summary()}")


def run(
    evaluate,
    generations: int = 8,
    dry_run: bool = False,
    model: str = "gpt-4o",
    out: str = "archives/mapelites.json",
):
    emit = DryRunEmitter() if dry_run else OpenAIEmitter(model=model)
    archive = run_map_elites(
        evaluate,
        emit,
        generations=generations,
        on_step=_print_step,
    )
    print()
    print(archive.grid())
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(archive.to_dict(), indent=2))
    print(f"\nwrote {path}  ({len(archive)} elites)")
    return archive
