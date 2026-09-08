"""Operator CLI for one-run SmashLab v0 experiments."""

from __future__ import annotations

import argparse
import json
import os
import re
import uuid
from pathlib import Path

from smashgym.lab.evaluator import FakeMatchBackend, ModalSmashGymBackend
from smashgym.lab.repl import OpenAIChatClient, ReplResearchAgent
from smashgym.lab.schemas import RunConfig
from smashgym.lab.service import LabService
from smashgym.lab.store import RunStore
from smashgym.lab.workspace import RunPaths, create_workspace

SYSTEM_PROMPT = """You are an autonomous programming researcher participating in SmashLab.

Your goal is to produce the strongest Super Smash Bros. Melee bot possible.
You have a working seed bot and an isolated workspace. You decide how to edit
the bot, what experiments to run, and how to use your finite game budget.

Take actions by writing Python in complete ```repl``` fenced blocks. The Python
session persists between turns. `workspace` is a pathlib.Path and `lab` exposes:
evaluate, inspect_replay, get_statistics, get_budget, and submit.

Form hypotheses, conduct experiments, inspect evidence, and improve the program.
When satisfied, call `lab.submit("bot.py")`. Final evaluation is independent.
"""

RUN_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _print(value) -> None:
    print(json.dumps(value, indent=2, sort_keys=True))


def _run_paths(runs_dir: str, run_id: str) -> RunPaths:
    if not RUN_ID.fullmatch(run_id):
        raise ValueError("run id may contain letters, digits, '_' and '-' only")
    return RunPaths((Path(runs_dir).expanduser().resolve() / run_id))


def _backend(args):
    if getattr(args, "fake", False):
        return FakeMatchBackend()
    url = getattr(args, "smashgym_url", None) or os.getenv("SMASHGYM_URL")
    if not url:
        raise ValueError("set SMASHGYM_URL or pass --smashgym-url")
    return ModalSmashGymBackend(
        url,
        token=os.getenv("SMASHGYM_MATCH_TOKEN"),
        timeout=getattr(args, "match_timeout", 600.0),
    )


def _service(paths: RunPaths, args) -> LabService:
    return LabService(paths, RunStore(paths), _backend(args))


def command_run(args) -> int:
    run_id = args.run_id or f"run-{uuid.uuid4().hex[:8]}"
    paths = _run_paths(args.runs_dir, run_id)
    if paths.root.exists():
        if not args.resume:
            raise FileExistsError(f"{paths.root} already exists; pass --resume")
        store = RunStore(paths)
        store.recover_reservations()
    else:
        paths = create_workspace(paths.root)
        store = RunStore.create(
            paths,
            RunConfig(
                run_id=run_id,
                games_total=args.budget,
                seed=args.seed,
                stage=args.stage,
                stocks=args.stocks,
                frames=args.frames,
                concurrency=args.concurrency,
            ),
        )
    service = LabService(paths, store, _backend(args))
    if service.submitted:
        _print(service.status())
        return 0

    api_key = os.getenv(args.api_key_env) if args.api_key_env else None
    client = OpenAIChatClient(
        args.chat_base_url,
        args.model,
        api_key=api_key,
        timeout=args.chat_timeout,
    )
    agent = ReplResearchAgent(
        client,
        service,
        paths.transcript,
        max_turns=args.max_turns,
        execution_timeout=args.repl_timeout,
        secret_env_names=(args.api_key_env,),
    )
    _print({"run_id": run_id, "workspace": str(paths.workspace)})
    result = agent.run(SYSTEM_PROMPT)
    _print(result)
    return 0 if result["status"] == "submitted" else 2


def command_status(args) -> int:
    paths = _run_paths(args.runs_dir, args.run_id)
    data = RunStore(paths).read()
    _print(
        {
            "run_id": data.config.run_id,
            "state": data.state.value,
            "budget": data.budget.response(),
            "experiments": [item.model_dump() for item in data.experiments],
            "submission": data.submission.model_dump() if data.submission else None,
        }
    )
    return 0


def _submitted_source(paths: RunPaths) -> tuple[str, RunConfig]:
    data = RunStore(paths).read()
    if not data.submission or not paths.submission.is_file():
        raise RuntimeError(f"run {data.config.run_id} has no frozen submission")
    return paths.submission.read_text(), data.config


def command_final_eval(args) -> int:
    paths = _run_paths(args.runs_dir, args.run_id)
    source, config = _submitted_source(paths)
    backend = _backend(args)
    results = []
    for index in range(args.games):
        result = backend.run_game(source, None, args.seed + index, config)
        results.append(result)
    report = {
        "run_id": args.run_id,
        "opponent": "cpu9",
        "games": len(results),
        "wins": sum(result.winner == 1 and not result.error for result in results),
        "losses": sum(result.winner == 2 or bool(result.error) for result in results),
        "draws": sum(
            result.winner not in (1, 2) and not result.error for result in results
        ),
        "errors": sum(bool(result.error) for result in results),
    }
    report["win_rate"] = report["wins"] / max(report["games"], 1)
    output = paths.root / "hidden_evaluation.json"
    output.write_text(json.dumps(report, indent=2))
    _print(report)
    return 0


def command_compare(args) -> int:
    paths_a = _run_paths(args.runs_dir, args.run_a)
    paths_b = _run_paths(args.runs_dir, args.run_b)
    source_a, config_a = _submitted_source(paths_a)
    source_b, _ = _submitted_source(paths_b)
    backend = _backend(args)
    outcomes = []
    for index in range(args.games):
        a_port = 1 if index % 2 == 0 else 2
        p1, p2 = (source_a, source_b) if a_port == 1 else (source_b, source_a)
        result = backend.run_game(p1, p2, args.seed + index, config_a)
        if result.error or result.winner not in (1, 2):
            outcome = "draw" if not result.error else "loss"
        else:
            outcome = "win" if result.winner == a_port else "loss"
        outcomes.append(outcome)
    report = {
        "run_a": args.run_a,
        "run_b": args.run_b,
        "games": len(outcomes),
        "run_a_wins": outcomes.count("win"),
        "run_b_wins": outcomes.count("loss"),
        "draws": outcomes.count("draw"),
    }
    rendered = json.dumps(report, indent=2)
    (paths_a.root / "tournament.json").write_text(rendered)
    (paths_b.root / "tournament.json").write_text(rendered)
    _print(report)
    return 0


def command_smoke(args) -> int:
    run_id = args.run_id or f"smoke-{uuid.uuid4().hex[:8]}"
    paths = _run_paths(args.runs_dir, run_id)
    paths = create_workspace(paths.root)
    store = RunStore.create(
        paths,
        RunConfig(
            run_id=run_id,
            games_total=args.games,
            frames=args.frames,
            concurrency=min(args.games, 4),
        ),
    )
    backend = _backend(args)
    service = LabService(paths, store, backend)
    research = service.evaluate("bot.py", "seed", args.games, "modal smoke")
    submission = service.submit("bot.py")
    source = paths.submission.read_text()
    final = backend.run_game(source, None, 9_000_000, store.read().config)
    report = {
        "run_id": run_id,
        "research": research,
        "submission": submission,
        "final": {
            "winner": final.winner,
            "frames": final.frames_played,
            "error": final.error,
        },
    }
    (paths.root / "smoke.json").write_text(json.dumps(report, indent=2))
    _print(report)
    return 0 if not final.error else 2


def _backend_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--smashgym-url")
    parser.add_argument("--match-timeout", type=float, default=600.0)
    parser.add_argument("--fake", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="smashlab")
    parser.add_argument("--runs-dir", default="runs")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="launch one autonomous research run")
    run.add_argument("--run-id")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--budget", type=int, default=100)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--stage", default="FINAL_DESTINATION")
    run.add_argument("--stocks", type=int, default=4)
    run.add_argument("--frames", type=int, default=1800)
    run.add_argument("--concurrency", type=int, default=4)
    run.add_argument("--model", required=True)
    run.add_argument("--chat-base-url", default="https://api.openai.com/v1")
    run.add_argument("--api-key-env", default="OPENAI_API_KEY")
    run.add_argument("--chat-timeout", type=float, default=300.0)
    run.add_argument("--repl-timeout", type=float, default=30.0)
    run.add_argument("--max-turns", type=int, default=100)
    _backend_options(run)
    run.set_defaults(func=command_run)

    status = commands.add_parser("status", help="inspect one run")
    status.add_argument("run_id")
    status.set_defaults(func=command_status)

    final = commands.add_parser("final-eval", help="score a frozen submission")
    final.add_argument("run_id")
    final.add_argument("--games", type=int, default=20)
    final.add_argument("--seed", type=int, default=1_000_000)
    _backend_options(final)
    final.set_defaults(func=command_final_eval)

    compare = commands.add_parser("compare", help="compare two frozen submissions")
    compare.add_argument("run_a")
    compare.add_argument("run_b")
    compare.add_argument("--games", type=int, default=20)
    compare.add_argument("--seed", type=int, default=2_000_000)
    _backend_options(compare)
    compare.set_defaults(func=command_compare)

    smoke = commands.add_parser("smoke", help="run a tiny end-to-end backend check")
    smoke.add_argument("--run-id")
    smoke.add_argument("--games", type=int, default=1)
    smoke.add_argument("--frames", type=int, default=600)
    _backend_options(smoke)
    smoke.set_defaults(func=command_smoke)

    mcp = commands.add_parser("mcp", help="serve lab tools over stdio MCP")
    mcp.set_defaults(func=lambda _: _run_mcp())
    return parser


def _run_mcp() -> int:
    from smashgym.lab.mcp import main

    main()
    return 0


def main() -> None:
    args = build_parser().parse_args()
    try:
        raise SystemExit(args.func(args))
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"smashlab: {error}")
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
