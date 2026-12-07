"""Both-sides self-play (or vs-CPU) GRPO/RLOO training for `LiquidAI/d1-2B` on SmashGym.

    export SMASHGYM_URL=https://<workspace>--smashgym-server.modal.run
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run --detach examples/train_d1_modal.py \
        --iterations 40 --group-size 6 --mode simple --out runs/d1-selfplay-01

In `--selfplay` mode (default):
- Runs `group_size` parallel SmashGym matches (`opponent="external"`) concurrently.
- 75% of matches are latest-vs-latest: both P1 and P2 use the active LoRA in one
  batched forward pass, and BOTH trajectories (`2x` data per match) go into GRPO.
- 25% of matches play against a frozen historical snapshot (base `d1-2B` or past
  LoRA checkpoints) via PEFT adapter switching to prevent strategy cycling; only
  the on-policy P1 trajectory goes into GRPO.
- In `simple` mode, P2's frame swaps `(me, opponent)` so blue is always "YOU" and
  red is always "OPP" — P1 and P2 share the exact same canonical observation space.
- Uses the Mario GRPO v2 hyperparameters (`lr=1e-4, kl_coef=0.005, entropy_coef=0.0`,
  adaptive targets disabled) and `COMPACT_CONTROLS` (10 focused actions).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
from typing import Any, Dict
import uuid

import modal

MODEL = "LiquidAI/d1-2B"
HF_CACHE = "/cache"
CHECKPOINTS = "/checkpoints"

app = modal.App("smashgym-d1-rl")
hf_volume = modal.Volume.from_name("byom-hf-cache", create_if_missing=True)
checkpoint_volume = modal.Volume.from_name("smashgym-rl-checkpoints", create_if_missing=True)

_PARENTS = Path(__file__).resolve().parents
SMASHGYM_DIR = _PARENTS[1] if len(_PARENTS) > 1 else None
JEVGYM_DIR = _PARENTS[2] / "jevgym" if len(_PARENTS) > 2 else None

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_pip_install(
        "transformers>=5.19",
        "torch",
        "torchvision",
        "peft>=0.17",
        "accelerate>=1.0",
        "pillow",
        "numpy",
        "gymnasium",
        "httpx",
        "pydantic>=2",
        "openenv>=0.4.1",
    )
    .env({"HF_HOME": HF_CACHE})
)
if SMASHGYM_DIR is not None and (SMASHGYM_DIR / "pyproject.toml").is_file():
    image = image.add_local_dir(
        str(SMASHGYM_DIR),
        "/opt/smashgym",
        copy=True,
        ignore=[
            ".git",
            "runs",
            "episodes",
            "videos",
            "archives",
            "**/__pycache__",
            ".pytest_cache",
            ".venv",
            "build",
            "*.egg-info",
        ],
    ).uv_pip_install("/opt/smashgym", extra_options="--no-deps")
if JEVGYM_DIR is not None and JEVGYM_DIR.is_dir():
    image = image.add_local_dir(
        str(JEVGYM_DIR),
        "/opt/jevgym",
        copy=True,
        ignore=[".git", "runs", "**/__pycache__", ".pytest_cache", ".venv"],
    ).uv_pip_install("/opt/jevgym", extra_options="--no-deps")


def _make_single_env(
    server_url: str,
    *,
    observe: tuple[str, ...],
    opponent: str,
    max_frames: int,
    stocks: int,
    hold: int,
    history: int,
    compact_actions: bool = True,
    save: bool = False,
):
    import gymnasium as gym
    from decisiongym.wrapper import ActionHistory

    from smashgym.wrappers import (
        COMPACT_CONTROLS,
        DISCRETE_CONTROLS,
        RemoteSmashEnv,
        as_decision_env,
    )

    class _WithResetOptions(gym.Wrapper):
        def reset(self, *, seed=None, options=None):
            merged = {
                "opponent": opponent,
                "max_frames": max_frames,
                "stocks": stocks,
                "render": "full" in observe,
                "save": save,
                "episode_id": uuid.uuid4().hex[:8],
                **(options or {}),
            }
            return self.env.reset(seed=seed, options=merged)

    controls = COMPACT_CONTROLS if compact_actions else DISCRETE_CONTROLS
    remote = RemoteSmashEnv(server_url)
    env = as_decision_env(
        remote, observe=observe, hold=hold, frames=history, controls=controls
    )
    env = ActionHistory(env, size=4)
    return _WithResetOptions(env)


def _rollout_selfplay_group(
    matches: list[Any],
    policy: Any,
    *,
    p2_adapters: list[str],
    seed: int,
    temperature: float = 1.0,
    compute_ref_logits: bool = True,
) -> tuple[list[Any], dict[str, Any]]:
    """Run `len(matches)` self-play matches in parallel with batched GPU inference.

    - When `p2_adapters[i] == "default"` (latest-vs-latest), BOTH P1 and P2
      trajectories are returned as on-policy `Episode`s for GRPO.
    - When `p2_adapters[i]` is `"base"` or a frozen snapshot adapter name,
      only P1's on-policy `Episode` is returned.
    """
    import torch
    from decisiongym.rollout import Episode, Step

    n = len(matches)
    with ThreadPoolExecutor(max_workers=n) as pool:
        reset_results = list(
            pool.map(lambda item: item[1].reset(seed=seed + item[0]), enumerate(matches))
        )

    p1_inputs = [res[0] for res in reset_results]
    p2_inputs = [res[1] for res in reset_results]
    last_infos = [res[2] for res in reset_results]

    device = getattr(policy, "device", torch.device("cpu"))
    p1_gens = [
        torch.Generator(device=device).manual_seed(seed * 1000 + i * 2 + 1)
        for i in range(n)
    ]
    p2_gens = [
        torch.Generator(device=device).manual_seed(seed * 1000 + i * 2 + 2)
        for i in range(n)
    ]

    active = [True] * n
    p1_steps: list[list[Step]] = [[] for _ in range(n)]
    p2_steps: list[list[Step]] = [[] for _ in range(n)]

    policy.eval()
    with ThreadPoolExecutor(max_workers=n) as pool:
        while any(active):
            active_idx = [i for i, alive in enumerate(active) if alive]

            # 1. Batch all on-policy decisions (all active P1s + latest-vs-latest P2s).
            policy.model.set_adapter("default")
            on_inputs = []
            on_gens = []
            on_keys: list[tuple[int, int]] = []  # (match_idx, player 1 or 2)
            for i in active_idx:
                on_inputs.append(p1_inputs[i])
                on_gens.append(p1_gens[i])
                on_keys.append((i, 1))
                if p2_adapters[i] == "default":
                    on_inputs.append(p2_inputs[i])
                    on_gens.append(p2_gens[i])
                    on_keys.append((i, 2))

            on_out = policy.act(
                on_inputs,
                temperature=temperature,
                greedy=False,
                generators=on_gens,
            )
            ref_logits = (
                policy.reference_logits(on_inputs) if compute_ref_logits else None
            )

            p1_act: dict[int, int] = {}
            p2_act: dict[int, int] = {}
            on_records: dict[tuple[int, int], tuple[Any, int, int, float, tuple, Any]] = {}
            for row, key in enumerate(on_keys):
                m_idx, player = key
                act_id = on_out.actions[row]
                if player == 1:
                    p1_act[m_idx] = act_id
                else:
                    p2_act[m_idx] = act_id
                ref_tuple = (
                    tuple(float(v) for v in ref_logits[row].cpu())
                    if ref_logits is not None
                    else None
                )
                on_records[key] = (
                    on_inputs[row],
                    act_id,
                    on_out.option_indices[row],
                    float(on_out.log_probs[row].cpu()),
                    tuple(float(v) for v in on_out.probs[row].cpu()),
                    ref_tuple,
                )

            # 2. Run any frozen snapshot P2 opponents grouped by adapter name.
            by_adapter: dict[str, list[int]] = {}
            for i in active_idx:
                if p2_adapters[i] != "default":
                    by_adapter.setdefault(p2_adapters[i], []).append(i)

            for adapter_name, idxs in by_adapter.items():
                snap_inputs = [p2_inputs[i] for i in idxs]
                snap_gens = [p2_gens[i] for i in idxs]
                if adapter_name == "base":
                    with torch.no_grad(), policy.model.disable_adapter():
                        snap_out = policy.act(
                            snap_inputs,
                            temperature=temperature,
                            greedy=False,
                            generators=snap_gens,
                        )
                else:
                    policy.model.set_adapter(adapter_name)
                    with torch.no_grad():
                        snap_out = policy.act(
                            snap_inputs,
                            temperature=temperature,
                            greedy=False,
                            generators=snap_gens,
                        )
                for row, i in enumerate(idxs):
                    p2_act[i] = snap_out.actions[row]

            policy.model.set_adapter("default")

            # 3. Step all active Dolphin sessions concurrently.
            step_results = list(
                pool.map(
                    lambda i: matches[i].step(p1_act[i], p2_act[i]),
                    active_idx,
                )
            )

            for i, res in zip(active_idx, step_results):
                d1, d2, r1, r2, terminated, truncated, info = res
                inp1, act1, opt1, lp1, probs1, ref1 = on_records[(i, 1)]
                p1_steps[i].append(
                    Step(
                        input=inp1,
                        action=act1,
                        option_index=opt1,
                        reward=r1,
                        terminated=bool(terminated),
                        truncated=bool(truncated),
                        old_log_prob=lp1,
                        probs=probs1,
                        ref_logits=ref1,
                    )
                )
                if p2_adapters[i] == "default":
                    inp2, act2, opt2, lp2, probs2, ref2 = on_records[(i, 2)]
                    p2_steps[i].append(
                        Step(
                            input=inp2,
                            action=act2,
                            option_index=opt2,
                            reward=r2,
                            terminated=bool(terminated),
                            truncated=bool(truncated),
                            old_log_prob=lp2,
                            probs=probs2,
                            ref_logits=ref2,
                        )
                    )
                last_infos[i] = info
                if terminated or truncated:
                    active[i] = False
                else:
                    p1_inputs[i] = d1
                    p2_inputs[i] = d2

    episodes: list[Episode] = []
    vs_snap_returns: list[float] = []
    sym_returns: list[float] = []
    total_damage_dealt = 0.0
    for i in range(n):
        ep1 = Episode(steps=p1_steps[i], env_name="smash_p1", info=last_infos[i])
        episodes.append(ep1)
        if p2_adapters[i] == "default":
            ep2 = Episode(steps=p2_steps[i], env_name="smash_p2", info=last_infos[i])
            episodes.append(ep2)
            sym_returns.extend([ep1.total_return, ep2.total_return])
        else:
            vs_snap_returns.append(ep1.total_return)

    returns = [ep.total_return for ep in episodes]
    stats = {
        "trajectories": len(episodes),
        "matches": n,
        "mean_return": sum(returns) / len(returns),
        "min_return": min(returns),
        "max_return": max(returns),
        "unique_trajectories": len({ep.action_sequence for ep in episodes}),
        "steps": sum(len(ep.steps) for ep in episodes),
        "vs_snapshot_mean": (
            sum(vs_snap_returns) / len(vs_snap_returns) if vs_snap_returns else None
        ),
        "sym_abs_return": (
            sum(abs(r) for r in sym_returns) / len(sym_returns) if sym_returns else None
        ),
    }
    return episodes, stats


def _run_eval_vs_cpu(
    server_url: str,
    policy: Any,
    *,
    observe: tuple[str, ...],
    opponent: str,
    frames: int,
    stocks: int,
    hold: int,
    history: int,
    compact_actions: bool,
    seed: int,
    save: bool = False,
) -> dict[str, Any]:
    policy.eval()
    if hasattr(policy.model, "set_adapter"):
        policy.model.set_adapter("default")
    eval_env = _make_single_env(
        server_url,
        observe=observe,
        opponent=opponent,
        max_frames=frames,
        stocks=stocks,
        hold=hold,
        history=history,
        compact_actions=compact_actions,
        save=save,
    )
    try:
        _, info = eval_env.reset(seed=seed)
        total_reward, steps = 0.0, 0
        action_counts: dict[int, int] = {}
        while True:
            decision = policy.act([info["decision"]], temperature=1.0, greedy=True)
            act = decision.actions[0]
            action_counts[act] = action_counts.get(act, 0) + 1
            _, reward, terminated, truncated, info = eval_env.step(act)
            total_reward += float(reward)
            steps += 1
            if terminated or truncated:
                break
        return {
            "opponent": opponent,
            "steps": steps,
            "return": round(total_reward, 4),
            "action_counts": action_counts,
            "job_id": info.get("remote_job_id"),
        }
    finally:
        eval_env.close()


@app.function(
    image=image,
    gpu="H100",
    timeout=6 * 60 * 60,
    volumes={HF_CACHE: hf_volume, CHECKPOINTS: checkpoint_volume},
)
def train_smash_rl(
    *,
    server_url: str,
    model_name: str = MODEL,
    algo: str = "grpo",
    mode: str = "simple",
    selfplay: bool = True,
    opponent: str = "cpu3",
    eval_opponent: str = "cpu3",
    iterations: int = 40,
    group_size: int = 6,
    frames: int = 900,
    stocks: int = 1,
    hold: int = 6,
    history: int = 4,
    compact_actions: bool = True,
    lr: float = 1e-4,
    lora_rank: int = 16,
    kl_coef: float = 0.005,
    entropy_coef: float = 0.0,
    update_epochs: int = 2,
    micro_batch_size: int = 2,
    snapshot_every: int = 5,
    eval_every: int = 10,
    max_snapshots: int = 4,
    seed: int = 0,
) -> Dict[str, Any]:
    from peft import LoraConfig, get_peft_model

    from decisiongym import TransformersDecisionPolicy
    from decisiongym.train import GRPOTrainer, RLConfig, RLOOTrainer
    from smashgym.wrappers import (
        COMPACT_CONTROLS,
        DISCRETE_CONTROLS,
        RemoteSmashEnv,
        SelfPlayDecisionMatch,
    )

    observe = tuple(mode.split("+"))
    policy = TransformersDecisionPolicy(model_name)
    hf_volume.commit()

    lora_cfg = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_rank * 2,
        lora_dropout=0.05,
        bias="none",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "in_proj",
            "out_proj",
            "gate_proj",
            "w1",
            "w2",
            "w3",
        ],
        exclude_modules=r".*vision_tower.*",
    )
    policy.model = get_peft_model(policy.model, lora_cfg)
    policy.model.print_trainable_parameters()

    tag = "selfplay" if selfplay else opponent
    run_id = (
        f"smash-{algo}-{tag}-{mode}-{model_name.split('/')[-1].lower()}-"
        f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    )
    run_dir = Path(CHECKPOINTS) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"

    # Mario GRPO v2 recipe: disable adaptive kl_target/entropy_target so the policy can specialize.
    config = RLConfig(
        lr=lr,
        kl_coef=kl_coef,
        kl_target=None,
        entropy_coef=entropy_coef,
        entropy_target=None,
        update_epochs=update_epochs,
        micro_batch_size=micro_batch_size,
    )
    trainer_cls = GRPOTrainer if algo.lower() == "grpo" else RLOOTrainer
    trainer = trainer_cls(policy, config)

    # Zero-shot baseline eval vs CPU before training starts.
    zero_shot_eval = _run_eval_vs_cpu(
        server_url,
        policy,
        observe=observe,
        opponent=eval_opponent,
        frames=frames,
        stocks=stocks,
        hold=hold,
        history=history,
        compact_actions=compact_actions,
        seed=seed + 777,
        save=False,
    )
    print(json.dumps({"event": "zero_shot_eval", **zero_shot_eval}, sort_keys=True), flush=True)

    history_rows: list[dict[str, Any]] = []

    if not selfplay:
        def env_fn(save: bool = False):
            return _make_single_env(
                server_url,
                observe=observe,
                opponent=opponent,
                max_frames=frames,
                stocks=stocks,
                hold=hold,
                history=history,
                compact_actions=compact_actions,
                save=save,
            )

        def _on_step(row: Dict[str, Any]) -> None:
            print(json.dumps(row, sort_keys=True), flush=True)
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, sort_keys=True) + "\n")
            iteration = int(row.get("iteration", 0))
            if (iteration + 1) % snapshot_every == 0:
                policy.model.save_pretrained(str(run_dir / f"lora_step_{iteration + 1:04d}"))
                checkpoint_volume.commit()

        history_rows = trainer.fit(
            {"smash": lambda: env_fn(save=False)},
            iterations=iterations,
            group_size=group_size,
            seed=seed,
            on_step=_on_step,
        )
    else:
        controls = COMPACT_CONTROLS if compact_actions else DISCRETE_CONTROLS
        rng = random.Random(seed)
        snapshot_pool: list[str] = ["base"]  # Start pool with frozen base d1-2B
        loaded_snapshots: list[str] = []

        matches = [
            SelfPlayDecisionMatch(
                lambda: RemoteSmashEnv(server_url),
                observe=observe,
                controls=controls,
                max_frames=frames,
                stocks=stocks,
                hold=hold,
                history=history,
            )
            for _ in range(group_size)
        ]
        try:
            # 25% of matches against historical snapshot pool (at least 1 if group_size >= 4).
            n_snap = max(1, group_size // 4) if group_size >= 4 else 0
            for iteration in range(iterations):
                p2_adapters = ["default"] * (group_size - n_snap) + [
                    rng.choice(snapshot_pool) for _ in range(n_snap)
                ]
                episodes, rollout_stats = _rollout_selfplay_group(
                    matches,
                    policy,
                    p2_adapters=p2_adapters,
                    seed=seed + iteration * 100,
                    temperature=config.temperature,
                    compute_ref_logits=trainer.kl_coef > 0.0,
                )
                advs = trainer.compute_advantages(episodes)
                samples = [
                    (step, adv)
                    for ep, ep_advs in zip(episodes, advs)
                    for step, adv in zip(ep.steps, ep_advs)
                ]
                policy.model.set_adapter("default")
                update_metrics = trainer._update_step(samples)

                row: dict[str, Any] = {
                    "iteration": iteration,
                    "p2_adapters": p2_adapters,
                    **rollout_stats,
                    **update_metrics,
                }

                # Periodic greedy eval vs CPU to track objective skill growth.
                if eval_every > 0 and (iteration + 1) % eval_every == 0:
                    ev = _run_eval_vs_cpu(
                        server_url,
                        policy,
                        observe=observe,
                        opponent=eval_opponent,
                        frames=frames,
                        stocks=stocks,
                        hold=hold,
                        history=history,
                        compact_actions=compact_actions,
                        seed=seed + 777,
                        save=False,
                    )
                    row["eval_cpu_return"] = ev["return"]
                    row["eval_cpu_steps"] = ev["steps"]

                history_rows.append(row)
                print(json.dumps(row, sort_keys=True), flush=True)
                with metrics_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, sort_keys=True) + "\n")

                # Save checkpoint and add to frozen self-play opponent pool.
                if (iteration + 1) % snapshot_every == 0:
                    snap_name = f"snap_{iteration + 1:04d}"
                    snap_dir = run_dir / f"lora_step_{iteration + 1:04d}"
                    policy.model.save_pretrained(str(snap_dir), selected_adapters=["default"])
                    checkpoint_volume.commit()

                    policy.model.load_adapter(
                        str(snap_dir), adapter_name=snap_name, is_trainable=False
                    )
                    policy.model.set_adapter("default")
                    loaded_snapshots.append(snap_name)
                    snapshot_pool.append(snap_name)

                    # Keep VRAM bounded to `max_snapshots` loaded adapters + "base".
                    while len(loaded_snapshots) > max_snapshots:
                        old = loaded_snapshots.pop(0)
                        snapshot_pool.remove(old)
                        policy.model.delete_adapter(old)
        finally:
            for m in matches:
                m.close()

    # Save final LoRA adapter checkpoint.
    adapter_dir = run_dir / "lora_adapter"
    policy.model.save_pretrained(str(adapter_dir), selected_adapters=["default"])
    checkpoint_volume.commit()

    # Final saved greedy evaluation episode vs eval_opponent (with replay video).
    final_eval = _run_eval_vs_cpu(
        server_url,
        policy,
        observe=observe,
        opponent=eval_opponent,
        frames=frames,
        stocks=stocks,
        hold=hold,
        history=history,
        compact_actions=compact_actions,
        seed=seed + 999,
        save=True,
    )

    return {
        "run_id": run_id,
        "checkpoint": str(adapter_dir),
        "zero_shot_eval": zero_shot_eval,
        "final_eval": final_eval,
        "eval_steps": final_eval["steps"],
        "eval_return": final_eval["return"],
        "eval_job_id": final_eval["job_id"],
        "history": history_rows,
    }


@app.local_entrypoint()
def main(
    algo: str = "grpo",
    mode: str = "simple",
    selfplay: bool = True,
    opponent: str = "cpu3",
    eval_opponent: str = "cpu3",
    iterations: int = 40,
    group_size: int = 6,
    frames: int = 900,
    stocks: int = 1,
    hold: int = 6,
    history: int = 4,
    compact_actions: bool = True,
    lr: float = 1e-4,
    kl_coef: float = 0.005,
    entropy_coef: float = 0.0,
    seed: int = 0,
    url: str = "",
    out: str = "runs/d1-selfplay-01",
    video: bool = True,
) -> None:
    server_url = url or os.getenv("SMASHGYM_URL")
    if not server_url:
        raise SystemExit("set SMASHGYM_URL or pass --url")

    result = train_smash_rl.remote(
        server_url=server_url,
        algo=algo,
        mode=mode,
        selfplay=selfplay,
        opponent=opponent,
        eval_opponent=eval_opponent,
        iterations=iterations,
        group_size=group_size,
        frames=frames,
        stocks=stocks,
        hold=hold,
        history=history,
        compact_actions=compact_actions,
        lr=lr,
        kl_coef=kl_coef,
        entropy_coef=entropy_coef,
        seed=seed,
    )
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2))

    if result.get("eval_job_id"):
        from smashgym.env.client import MeleeEnv

        with MeleeEnv(base_url=server_url) as client:
            client.save_episode(result["eval_job_id"], out_dir / "eval", video=video)
        print(f"saved eval artifacts to {out_dir / 'eval'}")
