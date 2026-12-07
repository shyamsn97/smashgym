"""Runtime bridge from semantic agents to SmashGym's frame loop."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from smashgym.policy.executor import PrimitiveExecutor
from smashgym.policy.frame import HistoryView, action_name, build_bot_frame
from smashgym.policy.moves import MoveSet
from smashgym.policy.types import ControlFrame, PrimitiveRequest, PrimitiveResult
from smashgym.env.models import MeleeAction


class MeleeAgentV2:
    """Candidate-facing semantic agent interface."""

    botkit_api = "semantic-v1"

    @property
    def character(self) -> str:
        raise NotImplementedError("Character must be set on the agent")

    def decide(self, frame, moves: MoveSet) -> PrimitiveRequest:
        raise NotImplementedError


class SemanticAgentRuntime:
    """Own semantic observation, primitive execution, and telemetry for one port."""

    def __init__(
        self,
        agent: MeleeAgentV2,
        *,
        player: int,
        opponent_character: str,
        stage: str,
        frame_data: Any = None,
        melee_module: Any = None,
    ):
        self.agent = agent
        self.player = player
        self.character = agent.character.upper()
        self.opponent_character = opponent_character.upper()
        self.stage = stage
        self.moves = MoveSet(self.character)
        self.executor = PrimitiveExecutor()
        self.history = HistoryView()
        self.frame_data = frame_data
        self.melee_module = melee_module
        self.current_frame = None
        self.previous_actions: tuple[str | None, str | None] = (None, None)
        self.same_action_for = [0, 0]
        self.previous_grounded: bool | None = None
        self.policy_events: list[dict[str, Any]] = []
        self.stats: dict[str, dict[str, Any]] = defaultdict(self._empty_stats)
        self._last_event: tuple[str, str, str] | None = None
        self._attribution: str | None = None
        self._last_damage_primitive: str | None = None
        self._last_damage_frame: int | None = None

    @staticmethod
    def _empty_stats() -> dict[str, Any]:
        return {
            "requests": 0,
            "legal_starts": 0,
            "illegal_starts": 0,
            "completions": 0,
            "failures": 0,
            "preemptions": 0,
            "timeouts": 0,
            "hits": 0,
            "whiffs": 0,
            "damage": 0.0,
            "stocks": 0,
            "active_frames": 0,
        }

    def _melee_characters(self) -> tuple[Any, Any]:
        if self.melee_module is None:
            return (None, None)
        try:
            return (
                getattr(self.melee_module.Character, self.character),
                getattr(self.melee_module.Character, self.opponent_character),
            )
        except AttributeError:
            return (None, None)

    def _affordance(self, request: PrimitiveRequest):
        if self.current_frame is None:
            raise RuntimeError("affordance requested before BotFrame was built")
        return self.executor.affordance(request, self.current_frame)

    def _build_frame(self, number: int, me: Any, opponent: Any):
        names = (action_name(me), action_name(opponent))
        for index, name in enumerate(names):
            if self.previous_actions[index] == name:
                self.same_action_for[index] += 1
            else:
                self.same_action_for[index] = 0
        self.history.advance(number)
        if (
            self.previous_grounded is False
            and bool(me.on_ground)
            and not bool(me.off_stage)
        ):
            self.history.record("landed")
        self.previous_grounded = bool(me.on_ground)
        frame = build_bot_frame(
            frame=number,
            me=me,
            opponent=opponent,
            character=self.character,
            opponent_character=self.opponent_character,
            stage=self.stage,
            history=self.history,
            active_primitive=self.executor.active,
            last_result=self.executor.last_result,
            affordance=self._affordance,
            previous_actions=self.previous_actions,
            same_action_for=(self.same_action_for[0], self.same_action_for[1]),
            frame_data=self.frame_data,
            melee_characters=self._melee_characters(),
        )
        self.previous_actions = names
        self.current_frame = frame
        return frame

    def observe_outcome(self, damage: float, taken: float, took_stock: bool) -> None:
        if damage > 0:
            self.history.record("dealt_damage")
        if taken > 0:
            self.history.record("took_damage")
        if took_stock:
            self.history.record("took_stock")
        if self._attribution:
            row = self.stats[self._attribution]
            if damage > 0:
                row["damage"] += damage
                row["hits"] += 1
                self._last_damage_primitive = self._attribution
                self._last_damage_frame = self.history.frame
            self.executor.observe_outcome(damage, took_stock)
        if (
            took_stock
            and self._last_damage_primitive
            and self._last_damage_frame is not None
            and self.history.frame - self._last_damage_frame <= 180
        ):
            self.stats[self._last_damage_primitive]["stocks"] += 1

    def step(self, number: int, me: Any, opponent: Any, controller: Any) -> None:
        frame = self._build_frame(number, me, opponent)
        if self.executor.active is None:
            request = self.agent.decide(frame, self.moves)
            if request is None:
                request = self.moves.wait()
            if not isinstance(request, PrimitiveRequest):
                raise TypeError(
                    "decide() must return a PrimitiveRequest from the supplied MoveSet"
                )
            if request.name == "wait":
                self._apply(controller, ControlFrame())
                self._attribution = None
                return
            self.stats[request.name]["requests"] += 1
            started = self.executor.start(request, frame)
            if started.status == "failed":
                self.stats[request.name]["illegal_starts"] += 1
                self.stats[request.name]["failures"] += 1
                self.history.record(f"{request.name}_failed")
                self._record(started, number, request)
                self._apply(controller, ControlFrame())
                self._attribution = None
                return
            self.stats[request.name]["legal_starts"] += 1
            self._record(started, number, request)

        active_before = self.executor.active
        attack_before = self.executor.active_attack
        step = self.executor.step(frame)
        if active_before:
            self.stats[active_before]["active_frames"] += 1
        self._record(step.result, number, PrimitiveRequest(step.result.name))
        if step.result.status == "succeeded" and step.result.phase != "idle":
            row = self.stats[step.result.name]
            row["completions"] += 1
            if (
                step.result.name in self.stats
                and "without attributed damage" in step.result.reason
            ):
                row["whiffs"] += 1
                self.history.record(f"{step.result.name}_whiffed")
            else:
                self.history.record(f"{step.result.name}_succeeded")
        elif step.result.status == "timed_out":
            self.stats[step.result.name]["timeouts"] += 1
            self.stats[step.result.name]["failures"] += 1
            self.history.record(f"{step.result.name}_timed_out")
        elif step.result.status == "failed":
            self.stats[step.result.name]["failures"] += 1

        self._apply(controller, step.control)
        self._attribution = attack_before
        controller.last_attack = attack_before

    def _record(
        self, result: PrimitiveResult, frame: int, request: PrimitiveRequest
    ) -> None:
        key = (result.name, result.status, result.phase)
        if key == self._last_event:
            return
        self._last_event = key
        self.policy_events.append(
            {
                "frame": frame,
                "player": self.player,
                "primitive": result.name,
                "chosen_move": result.name,
                "status": result.status,
                "phase": result.phase,
                "reason": result.reason,
                "parameters": dict(request.parameters),
            }
        )

    @staticmethod
    def _apply(controller: Any, control: ControlFrame) -> None:
        controller.apply(
            MeleeAction(
                main_x=control.main[0],
                main_y=control.main[1],
                c_x=control.c_stick[0],
                c_y=control.c_stick[1],
                buttons=sorted(control.buttons),
                shoulder=max(control.left_shoulder, control.right_shoulder),
            )
        )

    def primitive_stats(self) -> list[dict[str, Any]]:
        return [
            {"primitive": name, **values} for name, values in sorted(self.stats.items())
        ]
