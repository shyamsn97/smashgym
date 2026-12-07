"""Persistent execution of semantic primitives into complete control states."""

from __future__ import annotations

from dataclasses import dataclass

from smashgym.policy.frame import BotFrame
from smashgym.policy.moves import SPECS, PrimitiveSpec
from smashgym.policy.types import (
    Affordance,
    ControlFrame,
    PrimitiveRequest,
    PrimitiveResult,
)


@dataclass(frozen=True)
class ExecutorStep:
    control: ControlFrame
    result: PrimitiveResult


def _stick(x: float = 0.5, y: float = 0.5) -> tuple[float, float]:
    return (max(0.0, min(x, 1.0)), max(0.0, min(y, 1.0)))


class PrimitiveExecutor:
    """Own one action-aware primitive until completion or timeout."""

    def __init__(self):
        self.request: PrimitiveRequest | None = None
        self.spec: PrimitiveSpec | None = None
        self.started_at = 0
        self.phase = "idle"
        self.observed_action = False
        self.last_result: PrimitiveResult | None = None
        self.damage_dealt = 0.0
        self.took_stock = False

    @property
    def active(self) -> str | None:
        return self.request.name if self.request else None

    @property
    def active_attack(self) -> str | None:
        if self.request and self.spec and self.spec.attack:
            return self.request.name
        return None

    @staticmethod
    def _result(
        request: PrimitiveRequest,
        status: str,
        phase: str,
        frame: BotFrame,
        reason: str = "",
    ) -> PrimitiveResult:
        return PrimitiveResult(
            name=request.name,
            status=status,  # type: ignore[arg-type]
            phase=phase,
            observed_action=frame.me.action_name,
            reason=reason,
        )

    @staticmethod
    def legal(request: PrimitiveRequest, frame: BotFrame) -> tuple[bool, str]:
        spec = SPECS.get(request.name)
        if spec is None:
            return False, "primitive is not registered"
        if spec.requires_ground and not frame.me.on_ground:
            return False, "primitive requires a grounded state"
        if spec.requires_air and frame.me.on_ground:
            return False, "primitive requires an airborne state"
        if frame.me.in_hitstun and request.name not in {
            "wait",
            "directional_influence",
            "recover",
        }:
            return False, "player is in hitstun"
        if request.name == "recover" and not frame.me.off_stage:
            return False, "recovery requires an off-stage state"
        if request.name == "ledge_getup" and not frame.me.on_ledge:
            return False, "ledge getup requires an edge-hanging state"
        if request.name == "throw" and frame.me.action_name not in {
            "GRAB_PULLING",
            "GRAB_RUNNING_PULLING",
            "GRAB_WAIT",
        }:
            return False, "throw requires a held opponent"
        if spec.requires_ground and not frame.me.actionable:
            return False, "player is not actionable"
        return True, ""

    def start(self, request: PrimitiveRequest, frame: BotFrame) -> PrimitiveResult:
        if self.request is not None:
            if self.request == request:
                return self._result(request, "running", self.phase, frame)
            return self._result(
                request,
                "failed",
                "precondition",
                frame,
                f"{self.request.name} is still active",
            )
        legal, reason = self.legal(request, frame)
        if not legal:
            result = self._result(request, "failed", "precondition", frame, reason)
            self.last_result = result
            return result
        self.request = request
        self.spec = SPECS[request.name]
        self.started_at = frame.frame
        self.phase = "input"
        self.observed_action = False
        self.damage_dealt = 0.0
        self.took_stock = False
        result = self._result(request, "requested", self.phase, frame)
        self.last_result = result
        return result

    def observe_outcome(self, damage: float = 0.0, took_stock: bool = False) -> None:
        self.damage_dealt += max(0.0, damage)
        self.took_stock = self.took_stock or took_stock

    def step(self, frame: BotFrame) -> ExecutorStep:
        if self.request is None or self.spec is None:
            idle = PrimitiveResult("stand", "succeeded", "idle", frame.me.action_name)
            return ExecutorStep(ControlFrame(), idle)

        request, spec = self.request, self.spec
        elapsed = frame.frame - self.started_at
        if elapsed >= spec.timeout:
            return self._finish(
                frame,
                "timed_out",
                "timeout",
                f"no completion within {spec.timeout} frames",
            )

        custom = getattr(self, f"_step_{request.name}", None)
        if custom is not None:
            return custom(frame, elapsed)
        return self._step_action(frame, elapsed)

    def _finish(
        self, frame: BotFrame, status: str, phase: str, reason: str = ""
    ) -> ExecutorStep:
        assert self.request is not None
        result = self._result(self.request, status, phase, frame, reason)
        self.last_result = result
        self.request = None
        self.spec = None
        self.phase = "idle"
        self.observed_action = False
        return ExecutorStep(ControlFrame(), result)

    def _running(
        self, frame: BotFrame, control: ControlFrame, phase: str
    ) -> ExecutorStep:
        assert self.request is not None
        self.phase = phase
        result = self._result(self.request, "running", phase, frame)
        self.last_result = result
        return ExecutorStep(control, result)

    def _step_stand(self, frame: BotFrame, elapsed: int) -> ExecutorStep:
        del elapsed
        return self._finish(frame, "succeeded", "complete")

    def _step_wait(self, frame: BotFrame, elapsed: int) -> ExecutorStep:
        del elapsed
        return self._finish(frame, "succeeded", "complete")

    def _step_walk(self, frame: BotFrame, elapsed: int) -> ExecutorStep:
        del elapsed
        assert self.request is not None
        speed = max(0.05, min(float(self.request.parameters.get("speed", 0.35)), 0.75))
        sign = self._x_sign(frame, self.request.parameters.get("direction", "toward"))
        return self._finish_with_control(frame, _stick(0.5 + sign * speed, 0.5))

    def _step_dash(self, frame: BotFrame, elapsed: int) -> ExecutorStep:
        del elapsed
        assert self.request is not None
        sign = self._x_sign(frame, self.request.parameters.get("direction", "toward"))
        return self._finish_with_control(frame, _stick(0.5 + 0.5 * sign, 0.5))

    def _step_dash_to(self, frame: BotFrame, elapsed: int) -> ExecutorStep:
        del elapsed
        assert self.request is not None
        target = float(self.request.parameters["x"])
        if abs(frame.me.position[0] - target) <= 2.0:
            return self._finish(frame, "succeeded", "complete")
        sign = 1 if target > frame.me.position[0] else -1
        return self._finish_with_control(frame, _stick(0.5 + 0.5 * sign, 0.5))

    def _step_dash_dance(self, frame: BotFrame, elapsed: int) -> ExecutorStep:
        assert self.request is not None
        pivot = float(self.request.parameters["pivot"])
        radius = float(self.request.parameters.get("radius", 10.0))
        if elapsed >= 8:
            return self._finish(frame, "succeeded", "complete")
        target = pivot - radius if frame.me.position[0] > pivot else pivot + radius
        sign = 1 if target > frame.me.position[0] else -1
        return self._running(
            frame, ControlFrame(main=_stick(0.5 + 0.5 * sign, 0.5)), "moving"
        )

    def _step_crouch(self, frame: BotFrame, elapsed: int) -> ExecutorStep:
        del elapsed
        return self._finish_with_control(frame, _stick(0.5, 0.0))

    def _step_directional_influence(
        self, frame: BotFrame, elapsed: int
    ) -> ExecutorStep:
        del elapsed
        assert self.request is not None
        if not frame.me.in_hitstun and not frame.me.in_hitlag:
            return self._finish(frame, "succeeded", "complete")
        sign = self._x_sign(frame, self.request.parameters.get("direction", "center"))
        return self._running(
            frame,
            ControlFrame(main=_stick(0.5 + 0.5 * sign, 1.0)),
            "holding",
        )

    def _step_shield(self, frame: BotFrame, elapsed: int) -> ExecutorStep:
        assert self.request is not None
        duration = int(self.request.parameters.get("duration", 8))
        analog = float(self.request.parameters.get("analog", 1.0))
        if elapsed >= duration:
            return self._finish(frame, "succeeded", "released")
        return self._running(
            frame,
            ControlFrame(buttons=frozenset({"L"}), left_shoulder=analog),
            "holding",
        )

    def _step_spot_dodge(self, frame: BotFrame, elapsed: int) -> ExecutorStep:
        if elapsed == 0:
            return self._running(
                frame,
                ControlFrame(
                    main=_stick(0.5, 0.0),
                    buttons=frozenset({"L"}),
                    left_shoulder=1.0,
                ),
                "input",
            )
        return self._observe_expected(frame)

    def _step_ledge_getup(self, frame: BotFrame, elapsed: int) -> ExecutorStep:
        assert self.request is not None
        if not frame.me.on_ledge and frame.me.on_ground:
            return self._finish(frame, "succeeded", "returned")
        if elapsed == 0:
            center_sign = -1 if frame.me.position[0] > 0 else 1
            option = self.request.parameters.get("option", "normal")
            buttons = frozenset({"X"}) if option == "jump" else frozenset()
            return self._running(
                frame,
                ControlFrame(
                    main=_stick(0.5 + 0.5 * center_sign, 0.5),
                    buttons=buttons,
                ),
                "input",
            )
        return self._running(frame, ControlFrame(), "await_return")

    def _step_recover(self, frame: BotFrame, elapsed: int) -> ExecutorStep:
        del elapsed
        if frame.me.on_ground or frame.me.on_ledge:
            return self._finish(frame, "succeeded", "returned")
        center_sign = -1 if frame.me.position[0] > 0 else 1
        main = _stick(0.5 + 0.5 * center_sign, 1.0)
        if frame.me.in_hitstun:
            return self._running(frame, ControlFrame(main=main), "di")
        if frame.me.jumps_left > 0 and frame.me.position[1] > -38:
            return self._running(
                frame,
                ControlFrame(main=main, buttons=frozenset({"X"})),
                "double_jump",
            )
        action = frame.me.action_name
        if action in {
            "FIREFOX_WAIT_GROUND",
            "FIREFOX_WAIT_AIR",
            "SWORD_DANCE_3_MID",
            "SWORD_DANCE_3_LOW",
        }:
            return self._running(frame, ControlFrame(main=main), "aim_up_special")
        if action in {
            "FIREFOX_GROUND",
            "FIREFOX_AIR",
            "SWORD_DANCE_4_HIGH",
            "SWORD_DANCE_4_MID",
        }:
            return self._running(frame, ControlFrame(), "up_special")
        return self._running(
            frame,
            ControlFrame(main=main, buttons=frozenset({"B"})),
            "start_up_special",
        )

    def _step_up_special(self, frame: BotFrame, elapsed: int) -> ExecutorStep:
        assert self.request is not None
        sign = self._x_sign(frame, self.request.parameters.get("direction", "center"))
        aim = _stick(0.5 + 0.35 * sign, 1.0)
        if elapsed == 0:
            return self._running(
                frame,
                ControlFrame(main=aim, buttons=frozenset({"B"})),
                "input",
            )
        action = frame.me.action_name
        waits = {
            "FIREFOX_WAIT_GROUND",
            "FIREFOX_WAIT_AIR",
            "SWORD_DANCE_3_MID",
            "SWORD_DANCE_3_LOW",
        }
        travel = {
            "FIREFOX_GROUND",
            "FIREFOX_AIR",
            "SWORD_DANCE_4_HIGH",
            "SWORD_DANCE_4_MID",
        }
        if action in waits:
            self.observed_action = True
            return self._running(frame, ControlFrame(main=aim), "aim")
        if action in travel:
            self.observed_action = True
            return self._running(frame, ControlFrame(), "travel")
        if self.observed_action:
            return self._finish(frame, "succeeded", "complete")
        return self._running(frame, ControlFrame(), "await_action")

    def _step_short_hop_aerial(self, frame: BotFrame, elapsed: int) -> ExecutorStep:
        assert self.request is not None
        drift = self.request.parameters.get("drift", "toward")
        sign = self._x_sign(frame, drift)
        main = _stick(0.5 + 0.35 * sign, 0.5)
        if elapsed == 0:
            return self._running(
                frame,
                ControlFrame(main=main, buttons=frozenset({"X"})),
                "jump",
            )
        if frame.me.on_ground and elapsed < 8:
            return self._running(frame, ControlFrame(main=main), "wait_airborne")
        if not self.observed_action:
            aerial = self.request.parameters.get("aerial", "neutral")
            if aerial == "neutral":
                control = ControlFrame(main=main, buttons=frozenset({"A"}))
            else:
                c_stick = {
                    "forward": _stick(0.5 + 0.5 * sign, 0.5),
                    "back": _stick(0.5 - 0.5 * sign, 0.5),
                    "up": _stick(0.5, 1.0),
                    "down": _stick(0.5, 0.0),
                }[str(aerial)]
                control = ControlFrame(main=main, c_stick=c_stick)
            if frame.me.action_name in SPECS["short_hop_aerial"].expected_actions:
                self.observed_action = True
                return self._running(frame, ControlFrame(main=main), "aerial")
            return self._running(frame, control, "attack")
        if frame.me.on_ground:
            return self._finish(frame, "succeeded", "landed")
        return self._running(
            frame,
            ControlFrame(
                main=_stick(main[0], 0.0 if frame.me.speed_y_self < 0 else 0.5)
            ),
            "airborne",
        )

    def _step_action(self, frame: BotFrame, elapsed: int) -> ExecutorStep:
        assert self.request is not None
        if elapsed == 0:
            return self._running(frame, self._initial_control(frame), "input")
        return self._observe_expected(frame)

    def _observe_expected(self, frame: BotFrame) -> ExecutorStep:
        assert self.request is not None and self.spec is not None
        if frame.me.action_name in self.spec.expected_actions:
            self.observed_action = True
            return self._running(frame, ControlFrame(), "observed_action")
        if self.observed_action:
            reason = ""
            if self.spec.attack and self.damage_dealt <= 0:
                reason = "completed without attributed damage"
            return self._finish(frame, "succeeded", "complete", reason)
        return self._running(frame, ControlFrame(), "await_action")

    def _finish_with_control(
        self, frame: BotFrame, main: tuple[float, float]
    ) -> ExecutorStep:
        assert self.request is not None
        result = self._result(self.request, "succeeded", "complete", frame)
        self.last_result = result
        self.request = None
        self.spec = None
        self.phase = "idle"
        return ExecutorStep(ControlFrame(main=main), result)

    def _initial_control(self, frame: BotFrame) -> ControlFrame:
        assert self.request is not None
        name = self.request.name
        direction = self.request.parameters.get("direction", "toward")
        sign = self._x_sign(frame, direction)
        horizontal = _stick(0.5 + 0.5 * sign, 0.5)
        if name == "jab":
            return ControlFrame(buttons=frozenset({"A"}))
        if name in {"forward_tilt", "down_tilt"}:
            y = 0.5 if name == "forward_tilt" else 0.25
            return ControlFrame(
                main=_stick(0.5 + 0.3 * sign, y), buttons=frozenset({"A"})
            )
        if name == "up_tilt":
            return ControlFrame(main=_stick(0.5, 0.75), buttons=frozenset({"A"}))
        if name == "dash_attack":
            return ControlFrame(main=horizontal, buttons=frozenset({"A"}))
        if name == "side_smash":
            return ControlFrame(c_stick=horizontal)
        if name == "up_smash":
            return ControlFrame(c_stick=_stick(0.5, 1.0))
        if name == "down_smash":
            return ControlFrame(c_stick=_stick(0.5, 0.0))
        if name == "grab":
            return ControlFrame(buttons=frozenset({"Z"}))
        if name == "throw":
            direction = str(self.request.parameters.get("direction", "toward"))
            if direction == "up":
                throw_stick = _stick(0.5, 1.0)
            elif direction == "down":
                throw_stick = _stick(0.5, 0.0)
            else:
                throw_stick = horizontal
            return ControlFrame(c_stick=throw_stick)
        if name == "neutral_special":
            return ControlFrame(
                main=horizontal if sign else _stick(), buttons=frozenset({"B"})
            )
        if name == "side_special":
            return ControlFrame(main=horizontal, buttons=frozenset({"B"}))
        if name == "up_special":
            y = 1.0
            return ControlFrame(
                main=_stick(0.5 + 0.35 * sign, y), buttons=frozenset({"B"})
            )
        if name == "down_special":
            return ControlFrame(
                main=_stick(0.5 + 0.25 * sign, 0.0), buttons=frozenset({"B"})
            )
        return ControlFrame()

    @staticmethod
    def _x_sign(frame: BotFrame, direction: object) -> int:
        direction = str(getattr(direction, "value", direction)).lower()
        if direction == "toward":
            return 1 if frame.relative.toward == "right" else -1
        if direction == "away":
            return -1 if frame.relative.toward == "right" else 1
        if direction == "center":
            return -1 if frame.me.position[0] > 0 else 1
        if direction == "left":
            return -1
        if direction == "right":
            return 1
        return 0

    @classmethod
    def affordance(cls, request: PrimitiveRequest, frame: BotFrame) -> Affordance:
        spec = SPECS.get(request.name)
        if spec is None:
            return Affordance(
                False,
                0,
                False,
                False,
                False,
                0,
                0.0,
                False,
                0,
                0.0,
                ("primitive is not registered",),
            )
        legal, reason = cls.legal(request, frame)
        startup = spec.startup_frames
        opponent_speed = frame.opponent.speed_air_x_self + frame.opponent.speed_x_attack
        my_speed = frame.me.speed_air_x_self + frame.me.speed_ground_x_self
        predicted_gap = abs(
            (frame.opponent.position[0] + opponent_speed * startup)
            - (frame.me.position[0] + my_speed * startup)
        )
        current_gap = frame.relative.horizontal_gap
        range_gap = current_gap - spec.range
        advantage = frame.opponent.frames_until_actionable or 0
        vulnerable = advantage > startup or frame.opponent.in_hitstun
        direction = request.parameters.get("direction", "neutral")
        edge_risk = request.name in {
            "dash",
            "dash_attack",
            "side_special",
            "side_smash",
        } and not frame.stage.safe_to_dash(str(direction))
        reasons = []
        if reason:
            reasons.append(reason)
        if current_gap > spec.range:
            reasons.append(f"target is {range_gap:.1f} units beyond nominal range")
        if not vulnerable:
            reasons.append("target is not confirmed vulnerable through startup")
        return Affordance(
            legal_now=legal,
            startup_frames=startup,
            target_in_range_now=current_gap <= spec.range,
            target_in_predicted_range=predicted_gap <= spec.range,
            target_vulnerable_on_active_frame=vulnerable,
            frame_advantage=advantage,
            range_gap=range_gap,
            edge_risk=edge_risk,
            prediction_horizon=startup,
            confidence=(
                0.8 if frame.opponent.frames_until_actionable is not None else 0.55
            ),
            reasons=tuple(reasons),
        )
