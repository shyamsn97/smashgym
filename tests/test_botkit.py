import ast
from types import SimpleNamespace

from smashgym.policy.executor import PrimitiveExecutor
from smashgym.policy.frame import HistoryView, build_bot_frame
from smashgym.policy.moves import MoveSet
from smashgym.policy.bot import MeleeAgentV2, SemanticAgentRuntime
from smashgym.policy.validation import semantic_runtime_error, semantic_source_errors


def state(
    *,
    x=0.0,
    y=0.0,
    action="STANDING",
    action_frame=0,
    on_ground=True,
    off_stage=False,
    hitstun=0,
    jumps=2,
    facing="RIGHT",
):
    return SimpleNamespace(
        position=(x, y),
        percent=0.0,
        shield_strength=60.0,
        is_powershield=False,
        face_direction=SimpleNamespace(name=facing),
        stock=4,
        action=SimpleNamespace(name=action),
        action_frame=action_frame,
        invulnerable=False,
        invulnerability_left=0,
        hitlag_left=0,
        hitstun_frames_left=hitstun,
        jumps_left=jumps,
        on_ground=on_ground,
        speed_air_x_self=0.0,
        speed_y_self=0.0,
        speed_x_attack=0.0,
        speed_y_attack=0.0,
        speed_ground_x_self=0.0,
        off_stage=off_stage,
        ecb_right=(2.0, 0.0),
        ecb_left=(-2.0, 0.0),
        ecb_top=(0.0, 8.0),
        ecb_bottom=(0.0, 0.0),
    )


def bot_frame(number, me=None, opponent=None, executor=None):
    me = me or state()
    opponent = opponent or state(x=20.0, facing="LEFT")
    holder = {}
    frame = build_bot_frame(
        frame=number,
        me=me,
        opponent=opponent,
        character="FOX",
        opponent_character="FOX",
        stage="FINAL_DESTINATION",
        history=HistoryView(),
        active_primitive=executor.active if executor else None,
        last_result=executor.last_result if executor else None,
        affordance=lambda request: executor.affordance(request, holder["frame"]),
    )
    holder["frame"] = frame
    return frame


def test_observation_views_use_relative_geometry_and_history():
    history = HistoryView()
    history.advance(40)
    history.record("dealt_damage")
    history.advance(52)
    frame = build_bot_frame(
        frame=52,
        me=state(x=-70.0),
        opponent=state(x=-30.0, facing="LEFT"),
        character="FOX",
        opponent_character="FOX",
        stage="FINAL_DESTINATION",
        history=history,
        active_primitive=None,
        last_result=None,
        affordance=lambda request: None,
    )
    assert frame.relative.toward == "right"
    assert frame.relative.horizontal_gap == 40.0
    assert frame.relative.spacing_band == "midrange"
    assert frame.relative.same_height is True
    assert frame.relative.facing_each_other is True
    assert frame.stage.safe_to_dash("toward") is True
    assert frame.history.frames_since("dealt_damage") == 12
    assert frame.me.on_stage is True


def test_spacing_bands_normalize_melee_stage_units():
    expected = {
        8.0: "point_blank",
        12.0: "close",
        15.0: "close",
        18.0: "midrange",
        40.0: "midrange",
        58.0: "far",
        60.0: "far",
    }
    for gap, band in expected.items():
        assert bot_frame(0, opponent=state(x=gap)).relative.spacing_band == band


def test_static_semantic_validation_rejects_unknown_and_bad_literal_moves():
    source = """
from smashgym.policy import MeleeAgentV2
class Candidate(MeleeAgentV2):
    @property
    def character(self):
        return "FOX"
    def decide(self, frame, moves):
        try:
            moves.tilt()
        except Exception:
            pass
        frame.affordance(moves.short_hop_aerial)
        moves.dash_dance()
        moves.dash_dance("away")
        return moves.short_hop_aerial("sideways")
"""
    errors = semantic_source_errors(ast.parse(source))
    assert "unknown MoveSet method: moves.tilt()" in errors
    assert any("broad exception handler" in error for error in errors)
    assert any("missing a required argument: 'pivot'" in error for error in errors)
    assert any("invalid dash_dance pivot='away'" in error for error in errors)
    assert any(
        "invalid short_hop_aerial aerial='sideways'" in error for error in errors
    )
    assert any("moves.short_hop_aerial is a move factory" in error for error in errors)


def test_semantic_runtime_smoke_exercises_close_range_neutral():
    source = """
from smashgym.policy import MeleeAgentV2
class Candidate(MeleeAgentV2):
    @property
    def character(self):
        return "FOX"
    def decide(self, frame, moves):
        if frame.relative.spacing_band == "close":
            return frame.affordance(moves.short_hop_aerial)
        return moves.wait()
"""
    error = semantic_runtime_error(source)
    assert error is not None
    assert "decide() raised in smoke scenario 1" in error


def test_side_smash_pulses_then_waits_for_observed_action():
    moves = MoveSet("FOX")
    executor = PrimitiveExecutor()
    request = moves.side_smash("toward")

    frame0 = bot_frame(0, executor=executor)
    assert executor.start(request, frame0).status == "requested"
    first = executor.step(frame0)
    assert first.control.c_stick == (1.0, 0.5)

    frame1 = bot_frame(
        1,
        me=state(action="FSMASH_MID", action_frame=1),
        executor=executor,
    )
    observed = executor.step(frame1)
    assert observed.result.phase == "observed_action"
    assert observed.control.c_stick == (0.5, 0.5)

    frame2 = bot_frame(35, executor=executor)
    completed = executor.step(frame2)
    assert completed.result.status == "succeeded"
    assert executor.active is None


def test_directional_influence_persists_until_hitstun_ends():
    moves = MoveSet("FOX")
    executor = PrimitiveExecutor()
    frame0 = bot_frame(0, me=state(hitstun=20), executor=executor)
    executor.start(moves.directional_influence("center"), frame0)

    running = executor.step(frame0)
    assert running.result.status == "running"
    assert executor.active == "directional_influence"

    completed = executor.step(bot_frame(20, executor=executor))
    assert completed.result.status == "succeeded"
    assert executor.active is None


def test_affordance_combines_move_metadata_and_observation():
    executor = PrimitiveExecutor()
    frame = bot_frame(
        0,
        opponent=state(x=10.0, hitstun=20, facing="LEFT"),
        executor=executor,
    )
    check = executor.affordance(MoveSet("FOX").up_smash(), frame)
    assert check.legal_now is True
    assert check.target_in_range_now is True
    assert check.target_vulnerable_on_active_frame is True
    assert check.in_range_now is check.target_in_range_now
    assert check.in_range_soon is check.target_in_predicted_range
    assert check.vulnerability_frames == check.frame_advantage


def test_affordance_truthiness_reflects_legality():
    executor = PrimitiveExecutor()
    airborne = bot_frame(
        0,
        me=state(on_ground=False),
        executor=executor,
    )
    assert bool(executor.affordance(MoveSet("FOX").up_smash(), airborne)) is False
    assert bool(executor.affordance(MoveSet("FOX").stand(), airborne)) is True


class CountingAgent(MeleeAgentV2):
    def __init__(self):
        self.decisions = 0

    @property
    def character(self):
        return "FOX"

    def decide(self, frame, moves):
        self.decisions += 1
        return moves.side_smash("toward")


class FakeController:
    def __init__(self):
        self.actions = []
        self.last_attack = None

    def apply(self, action):
        self.actions.append(action)


class WaitAgent(MeleeAgentV2):
    @property
    def character(self):
        return "FOX"

    def decide(self, frame, moves):
        return moves.wait()


def test_semantic_runtime_does_not_redecide_during_active_primitive():
    agent = CountingAgent()
    runtime = SemanticAgentRuntime(
        agent,
        player=1,
        opponent_character="FOX",
        stage="FINAL_DESTINATION",
    )
    controller = FakeController()
    opponent = state(x=10.0, facing="LEFT")

    runtime.step(0, state(), opponent, controller)
    runtime.step(1, state(action="FSMASH_MID", action_frame=1), opponent, controller)
    runtime.step(2, state(action="FSMASH_MID", action_frame=2), opponent, controller)
    runtime.step(35, state(), opponent, controller)

    assert agent.decisions == 1
    assert runtime.primitive_stats()[0]["legal_starts"] == 1
    assert controller.actions[1].c_x == 0.5
    assert all(
        event["chosen_move"] == event["primitive"] for event in runtime.policy_events
    )


def test_wait_is_universal_neutral_and_omitted_from_mechanical_telemetry():
    runtime = SemanticAgentRuntime(
        WaitAgent(),
        player=1,
        opponent_character="FOX",
        stage="FINAL_DESTINATION",
    )
    controller = FakeController()
    runtime.step(
        0,
        state(on_ground=False, hitstun=8),
        state(x=20.0),
        controller,
    )
    assert controller.actions[0].main_x == 0.5
    assert controller.actions[0].buttons == []
    assert runtime.primitive_stats() == []
    assert runtime.policy_events == []


