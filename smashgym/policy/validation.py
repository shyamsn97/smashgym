"""Static validation helpers for semantic bot candidates."""

from __future__ import annotations

import ast
import inspect
from types import SimpleNamespace
from typing import Any

from smashgym.policy.moves import MoveSet

DIRECTIONS = {
    "toward",
    "away",
    "center",
    "left",
    "right",
    "up",
    "down",
    "neutral",
}

PARAMETER_OPTIONS: dict[str, dict[str, set[Any]]] = {
    "walk": {"direction": DIRECTIONS},
    "dash": {"direction": DIRECTIONS},
    "forward_tilt": {"direction": DIRECTIONS},
    "down_tilt": {"direction": DIRECTIONS},
    "dash_attack": {"direction": DIRECTIONS},
    "side_smash": {"direction": DIRECTIONS},
    "throw": {"direction": {"toward", "away", "left", "right", "up", "down"}},
    "neutral_special": {"direction": DIRECTIONS},
    "side_special": {
        "direction": DIRECTIONS,
        "variant": {None, "full"},
    },
    "up_special": {
        "direction": DIRECTIONS,
        "variant": {None, "full"},
    },
    "down_special": {"direction": DIRECTIONS},
    "short_hop_aerial": {
        "aerial": {"neutral", "forward", "back", "up", "down"},
        "drift": DIRECTIONS,
    },
    "ledge_getup": {"option": {"normal", "jump"}},
    "directional_influence": {"direction": DIRECTIONS},
    "recover": {"target": {"ledge", "stage"}},
}

NUMERIC_PARAMETERS: dict[str, set[str]] = {
    "walk": {"speed"},
    "dash_to": {"x"},
    "dash_dance": {"pivot", "radius"},
    "side_smash": {"charge_frames"},
    "up_smash": {"charge_frames"},
    "down_smash": {"charge_frames"},
    "shield": {"duration", "analog"},
}


def _base_name(base: ast.expr) -> str:
    if isinstance(base, ast.Name):
        return base.id
    if isinstance(base, ast.Attribute):
        return base.attr
    return ""


def semantic_classes(tree: ast.Module) -> list[ast.ClassDef]:
    """Return locally declared direct MeleeAgentV2 subclasses."""
    return [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and any(_base_name(base) == "MeleeAgentV2" for base in node.bases)
    ]


def semantic_class_name(source: str) -> str | None:
    """Return the sole semantic candidate class name, when statically clear."""
    try:
        classes = semantic_classes(ast.parse(source, "<candidate>", "exec"))
    except SyntaxError:
        return None
    return classes[0].name if len(classes) == 1 else None


def _literal(node: ast.expr) -> tuple[bool, Any]:
    if isinstance(node, ast.Constant):
        return True, node.value
    return False, None


def _move_methods() -> dict[str, Any]:
    return {
        name: method
        for name, method in MoveSet.__dict__.items()
        if not name.startswith("_") and name != "request" and callable(method)
    }


def semantic_source_errors(tree: ast.Module) -> list[str]:
    """Return deterministic API errors found in semantic candidate source."""
    classes = semantic_classes(tree)
    if not classes:
        return []
    methods = _move_methods()
    errors: list[str] = []
    for candidate in classes:
        candidate_methods = [
            node
            for node in candidate.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        decide = next(
            (node for node in candidate_methods if node.name == "decide"),
            None,
        )
        if decide is None:
            errors.append(f"{candidate.name} must define decide(self, frame, moves)")
            continue
        if len(decide.args.args) < 3:
            errors.append(f"{candidate.name}.decide must accept self, frame, and moves")
            continue
        for candidate_method in candidate_methods:
            for guarded in ast.walk(candidate_method):
                if not isinstance(guarded, ast.Try):
                    continue
                if any(
                    handler.type is None
                    or (
                        isinstance(handler.type, ast.Name)
                        and handler.type.id in {"Exception", "BaseException"}
                    )
                    for handler in guarded.handlers
                ):
                    errors.append(
                        f"{candidate.name}.{candidate_method.name} must not hide "
                        "policy failures with a broad exception handler"
                    )
            moves_argument = next(
                (
                    argument
                    for argument in candidate_method.args.args
                    if argument.arg == "moves"
                ),
                None,
            )
            if moves_argument is None:
                continue
            moves_name = moves_argument.arg
            called_factories = {
                id(node.func)
                for node in ast.walk(candidate_method)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == moves_name
            }
            for node in ast.walk(candidate_method):
                if (
                    isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Name)
                    and node.value.id == moves_name
                    and node.attr in methods
                    and id(node) not in called_factories
                ):
                    errors.append(
                        f"{moves_name}.{node.attr} is a move factory, not a "
                        f"PrimitiveRequest; call {moves_name}.{node.attr}(...)"
                    )
            for node in ast.walk(candidate_method):
                if not (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == moves_name
                ):
                    continue
                method_name = node.func.attr
                method = methods.get(method_name)
                if method is None:
                    errors.append(
                        f"unknown MoveSet method: {moves_name}.{method_name}()"
                    )
                    continue
                method_signature = inspect.signature(method)
                parameters_without_self = list(method_signature.parameters.values())[1:]
                call_signature = method_signature.replace(
                    parameters=parameters_without_self
                )
                if not any(
                    isinstance(argument, ast.Starred) for argument in node.args
                ) and all(keyword.arg is not None for keyword in node.keywords):
                    try:
                        call_signature.bind(
                            *([object()] * len(node.args)),
                            **{
                                keyword.arg: object()
                                for keyword in node.keywords
                                if keyword.arg is not None
                            },
                        )
                    except TypeError as error:
                        errors.append(
                            f"invalid {moves_name}.{method_name} call: {error}"
                        )
                        continue
                options = PARAMETER_OPTIONS.get(method_name, {})
                numeric = NUMERIC_PARAMETERS.get(method_name, set())
                if not options and not numeric:
                    continue
                parameters = list(method_signature.parameters)[1:]
                supplied: dict[str, ast.expr] = {
                    parameters[index]: argument
                    for index, argument in enumerate(node.args)
                    if index < len(parameters)
                }
                supplied.update(
                    {
                        keyword.arg: keyword.value
                        for keyword in node.keywords
                        if keyword.arg is not None
                    }
                )
                for parameter, allowed in options.items():
                    expression = supplied.get(parameter)
                    if expression is None:
                        continue
                    known, value = _literal(expression)
                    if known and value not in allowed:
                        choices = sorted(repr(item) for item in allowed)
                        errors.append(
                            f"invalid {method_name} {parameter}={value!r}; "
                            f"expected one of {choices}"
                        )
                for parameter in numeric:
                    expression = supplied.get(parameter)
                    if expression is None:
                        continue
                    known, value = _literal(expression)
                    if known and (
                        isinstance(value, bool) or not isinstance(value, (int, float))
                    ):
                        errors.append(
                            f"invalid {method_name} {parameter}={value!r}; "
                            "expected a number"
                        )
    return list(dict.fromkeys(errors))


def _smoke_state(
    *,
    x: float = 0.0,
    y: float = 0.0,
    action: str = "STANDING",
    on_ground: bool = True,
    off_stage: bool = False,
    hitstun: int = 0,
    invulnerable: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        position=(x, y),
        percent=0.0,
        shield_strength=60.0,
        is_powershield=False,
        face_direction=SimpleNamespace(name="RIGHT"),
        stock=4,
        action=SimpleNamespace(name=action),
        action_frame=0,
        invulnerable=invulnerable,
        invulnerability_left=1 if invulnerable else 0,
        hitlag_left=0,
        hitstun_frames_left=hitstun,
        jumps_left=1,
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


def semantic_runtime_error(source: str) -> str | None:
    """Exercise representative semantic decisions without libmelee or Dolphin."""
    tree = ast.parse(source, "<candidate>", "exec")
    classes = semantic_classes(tree)
    if len(classes) != 1:
        return None

    namespace: dict[str, Any] = {"__name__": "candidate_validation"}
    try:
        exec(compile(tree, "<candidate>", "exec"), namespace, namespace)
        agent_type = namespace[classes[0].name]
        character = agent_type().character
    except Exception as error:
        return f"load failed: {type(error).__name__}: {error}"
    if not isinstance(character, str):
        return f"character must be a str, got {type(character).__name__}"

    from smashgym.policy.bot import SemanticAgentRuntime

    class SmokeController:
        def __init__(self):
            self.calls: list[Any] = []
            self.last_attack = None

        def apply(self, action: Any) -> None:
            self.calls.append(action)

    scenarios = [
        (_smoke_state(), _smoke_state(x=8.0)),
        # Near an edge so close-range finishers fail edge-risk checks and the
        # candidate's neutral branch is exercised.
        (_smoke_state(x=80.0), _smoke_state(x=65.0)),
        (_smoke_state(), _smoke_state(x=35.0)),
        (_smoke_state(), _smoke_state(x=70.0)),
        (
            _smoke_state(x=-70.0, y=-20.0, on_ground=False, off_stage=True),
            _smoke_state(x=-40.0),
        ),
        (_smoke_state(on_ground=False, y=20.0), _smoke_state(x=15.0)),
        (_smoke_state(hitstun=8), _smoke_state(x=15.0)),
        (_smoke_state(), _smoke_state(x=15.0, invulnerable=True)),
    ]
    for index, (player, opponent) in enumerate(scenarios):
        try:
            runtime = SemanticAgentRuntime(
                agent_type(),
                player=1,
                opponent_character=character,
                stage="FINAL_DESTINATION",
            )
            runtime.step(0, player, opponent, SmokeController())
        except Exception as error:
            return (
                f"decide() raised in smoke scenario {index}: "
                f"{type(error).__name__}: {error}"
            )
    return None

