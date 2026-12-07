import ast
import importlib.util
import inspect
import math
import re

import melee

from smashgym.env.models import DIRECTION, FACE_DIRECTION, Button, PlayerState

BUTTONS: dict[str, melee.Button] = {
    name: getattr(melee.Button, f"BUTTON_{name}")
    for name in ("A", "B", "X", "Y", "Z", "L", "R")
}

# Named once, and resolved at import, so a libmelee that spells these differently
# breaks on startup rather than halfway through a match.
MAIN_STICK = melee.Button.BUTTON_MAIN
C_STICK = melee.Button.BUTTON_C

ATTACK_BUTTONS = ("A", "B", "Z")
AGENT_CONTROLLER_METHODS = {
    "press_button",
    "press_with_direction",
    "tilt_main_stick",
    "tilt_c_stick",
    "shield",
}
NON_PLAYABLE_CHARACTERS = {
    "NANA",
    "WIREFRAME_MALE",
    "WIREFRAME_FEMALE",
    "GIGA_BOWSER",
    "SANDBAG",
    "UNKNOWN_CHARACTER",
}

DEFLECTION = 0.3
"""How far a stick must leave neutral before it counts as a direction. Only
affects the labels used for stats, not what the emulator receives."""


def load_agent_module(
    code: str,
    module_name: str,
    start_tag: str | None = None,
    end_tag: str | None = None,
    language: str | None = None,
) -> type:
    """
    Dynamically load agent code and return the MeleeAgent subclass.
    """
    # Extract content between start and end tags (handles whitespace/indentation)
    if start_tag is not None and end_tag is not None:
        block_pattern = (
            rf"^\s*{re.escape(start_tag)}\s*\n(.*?)\n\s*{re.escape(end_tag)}"
        )
        block_match = re.search(block_pattern, code, re.DOTALL | re.MULTILINE)
        if block_match:
            code = block_match.group(1).strip()

    if language is not None:
        # Extract code from markdown code block ```python ... ```
        match = re.search(rf"```(?:{language})?\s*\n(.*?)```", code, re.DOTALL)
        if match:
            code = match.group(1)

    spec = importlib.util.spec_from_loader(module_name, loader=None)
    module = importlib.util.module_from_spec(spec)
    exec(code, module.__dict__)

    from smashgym.policy.bot import MeleeAgentV2

    candidates: dict[int, type] = {}
    for _, obj in inspect.getmembers(module, inspect.isclass):
        if obj.__module__ != module.__name__:
            continue
        if issubclass(obj, (MeleeAgent, MeleeAgentV2)):
            candidates[id(obj)] = obj
    if len(candidates) != 1:
        raise ValueError(
            "Candidate source must define exactly one MeleeAgent or "
            f"MeleeAgentV2 subclass, found {len(candidates)}"
        )
    return next(iter(candidates.values()))


def stick_label(x: float, y: float) -> str:
    """Name a stick position the way the discrete helpers do, for stat parity."""
    dirs = []
    if x < 0.5 - DEFLECTION:
        dirs.append("LEFT")
    elif x > 0.5 + DEFLECTION:
        dirs.append("RIGHT")
    if y > 0.5 + DEFLECTION:
        dirs.append("UP")
    elif y < 0.5 - DEFLECTION:
        dirs.append("DOWN")
    return "+".join(dirs) if dirs else "NEUTRAL"


def convert_direction_to_x_y(
    x_direction: DIRECTION, y_direction: DIRECTION
) -> tuple[float, float]:
    if x_direction == DIRECTION.LEFT:
        x = 0
    elif x_direction == DIRECTION.RIGHT:
        x = 1
    else:
        x = 0.5
    if y_direction == DIRECTION.DOWN:
        y = 0
    elif y_direction == DIRECTION.UP:
        y = 1
    else:
        y = 0.5
    return x, y


def convert_button_to_melee_button(button: Button) -> melee.Button:
    if button == Button.A:
        return melee.Button.BUTTON_A
    elif button == Button.B:
        return melee.Button.BUTTON_B
    elif button == Button.X:
        return melee.Button.BUTTON_X
    elif button == Button.Y:
        return melee.Button.BUTTON_Y
    elif button == Button.Z:
        return melee.Button.BUTTON_Z
    elif button == Button.L:
        return melee.Button.BUTTON_L
    else:
        return melee.Button.BUTTON_R


class Controller:
    def __init__(self, controller: melee.Controller):
        self.controller = controller
        self.last_input: str | None = None  # Track last input for stats
        self.last_attack: str | None = (
            None  # Track last attack input (for damage attribution)
        )

    def press_button(self, button: Button):
        """
        Simple press the button without a direction.
        Args:
            button: The button to press. Can be A, B, X, Y, Z, L, or R.
        Returns:
            None: The button is pressed.
        """
        self.press_with_direction(DIRECTION.NEUTRAL, DIRECTION.NEUTRAL, button)

    def press_with_direction(
        self, x_direction: DIRECTION, y_direction: DIRECTION, button: Button
    ):
        """Press a button with a direction.
        Args:
            x_direction: The direction to press on the x-axis. Can be LEFT, RIGHT, or NEUTRAL.
            y_direction: The direction to press on the y-axis. Can be DOWN, UP, or NEUTRAL.
            button: The button to press. Can be A, B, X, Y, Z, L, or R.
        Returns:
            None: The button is pressed with the given direction.
        """
        # Build input string for tracking
        dirs = []
        if x_direction == DIRECTION.LEFT:
            dirs.append("LEFT")
        elif x_direction == DIRECTION.RIGHT:
            dirs.append("RIGHT")
        if y_direction == DIRECTION.UP:
            dirs.append("UP")
        elif y_direction == DIRECTION.DOWN:
            dirs.append("DOWN")
        dir_str = "+".join(dirs) if dirs else "NEUTRAL"
        self.last_input = f"{dir_str}+{button.name}"
        self.last_attack = self.last_input  # Button press = attack

        x, y = convert_direction_to_x_y(x_direction, y_direction)
        melee_button = convert_button_to_melee_button(button)
        self.controller.simple_press(x, y, melee_button)

    def tilt_main_stick(self, x_direction: DIRECTION, y_direction: DIRECTION):
        """Tilt the main stick with a direction.
        Args:
            x_direction: The direction to tilt on the x-axis. Can be LEFT, RIGHT, or NEUTRAL.
            y_direction: The direction to tilt on the y-axis. Can be DOWN, UP, or NEUTRAL.
        Returns:
            None: The main stick is tilted with the given direction.
        """
        # Build input string for tracking
        dirs = []
        if x_direction == DIRECTION.LEFT:
            dirs.append("LEFT")
        elif x_direction == DIRECTION.RIGHT:
            dirs.append("RIGHT")
        if y_direction == DIRECTION.UP:
            dirs.append("UP")
        elif y_direction == DIRECTION.DOWN:
            dirs.append("DOWN")
        self.last_input = "+".join(dirs) if dirs else "NEUTRAL"

        x, y = convert_direction_to_x_y(x_direction, y_direction)
        self.controller.tilt_analog(MAIN_STICK, x, y)

    def tilt_c_stick(self, x_direction: DIRECTION, y_direction: DIRECTION):
        """Tilt the c-stick with a direction.
        Args:
            x_direction: The direction to tilt on the x-axis. Can be LEFT, RIGHT, or NEUTRAL.
            y_direction: The direction to tilt on the y-axis. Can be DOWN, UP, or NEUTRAL.
        Returns:
            None: The c-stick is tilted with the given direction.
        """
        # Build input string for tracking
        dirs = []
        if x_direction == DIRECTION.LEFT:
            dirs.append("LEFT")
        elif x_direction == DIRECTION.RIGHT:
            dirs.append("RIGHT")
        if y_direction == DIRECTION.UP:
            dirs.append("UP")
        elif y_direction == DIRECTION.DOWN:
            dirs.append("DOWN")
        dir_str = "+".join(dirs) if dirs else "NEUTRAL"
        self.last_input = f"C-{dir_str}"
        self.last_attack = self.last_input  # C-stick = smash attack

        x, y = convert_direction_to_x_y(x_direction, y_direction)
        self.controller.tilt_analog(C_STICK, x, y)

    def shield(self):
        self.controller.press_button(melee.Button.BUTTON_L)

    def apply(self, action) -> None:
        """Drive the controller from a raw MeleeAction.

        The input stays held until the next call, which is what makes
        `hold_frames` work: the emulator keeps reading it as the episode advances.
        """
        self.controller.tilt_analog(MAIN_STICK, action.main_x, action.main_y)
        self.controller.tilt_analog(C_STICK, action.c_x, action.c_y)
        self.controller.press_shoulder(BUTTONS["L"], action.shoulder)

        held = set(action.buttons)
        for name, button in BUTTONS.items():
            if name in held:
                self.controller.press_button(button)
            else:
                self.controller.release_button(button)

        main = stick_label(action.main_x, action.main_y)
        c_stick = stick_label(action.c_x, action.c_y)
        attack = next((b for b in ATTACK_BUTTONS if b in held), None)
        if c_stick != "NEUTRAL":
            self.last_input = self.last_attack = f"C-{c_stick}"
        elif attack:
            self.last_input = self.last_attack = f"{main}+{attack}"
        else:
            self.last_input = main

    def flush(self):
        self.controller.flush()


class MeleeAgent:
    @property
    def character(self) -> str:
        raise NotImplementedError("Character must be set on the agent!")

    def act(
        self,
        player_state: PlayerState,
        opponent_state: PlayerState,
        controller: Controller,
    ):
        """
        Implement this method to act in the game. Default implementation is a random agent.
        Args:
            player_state (PlayerState): The current state of the player.
            opponent_state (PlayerState): The current state of the opponent.
        Returns:
            None: The agent has acted.
        """
        import random

        button_choice = random.choice(
            [Button.A, Button.B, Button.X, Button.Y, Button.L, Button.R]
        )
        x_direction_choice = random.choice(
            [DIRECTION.LEFT, DIRECTION.RIGHT, DIRECTION.NEUTRAL]
        )
        y_direction_choice = random.choice(
            [DIRECTION.DOWN, DIRECTION.UP, DIRECTION.NEUTRAL]
        )
        controller.press_with_direction(
            x_direction_choice, y_direction_choice, button_choice
        )


class NullController(Controller):
    """Controller used to validate agent code without launching Dolphin."""

    def __init__(self):
        self.calls: list[str] = []
        self.last_input: str | None = None
        self.last_attack: str | None = None

    def press_button(self, button: Button):
        self.calls.append(f"press_button({button.name})")

    def press_with_direction(
        self, x_direction: DIRECTION, y_direction: DIRECTION, button: Button
    ):
        self.calls.append(f"press({x_direction.name},{y_direction.name},{button.name})")

    def tilt_main_stick(self, x_direction: DIRECTION, y_direction: DIRECTION):
        self.calls.append(f"main({x_direction.name},{y_direction.name})")

    def tilt_c_stick(self, x_direction: DIRECTION, y_direction: DIRECTION):
        self.calls.append(f"c({x_direction.name},{y_direction.name})")

    def shield(self):
        self.calls.append("shield()")

    def apply(self, action):
        self.calls.append(
            "apply("
            f"{action.main_x:.2f},{action.main_y:.2f},"
            f"{action.c_x:.2f},{action.c_y:.2f},"
            f"{','.join(action.buttons)}"
            ")"
        )

    def flush(self):
        pass


def sample_state(frame: int) -> PlayerState:
    """Build a varied synthetic state for agent validation."""
    actions = [
        melee.enums.Action.STANDING,
        melee.enums.Action.RUNNING,
        melee.enums.Action.FALLING,
        melee.enums.Action.SHIELD,
        melee.enums.Action.EDGE_HANGING,
    ]
    x = 60.0 * math.sin(frame * 0.7)
    y = max(-40.0, 30.0 * math.cos(frame * 0.4))
    airborne = y > 1.0
    return PlayerState(
        position=(x, y),
        percent=float((frame * 13) % 180),
        shield_strength=60.0 if frame % 5 else 20.0,
        is_powershield=False,
        face_direction=FACE_DIRECTION.RIGHT if x < 0 else FACE_DIRECTION.LEFT,
        stock=4 - (frame // 32) % 4,
        action=actions[frame % len(actions)],
        action_frame=frame % 30,
        invulnerable=frame % 17 == 0,
        invulnerability_left=0,
        hitlag_left=0,
        hitstun_frames_left=max(0, (frame % 23) - 20),
        jumps_left=0 if airborne and frame % 3 == 0 else 2,
        on_ground=not airborne,
        speed_air_x_self=0.4 if airborne else 0.0,
        speed_y_self=-1.2 if airborne else 0.0,
        speed_x_attack=0.0,
        speed_y_attack=0.0,
        speed_ground_x_self=0.0 if airborne else 1.1,
        off_stage=abs(x) > 55.0,
        ecb_right=(2.0, 0.0),
        ecb_left=(-2.0, 0.0),
        ecb_top=(0.0, 8.0),
        ecb_bottom=(0.0, 0.0),
    )


def validate_agent(code: str, name: str = "candidate", frames: int = 64) -> str | None:
    """Return why agent source cannot play, or None when it passes a smoke test."""
    try:
        tree = ast.parse(code, "<candidate>", "exec")
    except SyntaxError as error:
        return f"load failed: SyntaxError: {error}"
    from smashgym.policy.validation import semantic_source_errors

    semantic_errors = semantic_source_errors(tree)
    if semantic_errors:
        return f"semantic API validation failed: {'; '.join(semantic_errors)}"
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "controller"
            and node.func.attr not in AGENT_CONTROLLER_METHODS
        ):
            return (
                f"unsupported controller method: controller.{node.func.attr}(); "
                f"use one of {sorted(AGENT_CONTROLLER_METHODS)}"
            )

    try:
        agent = load_agent_module(code, name)()
    except Exception as error:
        return f"load failed: {type(error).__name__}: {error}"

    try:
        character = agent.character
    except Exception as error:
        return f"character property failed: {type(error).__name__}: {error}"
    if not isinstance(character, str):
        return f"character must be a str, got {type(character).__name__}"
    selectable = {
        item.name
        for item in melee.Character
        if item.name not in NON_PLAYABLE_CHARACTERS
    }
    if character not in selectable:
        return f"character must be selectable, got {character!r}"

    from smashgym.policy.bot import MeleeAgentV2, SemanticAgentRuntime

    controller = NullController()
    semantic = isinstance(agent, MeleeAgentV2)
    runtime = (
        SemanticAgentRuntime(
            agent,
            player=1,
            opponent_character=character,
            stage="FINAL_DESTINATION",
            frame_data=melee.FrameData(),
            melee_module=melee,
        )
        if semantic
        else None
    )
    for frame in range(frames):
        player = sample_state(frame)
        opponent = sample_state(frame + 500)
        scenario = frame % 8
        if scenario == 0:
            player = player.model_copy(
                update={"position": (0.0, 0.0), "on_ground": True, "off_stage": False}
            )
            opponent = opponent.model_copy(update={"position": (8.0, 0.0)})
        elif scenario == 1:
            player = player.model_copy(update={"position": (0.0, 0.0)})
            opponent = opponent.model_copy(update={"position": (35.0, 0.0)})
        elif scenario == 2:
            player = player.model_copy(update={"position": (0.0, 0.0)})
            opponent = opponent.model_copy(update={"position": (-100.0, 0.0)})
        elif scenario == 3:
            player = player.model_copy(
                update={
                    "position": (-70.0, -20.0),
                    "off_stage": True,
                    "on_ground": False,
                    "jumps_left": 1,
                }
            )
        elif scenario == 4:
            player = player.model_copy(
                update={
                    "position": (70.0, -45.0),
                    "off_stage": True,
                    "on_ground": False,
                    "jumps_left": 0,
                }
            )
        elif scenario == 5:
            player = player.model_copy(
                update={"position": (0.0, 20.0), "on_ground": False}
            )
            opponent = opponent.model_copy(update={"position": (15.0, 0.0)})
        elif scenario == 6:
            player = player.model_copy(update={"hitstun_frames_left": 8})
        else:
            opponent = opponent.model_copy(update={"hitstun_frames_left": 8})
        try:
            if runtime is not None:
                runtime.step(frame, player, opponent, controller)
            else:
                agent.act(player, opponent, controller)
        except Exception as error:
            method = "decide()" if semantic else "act()"
            return f"{method} raised on frame {frame}: {type(error).__name__}: {error}"

    if not controller.calls:
        method = "decide()" if semantic else "act()"
        return f"{method} never produced an action"
    return None
