import melee

from smashgym.models import DIRECTION, Button, PlayerState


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
    elif button == Button.L:
        return melee.Button.BUTTON_L
    else:
        return melee.Button.BUTTON_R


class Controller:
    def __init__(self, controller: melee.Controller):
        self.controller = controller

    def press_button(self, button: Button):
        """
        Simple press the button without a direction.
        Args:
            button: The button to press. Can be A, B, X, Y, L, or R.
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
            button: The button to press. Can be A, B, X, Y, L, or R.
        Returns:
            None: The button is pressed with the given direction.
        """
        x, y = convert_direction_to_x_y(x_direction, y_direction)
        button = convert_button_to_melee_button(button)
        self.controller.simple_press(x, y, button)

    def tilt_main_stick(self, x_direction: DIRECTION, y_direction: DIRECTION):
        """Tilt the main stick with a direction.
        Args:
            x_direction: The direction to tilt on the x-axis. Can be LEFT, RIGHT, or NEUTRAL.
            y_direction: The direction to tilt on the y-axis. Can be DOWN, UP, or NEUTRAL.
        Returns:
            None: The main stick is tilted with the given direction.
        """
        x, y = convert_direction_to_x_y(x_direction, y_direction)
        self.controller.tilt_analog(melee.Button.BUTTON_MAIN, x, y)

    def tilt_c_stick(self, x_direction: DIRECTION, y_direction: DIRECTION):
        """Tilt the c-stick with a direction.
        Args:
            x_direction: The direction to tilt on the x-axis. Can be LEFT, RIGHT, or NEUTRAL.
            y_direction: The direction to tilt on the y-axis. Can be DOWN, UP, or NEUTRAL.
        Returns:
            None: The c-stick is tilted with the given direction.
        """
        x, y = convert_direction_to_x_y(x_direction, y_direction)
        self.controller.tilt_analog(melee.Button.BUTTON_C_STICK, x, y)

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
