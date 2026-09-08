"""Starting bots and canned mutants for dry runs."""

SEED_AGENT = '''
from smashgym.env.agent import MeleeAgent
from smashgym.env.models import DIRECTION, Button


class AggressiveAgent(MeleeAgent):
    @property
    def character(self) -> str:
        return "FOX"

    def act(self, player_state, opponent_state, controller):
        toward = (
            DIRECTION.RIGHT
            if opponent_state.position[0] > player_state.position[0]
            else DIRECTION.LEFT
        )
        if abs(opponent_state.position[0] - player_state.position[0]) < 20:
            controller.press_with_direction(toward, DIRECTION.NEUTRAL, Button.A)
        else:
            controller.tilt_main_stick(toward, DIRECTION.NEUTRAL)
'''

CAMPER = '''
from smashgym.env.agent import MeleeAgent
from smashgym.env.models import DIRECTION, Button


class Camper(MeleeAgent):
    @property
    def character(self) -> str:
        return "FOX"

    def act(self, player_state, opponent_state, controller):
        distance = abs(opponent_state.position[0] - player_state.position[0])
        if distance < 18:
            controller.press_with_direction(
                DIRECTION.NEUTRAL, DIRECTION.NEUTRAL, Button.A
            )
        elif distance > 40:
            toward = (
                DIRECTION.RIGHT
                if opponent_state.position[0] > player_state.position[0]
                else DIRECTION.LEFT
            )
            controller.tilt_main_stick(toward, DIRECTION.NEUTRAL)
'''

JUMPER = '''
from smashgym.env.agent import MeleeAgent
from smashgym.env.models import DIRECTION, Button


class Jumper(MeleeAgent):
    @property
    def character(self) -> str:
        return "FOX"

    def act(self, player_state, opponent_state, controller):
        toward = (
            DIRECTION.RIGHT
            if opponent_state.position[0] > player_state.position[0]
            else DIRECTION.LEFT
        )
        if player_state.on_ground:
            controller.press_with_direction(toward, DIRECTION.UP, Button.X)
        elif abs(opponent_state.position[0] - player_state.position[0]) < 25:
            controller.press_with_direction(toward, DIRECTION.DOWN, Button.A)
        else:
            controller.tilt_main_stick(toward, DIRECTION.NEUTRAL)
'''

SPAMMER = '''
from smashgym.env.agent import MeleeAgent
from smashgym.env.models import DIRECTION, Button


class Spammer(MeleeAgent):
    @property
    def character(self) -> str:
        return "FOX"

    def act(self, player_state, opponent_state, controller):
        toward = (
            DIRECTION.RIGHT
            if opponent_state.position[0] > player_state.position[0]
            else DIRECTION.LEFT
        )
        controller.press_with_direction(toward, DIRECTION.NEUTRAL, Button.B)
'''

DRY_RUN_MUTANTS = (CAMPER, JUMPER, SPAMMER)
