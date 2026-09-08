from smashgym.env.agent import MeleeAgent
from smashgym.env.models import Button, DIRECTION


class SeedAgent(MeleeAgent):
    @property
    def character(self) -> str:
        return "FOX"

    def act(self, player_state, opponent_state, controller):
        toward = (
            DIRECTION.RIGHT
            if opponent_state.position[0] > player_state.position[0]
            else DIRECTION.LEFT
        )
        distance = abs(opponent_state.position[0] - player_state.position[0])
        if distance < 20:
            controller.press_with_direction(toward, DIRECTION.NEUTRAL, Button.A)
        else:
            controller.tilt_main_stick(toward, DIRECTION.NEUTRAL)
