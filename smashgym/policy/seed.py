from smashgym.policy import MeleeAgentV2


class SeedAgent(MeleeAgentV2):
    """Compact Fox policy expressed entirely through semantic primitives."""

    POINT_BLANK_GAP = 13.0
    APPROACH_GAP = 34.0
    CHASE_GAP = 58.0
    PIVOT_RADIUS = 12.0
    SHIELD_FRAMES = 6

    @property
    def character(self) -> str:
        return "FOX"

    def _survival(self, frame, moves):
        if frame.me.in_hitstun:
            return moves.directional_influence("center")
        if frame.me.on_ledge:
            return moves.ledge_getup("normal")
        if frame.me.recovering:
            return moves.recover(target="ledge")
        if not frame.me.on_ground or not frame.me.actionable:
            return moves.wait()
        return None

    def _defense(self, frame, moves):
        if frame.opponent.invulnerable:
            return moves.dash("away")
        return None

    def _finisher(self, frame, moves):
        up_smash = moves.up_smash()
        up_smash_check = frame.affordance(up_smash)
        if (
            up_smash_check.legal_now
            and up_smash_check.target_in_predicted_range
            and up_smash_check.target_vulnerable_on_active_frame
            and not up_smash_check.edge_risk
        ):
            return up_smash

        side_smash = moves.side_smash("toward")
        side_smash_check = frame.affordance(side_smash)
        if (
            frame.opponent.off_stage
            and side_smash_check.legal_now
            and side_smash_check.target_in_predicted_range
            and not side_smash_check.edge_risk
        ):
            return side_smash
        return None

    def _neutral(self, frame, moves):
        if frame.relative.spacing_band == "point_blank":
            if frame.frame % 48 < 8:
                return moves.shield(duration=self.SHIELD_FRAMES)
            return moves.jab()
        if (
            frame.relative.horizontal_gap < self.APPROACH_GAP
            and frame.stage.safe_to_dash("toward")
        ):
            return moves.short_hop_aerial("neutral", drift="toward")
        if frame.relative.horizontal_gap > self.CHASE_GAP and frame.stage.safe_to_dash(
            "toward"
        ):
            return moves.dash("toward")
        return moves.dash_dance(
            pivot=frame.opponent.position[0],
            radius=self.PIVOT_RADIUS,
        )

    def decide(self, frame, moves):
        for tactic in (self._survival, self._defense, self._finisher):
            request = tactic(frame, moves)
            if request is not None:
                return request
        return self._neutral(frame, moves)
