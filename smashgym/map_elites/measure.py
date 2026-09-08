"""How an evaluated match becomes a MAP-Elites cell and a fitness number."""

from smashgym.env.models import MatchResult

BINS = 5
AGGRESSION = ("passive", "cautious", "balanced", "aggressive", "berserk")
AIRTIME = ("grounded", "low-air", "mixed", "aerial", "floaty")


def bin_unit(value: float, bins: int = BINS) -> int:
    """Put a value in [0, 1] into `bins` equal-width buckets."""
    return max(0, min(bins - 1, int(value * bins)))


def descriptor(result: MatchResult, bins: int = BINS) -> tuple[int, int]:
    """Playstyle cell: (aggression, airtime).

    Aggression is damage share. Airtime is the fraction of frames spent airborne.
    Both already live on `PlayerStats`.
    """
    dealt = result.p1.damage_dealt
    taken = result.p1.damage_taken
    aggression = dealt / (dealt + taken + 1.0)
    air = result.p1.airborne_pct / 100.0
    return bin_unit(aggression, bins), bin_unit(air, bins)


def fitness(result: MatchResult) -> float:
    """Stocks traded, plus chip damage, plus a win bonus.

    A crashed or illegal agent is worse than any finished match.
    """
    if result.error:
        return -100.0
    win = {1: 1.0, 2: -1.0}.get(result.winner, 0.0)
    return (
        win
        + result.p1.kills
        - result.p1.deaths
        + result.p1.damage_dealt / 100.0
        - result.p1.damage_taken / 100.0
    )


def describe_cell(cell: tuple[int, int]) -> str:
    aggression, air = cell
    return f"{AGGRESSION[aggression]}/{AIRTIME[air]}"
