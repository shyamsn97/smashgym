"""MatchTracker turns a stream of frames into stats and events.

These pin down the attribution rules that are easy to break silently: who gets
credit for damage, whether a lost stock is a kill or a self-destruct, and when a
combo starts and ends.
"""

import pytest
from types import SimpleNamespace

pytest.importorskip("melee", reason="PlayerState needs libmelee")

from helpers import make_state as state  # noqa: E402

from smashgym.env.models import EventType, MatchResult  # noqa: E402
from smashgym.env.engine import Episode, SD_THRESHOLD_FRAMES, MatchTracker  # noqa: E402

NAMES = {1: "Alice", 2: "Bob"}


def tracker(stocks=None) -> MatchTracker:
    return MatchTracker(NAMES, starting_stocks=4, stocks=stocks)


def kinds(t: MatchTracker) -> list[EventType]:
    return [e.type for e in t.events.events]


def test_non_finite_readings_are_zeroed():
    """Melee leaves the collision box uninitialised on early frames, so it reads
    back as NaN. Pydantic writes NaN to JSON as null, which will not parse back,
    and a NaN reaching a policy poisons it."""
    import json
    import math

    from smashgym.env.models import PlayerState

    reading = state(
        ecb_top=(float("nan"), 1.0),
        percent=float("inf"),
        speed_y_self=float("-inf"),
    )
    assert reading.ecb_top == (0.0, 1.0)
    assert reading.percent == 0.0
    assert reading.speed_y_self == 0.0

    raw = reading.model_dump_json()
    assert "null" not in raw and "NaN" not in raw
    assert not any(math.isnan(v) for v in PlayerState(**json.loads(raw)).ecb_top)


def test_non_finite_readings_are_zeroed_for_numpy_scalars():
    """libmelee reads the collision box out of emulator memory and returns numpy
    scalars, which are not float instances. The obvious isinstance check waved
    those through and every observation went out with a null in it."""
    numpy = pytest.importorskip("numpy")

    reading = state(ecb_top=(numpy.float32("nan"), numpy.float32(1.0)))

    assert reading.ecb_top == (0.0, 1.0)
    assert "null" not in reading.model_dump_json()


def test_damage_is_credited_to_the_player_who_dealt_it():
    t = tracker()
    t.observe({1: state(), 2: state()})
    delta = t.observe({1: state(), 2: state(percent=12.0)}, {1: "RIGHT+A"})

    assert delta.damage_taken[2] == 12.0
    assert delta.dealt(1) == 12.0
    assert delta.taken(1) == 0.0

    result = t.fill(MatchResult(), {1: state(), 2: state(percent=12.0)}, {}, {})
    assert result.p1.damage_dealt == 12.0
    assert result.p1.damage_taken == 0.0
    assert result.p2.damage_taken == 12.0
    assert [i.input for i in result.p1.top_inputs] == ["RIGHT+A"]
    assert result.p1.top_inputs[0].damage == 12.0
    assert result.p1.top_inputs[0].hits == 1


def test_damage_event_records_both_positions():
    t = tracker()
    t.observe({1: state(x=-10.0), 2: state(x=10.0)})
    t.observe({1: state(x=-10.0), 2: state(x=10.0, percent=5.0)})

    damage = [e for e in t.events.events if e.type is EventType.DAMAGE]
    assert len(damage) == 1
    assert damage[0].player == 1 and damage[0].target == 2
    assert damage[0].position == (-10.0, 0.0)
    assert damage[0].target_position == (10.0, 0.0)


def test_offstage_damage_is_an_edgeguard():
    t = tracker()
    t.observe({1: state(), 2: state(off_stage=True)})
    t.observe({1: state(), 2: state(percent=8.0, off_stage=True)})
    assert EventType.EDGEGUARD in kinds(t)


def test_recent_hit_makes_a_lost_stock_a_kill():
    t = tracker()
    t.observe({1: state(), 2: state()})
    t.observe({1: state(), 2: state(percent=90.0)})  # p1 connects
    t.observe({1: state(), 2: state(stock=3)})  # p2 dies right after

    assert EventType.KILL in kinds(t)
    assert EventType.SELF_DESTRUCT not in kinds(t)

    result = t.fill(MatchResult(), {1: state(), 2: state(stock=3)}, {}, {})
    assert result.p1.kills == 1
    assert result.p2.deaths == 1


def test_a_stale_hit_makes_it_a_self_destruct():
    t = tracker()
    t.observe({1: state(), 2: state()})
    t.observe({1: state(), 2: state(percent=90.0)})
    for _ in range(SD_THRESHOLD_FRAMES + 1):
        t.observe({1: state(), 2: state(percent=90.0)})
    t.observe({1: state(), 2: state(percent=90.0, stock=3)})

    assert EventType.SELF_DESTRUCT in kinds(t)
    assert EventType.KILL not in kinds(t)
    assert t.fill(MatchResult(), None, {}, {}).p1.kills == 0


def test_dying_untouched_is_a_self_destruct():
    t = tracker()
    t.observe({1: state(), 2: state()})
    t.observe({1: state(), 2: state(stock=3)})
    assert EventType.SELF_DESTRUCT in kinds(t)


def test_episode_observes_the_terminal_stock_loss_frame():
    class TerminalRunner:
        cpu_level = 9
        starting_stocks = 1
        stocks = 1

        def reset(self, *args, **kwargs):
            del args, kwargs
            states = {1: state(stock=1), 2: state(stock=1)}
            controllers = {
                1: SimpleNamespace(last_attack=None),
                2: SimpleNamespace(last_attack=None),
            }
            return states, controllers

        def step(self):
            return {1: state(stock=1), 2: state(stock=0)}, True, 1

        def determine_winner(self, first, second):
            del first, second
            return 1

    episode = Episode(TerminalRunner())
    episode.start("FOX", "FOX", NAMES)
    terminal = episode.advance()

    assert terminal.done is True
    assert terminal.delta.stocks_lost[2] == 1
    assert EventType.SELF_DESTRUCT in kinds(episode.tracker)


def test_a_new_stock_does_not_count_as_healing_or_damage():
    """Percent resets to 0 on death; the next hit must not be measured from 90."""
    t = tracker()
    t.observe({1: state(), 2: state()})
    t.observe({1: state(), 2: state(percent=90.0)})
    t.observe({1: state(), 2: state(percent=0.0, stock=3)})
    delta = t.observe({1: state(), 2: state(percent=7.0, stock=3)})

    assert delta.dealt(1) == 7.0
    assert t.fill(MatchResult(), None, {}, {}).p1.damage_dealt == 97.0


def test_consecutive_hits_form_one_combo():
    t = tracker()
    t.observe({1: state(), 2: state()})
    t.observe({1: state(), 2: state(percent=5.0, hitstun=10)})
    t.observe({1: state(), 2: state(percent=11.0, hitstun=10)})
    t.observe({1: state(), 2: state(percent=18.0, hitstun=10)})
    t.observe({1: state(), 2: state(percent=18.0, hitstun=0)})  # combo drops

    assert kinds(t).count(EventType.COMBO_START) == 1
    ends = [e for e in t.events.events if e.type is EventType.COMBO_END]
    assert len(ends) == 1
    assert ends[0].combo_count == 3
    assert ends[0].combo_damage == pytest.approx(18.0)


def test_a_single_hit_is_not_a_combo():
    t = tracker()
    t.observe({1: state(), 2: state()})
    t.observe({1: state(), 2: state(percent=5.0, hitstun=10)})
    t.observe({1: state(), 2: state(percent=5.0, hitstun=0)})

    assert EventType.COMBO_END not in kinds(t)


def test_a_kill_closes_the_open_combo():
    t = tracker()
    t.observe({1: state(), 2: state()})
    t.observe({1: state(), 2: state(percent=50.0, hitstun=10)})
    t.observe({1: state(), 2: state(percent=99.0, hitstun=10)})
    t.observe({1: state(), 2: state(stock=3, hitstun=10)})

    assert EventType.COMBO_END in kinds(t)
    assert EventType.KILL in kinds(t)


def test_both_players_are_tracked_independently():
    t = tracker()
    t.observe({1: state(), 2: state()})
    t.observe({1: state(percent=10.0), 2: state(percent=4.0)})

    result = t.fill(MatchResult(), None, {}, {})
    assert result.p1.damage_dealt == 4.0 and result.p1.damage_taken == 10.0
    assert result.p2.damage_dealt == 10.0 and result.p2.damage_taken == 4.0


def test_time_based_stats_are_percentages_of_frames():
    t = tracker()
    for _ in range(3):
        t.observe({1: state(on_ground=False), 2: state()})
    t.observe({1: state(), 2: state()})

    result = t.fill(MatchResult(), None, {}, {})
    assert t.frames == 4
    assert result.p1.airborne_pct == 75.0
    assert result.p2.airborne_pct == 0.0


def test_distance_is_symmetric_and_averaged():
    t = tracker()
    t.observe({1: state(x=0.0), 2: state(x=10.0)})
    t.observe({1: state(x=0.0), 2: state(x=20.0)})

    result = t.fill(MatchResult(), None, {}, {})
    assert result.p1.avg_distance_to_opponent == 15.0
    assert result.p2.avg_distance_to_opponent == 15.0


def test_stocks_remaining_follows_the_configured_limit():
    """The game always starts at 4; a 2-stock match reports out of 2."""
    t = tracker(stocks=2)
    t.observe({1: state(), 2: state()})
    result = t.fill(MatchResult(), {1: state(stock=3), 2: state(stock=4)}, {}, {})
    assert result.p1.stocks_remaining == 1
    assert result.p2.stocks_remaining == 2


def test_slow_frames_and_errors_are_reported():
    t = tracker()
    for _ in range(10):
        t.observe({1: state(), 2: state()})
    result = t.fill(MatchResult(), None, {1: 3, 2: 0}, {1: 0, 2: 2})

    assert result.p1.slow_frames == 3
    assert result.p1.slow_frame_pct == 30.0
    assert result.p2.act_errors == 2
