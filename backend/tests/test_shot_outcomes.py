"""Shots counted by what happened to them (engine.shot_stats). The user,
2026-11-07: "the match statistics are not always accurate, especially shots
and shots on target"."""
import numpy as np

from app.engine import shot_stats
from app.engine.factory import build_test_state
from app.engine.game_loop import tick


def _shot(heading_in=True):
    """A home striker's shot from 10 m out, in or wide of the far post."""
    state = build_test_state(seed=3)
    shooter = next(p for p in state.home_team.players if p.position == "CF")
    keeper = next(p for p in state.away_team.players if p.position == "GK")
    defender = next(p for p in state.away_team.players if p.position == "CD")
    for p in state.all_players():
        p.has_ball = False
    ball = state.ball
    ball.owner_id = None
    ball.pos = np.array([95.0, 34.0])
    ball.velocity = np.array([1.0, 0.0 if heading_in else 0.5])
    ball.height, ball.vz, ball.curl = 0.0, 0.0, 0.0
    ball.last_toucher_team_id = shooter.team_id
    shot_stats.start(state, shooter)
    return state, shooter, keeper, defender


def _home(state):
    return state.stats.home


def test_a_goal_is_on_target():
    state, *_ = _shot()
    state.home_score += 1
    shot_stats.resolve(state)
    assert (_home(state).shots, _home(state).shots_on_target) == (1, 1)


def test_a_keeper_stopping_a_ball_going_in_is_a_save():
    state, _, keeper, _ = _shot(heading_in=True)
    shot_stats.keeper_stopped(state, keeper)
    assert _home(state).shots_on_target == 1 and state.stats.away.saves == 1


def test_a_keeper_claiming_a_ball_going_wide_is_no_save():
    state, _, keeper, _ = _shot(heading_in=False)
    shot_stats.keeper_stopped(state, keeper)
    assert _home(state).shots_on_target == 0 and state.stats.away.saves == 0
    assert _home(state).shots_off_target == 1


def test_a_defender_taking_it_is_a_block_even_if_it_was_going_in():
    state, _, _, defender = _shot(heading_in=True)
    state.ball.owner_id = defender.player_id
    shot_stats.resolve(state)
    assert _home(state).shots_blocked == 1 and _home(state).shots_on_target == 0


def test_a_deflection_that_goes_out_is_a_block_and_one_that_goes_in_a_goal():
    state, *_ = _shot()
    state.ball.last_toucher_team_id = state.away_team.team_id
    shot_stats.resolve(state)
    assert state.shot_watch is not None          # deflected, still live
    state.restart_pause = 30
    shot_stats.resolve(state)
    assert _home(state).shots_blocked == 1

    state, *_ = _shot()
    state.ball.last_toucher_team_id = state.away_team.team_id
    shot_stats.resolve(state)
    state.home_score += 1
    shot_stats.resolve(state)
    assert _home(state).shots_on_target == 1 and _home(state).shots_blocked == 0


def test_a_match_adds_up():
    state = build_test_state(seed=5)
    for _ in range(9000):
        tick(state)
    shot_stats.finish(state)
    for side, other in ((state.stats.home, state.stats.away), (state.stats.away, state.stats.home)):
        assert side.shots == side.shots_on_target + side.shots_blocked + side.shots_off_target
        assert side.shots_on_target <= side.goals + other.saves
        assert side.possession_own_half_ticks + side.possession_opp_half_ticks == side.possession_ticks
        assert side.possession_final_third_ticks <= side.possession_opp_half_ticks
