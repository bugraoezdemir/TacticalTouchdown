"""Fixes of 2026-11-13 (next30): throw-in defence, clearances never through
the own goal mouth, the keeper and balls nobody has."""
import numpy as np
import pytest

import app.engine.game_loop as gl
from app.engine import kinematics, physics, restart_runs
from app.engine.constants import GOAL_CENTER_Y, PITCH_WIDTH
from app.engine.decisions import off_ball, on_ball
from app.engine.factory import build_test_state


def _attacking_throw_in():
    """A throw-in for the home side 10 m from the goal they attack."""
    st = build_test_state(seed=4)
    team = st.home_team
    goal_x = 105.0 if team.direction == 1 else 0.0
    spot = np.array([goal_x - 10.0 * team.direction, 0.0])
    st.ball.last_toucher_team_id = st.away_team.team_id
    st.ball.pos = spot.copy()
    physics._throw_in(st, spot)
    return st, team


@pytest.mark.skipif(not restart_runs.RESTART_RUNS, reason="throw-ins taken on the run")
def test_the_defending_side_defends_a_throw_in():
    st, team = _attacking_throw_in()
    setup = st.restart_setup
    acts = gl._throw_in_defence(st, setup)
    defenders = [p for p in st.away_team.players]
    assert set(acts) == {p.player_id for p in defenders}
    for a in acts.values():
        assert np.hypot(*(a.target_pos - setup.spot)) >= restart_runs.THROW_DISTANCE_M - 1e-6
    # the thrower is put back where he was
    taker = st.get_player(setup.taker_id)
    assert not taker.has_ball and st.ball.owner_id is None


def test_a_clearance_never_goes_through_his_own_goal():
    st = build_test_state(seed=2)
    team = st.home_team
    own_goal_x = 0.0 if team.direction == 1 else 105.0
    d = next(p for p in team.players if p.position == "CD")
    d.pos = np.array([abs(own_goal_x - 9.0), GOAL_CENTER_Y + 1.0])
    d.facing = np.array([-float(team.direction), 0.0])       # facing his own goal
    for c in on_ball._clearing_headers(d, st, team, []):
        assert not on_ball._into_own_goal(d.pos, c.target, own_goal_x)
    assert on_ball._into_own_goal(d.pos, d.pos + d.facing * 25.0, own_goal_x)


@pytest.mark.skipif(not off_ball.GK_SWEEP, reason="FB_GK_SWEEP off")
def test_the_keeper_goes_for_a_ball_rolling_into_his_goal():
    st = build_test_state(seed=2)
    team = st.home_team
    own_goal_x = 0.0 if team.direction == 1 else 105.0
    gk = next(p for p in team.players if p.position == "GK")
    gk.pos = np.array([own_goal_x + 1.0 * team.direction, GOAL_CENTER_Y - 3.0])
    gk.velocity = np.zeros(2)
    for p in st.all_players():
        p.has_ball = False
    b = st.ball
    b.owner_id = None
    b.state = "in_pass"
    b.pos = np.array([own_goal_x + 14.0 * team.direction, GOAL_CENTER_Y + 2.0])
    b.velocity = np.array([-team.direction * 0.35, -0.03])  # ~10 m/s, into his goal
    b.last_toucher_team_id = team.team_id
    b.intended_receiver_id = None
    act = off_ball.off_ball_decision(gk, st, [])
    spot = off_ball._gk_spot(b.pos, own_goal_x, team)
    assert np.hypot(*(act.target_pos - spot)) > 0.5          # not his usual spot
    # a point on the ball's way in, ahead of the line
    assert abs(float(act.target_pos[1]) - GOAL_CENTER_Y) < 6.0
