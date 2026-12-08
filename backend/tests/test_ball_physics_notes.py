"""The user's ball-physics notes, 2026-11-05 (tracker: Shoot): a ball in the
air slows with the air (ball_flight.AIR_DRAG), and a first-time strike knows
where the ball came from (control.strike_weight, strike_speed)."""
import math

import numpy as np

from app.engine import ball_flight as bf
from app.engine.constants import SHOT_SPEED, STRIKE_REBOUND
from app.engine.decisions import control
from app.engine.factory import build_test_state


def test_the_flight_and_its_closed_form_agree():
    assert bf.AIR_DRAG and bf.AIR_DRAG_PER_M > 0.0
    vh = 0.8
    pos, vel, h, vz = np.zeros(2), np.array([vh, 0.0]), 0.0, 0.6
    for n in range(1, 40):
        pos, vel, h, vz = bf.step(pos, vel, h, vz, 0.0)
        if h <= 0.0:
            break
        assert math.isclose(pos[0], bf.air_dist(vh, n), rel_tol=1e-9)
        assert math.isclose(vel[0], bf.air_pace(vh, n), rel_tol=1e-9)
        assert math.isclose(bf.air_ticks(vh, pos[0]), n, rel_tol=1e-9)


def test_a_lofted_ball_lands_where_it_was_aimed_and_slower():
    for dist in (15.0, 30.0, 45.0):
        vh, vz, T = bf.loft_launch(dist, 30.0)
        pos, vel, h, v = np.zeros(2), np.array([vh, 0.0]), 0.0, vz
        while True:
            last = vel.copy()
            pos, vel, h, v = bf.step(pos, vel, h, v, 0.0)
            if h <= 0.0:
                break
        assert abs(pos[0] - dist) < 0.5
        assert last[0] < vh * 0.85     # it lost pace on the way


def test_where_the_ball_comes_from_sets_the_error():
    kick = np.array([1.0, 0.0])
    head_on = control.strike_weight(np.array([1.0, 0.0]), kick, False)
    across = control.strike_weight(np.array([0.0, 1.0]), kick, False)
    behind = control.strike_weight(np.array([-1.0, 0.0]), kick, False)
    behind_air = control.strike_weight(np.array([-1.0, 0.0]), kick, True)
    assert head_on < across < behind < behind_air


def _first_timer(incoming):
    state = build_test_state()
    p = next(x for x in state.home_team.players if x.position != "GK")
    p.velocity = np.zeros(2)
    p.first_touch_speed = float(np.hypot(*incoming))
    p.first_touch_velocity = np.asarray(incoming, float)
    p.first_touch_height = 0.0
    return p


def test_a_ball_coming_at_him_leaves_faster_one_going_away_slower():
    kick = np.array([1.0, 0.0])
    at_him = _first_timer([-0.6, 0.0])         # comes from where he shoots
    assert math.isclose(control.strike_speed(at_him, kick, SHOT_SPEED), SHOT_SPEED + STRIKE_REBOUND * 0.6)
    across = _first_timer([0.0, 0.6])
    assert math.isclose(control.strike_speed(across, kick, SHOT_SPEED), SHOT_SPEED)
    away = _first_timer([0.6, 0.0])            # overtaking him the way he shoots
    assert control.strike_speed(away, kick, SHOT_SPEED) < SHOT_SPEED
    assert control.strike_error_factor(at_him, kick) < control.strike_error_factor(across, kick) \
        < control.strike_error_factor(away, kick)


def test_nothing_pending_changes_nothing():
    state = build_test_state()
    p = next(x for x in state.home_team.players if x.position != "GK")
    assert control.strike_error_factor(p, np.array([1.0, 0.0])) == 1.0
    assert control.strike_speed(p, np.array([1.0, 0.0]), SHOT_SPEED) == SHOT_SPEED


def test_a_ball_almost_square_to_the_goal_line_does_not_break_the_keeper():
    # The browser crashed here: 0.001 m/tick toward the line, 0.9 across,
    # put the line kilometres along its path and math.expm1 overflowed.
    from app.engine.decisions.off_ball import _crossing_height, _predict_goal_crossing_y

    state = build_test_state()
    ball = state.ball
    ball.owner_id = None
    ball.pos = np.array([60.0, 30.0])
    ball.velocity = np.array([-0.001, 0.9])
    ball.height, ball.vz = 1.5, 0.2
    assert _crossing_height(ball, 0.0) == -math.inf
    _predict_goal_crossing_y(ball, 0.0)
    assert bf.air_ticks(0.9, 1e6) == math.inf
