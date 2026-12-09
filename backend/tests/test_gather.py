"""Taking the ball: it is gathered to his feet, and turning with it he keeps moving."""
import numpy as np
import pytest

import app.engine.game_loop as gl
from app.engine import kinematics as k
from app.engine import physics
from app.engine.constants import BALL_GATHER_PER_TICK
from app.engine.decisions.on_ball import OnBallAction
from app.engine.factory import build_test_state

pytestmark = pytest.mark.skipif(not (k.GATHER and k.FACING), reason="needs FB_INERTIA=1 with gather and facing on")


def _alone():
    state = build_test_state(seed=1)
    p = next(q for q in state.home_team.players if q.position == "CM")
    for q in state.all_players():
        q.has_ball = False
        if q is not p:
            q.pos = np.array([5.0 + q.player_id * 4.0, 2.0])
    p.pos, p.velocity = np.array([50.0, 34.0]), np.zeros(2)
    return state, p


def test_the_ball_comes_to_his_feet_a_step_at_a_time():
    feet = np.array([50.0, 34.0])
    ball = gl._at_his_feet(np.array([51.0, 34.0]), feet)
    assert np.hypot(*(ball - feet)) == pytest.approx(1.0 - BALL_GATHER_PER_TICK)
    assert gl._at_his_feet(np.array([50.2, 34.0]), feet) == pytest.approx(feet)


def test_a_pass_he_takes_stops_where_his_foot_met_it():
    state, p = _alone()
    ball = state.ball
    ball.owner_id, ball.state, ball.height, ball.vz = None, "in_pass", 0.0, 0.0
    state.ball_prev_pos = np.array([49.0, 34.8])
    ball.pos, ball.velocity = np.array([49.6, 34.8]), np.array([0.6, 0.0])
    ball.last_toucher_team_id = p.team_id
    physics.resolve_possession(state)
    assert ball.owner_id == p.player_id
    # The nearest point of its path to him, (49.6, 34.8): not at his feet.
    assert ball.pos == pytest.approx(np.array([49.6, 34.8]))


def test_turning_with_the_ball_he_keeps_moving():
    state, p = _alone()
    p.has_ball = True
    state.ball.owner_id = p.player_id
    p.velocity, p.facing = np.array([0.2, 0.0]), np.array([1.0, 0.0])
    before = p.pos.copy()
    gl._apply_inertial_movement(p, OnBallAction("hold", np.zeros(2), None, None, face=np.array([-1.0, 0.0])), state)
    assert p.pos[0] > before[0] + 0.1          # still going
    assert np.hypot(*p.velocity) < 0.2         # but easing off


def test_trapping_it_he_does_not_stop_dead():
    state, p = _alone()
    p.has_ball = True
    p.velocity = np.array([0.2, 0.0])
    before = p.pos.copy()
    gl._apply_inertial_movement(p, OnBallAction("control", np.zeros(2), None, None), state)
    assert p.pos[0] > before[0]
