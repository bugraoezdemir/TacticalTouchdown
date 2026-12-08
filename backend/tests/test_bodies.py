"""Bodies: players are discs that do not overlap, and a body in the way stops a reach."""
import numpy as np
import pytest

from app.engine import kinematics as k
from app.engine import physics
from app.engine.constants import BODY_RADIUS, BODY_REACH_HEIGHT
from app.engine.factory import build_test_state

pytestmark = pytest.mark.skipif(not k.BODIES, reason="bodies need FB_INERTIA=1 (and FB_BODIES not 0)")


def _two():
    state = build_test_state(seed=1)
    a = next(p for p in state.home_team.players if p.position != "GK")
    b = next(p for p in state.away_team.players if p.position != "GK")
    for p in state.all_players():
        if p is not a and p is not b:
            p.pos = np.array([5.0 + p.player_id * 4.0, 2.0])
    return state, a, b


def test_two_bodies_never_overlap():
    state, a, b = _two()
    a.pos, b.pos = np.array([50.0, 34.0]), np.array([50.2, 34.0])
    physics.resolve_bodies(state)
    assert np.hypot(*(a.pos - b.pos)) == pytest.approx(2.0 * BODY_RADIUS)
    assert (a.pos + b.pos) / 2.0 == pytest.approx(np.array([50.1, 34.0]))


def test_a_runner_shoves_a_standing_man_and_slows():
    state, a, b = _two()
    a.pos, a.velocity = np.array([50.0, 34.0]), np.array([0.25, 0.0])
    b.pos, b.velocity = np.array([50.5, 34.0]), np.zeros(2)
    physics.resolve_bodies(state)
    assert a.velocity[0] == pytest.approx(0.125)
    assert b.velocity[0] == pytest.approx(0.125)


def test_moving_apart_keeps_their_speeds():
    state, a, b = _two()
    a.pos, a.velocity = np.array([50.0, 34.0]), np.array([-0.2, 0.0])
    b.pos, b.velocity = np.array([50.5, 34.0]), np.array([0.2, 0.0])
    physics.resolve_bodies(state)
    assert a.velocity[0] == pytest.approx(-0.2) and b.velocity[0] == pytest.approx(0.2)


def test_a_body_in_front_of_the_ball_keeps_the_man_behind_off_it():
    state, receiver, defender = _two()
    state.ball.pos, state.ball.height = np.array([50.8, 34.0]), 0.0
    receiver.pos = np.array([50.0, 34.0])
    defender.pos = np.array([49.4, 34.0])          # right behind him, 1.4 m from the ball
    assert physics._reach_blocked(state, defender, state.ball, None)
    assert not physics._reach_blocked(state, receiver, state.ball, None)
    defender.pos = np.array([50.2, 34.9])          # beside him: a clear line
    assert not physics._reach_blocked(state, defender, state.ball, None)


def test_nobody_is_in_the_way_of_a_high_ball():
    state, receiver, defender = _two()
    state.ball.pos, state.ball.height = np.array([50.8, 34.0]), BODY_REACH_HEIGHT + 0.5
    receiver.pos, defender.pos = np.array([50.0, 34.0]), np.array([49.4, 34.0])
    assert not physics._reach_blocked(state, defender, state.ball, None)


def test_the_man_behind_does_not_win_a_loose_ball_through_the_receiver():
    state, receiver, defender = _two()
    defender.strength, receiver.strength = 90.0, 50.0     # he would win a contest
    receiver.pos, receiver.velocity = np.array([50.0, 34.0]), np.zeros(2)
    defender.pos, defender.velocity = np.array([49.4, 34.0]), np.zeros(2)
    state.ball.pos, state.ball.velocity = np.array([50.8, 34.0]), np.zeros(2)
    state.ball.owner_id, state.ball.height, state.ball.state = None, 0.0, "stationary"
    state.ball_prev_pos = None
    for p in state.all_players():
        p.has_ball = False
    physics.resolve_possession(state)
    assert state.ball.owner_id == receiver.player_id
