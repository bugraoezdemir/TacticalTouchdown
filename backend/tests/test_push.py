"""Body pushes (push.py, FB_PUSH): mass from strength, the push added to his
own run, bracing against a push from behind, the shoulder lean, and a carrier
pushed off the ball (it goes on with its own momentum)."""
import os

os.environ.setdefault("FB_INERTIA", "1")
os.environ.setdefault("FB_GRIP", "1")

import numpy as np
import pytest

from app.engine import physics
from app.engine import push as P
from app.engine.constants import BODY_RADIUS
from app.engine.factory import build_test_state

pytestmark = pytest.mark.skipif(not P.PUSH, reason="FB_PUSH off (or no bodies)")


def _two(sa=50.0, sb=50.0):
    state = build_test_state(seed=1)
    a = next(p for p in state.home_team.players if p.position != "GK")
    b = next(p for p in state.away_team.players if p.position != "GK")
    for p in state.all_players():
        if p is not a and p is not b:
            p.pos = np.array([5.0 + p.player_id * 4.0, 2.0])
    a.strength, b.strength = sa, sb
    state.ball.pos = np.array([90.0, 60.0])        # far away unless a test says
    state.ball.owner_id = None
    for p in state.all_players():
        p.has_ball = False
    return state, a, b


def _own(state, p, ball_at):
    physics._give_possession(state, state.ball, p)
    state.ball.pos = np.array(ball_at, dtype=float)


def test_equal_men_meet_as_before():
    state, a, b = _two()
    a.pos, a.velocity = np.array([50.0, 34.0]), np.array([0.25, 0.0])
    b.pos, b.velocity = np.array([50.5, 34.0]), np.zeros(2)
    physics.resolve_bodies(state)
    assert a.velocity[0] == pytest.approx(0.125) and b.velocity[0] == pytest.approx(0.125)
    assert np.hypot(*(a.pos - b.pos)) == pytest.approx(2.0 * BODY_RADIUS)


def test_the_stronger_man_moves_the_weaker_one_more():
    state, a, b = _two(sa=90.0, sb=20.0)
    a.pos, a.velocity = np.array([50.0, 34.0]), np.array([0.25, 0.0])
    b.pos, b.velocity = np.array([50.5, 34.0]), np.zeros(2)
    physics.resolve_bodies(state)
    # Momentum is kept; the light man takes more of the speed.
    ma, mb = P.mass(90.0), P.mass(20.0)
    assert ma * a.velocity[0] + mb * b.velocity[0] == pytest.approx(ma * 0.25)
    assert a.velocity[0] == pytest.approx(b.velocity[0])
    assert a.velocity[0] > 0.125


def test_his_run_and_the_push_add_up():
    state, a, b = _two()
    # a runs along x; b runs into his side along -y.
    a.pos, a.velocity = np.array([50.0, 34.0]), np.array([0.2, 0.0])
    b.pos, b.velocity = np.array([50.0, 34.5]), np.array([0.0, -0.2])
    physics.resolve_bodies(state)
    assert a.velocity[0] > 0.12          # still going forward (less a little friction)
    assert a.velocity[1] < -0.05         # and knocked sideways: a diagonal


def _knock(from_behind: bool):
    """A carrier running +x with the ball ahead of him, hit by a man running
    at him -- from behind or from the side -- at the same speed."""
    state, a, b = _two()
    a.pos, a.velocity = np.array([50.0, 34.0]), np.array([0.1, 0.0])
    _own(state, a, [50.25, 34.0])          # ball on his front side
    if from_behind:
        b.pos, b.velocity = np.array([49.5, 34.0]), np.array([0.3, 0.0])
    else:
        b.pos, b.velocity = np.array([50.0, 33.5]), np.array([0.0, 0.3])
    v0 = a.velocity.copy()
    physics.resolve_bodies(state)
    return state, a, b, float(np.hypot(*(a.velocity - v0)))


def test_a_push_in_the_back_moves_the_carrier_much_less_than_one_from_the_side():
    _, _, _, side = _knock(from_behind=False)
    _, _, _, behind = _knock(from_behind=True)
    assert behind < 0.5 * side


def test_pushed_off_the_ball_from_the_side_it_goes_on_without_him():
    P.reset_stats()
    state, a, b, _ = _knock(from_behind=False)
    ball = state.ball
    assert ball.owner_id is None and not a.has_ball
    assert np.allclose(ball.velocity, [0.1, 0.0])      # as it was going with him
    assert ball.no_capture_id == a.player_id
    assert P.STATS["release_side"] == 1


def test_the_same_charge_into_his_back_leaves_him_the_ball():
    state, a, b, _ = _knock(from_behind=True)
    assert state.ball.owner_id == a.player_id and a.has_ball


def test_a_dribbler_knocked_off_his_touch_cannot_take_it_for_a_moment():
    state, a, b = _two()
    a.pos, a.velocity = np.array([50.0, 34.0]), np.array([0.2, 0.0])
    ball = state.ball
    ball.pos, ball.velocity, ball.height = np.array([51.0, 34.0]), np.array([0.25, 0.0]), 0.0
    ball.state, ball.last_dribbler_id = "in_dribble", a.player_id
    ball.no_capture_id, ball.no_capture_until = a.player_id, state.tick - 1
    b.pos, b.velocity = np.array([50.0, 33.5]), np.array([0.0, 0.3])
    physics.resolve_bodies(state)
    assert ball.no_capture_id == a.player_id and ball.no_capture_until >= state.tick + 2
    assert np.allclose(ball.velocity, [0.25, 0.0])          # the ball goes on as it was


def test_a_keeper_is_never_pushed_off_the_ball_in_his_hands():
    state = build_test_state(seed=1)
    gk = next(p for p in state.home_team.players if p.position == "GK")
    b = next(p for p in state.away_team.players if p.position != "GK")
    gk.pos, gk.velocity = np.array([10.0, 34.0]), np.zeros(2)
    physics._give_possession(state, state.ball, gk)
    state.ball.pos = gk.pos.copy()
    b.pos, b.velocity = np.array([10.0, 33.5]), np.array([0.0, 0.3])
    physics.resolve_bodies(state)
    assert state.ball.owner_id == gk.player_id


def test_the_stronger_man_leans_the_weaker_off_a_loose_ball_and_equals_hold():
    state, a, b = _two(sa=90.0, sb=30.0)
    a.pos, a.velocity = np.array([50.0, 34.0]), np.zeros(2)
    b.pos, b.velocity = np.array([50.0, 34.0 + 2 * BODY_RADIUS]), np.zeros(2)
    state.ball.pos, state.ball.height = np.array([51.0, 34.3]), 0.0
    physics.resolve_bodies(state)
    assert b.velocity[1] > 0.0 and b.pos[1] > 34.6           # eased off
    state, a, b = _two(sa=60.0, sb=60.0)
    a.pos, a.velocity = np.array([50.0, 34.0]), np.zeros(2)
    b.pos, b.velocity = np.array([50.0, 34.0 + 2 * BODY_RADIUS]), np.zeros(2)
    state.ball.pos, state.ball.height = np.array([51.0, 34.3]), 0.0
    physics.resolve_bodies(state)
    assert np.allclose(a.velocity, 0.0) and np.allclose(b.velocity, 0.0)
