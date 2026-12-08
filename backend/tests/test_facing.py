"""Facing: a player faces a way, runs and kicks around it, and turns it in time."""
import math
import pickle

import numpy as np
import pytest

import app.engine.decisions.interception as ic
import app.engine.decisions.on_ball as onb
import app.engine.game_loop as gl
from app import browser
from app.engine import kinematics as k
from app.engine.constants import (
    BLOCKED_LANE_RISK, FACE_BACK_SHARE, FACE_TURN_PER_S, KICK_CONE_RAD, PASS_SPEED_MAX, TICK_RATE,
)
from app.engine.decisions.candidates import Candidate
from app.engine.factory import build_test_state

pytestmark = pytest.mark.skipif(not k.FACING, reason="facing needs FB_INERTIA=1 (and FB_FACING not 0)")

TOP = 7.0 / TICK_RATE


def _unit(deg):
    return np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])


def test_a_turn_takes_time_and_more_at_speed():
    rate = k.turn_rate(0.0, TOP)
    assert rate == pytest.approx(FACE_TURN_PER_S / TICK_RATE)
    assert k.turn_rate(TOP, TOP) < rate
    turned = k.turn_toward(_unit(0), _unit(180), rate)
    assert k.angle_off(_unit(0), turned) == pytest.approx(rate)
    assert k.turn_toward(_unit(0), _unit(5), rate) == pytest.approx(_unit(5))


def test_he_runs_freely_ahead_and_backpedals_behind():
    assert k.facing_share(_unit(0), _unit(30)) == 1.0
    assert k.facing_share(_unit(0), _unit(180)) == pytest.approx(FACE_BACK_SHARE)
    back = k.facing_cap(_unit(180) * TOP, _unit(0), TOP)
    assert np.hypot(*back) == pytest.approx(TOP * FACE_BACK_SHARE)


def test_kicking_outside_the_cone_needs_a_turn():
    assert k.kick_turn_ticks(_unit(0), _unit(60), 0.0, TOP) == 0.0
    behind = k.kick_turn_ticks(_unit(0), _unit(180), 0.0, TOP)
    if k.TURN_BRAKE:
        # the braked turn, simulated with the real movement (kinematics.turn_ticks)
        assert behind == pytest.approx(float(k.turn_ticks(0.0, math.pi - KICK_CONE_RAD)))
    else:
        assert behind == math.ceil((math.pi - KICK_CONE_RAD) / k.turn_rate(0.0, TOP))
    assert k.kick_turn_ticks(_unit(0), _unit(180), TOP, TOP) > behind


def _carrier():
    state = build_test_state(seed=1)
    p = next(q for q in state.home_team.players if q.position == "CM")
    p.pos, p.velocity = np.array([50.0, 34.0]), np.zeros(2)
    p.has_ball = True
    p.first_touch_speed = 0.0
    state.ball.pos = p.pos.copy()
    state.ball.owner_id = p.player_id
    return state, p


def test_a_pass_behind_him_waits_for_the_turn():
    state, p = _carrier()
    mate = next(q for q in state.home_team.players if q is not p and q.position != "GK")
    mate.pos = np.array([40.0, 34.0])
    fwd = Candidate(kind="pass", target=mate.pos.copy(), speed=PASS_SPEED_MAX * 0.6,
                    friction=0.01, recipient_id=mate.player_id)
    p.facing = _unit(180)
    open_ = onb.score_candidate(onb._face_options([fwd], p, False)[0], p, state).p
    p.facing = _unit(0)
    back = Candidate(kind="pass", target=mate.pos.copy(), speed=PASS_SPEED_MAX * 0.6,
                     friction=0.01, recipient_id=mate.player_id)
    turned = onb._face_options([back], p, False)[0]
    assert turned.turn > 0
    assert onb.score_candidate(turned, p, state).p <= open_


def test_a_first_time_ball_cannot_be_played_behind_him():
    state, p = _carrier()
    p.facing = _unit(0)
    ahead = Candidate(kind="pass", target=p.pos + _unit(10) * 15.0, speed=1.0, friction=0.01)
    behind = Candidate(kind="pass", target=p.pos + _unit(170) * 15.0, speed=1.0, friction=0.01)
    kept = onb._face_options([ahead, behind], p, first_time=True)
    assert kept == [ahead]


def test_the_chosen_pass_behind_him_is_a_turn_with_the_ball():
    state, p = _carrier()
    best = Candidate(kind="pass", target=p.pos + _unit(180) * 15.0, speed=1.0, friction=0.01)
    p.facing = _unit(0)
    onb._face_options([best], p, False)
    action = onb._action_from(best, p, state)
    assert action.action_type == "hold" and action.face is not None
    assert k.angle_off(action.face, _unit(180)) < 1e-6


def test_physics_refuses_a_kick_outside_the_cone():
    state, p = _carrier()
    p.facing = _unit(0)
    refused = k.CONE_REFUSALS
    actions = {q.player_id: gl.off_ball_decision(q, state, []) for q in state.all_players() if q is not p}
    actions[p.player_id] = onb.OnBallAction("pass", _unit(180) * 1.0, None, None)
    gl.on_ball_decision, keep = (lambda q, s: actions[q.player_id]), gl.on_ball_decision
    gl.off_ball_decision, keep_off = (lambda q, s, c: actions[q.player_id]), gl.off_ball_decision
    try:
        gl.tick(state)
    finally:
        gl.on_ball_decision, gl.off_ball_decision = keep, keep_off
    assert k.CONE_REFUSALS == refused + 1
    assert p.has_ball


def test_a_man_at_his_side_on_the_line_blocks_the_strike():
    state, p = _carrier()
    o = next(q for q in state.away_team.players if q.position != "GK")
    o.pos, o.velocity = p.pos + np.array([0.15, 0.4]), np.zeros(2)
    risk = ic.opponent_risk(o, p.pos, p.pos + np.array([20.0, 0.0]), 1.0, 0.01, struck=True)
    assert risk >= BLOCKED_LANE_RISK
    many = ic.route_survival_many(p.pos, np.array([p.pos + np.array([20.0, 0.0])]), np.array([1.0]), 0.01, [o])
    assert many[0] <= 1.0 - BLOCKED_LANE_RISK + 1e-9


def test_a_standing_man_turning_round_is_late():
    def ticks_to(face):
        pos, vel, f = np.zeros(2), np.zeros(2), face
        q = np.array([-15.0, 0.0])
        for n in range(1, 300):
            desired = k.pursuit_velocity(pos, vel, q, TOP, 1.0)
            look = desired
            desired = k.facing_cap(desired, f, TOP)
            vel = k.step_velocity(vel, desired, TOP)
            pos = pos + vel
            f = k.turn_toward(f, look, k.turn_rate(float(np.hypot(*vel)), TOP))
            if np.hypot(*(q - pos)) <= 1.0:
                return n
    assert ticks_to(_unit(0)) >= ticks_to(_unit(180)) + 2   # ~4 ticks at 8 rad/s standing


def test_an_older_save_gets_the_new_fields():
    state, p = _carrier()
    tactics = state.home_team.tactics
    blob = pickle.dumps(tactics)
    fresh = pickle.loads(blob)
    object.__delattr__(fresh, "wing_attacks")
    browser._fill_new_fields(fresh)
    assert fresh.wing_attacks == 1.0
