"""Pushing on purpose (decisions/push_intent.py): defenders box a receiver out
of the spot a pass is arriving at; attackers screen a runner's marker."""
import os

os.environ.setdefault("FB_INERTIA", "1")
os.environ.setdefault("FB_GRIP", "1")

import numpy as np
import pytest

from app.engine import physics
from app.engine import push as P
from app.engine.constants import BODY_RADIUS
from app.engine.decisions import push_intent as I
from app.engine.decisions.off_ball import OffBallAction
from app.engine.factory import build_test_state
from app.engine.signals import emit_attack_call

pytestmark = pytest.mark.skipif(not I.INTENT, reason="FB_PUSH_INTENT off (or no pushes)")


def _clear(state, keep):
    for p in state.all_players():
        if p not in keep:
            p.pos = np.array([5.0 + p.player_id * 4.0, 2.0])
        p.has_ball = False
        p.velocity = np.zeros(2)
        p.marking_id = None
        p.attack_call = None
    state.ball.owner_id = None


def _idle(state):
    return {p.player_id: OffBallAction(target_pos=p.pos.copy(), sprint=False) for p in state.all_players()}


def _pass_to(state, receiver, target, from_x=40.0):
    ball = state.ball
    ball.pos, ball.height, ball.vz = np.array([from_x, target[1]]), 0.0, 0.0
    ball.velocity = np.array([0.6, 0.0])
    ball.state, ball.intended_receiver_id = "in_pass", receiver.player_id
    ball.pass_target = np.array(target, dtype=float)
    ball.last_toucher_team_id = receiver.team_id


def test_a_defender_steps_into_the_receivers_way_to_the_ball():
    st = build_test_state(seed=3)
    r = st.home_team.players[9]
    d = st.away_team.players[3]
    _clear(st, (r, d))
    r.pos = np.array([55.0, 30.0])
    d.pos = np.array([56.0, 31.5])
    _pass_to(st, r, [58.0, 30.0])                 # arrives in 30 ticks
    actions = _idle(st)
    intents = I.decide(st, actions)
    assert intents == {d.player_id: r.player_id}
    spot = actions[d.player_id].target_pos
    # Between the receiver and where the ball is going, touching him.
    assert spot[0] > r.pos[0] and abs(float(np.hypot(*(spot - r.pos))) - I.CONTACT) < 1e-9


def test_a_defender_going_for_the_ball_himself_is_left_to_it():
    st = build_test_state(seed=3)
    r = st.home_team.players[9]
    d = st.away_team.players[3]
    _clear(st, (r, d))
    r.pos, d.pos = np.array([55.0, 30.0]), np.array([56.0, 31.5])
    _pass_to(st, r, [58.0, 30.0])
    actions = _idle(st)
    actions[d.player_id] = OffBallAction(target_pos=np.array([58.0, 30.0]), sprint=True, through=True)
    assert I.decide(st, actions) == {}


def test_no_box_out_while_the_pass_is_still_far_off():
    st = build_test_state(seed=3)
    r = st.home_team.players[9]
    d = st.away_team.players[3]
    _clear(st, (r, d))
    r.pos, d.pos = np.array([85.0, 30.0]), np.array([86.0, 31.5])
    _pass_to(st, r, [88.0, 30.0], from_x=20.0)    # 68 m away: over 100 ticks
    assert I.decide(st, _idle(st)) == {}


def test_an_attacker_screens_the_runners_marker():
    st = build_test_state(seed=4)
    home = st.home_team
    carrier, runner, screener = home.players[6], home.players[9], home.players[8]
    marker = st.away_team.players[3]
    _clear(st, (carrier, runner, screener, marker))
    carrier.pos = np.array([40.0, 34.0])
    physics._give_possession(st, st.ball, carrier)
    st.ball.pos = carrier.pos.copy()
    runner.pos, runner.velocity = np.array([60.0, 30.0]), np.array([0.25, 0.0]) * home.direction
    marker.pos = np.array([58.0, 31.0]); marker.marking_id = runner.player_id
    screener.pos = np.array([58.5, 32.5])
    emit_attack_call(st, runner.player_id, runner.player_id, spot=np.array([75.0, 30.0]))
    actions = _idle(st)
    intents = I.decide(st, actions)
    assert intents.get(screener.player_id) == marker.player_id
    spot = actions[screener.player_id].target_pos
    assert abs(float(np.hypot(*(spot - marker.pos))) - I.CONTACT) < 1e-9


def test_the_man_pushing_on_purpose_wins_an_even_lean_far_from_the_ball():
    st = build_test_state(seed=1)
    a = next(p for p in st.home_team.players if p.position != "GK")
    b = next(p for p in st.away_team.players if p.position != "GK")
    _clear(st, (a, b))
    a.strength = b.strength = 60.0
    st.ball.pos, st.ball.height = np.array([95.0, 60.0]), 2.5     # far, and in the air
    a.pos = np.array([50.0, 34.0])
    b.pos = np.array([50.0, 34.0 + 2 * BODY_RADIUS])
    st.push_intents = {b.player_id: a.player_id}                  # b boxes a out
    physics.resolve_bodies(st)
    assert a.velocity[1] < 0.0 and a.pos[1] < 34.0                # a eased off
    st.push_intents = {}
    a.pos, b.pos = np.array([50.0, 34.0]), np.array([50.0, 34.0 + 2 * BODY_RADIUS])
    a.velocity = np.zeros(2); b.velocity = np.zeros(2)
    physics.resolve_bodies(st)
    assert np.allclose(a.velocity, 0.0)                            # no intent, far ball: nothing
