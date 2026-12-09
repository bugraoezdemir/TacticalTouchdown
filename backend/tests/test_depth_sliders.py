"""Defensive depth and Attacking depth (engine/depth.py): how high the team
plays without the ball and with it."""
import os

os.environ.setdefault("FB_INERTIA", "1")
os.environ.setdefault("FB_GRIP", "1")

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.engine import depth as D
from app.engine import physics
from app.engine.decisions import off_ball
from app.engine.decisions.shape_call import make_call
from app.engine.factory import build_test_state
from app.main import app


def _mid(team):
    """A central midfielder (a station well up from our goal)."""
    return max((p for p in team.players if p.position != "GK"),
               key=lambda p: -abs(float(p.assigned_pos[0]) - 52.5))


def _depth_of(point, team):
    own = 0.0 if team.direction == 1 else 105.0
    return (float(point[0]) - own) * team.direction


def test_neutral_changes_nothing():
    st = build_test_state(seed=0)
    team = st.home_team
    p = _mid(team)
    assert D.station_shift(p, team, 1.0) == 0.0
    assert D.called_line(20.0, 50.0, team) == 20.0
    assert D.engage_here(team, np.array([100.0, 34.0]))


def test_attacking_depth_moves_the_shape_up_only_with_the_ball():
    st = build_test_state(seed=0)
    team = st.home_team
    p = _mid(team)
    team.tactics.offensive_depth = 1.6
    # Ours: the resting point moves up.
    physics._give_possession(st, st.ball, team.players[2])
    up = off_ball._shape_anchor(p, st.ball, team, st)
    team.tactics.offensive_depth = 1.0
    flat = off_ball._shape_anchor(p, st.ball, team, st)
    assert _depth_of(up, team) > _depth_of(flat, team) + 2.0
    # Theirs: Attacking depth does nothing.
    team.tactics.offensive_depth = 1.6
    physics._give_possession(st, st.ball, st.away_team.players[2])
    a = off_ball._shape_anchor(p, st.ball, team, st)
    team.tactics.offensive_depth = 1.0
    b = off_ball._shape_anchor(p, st.ball, team, st)
    assert np.allclose(a, b)


def test_defensive_depth_drops_the_block_and_the_called_line():
    st = build_test_state(seed=0)
    team = st.home_team
    p = _mid(team)
    physics._give_possession(st, st.ball, st.away_team.players[2])
    st.ball.pos = np.array([60.0, 34.0])
    flat_anchor = off_ball._shape_anchor(p, st.ball, team, st)
    flat_line = make_call(st, team).line
    team.tactics.defensive_depth = 0.5
    low_anchor = off_ball._shape_anchor(p, st.ball, team, st)
    low_line = make_call(st, team).line
    assert _depth_of(low_anchor, team) < _depth_of(flat_anchor, team) - 2.0
    assert low_line < flat_line - 2.0
    team.tactics.defensive_depth = 2.0
    assert make_call(st, team).line > flat_line


def test_a_low_block_lets_the_carrier_come_before_anyone_steps_out():
    st = build_test_state(seed=0)
    team = st.home_team
    team.tactics.defensive_depth = 0.5
    own = 0.0 if team.direction == 1 else 105.0
    far = np.array([own + team.direction * 60.0, 34.0])
    near = np.array([own + team.direction * 30.0, 34.0])
    assert not D.engage_here(team, far) and D.engage_here(team, near)
    # In play: a carrier 60 m out is not gone at by anybody.
    carrier = st.away_team.players[9]
    for p in st.all_players():
        p.velocity = np.zeros(2)
    carrier.pos = far.copy()
    physics._give_possession(st, st.ball, carrier)
    st.ball.pos = carrier.pos.copy()
    for p in team.players:
        if p.position == "GK":
            continue
        act = off_ball.off_ball_decision(p, st, [])
        assert act.press_velocity is None or float(np.hypot(*(act.target_pos - carrier.pos))) > 3.0


def test_the_endpoint_sets_both():
    c = TestClient(app)
    c.post("/simulate/start")
    r = c.post("/simulate/tactics", json={"team_id": 1, "defensive_depth": 0.6, "offensive_depth": 1.4})
    assert r.status_code == 200
    t = r.json()["home_team"]["tactics"]
    assert t["defensive_depth"] == pytest.approx(0.6) and t["offensive_depth"] == pytest.approx(1.4)
