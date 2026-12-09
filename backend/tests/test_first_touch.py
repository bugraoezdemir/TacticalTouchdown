"""The first touch as a choice (the user, 2026-11-15): a fast ball can be taken on with one
touch, and a carry touch against his own run costs the time his momentum takes him."""
import numpy as np
import pytest

from app.engine import kinematics
from app.engine.decisions import candidates as C
from app.engine.decisions import control
from app.engine.factory import build_test_state


def _receiver(v_ball, v_own=(0.0, 0.0)):
    st = build_test_state(seed=3)
    p = next(q for q in st.home_team.players if q.position == "CM")
    p.velocity = np.array(v_own, float)
    p.first_touch_velocity = np.array(v_ball, float)
    p.first_touch_speed = float(np.hypot(*(p.first_touch_velocity - p.velocity)))
    p.first_touch_height = 0.0
    return st, p


def test_a_touch_the_way_the_ball_travels_is_easier_than_stopping_it_and_one_back_is_harder():
    _, p = _receiver((0.8, 0.0))                      # 24 m/s past him along +x
    stop = control.trap_probability(p)
    assert 0.0 < stop < 1.0
    along = control.touch_probability(p, np.array([3.0, 0.0]))
    across = control.touch_probability(p, np.array([0.0, 3.0]))
    back = control.touch_probability(p, np.array([-3.0, 0.0]))
    assert along > across > back
    assert along > stop > back
    assert along == pytest.approx(stop ** 0.5) and back == pytest.approx(stop ** 1.2)


def test_a_slow_ball_is_taken_on_as_surely_as_it_is_stopped():
    _, p = _receiver((0.2, 0.0))
    assert control.trap_probability(p) == 1.0
    assert control.touch_probability(p, np.array([0.0, 3.0])) == 1.0


@pytest.mark.skipif(not kinematics.INERTIA, reason="needs FB_INERTIA=1")
def test_his_own_momentum_costs_time_only_against_his_run(monkeypatch):
    monkeypatch.setattr(C, "TOUCH_TIME", True)
    st, p = _receiver((0.0, 0.0))
    p.first_touch_speed = 0.0
    top = C.dribble_top_speed(p)
    ahead, behind = p.pos + np.array([4.0, 0.0]), p.pos + np.array([-4.0, 0.0])
    p.velocity = np.zeros(2)
    assert C._touch_late(p, 4.0, ahead) == 0.0        # from a standstill: nothing lost
    p.velocity = np.array([0.9 * top, 0.0])
    if p.facing is not None:
        p.facing = np.array([1.0, 0.0])
    assert C._touch_late(p, 4.0, ahead) == 0.0        # along his run
    assert C._touch_late(p, 4.0, behind) > 10.0       # back the way he came: he stops and turns first
    monkeypatch.setattr(C, "TOUCH_TIME", False)
    assert C._touch_late(p, 4.0, behind) == 0.0       # the switch restores the engine as it was


def test_one_side_only_for_head_to_head_tests(monkeypatch):
    monkeypatch.setattr(control, "TOUCH_TEAMS", {2})
    assert control.touch_side(2) and not control.touch_side(1)
    monkeypatch.setattr(control, "TOUCH_TEAMS", None)
    assert control.touch_side(1) and control.touch_side(2)


def test_a_failed_touch_squirms_loose():
    import app.engine.game_loop as gl
    st, p = _receiver((0.9, 0.0))
    for q in st.all_players():
        q.has_ball = False
    p.has_ball = True
    st.ball.owner_id = p.player_id
    st.ball.pos = p.pos.copy()
    gl._miscontrol(p, st)
    assert not p.has_ball and st.ball.owner_id is None
    assert p.first_touch_speed == 0.0 and p.first_touch_velocity is None
    assert float(np.hypot(*st.ball.velocity)) == pytest.approx(0.9 * 0.35)
    assert st.ball.no_capture_id == p.player_id
