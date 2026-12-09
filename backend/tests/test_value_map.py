"""The value map (value_map.py): V on one scale, expected goals."""
import numpy as np
import pytest

from app.engine import value_map as vm
from app.engine.constants import PITCH_LENGTH, VALUE_KIND_SCALE

pytestmark = pytest.mark.skipif(not vm.VALUE_MAP, reason="no value map built or FB_VALUE_MAP=0")


def test_further_up_is_never_worth_less():
    for y in (34.0, 20.0, 5.0):
        vals = [vm.map_value(np.array([x, y]), PITCH_LENGTH) for x in np.linspace(0, 105, 61)]
        assert all(b >= a - 1e-9 for a, b in zip(vals, vals[1:]))


def test_the_map_is_the_same_from_either_end():
    a = vm.map_value(np.array([80.0, 30.0]), PITCH_LENGTH)
    b = vm.map_value(np.array([25.0, 38.0]), 0.0)
    assert a == pytest.approx(b)


def test_the_ball_lost_is_their_value_there():
    pos = np.array([20.0, 34.0])
    assert vm.loss_cost(pos, PITCH_LENGTH) == pytest.approx(vm.map_value(pos, 0.0))
    # lost near our goal costs more than lost near theirs
    assert vm.loss_cost(np.array([15.0, 34.0]), PITCH_LENGTH) > vm.loss_cost(np.array([90.0, 34.0]), PITCH_LENGTH)


def test_kinds_are_scaled_as_measured():
    o = np.array([50.0, 34.0])
    assert vm.kind_scale(o, np.array([60.0, 34.0]), 1, False) == VALUE_KIND_SCALE["pass_fwd"]
    assert vm.kind_scale(o, np.array([45.0, 34.0]), 1, False) == VALUE_KIND_SCALE["pass_back"]
    assert vm.kind_scale(o, np.array([51.0, 20.0]), 1, False) == VALUE_KIND_SCALE["pass_side"]
    assert vm.kind_scale(o, np.array([45.0, 34.0]), -1, False) == VALUE_KIND_SCALE["pass_fwd"]
    assert vm.kind_scale(o, np.array([70.0, 34.0]), 1, True) == VALUE_KIND_SCALE["pass_air"]
    assert vm.kind_scale(o, np.array([53.0, 34.0]), 1, False, dribble=True) == VALUE_KIND_SCALE["dribble"]


def test_xg_falls_with_distance():
    assert vm.xg(8.0, 0.8, False) > vm.xg(16.0, 0.45, False) > vm.xg(28.0, 0.25, False)
    assert vm.xg(16.0, 0.45, True) < vm.xg(16.0, 0.45, False)


def test_a_pass_that_fails_costs_the_ball_lost(monkeypatch):
    """The possession mode (the first try): a loss cost on top of P x V."""
    monkeypatch.setattr(vm, "NET_MODE", False)
    from app.engine.decisions.candidates import Candidate
    from app.engine.decisions.on_ball import _set_utility
    from app.engine.factory import build_test_state
    from app.engine.constants import BALL_FRICTION_COEFF

    st = build_test_state(seed=3)
    team = st.home_team
    player = team.players[3]
    c = Candidate(kind="pass", target=np.array([15.0, 34.0]) if team.direction == 1 else np.array([90.0, 34.0]),
                  speed=1.0, friction=BALL_FRICTION_COEFF)
    c.p, c.v, c.context = 0.6, 0.05, 1.0
    _set_utility(c, player, team)
    goal_x = PITCH_LENGTH if team.direction == 1 else 0.0
    assert c.utility == pytest.approx(0.6 * 0.05 - 0.4 * vm.loss_cost(c.target, goal_x))


def test_net_mode_is_an_expected_value(monkeypatch):
    """fail + P x (success - fail) x C, success and failure from the net map."""
    monkeypatch.setattr(vm, "NET_MODE", True)
    from app.engine.decisions.candidates import Candidate
    from app.engine.decisions.on_ball import _net_values, _set_utility
    from app.engine.factory import build_test_state
    from app.engine.constants import BALL_FRICTION_COEFF

    st = build_test_state(seed=3)
    team = st.home_team
    player = team.players[5]
    goal_x = PITCH_LENGTH if team.direction == 1 else 0.0
    target = player.pos + np.array([8.0 * team.direction, 0.0])
    c = Candidate(kind="pass", target=target, speed=1.0, friction=BALL_FRICTION_COEFF)
    _net_values(c, player, st, st.opponents_of(player.team_id), goal_x)
    assert c.v_fail == pytest.approx(vm.net_lost(target, goal_x))
    assert c.v == pytest.approx(max(0.0, vm.net_value(target, goal_x) - c.v_fail))
    c.p, c.context = 0.7, 1.0
    _set_utility(c, player, team)
    assert c.utility == pytest.approx(c.v_fail + 0.7 * c.v)


def test_net_map_values_the_ball_lost_by_where(monkeypatch):
    # losing it deep in your own half is worse than losing it in theirs
    assert vm.net_lost(np.array([12.0, 34.0]), PITCH_LENGTH) < vm.net_lost(np.array([90.0, 34.0]), PITCH_LENGTH)
    # having it in their half is worth more than in yours
    assert vm.net_value(np.array([90.0, 34.0]), PITCH_LENGTH) > vm.net_value(np.array([20.0, 34.0]), PITCH_LENGTH)
