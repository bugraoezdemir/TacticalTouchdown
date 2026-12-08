"""The intelligence dial (decisions/judgement.py, WP8 task 8.1, decision D-20)."""
import numpy as np
import pytest

from app.engine.constants import BALL_FRICTION_COEFF, INTEL_REFERENCE
from app.engine.decisions import judgement as J
from app.engine.decisions.candidates import Candidate
from app.engine.decisions.on_ball import _set_utility
from app.engine.factory import build_test_state


def _cand(x=60.0, y=30.0, p=0.6, v=0.2):
    c = Candidate(kind="pass", target=np.array([x, y]), speed=1.0, friction=BALL_FRICTION_COEFF, recipient_id=7)
    c.p, c.v, c.context = p, v, 1.0
    return c


def test_the_default_player_plays_at_the_reference():
    st = build_test_state(seed=1)
    assert all(pl.intelligence == INTEL_REFERENCE for pl in st.all_players())


def test_at_or_above_the_reference_he_judges_as_the_engine():
    st = build_test_state(seed=1)
    pl = st.home_team.players[4]
    for iq in (INTEL_REFERENCE, 70.0, 100.0):
        pl.intelligence = iq
        assert J.seen(_cand(), pl) == (0.6, 0.2)


def test_below_it_he_misjudges_and_more_the_lower():
    st = build_test_state(seed=1)
    pl = st.home_team.players[4]
    spread = {}
    for iq in (40.0, 10.0):
        pl.intelligence = iq
        ps = []
        for k in range(400):
            J.NOW["tick"] = k * 15
            ps.append(J.seen(_cand(), pl)[0])
        spread[iq] = np.std(ps)
        assert all(0.0 < q < 1.0 for q in ps)
    assert spread[10.0] > spread[40.0] > 0.0


def test_the_same_option_is_misread_alike_for_a_while():
    st = build_test_state(seed=1)
    pl = st.home_team.players[4]
    pl.intelligence = 20.0
    J.NOW["tick"] = 30
    a = J.seen(_cand(), pl)
    J.NOW["tick"] = 31
    assert J.seen(_cand(60.5, 30.2), pl) == a          # same window, same 3 m cell
    J.NOW["tick"] = 30 + 15
    assert J.seen(_cand(), pl) != a                    # the next window


def test_the_utility_uses_what_he_sees():
    st = build_test_state(seed=1)
    team = st.home_team
    pl = team.players[4]
    pl.intelligence = 20.0
    J.NOW["tick"] = 90
    c = _cand()
    _set_utility(c, pl, team)
    p, v = J.seen(c, pl)
    assert c.utility == pytest.approx(p * v)
    assert (c.p, c.v) == (0.6, 0.2)                    # the truth is kept
