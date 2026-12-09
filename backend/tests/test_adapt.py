"""Adapting in the game (decisions/adapt.py, workplan 8.9)."""
import numpy as np

from app.engine.decisions import adapt as A
from app.engine.factory import build_test_state


def test_choices_are_named_from_where_the_ball_goes():
    assert A.CLASSES[A.class_of("shot", 0.0, False, np.array([10.0, 0.0]), 1)] == "shot"
    assert A.CLASSES[A.class_of("pass", 0.0, False, np.array([12.0, 3.0]), 1)] == "pass forward"
    assert A.CLASSES[A.class_of("pass", 0.0, False, np.array([12.0, 3.0]), -1)] == "pass back"
    assert A.CLASSES[A.class_of("pass", 0.0, False, np.array([2.0, 14.0]), 1)] == "pass sideways"
    assert A.CLASSES[A.class_of("pass", 0.3, False, np.array([30.0, 0.0]), 1)] == "pass in the air"
    assert A.CLASSES[A.class_of("pass", 0.3, True, np.array([10.0, 20.0]), 1)] == "cross"
    assert A.CLASSES[A.class_of("dribble", 0.0, False, np.array([0.3, 0.05]), 1)] == "carry forward"
    assert A.CLASSES[A.class_of("dribble", 0.0, False, np.array([-0.3, 0.05]), 1)] == "carry sideways or back"


def _chain(tr, team, acts, pos=0.0, neg=0.0):
    c = A.Chain(team)
    c.acts = list(acts)
    c.pos, c.neg = pos, neg
    return c


def test_a_chain_rewards_its_acts_the_last_one_most():
    st = build_test_state(seed=3)
    tr = A.Tracker(st)
    home = st.home_team.team_id
    back, fwd = A.CLASSES.index("pass back"), A.CLASSES.index("pass forward")
    tr._apply(_chain(tr, home, [(1, 2, back), (2, 2, fwd)], pos=A.ENTRY))
    q_back, q_fwd = tr.table(1)[0][2, back], tr.table(2)[0][2, fwd]
    assert q_fwd == A.STEP * A.ENTRY                    # the act before the entry: the full step
    assert 0.0 < q_back < q_fwd                         # further back: a share (FADE)
    assert abs(q_back - A.STEP * A.FADE * A.ENTRY) < 1e-12


def test_a_back_pass_that_arrives_earns_nothing_and_a_conceded_goal_punishes():
    st = build_test_state(seed=3)
    tr = A.Tracker(st)
    home = st.home_team.team_id
    back = A.CLASSES.index("pass back")
    tr._apply(_chain(tr, home, [(1, 0, back)]))                    # led to nothing
    assert tr.table(1)[0][0, back] == 0.0
    tr._apply(_chain(tr, home, [(1, 0, back)], neg=1.0))           # its chain led to a goal against
    assert tr.table(1)[0][0, back] == -A.STEP


def test_a_weight_is_the_choice_against_his_others_in_the_same_situation():
    st = build_test_state(seed=3)
    tr = A.Tracker(st)
    home = st.home_team.team_id
    back, fwd = A.CLASSES.index("pass back"), A.CLASSES.index("pass forward")
    # One choice tried only: nothing to compare it with, weight 1.
    tr._apply(_chain(tr, home, [(1, 4, fwd)], pos=1.0))
    assert tr.weight(1, 4, fwd) == 1.0
    assert tr.weight(1, 4, back) == 1.0                            # never tried: neutral
    # A second choice that led to nothing: the first is now above it.
    tr._apply(_chain(tr, home, [(1, 4, back)]))
    assert tr.weight(1, 4, fwd) > 1.0 > tr.weight(1, 4, back)
    assert tr.weight(1, 5, fwd) == 1.0                             # another situation: untouched
    assert 1.0 / A.CAP <= tr.weight(1, 4, back) and tr.weight(1, 4, fwd) <= A.CAP


def test_what_every_choice_shares_in_a_situation_cancels():
    st = build_test_state(seed=3)
    tr = A.Tracker(st)
    home = st.home_team.team_id
    back, fwd = A.CLASSES.index("pass back"), A.CLASSES.index("pass forward")
    for cls in (back, fwd):
        tr._apply(_chain(tr, home, [(1, 6, cls)], pos=A.ENTRY))
    assert abs(tr.weight(1, 6, back) - 1.0) < 1e-12 and abs(tr.weight(1, 6, fwd) - 1.0) < 1e-12
