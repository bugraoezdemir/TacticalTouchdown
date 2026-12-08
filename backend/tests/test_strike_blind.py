"""A ball from behind is hard to strike first time whatever its pace, most of all in the air (the user, 2026-11-16:
"speed is sure important. But angle should be important, too. A player cannot see his back so should not so easily
coordinate a shot." and "it should be a bit easier with ground balls. But aerial balls are more difficult especially
coming from behind."). What really happens is the engine's; what the finisher and the crosser think of it are mind
values ("anything player chooses should be parameterised and included in our searches")."""
from types import SimpleNamespace

import numpy as np
import pytest

from app.engine import constants as C
from app.engine.decisions import control, mind as M

GOAL = np.array([1.0, 0.0])                     # he strikes toward +x
FRONT, SIDE, BEHIND = np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([-1.0, 0.0])     # where the ball comes from


def header(came, pace=0.40):
    """A man standing still with a slow ball pending above head height, coming from `came`."""
    return SimpleNamespace(first_touch_speed=pace, first_touch_height=2.0, first_touch_velocity=-np.asarray(came) * pace,
                           velocity=np.zeros(2), dribbling=60.0)


def test_the_rule_is_on_and_costs_nothing_in_front_or_at_the_side():
    assert control.STRIKE_BLIND
    for air in (True, False):
        assert control.blind_share(FRONT, GOAL, air) == 0.0
        assert control.blind_share(SIDE, GOAL, air) == pytest.approx(0.0, abs=1e-12)
    assert control.blind_share(BEHIND, GOAL, True) == pytest.approx(C.STRIKE_BLIND_AIR)
    assert control.blind_share(BEHIND, GOAL, False) == pytest.approx(C.STRIKE_BLIND_GROUND)
    assert C.STRIKE_BLIND_AIR > 2.0 * C.STRIKE_BLIND_GROUND                 # the ground ball is the easier one
    half = control.blind_share(np.array([-1.0, 1.0]), GOAL, True)            # 135 degrees
    assert 0.0 < half < C.STRIKE_BLIND_AIR


def test_it_does_not_depend_on_the_balls_pace():
    slow, slower = header(BEHIND, 0.40), header(BEHIND, 0.10)
    assert control.hardness(0.40, slow) == 0.0                               # below his easy speed: the old rule saw nothing
    assert control.strike_error_factor(slow, GOAL) == pytest.approx(control.strike_error_factor(slower, GOAL))
    assert control.strike_error_factor(slow, GOAL) > control.strike_error_factor(header(SIDE), GOAL) + 1.0
    on_the_ground = SimpleNamespace(first_touch_speed=0.40, first_touch_height=0.0, first_touch_velocity=-BEHIND * 0.40,
                                    velocity=np.zeros(2), dribbling=60.0)
    assert control.strike_error_factor(on_the_ground, GOAL) == pytest.approx(1.0 + C.STRIKE_BLIND_ERROR * C.STRIKE_BLIND_GROUND)


def test_switched_off_it_is_the_play_of_before(monkeypatch):
    monkeypatch.setattr(control, "STRIKE_BLIND", False)
    assert control.blind_share(BEHIND, GOAL, True) == 0.0
    slow = header(BEHIND)
    assert control.strike_error_factor(slow, GOAL) == pytest.approx(1.0 + C.FIRST_TIME_ERROR_GAIN * 0.5 * C.STRIKE_BEHIND_AIR)
    still = SimpleNamespace(velocity=np.zeros(2), dribbling=60.0)
    assert control.planned_first_time_quality(still, np.array([0.40, 0.0]), GOAL, True) == 1.0


def test_the_finisher_and_the_crosser_judge_it_with_their_own_minds():
    d = M.DEFAULT
    assert (d.JUDGE_BLIND_AIR, d.JUDGE_BLIND_GROUND) == (C.STRIKE_BLIND_AIR, C.STRIKE_BLIND_GROUND)
    assert (d.JUDGE_PACE_DOUBT, d.CROSS_JUDGE_BLIND, d.CROSS_JUDGE_PACE) == (1.0, 1.0, 1.0)
    bold = M.make({"blind_air": 0.5, "blind_ground": 0.5})
    assert bold.JUDGE_BLIND_AIR == pytest.approx(0.5 * C.STRIKE_BLIND_AIR)
    assert M.make({"blind_air": 2.0}).JUDGE_BLIND_AIR == 0.95                # a share stays a share
    # The finisher's own estimate: the share he takes off his chance.
    assert control.blind_share(BEHIND, GOAL, True, bold.JUDGE_BLIND_AIR, bold.JUDGE_BLIND_GROUND) == pytest.approx(0.5 * C.STRIKE_BLIND_AIR)
    assert control.blind_share(BEHIND, GOAL, False, bold.JUDGE_BLIND_AIR, bold.JUDGE_BLIND_GROUND) == pytest.approx(0.5 * C.STRIKE_BLIND_GROUND)
    # The crosser's estimate of the finish: a ball that reaches the man from behind, slow and in the air.
    still = SimpleNamespace(velocity=np.zeros(2), dribbling=60.0)
    arriving = np.array([0.40, 0.0])                                         # travelling the way he shoots: from behind him
    plain = control.planned_first_time_quality(still, arriving, GOAL, True)
    assert plain == pytest.approx(1.0 - C.STRIKE_BLIND_AIR)
    assert control.planned_first_time_quality(still, arriving, GOAL, True, 1.0, 0.5) == pytest.approx(1.0 - 0.5 * C.STRIKE_BLIND_AIR)
    assert control.planned_first_time_quality(still, arriving, GOAL, True, 1.0, 2.0) == pytest.approx(0.05)
    # Pace, as each of them sees it.
    fast = 0.9
    engine = control.first_time_quality(fast, still)
    assert control.first_time_quality(fast, still, 1.0, 2.0) < engine < control.first_time_quality(fast, still, 1.0, 0.5)
    assert control.first_time_quality(0.3, still, 1.0, 2.0) == 1.0           # a slow ball is nobody's worry


def test_what_really_happens_is_not_a_matter_of_opinion():
    import inspect
    assert "mind" not in inspect.getsource(control.strike_error_factor)
