"""The physics of the first touch (workplan 8.11; the user, 2026-11-17): control TAMES the ball -- no success or
failure, it jumps on by what he cannot cushion -- and a first-time strike REDIRECTS it: the incoming ball pulls it
toward its old line and sets a floor on its pace; he aims off by his estimate of the pull. Switch FB_TOUCH_PHYSICS,
off by default (the dice of before)."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from app.engine import constants as C
from app.engine.decisions import control, mind as M

MS = 1.0 / C.TICK_RATE            # m/s -> m/tick


def _player(dribbling=70.0):
    return SimpleNamespace(dribbling=dribbling, velocity=np.zeros(2), first_touch_speed=0.0,
                           first_touch_velocity=None, first_touch_height=0.0)


def _jump_dist(speed_ms, player=None, aerial=False):
    p = player or _player()
    return control.roll_distance(control.jump_speed(speed_ms * MS, p, aerial))


def test_switch_is_on_unless_turned_off():
    """On by default since 2026-11-17 (the training and the game play with it); FB_TOUCH_PHYSICS=0 turns it off."""
    import os
    assert control.TOUCH_PHYSICS is (os.environ.get("FB_TOUCH_PHYSICS", "1") != "0")


def test_a_slow_ball_sits_and_a_hard_one_jumps_two_to_three_metres():
    """The user's target: a 30 m/s ball tamed standing ends 2-3 m away."""
    p = _player()
    assert control.jump_share(control.easy_speed(p) * 0.99, p) == 0.0
    assert _jump_dist(15.0) == 0.0
    assert _jump_dist(22.0) <= C.CAPTURE_RADIUS            # still at his feet
    d25, d27, d30 = _jump_dist(25.0), _jump_dist(27.0), _jump_dist(30.0)
    assert 0.5 < d25 < 1.0 and 1.0 < d27 < 1.7 and 2.0 <= d30 <= 3.0
    assert d25 < d27 < d30


def test_skill_and_the_air_change_the_jump():
    assert _jump_dist(27.0, _player(100.0)) < _jump_dist(27.0, _player(70.0)) < _jump_dist(27.0, _player(20.0))
    assert _jump_dist(27.0, aerial=True) > _jump_dist(27.0)


def test_the_pace_that_counts_is_relative_to_his_run():
    """Moving with the ball it is softer; against it, harder (the vector difference)."""
    ball = np.array([25.0 * MS, 0.0])
    with_it = control.relative_speed(ball, np.array([6.0 * MS, 0.0]))
    against = control.relative_speed(ball, np.array([-6.0 * MS, 0.0]))
    p = _player()
    assert control.jump_speed(with_it, p) < control.jump_speed(25.0 * MS, p) < control.jump_speed(against, p)


def test_a_header_cannot_be_tamed():
    p = _player()
    p.first_touch_speed, p.first_touch_height = 25.0 * MS, C.CONTROL_HEIGHT + 0.3
    assert control.pending_jump(p) == 0.0


@pytest.mark.parametrize("angle_deg", [0.0, 45.0, 90.0, 135.0])   # from behind the floor binds (next test)
def test_aiming_off_with_the_true_estimate_gives_the_ball_he_wants(angle_deg):
    """read 1 (the engine's mind): after aiming off, the pull is gone wherever the floor allows."""
    a = math.radians(angle_deg)
    incoming = 25.0 * MS * np.array([-math.cos(a), -math.sin(a)])     # comes from `a` relative to the kick
    wanted = np.array([20.0 * MS, 0.0])
    out = control.redirect(incoming, control.aim_off(incoming, wanted, 1.0))
    assert np.allclose(out, wanted, atol=1e-4)


def test_without_aiming_off_the_ball_is_pulled_about_ten_degrees():
    """25 m/s turned through 90 degrees pulls a 20 m/s pass ~10 degrees toward the old line."""
    incoming = np.array([0.0, -25.0 * MS])                            # across the kick
    wanted = np.array([20.0 * MS, 0.0])
    out = control.redirect(incoming, control.aim_off(incoming, wanted, 0.0))
    pull = math.degrees(math.atan2(-out[1], out[0]))
    assert 9.0 < pull < 12.0
    half = control.redirect(incoming, control.aim_off(incoming, wanted, 0.5))
    assert 0.0 < math.degrees(math.atan2(-half[1], half[0])) < pull


def test_a_fast_ball_cannot_be_made_soft():
    """\"If the pass 1 is very fast, of course the pass 2 will not get soft and easy all of a sudden.\""""
    back = np.array([-30.0 * MS, 0.0])                # coming straight at a foot that plays it back (+x)
    soft = np.array([5.0 * MS, 0.0])
    out = control.redirect(back, soft)
    assert math.isclose(float(np.hypot(*out)), C.STRIKE_REBOUND * 30.0 * MS, rel_tol=1e-6)
    assert math.isclose(control.redirect_floor(back, soft), C.STRIKE_REBOUND * 30.0 * MS)
    on = np.array([24.0 * MS, 0.0])                   # already going the kick's way
    out = control.redirect(on, np.array([10.0 * MS, 0.0]))
    assert math.isclose(float(out[0]), 24.0 * MS) and abs(float(out[1])) < 1e-12
    firm = np.array([28.0 * MS, 0.0])                 # firmer than the floor: as he means it
    assert np.allclose(control.redirect(back, firm), firm)


def test_the_two_estimates_are_mind_values_neutral_at_the_physics():
    assert {"touch_jump", "aim_off"} <= set(M.GENE_NAMES)
    neutral = M.Mind({})
    assert neutral.JUDGE_TOUCH_JUMP == 1.0 and neutral.JUDGE_AIM_OFF == 1.0
    assert M.Mind({"touch_jump": 1.5}).JUDGE_TOUCH_JUMP == 1.5


def test_a_match_plays_with_the_physics_on(monkeypatch):
    """A seeded stretch of play with the switch on: no dice of before, tamed balls and redirects happen."""
    for name in ("FB_INERTIA", "FB_GRIP", "FB_RUST"):
        monkeypatch.setenv(name, "1")           # restored after the test
    from app.engine import headless
    from app.engine.models import TeamTactics

    monkeypatch.setattr(control, "TOUCH_PHYSICS", True)
    for k in list(control.TOUCH_COUNTS):
        control.TOUCH_COUNTS[k] = 0
    spec = headless.MatchSpec(match_id="touch-physics", seed=5, home_name="Home", away_name="Away",
                              home_tactics=TeamTactics(), away_tactics=TeamTactics(), matchday=1, home_id=1, away_id=2)
    r = headless.simulate(spec, 1800, None, False)
    counts = dict(control.TOUCH_COUNTS)
    assert r.ticks > 0
    assert counts.get("touch_lost", 0) == 0 and counts.get("stop_lost", 0) == 0     # no dice
    assert counts.get("tame_kept", 0) + counts.get("tame_jumped", 0) > 0
    assert counts.get("redirect", 0) > 0
