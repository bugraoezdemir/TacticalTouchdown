"""The passer reads the defenders (interception.LANE_READ, constants READ_*).

The user, 2026-11-11: the pass lane was pessimistic, and it is the passer's
prediction of what the defenders will do that is corrected -- the defenders
themselves are untouched. Fitted on 817 ground passes (scratch/lane_log.py,
lane_fit3.py)."""
import math

import numpy as np
import pytest

from app.engine import kinematics as k
from app.engine.constants import (
    BALL_FRICTION_COEFF,
    BLOCKED_LANE_RISK,
    PRESSER_SIDE_RISK,
    READ_PRESSER_AHEAD_RISK,
    READ_PRESSER_SIDE_RISK,
    READ_SHIFT_TICKS,
    READ_WIDTH_TICKS,
    RISK_TAU,
)
from app.engine.decisions import interception as I
from app.engine.decisions import on_ball as OB
from app.engine.factory import build_test_state


class _Far:
    """A defender nowhere near the passer: only the race and the body rule apply."""
    pos = np.array([60.0, 50.0])


FAR = _Far()


def _state(seed=4):
    st = build_test_state(seed=seed)
    rng = np.random.default_rng(seed + 1)
    for p in st.away_team.players:
        p.pos = rng.uniform([0.0, 0.0], [105.0, 68.0])
        p.velocity = rng.normal(0.0, 0.12, 2)
    return st


def test_one_at_a_time_equals_the_batch_when_reading():
    st = _state()
    opps = st.away_team.players
    origin = np.array([40.0, 30.0])
    rng = np.random.default_rng(9)
    targets = rng.uniform([0.0, 0.0], [105.0, 68.0], (60, 2))
    speeds = rng.uniform(0.5, 1.6, 60)
    many = I.route_survival_many(origin, targets, speeds, BALL_FRICTION_COEFF, opps, read=True)
    one = [I.route_survival(origin, t, float(s), BALL_FRICTION_COEFF, opps, read=True)
           for t, s in zip(targets, speeds)]
    assert np.abs(many - np.array(one)).max() < 1e-4


def test_a_level_race_is_no_longer_a_coin_flip():
    """Arriving level with the ball: 0.5 before; read, the defender has to be
    READ_SHIFT_TICKS early for that."""
    risk = I._finish_risk(20.0, 20.0, 5.0, 10.0, FAR, 0.0, 0.0, 20.0, 0.0, 400.0, True, True)
    assert risk == pytest.approx(1.0 / (1.0 + math.exp(READ_SHIFT_TICKS / READ_WIDTH_TICKS)))
    assert I._finish_risk(20.0, 20.0, 5.0, 10.0, FAR, 0.0, 0.0, 20.0, 0.0, 400.0, True, False) == pytest.approx(0.5)
    early = I._finish_risk(20.0 + READ_SHIFT_TICKS, 20.0, 5.0, 10.0, FAR, 0.0, 0.0, 20.0, 0.0, 400.0, True, True)
    assert early == pytest.approx(0.5)


def test_reading_is_never_more_pessimistic_about_the_race():
    """...from a defender 36 ticks late upward. The read curve is a little
    wider (READ_WIDTH_TICKS 4.8 against RISK_TAU 4), so a man hopelessly late
    is read a hair higher -- both below 1e-4 there."""
    assert READ_WIDTH_TICKS > RISK_TAU
    for margin in np.linspace(-35.0, 60.0, 96):
        old = 1.0 / (1.0 + math.exp(-margin / RISK_TAU))
        new = I._finish_risk(40.0 + margin, 40.0, 5.0, 10.0, FAR, 0.0, 0.0, 20.0, 0.0, 400.0, True, True)
        assert new <= old + 1e-12


def test_a_body_in_the_lane_still_blocks_it():
    """raw gap 0.2 m, 10 m along: the body rule is not the race's to soften."""
    risk = I._finish_risk(5.0, 30.0, 0.2, 10.0, FAR, 0.0, 0.0, 20.0, 0.0, 400.0, True, True)
    assert risk == pytest.approx(BLOCKED_LANE_RISK)


def test_the_man_at_his_feet_is_read_by_where_he_stands():
    """Outside the cone: PRESSER_SIDE_RISK before, wherever he stood. Read:
    READ_PRESSER_AHEAD_RISK in front of the passer (his point on the lane
    beyond the foot), READ_PRESSER_SIDE_RISK beside or behind."""
    o = _Far()
    o.pos = np.array([0.0, 1.5])       # 1.5 m beside him, 90 deg off a pass along +x
    old = I._finish_risk(5.0, 0.0, 1.5, 0.0, o, 0.0, 0.0, 20.0, 0.0, 400.0, True, False)
    beside = I._finish_risk(5.0, 0.0, 1.5, 0.0, o, 0.0, 0.0, 20.0, 0.0, 400.0, True, True)
    assert old == pytest.approx(PRESSER_SIDE_RISK)
    assert beside == pytest.approx(READ_PRESSER_SIDE_RISK)
    o.pos = np.array([1.0, 1.5])       # 56 deg off it, in front of the foot
    ahead = I._finish_risk(5.0, 0.0, 1.5, 1.0, o, 0.0, 0.0, 20.0, 0.0, 400.0, True, True)
    assert ahead == pytest.approx(READ_PRESSER_AHEAD_RISK)
    assert I._finish_risk(5.0, 0.0, 1.5, 1.0, o, 0.0, 0.0, 20.0, 0.0, 400.0, True, False) == pytest.approx(PRESSER_SIDE_RISK)


def test_a_presser_the_race_already_rules_out_keeps_his_race():
    """Where the old cap did not bite (his race below PRESSER_SIDE_RISK) the
    read race stands, as fitted."""
    o = _Far()
    o.pos = np.array([1.0, 1.5])
    plain_low = I._finish_risk(0.0, 12.0, 1.5, 1.0, o, 0.0, 0.0, 20.0, 0.0, 400.0, True, False)
    assert plain_low < PRESSER_SIDE_RISK
    read = I._finish_risk(0.0, 12.0, 1.5, 1.0, o, 0.0, 0.0, 20.0, 0.0, 400.0, True, True)
    assert read == pytest.approx(1.0 / (1.0 + math.exp((12.0 + READ_SHIFT_TICKS) / READ_WIDTH_TICKS)))


def test_only_the_passers_ground_passes_are_read():
    from app.engine.decisions.candidates import Candidate
    mk = lambda **kw: Candidate(kind=kw.pop("kind", "pass"), target=np.array([60.0, 30.0]), speed=1.0,
                                friction=BALL_FRICTION_COEFF, **kw)
    if not I.LANE_READ:
        pytest.skip("FB_LANE_READ=0")
    assert OB._reads(mk())
    assert not OB._reads(mk(vz=3.0))
    assert not OB._reads(mk(is_cross=True))
    assert not OB._reads(mk(is_clearance=True))
    assert not OB._reads(mk(kind="shot"))
    assert not OB._reads(mk(kind="dribble"))


def test_off_switch_gives_the_old_lanes(monkeypatch):
    st = _state(7)
    carrier = st.home_team.players[5]
    cands = [c for c in OB.build_candidates(carrier, st)
             if c.kind == "pass" and c.vz == 0.0 and not c.is_cross and not c.is_clearance]
    assert cands
    monkeypatch.setattr(OB, "LANE_READ", False)
    OB._batch_lanes(cands, carrier, st)
    off = [c.lane for c in cands]
    last = OB._last_line(carrier, st)
    old = I.route_survival_many(
        carrier.pos, np.array([OB._lane_end(c, carrier, st, last) for c in cands]),
        np.array([c.speed for c in cands]), cands[0].friction, st.opponents_of(carrier.team_id),
        delays=np.array([c.turn for c in cands]))
    assert np.allclose(off, old)


# ── The carrier's other options (READ_DRIBBLE_*, READ_KEEPER_*, READ_CROSS_*) ──

def test_shift_logit_is_monotone_and_keeps_the_ends():
    xs = np.linspace(0.0, 1.0, 101)
    for shift, slope in ((1.63, 1.27), (-1.77, 1.0), (0.96, 1.0)):
        ys = [I.shift_logit(x, shift, slope) for x in xs]
        assert all(b >= a for a, b in zip(ys, ys[1:]))
        assert ys[0] < 1e-6 and ys[-1] > 1.0 - 1e-6
    assert I.shift_logit(0.5, 0.0) == pytest.approx(0.5)


def test_the_keeper_reading_moves_only_the_keeper():
    st = _state(11)
    shooter = st.home_team.players[9]
    shooter.pos = np.array([92.0, 34.0])
    opps = st.away_team.players
    for o in opps:
        if o.position != "GK":
            o.pos = np.array([60.0, 10.0])          # nobody near the shot
    goal = np.array([105.0, 36.0])
    plain = I.route_survival(shooter.pos, goal, 1.0, 0.0, opps, is_shot=True)
    read = I.route_survival(shooter.pos, goal, 1.0, 0.0, opps, is_shot=True, keeper_shift=-1.61)
    assert read >= plain
    outfield = [o for o in opps if o.position != "GK"]
    assert (I.route_survival(shooter.pos, goal, 1.0, 0.0, outfield, is_shot=True, keeper_shift=-1.61)
            == I.route_survival(shooter.pos, goal, 1.0, 0.0, outfield, is_shot=True))


def test_a_tied_landing_race_reads_as_a_quarter():
    """A lofted cross whose landing race ties (all who can be there before it
    drops tie at 0.5, 61% of forced crosses) reads READ_CROSS_A on its own:
    ~0.25, against 0.195 measured and the 0.04 he had."""
    from app.engine.constants import READ_CROSS_A, READ_CROSS_B
    tie = I.shift_logit(0.5, READ_CROSS_A, READ_CROSS_B)
    assert tie == pytest.approx(1.0 / (1.0 + math.exp(-READ_CROSS_A)))
    assert 0.2 < tie < 0.3
    assert I.shift_logit(0.9, READ_CROSS_A, READ_CROSS_B) > tie > I.shift_logit(0.1, READ_CROSS_A, READ_CROSS_B)
