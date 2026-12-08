"""Finer minds (the user, 2026-11-15): a gene's value by place (nine slots, the two flanks
sharing theirs) and by moment (just won the ball, just lost it), and genes for the first touch."""
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from app.engine import constants as C
from app.engine.decisions import mind as M


def side(mind, direction=1, **kw):
    return SimpleNamespace(mind=mind, direction=direction, **kw)


def man(x, y):
    return SimpleNamespace(mind=None, pos=np.array([x, y], float))


def test_every_gene_has_six_slots_and_the_moment_that_fits_it():
    assert len(M.GENE_NAMES) == 106 and len(M.SLOTS) == 6
    assert len(M.SLOT_PARAMS) == 106 * 6
    assert M.MOMENT_OF["pass_worth"] == "won" and M.MOMENT_OF["danger_press"] == "lost" and M.MOMENT_OF["gk_hold"] is None
    assert len(M.MOMENT_PARAMS) == 102 and len(M.PARAMS) == 106 + 636 + 102
    assert {"touch_time", "first_time", "touch_take", "body_open", "arrive_early"} <= set(M.GENE_NAMES)


def test_whole_genes_make_a_plain_mind_and_a_split_makes_a_set():
    assert M.make({"line_drop": 1.0, "line_drop:own_mid": 1.0}) is None
    assert type(M.make({"line_drop": 1.3})) is M.Mind
    assert type(M.make({"line_drop:own_mid": 1.3})) is M.MindSet
    with pytest.raises(KeyError):
        M.make({"line_drop:nowhere": 1.3})
    with pytest.raises(KeyError):
        M.make({"gk_hold:won": 1.3})                     # the keeper's genes have no moment


def test_the_first_touch_genes_are_the_engine_at_neutral():
    for constant in ("TOUCH_LATE_WEIGHT", "FIRST_TIME_BIAS", "FIRST_TOUCH_BIAS", "RECEIVE_OPEN_RAD", "TIMED_RUN_EARLY_TICKS"):
        assert getattr(M.DEFAULT, constant) == getattr(C, constant)
    assert M.make({"body_open": 2.0}).RECEIVE_OPEN_RAD == pytest.approx(C.KICK_CONE_RAD)      # never past his kick cone


def test_a_slot_value_acts_in_its_slot_and_blends_across_the_border(monkeypatch):
    monkeypatch.setattr(M, "NOW", 100)
    team = side(M.make({"zone_size:own_mid": 1.4}))
    at = lambda x, y: M.of(team, man(x, y)).ZONE_RADIUS / C.ZONE_RADIUS
    assert at(17.0, 34.0) == pytest.approx(1.4)          # our third, the middle
    assert at(17.0, 5.0) == pytest.approx(1.0)           # our third, the flank
    assert at(52.0, 34.0) == pytest.approx(1.0)          # the middle third
    assert at(35.0, 34.0) == pytest.approx(1.4 ** 0.5)   # on the border: half and half
    assert 1.0 < at(36.5, 34.0) < at(35.0, 34.0) < at(33.5, 34.0) < 1.4
    assert at(17.0, C.PENALTY_AREA_TOP) == pytest.approx(1.4 ** 0.5)
    away = side(team.mind, direction=-1)                 # the same ground seen from the other end
    assert M.of(away, man(105.0 - 17.0, 34.0)).ZONE_RADIUS == pytest.approx(1.4 * C.ZONE_RADIUS)
    assert M.of(away, man(17.0, 34.0)).ZONE_RADIUS == pytest.approx(C.ZONE_RADIUS)


def test_the_two_flanks_share_their_values():
    for x in (10.0, 50.0, 95.0):
        assert M.place_class((x, 4.0), 1) == M.place_class((x, C.PITCH_WIDTH - 4.0), 1)
    assert len({M.place_class((x, y), 1) for x in (10.0, 52.0, 95.0) for y in (4.0, 34.0)}) == 6


def test_base_and_slot_multiply_and_stay_in_range(monkeypatch):
    monkeypatch.setattr(M, "NOW", 100)
    team = side(M.make({"penetration": 1.5, "penetration:fin_mid": 1.2}))
    assert M.of(team, man(90.0, 34.0)).PENETRATION_WEIGHT == pytest.approx(1.8 * C.PENETRATION_WEIGHT)
    assert M.of(team, man(17.0, 34.0)).PENETRATION_WEIGHT == pytest.approx(1.5 * C.PENETRATION_WEIGHT)
    far = side(M.make({"penetration": 2.0, "penetration:fin_mid": 2.0}))
    assert M.of(far, man(90.0, 34.0)).PENETRATION_WEIGHT == pytest.approx(M.GENE_MAX * C.PENETRATION_WEIGHT)


def test_a_moment_lasts_three_seconds_and_fades(monkeypatch):
    mind = M.make({"penetration:won": 1.5, "danger_press:lost": 1.5})
    here = man(52.0, 34.0)

    def now(tick, **kw):
        monkeypatch.setattr(M, "NOW", tick)
        m = M.of(side(mind, **kw), man(52.0, 34.0))
        return m.PENETRATION_WEIGHT / C.PENETRATION_WEIGHT, m.DANGER_PRESS_GAIN / C.DANGER_PRESS_GAIN

    long_ago = -10 ** 6
    assert now(1000, in_possession=True, won_tick=990, lost_tick=long_ago) == pytest.approx((1.5, 1.0))
    assert now(1000, in_possession=True, won_tick=940, lost_tick=long_ago) == pytest.approx((1.5, 1.0))
    assert now(1000, in_possession=True, won_tick=925, lost_tick=long_ago) == pytest.approx((1.5 ** 0.5, 1.0))
    assert now(1000, in_possession=True, won_tick=910, lost_tick=long_ago) == pytest.approx((1.0, 1.0))
    assert now(1000, in_possession=False, won_tick=long_ago, lost_tick=990) == pytest.approx((1.0, 1.5))
    assert now(1000, in_possession=False, won_tick=990, lost_tick=long_ago) == pytest.approx((1.0, 1.0))


def test_the_tick_notes_who_won_and_lost_the_ball_but_not_at_a_restart():
    from app.engine.factory import build_test_state
    st = build_test_state(seed=1)
    home, away = st.home_team, st.away_team
    a, b = home.players[5], away.players[5]
    st.restart_pause, st.restart_setup, st.kickoff_pending = 0, None, False

    def give(p, tick):
        st.tick = tick
        st.ball.owner_id = p.player_id
        st.ball.last_toucher_team_id = p.team_id
        M.begin_tick(st)

    give(a, 10)                                           # the first holder: nobody has won anything
    assert home.in_possession and home.won_tick < 0 and M.moment_of(home) == 0
    give(b, 50)                                           # taken off him in open play
    assert away.in_possession and away.won_tick == 50 and home.lost_tick == 50
    assert M.moment_of(away) == M.STEPS and M.moment_of(home) == -M.STEPS
    st.restart_pause = 20                                 # a restart hands it back: not a moment
    give(a, 60)
    assert home.in_possession and home.won_tick < 0 and M.moment_of(home) == 0 and M.moment_of(away) == 0


def test_a_sides_own_decision_reads_the_slot_of_the_ball(monkeypatch):
    monkeypatch.setattr(M, "NOW", 7)
    team = side(M.make({"line_drop:own_mid": 0.6}))
    monkeypatch.setattr(M, "BALL", np.array([15.0, 34.0]))
    assert M.of(team).LINE_SHARE == pytest.approx(0.6 * C.LINE_SHARE)
    monkeypatch.setattr(M, "NOW", 8)
    monkeypatch.setattr(M, "BALL", np.array([80.0, 34.0]))
    assert M.of(team).LINE_SHARE == pytest.approx(C.LINE_SHARE)


def test_his_values_are_kept_for_the_tick_and_a_decision_works_them_out_afresh(monkeypatch):
    monkeypatch.setattr(M, "NOW", 3)
    team, p = side(M.make({"zone_size:own_mid": 1.4})), man(17.0, 34.0)
    first = M.of(team, p)
    p.pos = np.array([52.0, 34.0])
    assert M.of(team, p) is first                         # the same tick: kept
    M.enter(team, p)                                      # his decision starts: where he is now
    assert M.cur.ZONE_RADIUS == pytest.approx(C.ZONE_RADIUS)
    monkeypatch.setattr(M, "NOW", 4)
    assert M.of(team, p).ZONE_RADIUS == pytest.approx(C.ZONE_RADIUS)


def test_a_split_mind_survives_pickling_and_a_fixture_carries_it():
    from app.engine.headless import MatchSpec
    from app.engine.models import TeamTactics
    params = {"zone_size": 1.2, "zone_size:own_mid": 1.3, "penetration:won": 0.8}
    m = pickle.loads(pickle.dumps(M.make(params)))
    assert type(m) is M.MindSet and m.off_neutral() == params
    spec = MatchSpec(match_id="m", seed=1, home_name="A", away_name="B", home_tactics=TeamTactics(),
                     away_tactics=TeamTactics(), matchday=1, home_id=1, away_id=2, home_mind=params)
    assert M.make(spec.home_mind).off_neutral() == params
