"""Richer crossing and the shape of runs as mind values (the user, 2026-11-15): "The cross seems too fixed. We need
to add parameters there. It should be richer. The shape of runs is also a feature that can affect the outcome a lot.
It should also be parameterised and optimised." Two new groups of values, each neutral at 1.0."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from app.engine import constants as C
from app.engine.decisions import mind as M

CROSSING = ("cross_depth", "byline_pull", "low_cross", "float_cross", "cross_loft", "loft_choice", "finisher_freedom", "crowd_cross",
            "near_post", "far_post", "cut_back", "box_depth", "box_spread", "box_numbers", "late_arrival", "cross_blind", "cross_pace")
RUNS = ("run_length", "run_reach", "diagonal_runs", "inside_runs", "run_behind", "run_space", "run_lane", "run_spacing",
        "run_persistence", "run_bend")


def side(mind=None, direction=1):
    return SimpleNamespace(mind=M.make(mind), direction=direction, team_id=1)


def man(x, y):
    return SimpleNamespace(mind=None, pos=np.array([x, y], float), player_id=7)


def test_two_new_groups_and_every_new_value_is_the_engine_at_neutral():
    groups = {g: [n for n in M.GENE_NAMES if M.GENES[n][0] == g] for g in ("crossing", "runs")}
    assert tuple(groups["crossing"]) == CROSSING and tuple(groups["runs"]) == RUNS
    assert len(M.GENE_NAMES) == 66 and len(M.PARAMS) == 66 + 66 * 6 + 62
    assert all(M.MOMENT_OF[g] == "won" for g in CROSSING + RUNS)
    d = M.DEFAULT
    assert (d.CROSS_FROM, d.CROSS_WHIP_DEG, d.CROSS_FLOAT_DEG, d.CROSS_LOFTS) == (C.CROSS_FROM, C.CROSS_WHIP_DEG, C.CROSS_FLOAT_DEG, 2)
    assert (d.CROSS_BYLINE_PULL, d.BOX_HOLD_OFF, d.JOIN_BEND) == (0.0, 0.0, 0.0)
    assert (d.BOX_NUMBERS, d.JOIN_WAIT_TICKS, d.RUN_CLAIM_RADIUS) == (4, C.JOIN_WAIT_TICKS, C.RUN_CLAIM_RADIUS)
    for one in ("CROSS_LOW_WORTH", "CROSS_FLOAT_WORTH", "BOX_NEAR_POST", "BOX_FAR_POST", "BOX_CUT_BACK", "BOX_DEPTH_SCALE",
                "BOX_SPREAD_SCALE", "JOIN_LENGTH_SCALE", "JOIN_DIAGONAL", "JOIN_INSIDE", "JOIN_BEHIND", "JOIN_SPACE_EXP", "JOIN_LANE_EXP"):
        assert getattr(d, one) == 1.0


def test_a_shifted_value_moves_one_span_either_way_and_stays_sound():
    assert M.make({"cross_depth": 2.0}).CROSS_FROM == pytest.approx(C.CROSS_FROM + C.CROSS_FROM_SPAN)
    assert M.make({"cross_depth": 0.5}).CROSS_FROM == pytest.approx(C.CROSS_FROM - C.CROSS_FROM_SPAN)
    assert M.make({"byline_pull": 2.0}).CROSS_BYLINE_PULL == pytest.approx(C.CROSS_BYLINE_SPAN)
    assert M.make({"run_bend": 0.5}).JOIN_BEND == pytest.approx(-C.JOIN_BEND_SPAN)
    assert M.make({"late_arrival": 2.0}).BOX_HOLD_OFF == pytest.approx(C.BOX_HOLD_SPAN)
    assert M.make({"late_arrival": 0.5}).BOX_HOLD_OFF == 0.0            # he cannot wait behind... less than not at all
    both = M.make({"cross_loft": 1.5})                                   # one value, both lofts
    assert both.CROSS_WHIP_DEG == pytest.approx(27.0) and both.CROSS_FLOAT_DEG == pytest.approx(48.0)
    assert M.make({"cross_loft": 2.0}).CROSS_FLOAT_DEG == 50.0 and M.make({"cross_loft": 0.5}).CROSS_FLOAT_DEG == 22.0
    assert M.make({"run_persistence": 2.0}).JOIN_WAIT_TICKS == 2 * C.JOIN_WAIT_TICKS


def test_he_weighs_as_many_lofts_as_his_mind_says():
    from app.engine.decisions.candidates import _cross_lofts
    him = man(90.0, 5.0)
    assert _cross_lofts(him, side()) == (C.CROSS_WHIP_DEG, C.CROSS_FLOAT_DEG)
    four = _cross_lofts(him, side({"loft_choice": 2.0}))
    assert len(four) == 4 and four[0] == C.CROSS_WHIP_DEG and four[-1] == pytest.approx(C.CROSS_FLOAT_DEG)
    assert all(b > a for a, b in zip(four, four[1:]))
    assert _cross_lofts(him, side({"loft_choice": 0.5})) == ((C.CROSS_WHIP_DEG + C.CROSS_FLOAT_DEG) / 2.0,)
    high = _cross_lofts(him, side({"cross_loft": 1.5, "loft_choice": 1.5}))
    assert len(high) == 3 and high[0] == pytest.approx(27.0) and high[-1] == pytest.approx(48.0)


def test_the_cross_zone_starts_where_his_mind_puts_it():
    from app.engine.decisions.candidates import _in_cross_zone
    him = man(62.0, 5.0)
    assert not _in_cross_zone(him, side())
    assert _in_cross_zone(him, side({"cross_depth": 0.6}))               # an early crosser
    late = man(80.0, 5.0)
    assert _in_cross_zone(late, side()) and not _in_cross_zone(late, side({"cross_depth": 2.0}))
    assert not _in_cross_zone(man(95.0, 30.0), side({"cross_depth": 0.5}))   # the middle is never the flank


def test_the_box_spots_follow_the_mind():
    from app.engine.decisions.off_ball import box_slots, box_spot_weight
    plain = box_slots(M.DEFAULT)
    assert [(r, d, a) for r, d, a, _ in plain] == list(C.BOX_SLOTS) and all(w == 1.0 for *_, w in plain)
    doubts = box_slots(M.make({"near_post": 0.6}))
    assert [r for r, *_ in doubts] == ["penalty spot", "far post", "cut-back", "near post"]
    trusts = box_slots(M.make({"far_post": 1.5}))
    assert [r for r, *_ in trusts][0] == "far post"
    assert [r for r, *_ in box_slots(M.make({"box_numbers": 0.5}))] == ["penalty spot", "near post"]
    five = box_slots(M.make({"box_numbers": 1.3}))
    assert len(five) == 5 and five[-1][0] == "edge of the box"
    deep = {r: (d, a) for r, d, a, _ in box_slots(M.make({"box_depth": 1.5, "box_spread": 2.0}))}
    assert deep["near post"] == (pytest.approx(C.PITCH_LENGTH - 9.0), pytest.approx(8.0))
    assert deep["far post"][1] == pytest.approx(-10.0)
    team = side()
    m = M.make({"far_post": 1.6, "cut_back": 0.7})
    y = C.PITCH_WIDTH / 2.0
    assert box_spot_weight(np.array([99.0, y - 5.0]), team, 60.0, m) == pytest.approx(1.6)   # ball on the high-y side
    assert box_spot_weight(np.array([87.0, y + 7.0]), team, 60.0, m) == pytest.approx(0.7)
    assert box_spot_weight(np.array([75.0, y]), team, 60.0, m) == 1.0
    assert box_spot_weight(np.array([99.0, y - 5.0]), team, 60.0, M.DEFAULT) == 1.0


def test_a_cross_is_worth_what_his_taste_makes_of_it():
    from app.engine.decisions.on_ball import _cross_taste
    y = C.PITCH_WIDTH / 2.0
    him = man(100.0, 4.0)
    ground = SimpleNamespace(vz=0.0, speed=1.0, target=np.array([94.0, y]))
    whipped = SimpleNamespace(vz=math.tan(math.radians(18.0)), speed=1.0, target=np.array([94.0, y]))
    floated = SimpleNamespace(vz=math.tan(math.radians(32.0)), speed=1.0, target=np.array([94.0, y]))
    assert _cross_taste(ground, him, side()) == 1.0 and _cross_taste(floated, him, side()) == 1.0
    t = side({"low_cross": 1.5, "float_cross": 0.6})
    assert _cross_taste(ground, him, t) == pytest.approx(1.5)
    assert _cross_taste(whipped, him, t) == pytest.approx(1.0)
    assert _cross_taste(floated, him, t) == pytest.approx(0.6)
    by = side({"byline_pull": 2.0})                                      # he is 30 of the 35 m to the goal line
    assert _cross_taste(ground, him, by) == pytest.approx(1.0 + C.CROSS_BYLINE_SPAN * 30.0 / 35.0)
    assert _cross_taste(ground, man(70.0, 4.0), by) == pytest.approx(1.0)


def test_the_taste_in_runs_is_read_from_the_run_itself():
    from app.engine.decisions.runs import _run_shape
    him = man(60.0, 20.0)                                                # left of the middle (y 34)
    pts = np.array([[70.0, 20.0],                                        # straight
                    [60.0 + 10 * math.cos(math.radians(30)), 20.0 + 10 * math.sin(math.radians(30))],   # 30 degrees, inside
                    [60.0 + 10 * math.cos(math.radians(60)), 20.0 - 10 * math.sin(math.radians(60))]])  # 60 degrees, outside
    team = side()
    assert list(_run_shape(him, pts, team, None, M.DEFAULT)) == [1.0, 1.0, 1.0]
    d = _run_shape(him, pts, team, None, M.make({"diagonal_runs": 2.0}))
    assert d == pytest.approx([1.0, math.sqrt(2.0), 2.0])
    i = _run_shape(him, pts, team, None, M.make({"inside_runs": 2.0}))
    assert i == pytest.approx([1.0, math.sqrt(2.0), 0.5])


def test_a_bent_run_goes_through_a_point_to_the_side(monkeypatch):
    from app.engine.decisions.runs import _bend_point
    from app.engine import signals
    him = man(50.0, 20.0)
    spot = np.array([70.0, 20.0])
    assert _bend_point(him, spot, side()) is None                        # the engine: straight
    out = _bend_point(him, spot, side({"run_bend": 2.0}))                # out: toward the nearer touchline (y 0)
    assert out == pytest.approx([60.0, 20.0 - C.JOIN_BEND_SPAN * 20.0])
    inn = _bend_point(him, spot, side({"run_bend": 0.5}))
    assert inn == pytest.approx([60.0, 20.0 + C.JOIN_BEND_SPAN * 20.0])
    assert _bend_point(him, np.array([55.0, 20.0]), side({"run_bend": 2.0})) is None   # too short to bend
    # He heads for the middle point until he is at it or past it, then for his spot.
    monkeypatch.setattr(signals, "join_spot_now", lambda call, state: spot)
    call = SimpleNamespace(via=out.copy())
    assert signals.run_target_now(him, call, None) == pytest.approx(out)
    assert signals.run_target_now(man(60.5, 14.0), call, None) == pytest.approx(spot) and call.via is None


def test_the_runs_on_offer_scale_with_his_mind(monkeypatch):
    from app.engine import offside
    from app.engine.decisions import playmaking
    monkeypatch.setattr(offside, "onside_limit", lambda state, team: 100.0)
    him = man(50.0, 34.0)
    reach = lambda spots: max(float(np.hypot(*(s - him.pos))) for s in spots)
    plain = playmaking._run_spots(him, None, side())
    longer = playmaking._run_spots(him, None, side({"run_length": 1.5}))
    assert reach(plain) == pytest.approx(50.0)                           # the run to the offside line
    straight = lambda spots: sorted(float(s[0]) for s in spots if abs(float(s[1]) - 34.0) < 1e-9)[:3]
    assert straight(plain) == pytest.approx([56.0, 60.0, 68.0]) and straight(longer) == pytest.approx([59.0, 65.0, 77.0])


def test_a_match_with_every_new_value_far_from_neutral_plays_and_counts(monkeypatch):
    import app.engine.game_loop as gl
    from app.engine import tournament as T
    from app.engine.headless import MatchSpec, simulate
    from app.engine.models import TeamTactics
    monkeypatch.setattr(gl, "HALF_LENGTH_TICKS", 600)
    rng = np.random.default_rng(3)
    wild = lambda: {g: float(rng.choice([0.5, 0.62, 1.6, 2.0])) for g in CROSSING + RUNS}
    home = dict(wild(), **{"box_numbers:fin_flank": 1.4, "run_bend:mid_flank": 0.6, "cross_loft:won": 1.3})
    spec = MatchSpec(match_id="wild", seed=11, home_name="A", away_name="B", home_tactics=TeamTactics(crossing=2.0, wing_attacks=2.0),
                     away_tactics=TeamTactics(crossing=2.0, wing_attacks=2.0), matchday=1, home_id=1, away_id=2,
                     home_mind=home, away_mind=wild())
    r = simulate(spec, 200_000, None, T.REACTIVE)
    assert r.ticks >= 1200
    for s in (r.stats.home, r.stats.away):
        assert s.runs > 0 and s.run_passes_completed <= s.run_passes <= s.passes
        assert s.cross_goals <= s.cross_shots <= s.shots and s.cross_goals <= s.goals
        assert s.crosses_completed <= s.crosses
