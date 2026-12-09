"""Through balls as mind values (2026-11-28): 13 genes, group "through balls", neutral = the engine as it was."""
import math

from app.engine import constants as C
from app.engine.decisions import mind as M

NEW = ("through_worth", "through_trust", "through_line", "through_lane", "through_carry", "through_headstart",
       "through_caught", "through_loft", "through_clip", "lead_length", "lead_late", "ball_ahead", "ball_across",
       "through_react")


def test_the_group_is_there_and_at_the_end():
    assert tuple(g for g in M.GENE_NAMES if M.GENES[g][0] == "through balls")[:len(NEW)] == NEW   # four more follow (2026-11-29)
    assert M.GENE_NAMES[83:83 + len(NEW)] == NEW      # the first 83 genes keep their places
    assert all(M.MOMENT_OF[g] == "won" for g in NEW)


def test_neutral_is_the_engine():
    m = M.Mind()
    assert m.THROUGH_WORTH == 1.0 and m.THROUGH_READ_SHIFT == 0.0 and m.THROUGH_REACT_TICKS == 0.0
    assert m.THROUGH_LOFT_TASTE == 1.0 and m.THROUGH_CLIP_TASTE == 1.0
    assert m.THROUGH_BEYOND_M == C.THROUGH_BEYOND_M and m.THROUGH_SHOT_FROM_M == C.THROUGH_SHOT_FROM_M
    assert m.THROUGH_LANE_FRACTION == C.RECEPTION_FROM_FRACTION
    assert m.THROUGH_FREE_TAU == C.CROSS_FREE_TAU and m.THROUGH_FREE_FLOOR == C.CROSS_FREE_FLOOR
    assert m.RUNWAY_MAX_LEAD == C.RUNWAY_MAX_LEAD and m.RUNWAY_LATE_TOLERANCE == C.RUNWAY_LATE_TOLERANCE
    assert m.RUNWAY_ARRIVE_MARGIN == C.RUNWAY_ARRIVE_MARGIN and m.RUNWAY_CROSS_MARGIN == C.RUNWAY_CROSS_MARGIN


def test_a_gene_moves_its_value_within_bounds():
    m = M.Mind({"through_worth": 2.0, "through_trust": 2.0, "through_line": 0.5, "through_lane": 2.0,
                "through_carry": 0.5, "lead_length": 2.0, "ball_ahead": 0.5})
    assert m.THROUGH_WORTH == 2.0
    assert math.isclose(m.THROUGH_READ_SHIFT, C.THROUGH_READ_SPAN)             # one span up
    assert math.isclose(m.THROUGH_BEYOND_M, C.THROUGH_BEYOND_M - C.THROUGH_BEYOND_SPAN)
    assert m.THROUGH_LANE_FRACTION == 1.0                                      # a share stays a share
    assert math.isclose(m.THROUGH_SHOT_FROM_M, C.THROUGH_SHOT_FROM_M / 2.0)
    assert m.RUNWAY_MAX_LEAD == 2.0 * C.RUNWAY_MAX_LEAD
    assert m.RUNWAY_ARRIVE_MARGIN == 0.5                                       # its lower bound


def test_last_line_is_neutral_at_one_and_moves_a_forwards_station_up():
    """2026-11-29: a forward's station on the shoulder of the last defender (SHOULDER_SHARE)."""
    assert M.GENE_NAMES[97] == "last_line" and M.GENES["last_line"][0] == "runs"
    assert M.Mind({}).SHOULDER_SHARE == 0.0
    assert math.isclose(M.Mind({"last_line": 2.0}).SHOULDER_SHARE, 1.0 / 3.0)       # the game keeps a gene within 0.5..2
    assert math.isclose(M.Mind({"last_line": 8.0}).SHOULDER_SHARE, 1.0 / 3.0)
    assert 0.0 < M.Mind({"last_line": 1.5}).SHOULDER_SHARE < 1.0 / 3.0
    assert M.Mind({"last_line": 0.5}).SHOULDER_SHARE == 0.0          # never below the engine's station


def test_the_genes_of_2026_11_29_follow_in_order_and_are_neutral_at_one():
    """Runs in behind, crossing ground, lofted through balls, the worth of being behind the defence: every one of them
    leaves the engine's value alone at 1 and moves it at its upper end."""
    from app.engine import constants as C
    assert M.GENE_NAMES[98:] == ("behind_space", "behind_depth", "run_hold", "through_cross", "cross_ground", "loft_trust",
                                 "loft_deeper", "through_behind")
    plain = M.Mind({})
    for name in M.GENE_NAMES[98:]:
        for spec in M.GENES[name][2]:
            assert getattr(plain, spec[0]) == getattr(C, spec[0]), (name, spec[0])
            assert getattr(M.Mind({name: 8.0}), spec[0]) != getattr(C, spec[0]), (name, spec[0])
