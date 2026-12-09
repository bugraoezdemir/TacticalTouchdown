"""Minds: per-side values for the engine's judgement constants (decisions/mind.py, workplan 8.10)."""
import pickle
from types import SimpleNamespace

import pytest

from app.engine import constants as C
from app.engine.decisions import mind as M


def test_the_default_mind_is_the_engine_as_it_is():
    for constant in M.CONSTANTS:
        assert getattr(M.DEFAULT, constant) == M.base(constant)
        assert type(getattr(M.DEFAULT, constant)) is type(M.base(constant))
    assert M.DEFAULT.off_neutral() == {}
    assert len(M.GENE_NAMES) == 106         # 66 + 11 defending + 4 clearing + 2 first-touch physics (2026-11-17) + 14 through balls (2026-11-28) + last_line and 8 for runs in behind, crossing ground and lofted through balls (2026-11-29)


def test_nothing_off_neutral_makes_no_mind():
    assert M.make(None) is None
    assert M.make({}) is None
    assert M.make({"pass_worth": 1.0}) is None


def test_a_gene_scales_its_constant_and_leaves_the_others():
    m = M.make({"penetration": 2.0})
    assert m.PENETRATION_WEIGHT == pytest.approx(2.0 * C.PENETRATION_WEIGHT)
    assert m.GOALSIDE_WEIGHT == C.GOALSIDE_WEIGHT
    both = M.make({"mark_standoff": 0.5})              # one gene, two constants
    assert both.MARK_STANDOFF_NEAR == pytest.approx(0.5 * C.MARK_STANDOFF_NEAR)
    assert both.MARK_STANDOFF_FAR == pytest.approx(0.5 * C.MARK_STANDOFF_FAR)


def test_genes_stay_in_range_and_values_stay_sound():
    m = M.make({"funnel": 9.0, "box_from": 9.0, "gk_hold": 0.1, "open_carry": 0.5, "pass_worth": 2.0})
    assert m.genes["funnel"] == M.GENE_MAX and m.genes["gk_hold"] == M.GENE_MIN
    assert m.NARROW_SHARE <= 0.9                        # the narrow call never folds the shape onto one line
    assert m.BOX_ATTACK_FROM < C.BOX_ATTACK_FULL        # no division by zero in the box roles
    assert isinstance(m.GK_HOLD_TICKS, int) and m.GK_HOLD_TICKS >= 1
    assert m.CLEAR_PATH_BONUS == pytest.approx(1.0 + 0.5 * (C.CLEAR_PATH_BONUS - 1.0))   # a bonus stays a bonus
    assert m.PASS_CONTINUATION_DISCOUNT <= 1.0
    with pytest.raises(KeyError):
        M.make({"no_such_gene": 1.5})


def test_a_player_decides_with_his_own_mind_else_his_captains():
    captain, own = M.make({"pass_worth": 0.8}), M.make({"pass_worth": 1.1})
    team = SimpleNamespace(mind=captain)
    assert M.of(team) is captain
    assert M.of(team, SimpleNamespace(mind=None)) is captain
    assert M.of(team, SimpleNamespace(mind=own)) is own
    assert M.of(SimpleNamespace(mind=None)) is M.DEFAULT
    M.enter(team)
    assert M.cur is captain
    M.enter(SimpleNamespace(mind=None))
    assert M.cur is M.DEFAULT


def test_a_mind_survives_pickling():
    m = pickle.loads(pickle.dumps(M.make({"zone_size": 1.3, "gk_sweep": 0.7})))
    assert m.genes["zone_size"] == 1.3 and m.ZONE_RADIUS == pytest.approx(1.3 * C.ZONE_RADIUS)


def test_a_match_spec_carries_the_minds():
    from app.engine.headless import MatchSpec
    from app.engine.models import TeamTactics
    spec = MatchSpec(match_id="m", seed=1, home_name="A", away_name="B", home_tactics=TeamTactics(),
                     away_tactics=TeamTactics(), matchday=1, home_id=1, away_id=2, home_mind={"waiting": 1.5})
    assert spec.home_mind == {"waiting": 1.5} and spec.away_mind is None
