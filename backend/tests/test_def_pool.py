"""Defending as weighted options (workplan 8.12; the user, 2026-11-16): the carrier's view, the scored pool and its
choke, and the goal funnel as part of the shape call. Decided by the user: the scored pool is the new neutral, judged
on what the carrier can still do; defenders decide one by one, hearing who has already engaged."""
import numpy as np
import pytest

from app.engine.factory import build_test_state
from app.engine.decisions import carrier_view, def_pool, mind as M, off_ball as OB, on_ball, shape_call


def _scene(defender_spots, attacker_spots, carrier_spot, carrier_velocity=(0.0, 0.0)):
    """Home defends the goal at its own end, away attacks it; everyone not placed is parked far upfield."""
    state = build_test_state()
    home, away = state.home_team, state.away_team
    gx = 0.0 if home.direction == 1 else 105.0
    flip = lambda x, y: np.array([abs(gx - x), y], float)
    for p in state.all_players():
        p.has_ball = False
        p.velocity = np.zeros(2)
    oh = [p for p in home.players if p.position != "GK"]
    oa = [p for p in away.players if p.position != "GK"]
    for p in oh + oa:
        p.pos = flip(95.0, 5.0 + 3.0 * (p.player_id % 20))
    named = {}
    for name, (x, y) in defender_spots.items():
        p = oh.pop(0); p.pos = flip(x, y); named[name] = p
    for name, (x, y) in attacker_spots.items():
        p = oa.pop(0); p.pos = flip(x, y); named[name] = p
    carrier = oa.pop(0)
    carrier.pos = flip(*carrier_spot)
    carrier.velocity = np.array(carrier_velocity, float) * (-1 if gx else 1)
    carrier.has_ball = True
    state.ball.pos = carrier.pos.copy()
    state.ball.owner_id = carrier.player_id
    named["carrier"] = carrier
    return state, named


def test_off_by_default_and_the_values_are_neutral():
    assert def_pool.DEF_POOL is True             # the new neutral in this copy (the user, 2026-11-16)
    assert "mark_other" not in def_pool.KINDS
    for g in ("press_worth", "choke_worth", "cut_worth", "mark_worth", "hold_worth", "recover_worth",
              "cover_worth", "reach_doubt", "outlet_read", "rule_trust"):
        assert M.GENES[g][0] == "defending"
        assert getattr(M.DEFAULT, M.GENES[g][2][0][0]) == 1.0


def test_the_carrier_leaves_his_scored_options_for_the_defenders():
    state, n = _scene({"cb": (20, 34)}, {"st": (18, 40)}, (30, 30))
    carrier_view.clear()
    on_ball.on_ball_decision(n["carrier"], state)
    defending = state.home_team.team_id
    view = carrier_view.of_opponents(state, defending)
    assert view is not None and view.carrier_id == n["carrier"].player_id and view.options
    assert all(o.w == pytest.approx(o.p * o.v) for o in view.options)
    assert [o.w for o in view.options] == sorted((o.w for o in view.options), reverse=True)
    assert carrier_view.of_opponents(state, state.away_team.team_id) is None      # not his own side's
    state.tick += carrier_view.MAX_AGE_TICKS + 1
    assert carrier_view.of_opponents(state, defending) is None                      # stale
    other = build_test_state()
    other.tick = view.tick
    assert carrier_view.of_opponents(other, defending) is None                      # another match


def test_a_man_on_the_path_before_the_carrier_acts_takes_the_option_away():
    O = carrier_view.Option
    opts = [O("dribble", np.zeros(2), np.array([8.0, 0.0]), 0.8, 0.2, 0.16, None, False, 0.25),
            O("pass", np.zeros(2), np.array([20.0, 0.0]), 0.7, 0.3, 0.21, 7, True, 0.6)]
    paths = def_pool._Paths(opts)
    on_it = paths.block(np.array([4.0, 0.0]), t=5.0)
    assert on_it[0] > 0.8                                   # standing on the carry's way, in time
    assert on_it[1] == 0.0                                  # the ball in the air passes over him there
    assert paths.block(np.array([4.0, 6.0]), t=5.0)[0] < 0.05          # off the path
    assert paths.block(np.array([4.0, 0.0]), t=200.0)[0] < 0.05        # far too late
    at_landing = paths.block(np.array([20.0, 0.0]), t=5.0)
    assert at_landing[1] > 0.8                              # where it comes down
    w = np.array([0.1, 0.3, 0.2])
    assert def_pool._threat(w, 50.0) == pytest.approx(0.3, rel=0.05)    # reading only the likeliest
    assert def_pool._threat(w, 1.0) == pytest.approx(0.6)               # counting them all


def test_the_pool_decides_one_by_one_and_a_second_man_takes_an_exit(monkeypatch):
    """A carrier 25 m out with a mate to his side; three defenders. The first commits to him; the next hears it."""
    monkeypatch.setattr(def_pool, "DEF_POOL", True)
    state, n = _scene({"d1": (22, 30), "d2": (20, 38), "d3": (16, 26)}, {"st": (14, 40), "w": (24, 48)},
                      (27, 32), carrier_velocity=(-0.15, 0.0))
    carrier_view.clear()
    on_ball.on_ball_decision(n["carrier"], state)
    chosen = []
    def_pool.HOOK = lambda player, st, pool, best, u: chosen.append((player.player_id, best.kind))
    try:
        committed = []
        for name in ("d1", "d2", "d3"):
            a = OB.off_ball_decision(n[name], state, committed)
            committed.append((n[name].player_id, a.target_pos))
    finally:
        def_pool.HOOK = None
    kinds = [k for _, k in chosen]
    assert len(kinds) == 3
    assert "press" in kinds                                  # somebody closes him
    assert kinds.count("press") < 3                          # not all three run at him


def test_the_narrow_call_tightens_the_shape_across_and_only_when_called(monkeypatch):
    """The user, 2026-11-16: "make it narrow only, turn it also into a call that simply makes defense tighter toward
    the middle. Unless called has no effect." """
    from app.engine import constants as C
    monkeypatch.setattr(shape_call, "SHAPE_FUNNEL", True)
    state, n = _scene({"d1": (18, 30), "d2": (18, 38)}, {"st": (10, 34), "w": (14, 46)}, (20, 30))
    team = state.home_team
    call = shape_call.make_call(state, team)
    assert call.narrow == pytest.approx(C.NARROW_SHARE)     # danger near our goal: called
    plain = shape_call.ShapeCall(**{f: getattr(call, f) for f in call.__slots__ if f != "narrow"})
    assert plain.narrow == 0.0
    for p in (q for q in team.players if q.position != "GK"):
        a = shape_call._station(p, call, team)
        b = shape_call._station(p, plain, team)
        assert a[0] == pytest.approx(b[0])                   # the depth is the call's
        assert abs(a[1] - 34.0) == pytest.approx(abs(b[1] - 34.0) * (1.0 - C.NARROW_SHARE))
    far, _ = _scene({"d1": (40, 30)}, {"st": (60, 34)}, (80, 30))
    assert shape_call.make_call(far, far.home_team).narrow == 0.0           # no danger: not called
    # Kept while the danger has not clearly fallen.
    from app.engine.decisions import off_ball
    level = off_ball._danger_level(state, team, 0.0 if team.direction == 1 else 105.0)
    monkeypatch.setattr(C, "NARROW_RELEASE", 0.0)
    assert shape_call.make_call(far, far.home_team, previous=call).narrow > 0.0
    monkeypatch.setattr(shape_call, "SHAPE_FUNNEL", False)
    assert shape_call.make_call(state, team).narrow == 0.0
