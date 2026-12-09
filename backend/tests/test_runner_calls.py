"""Runner calls (decisions/runs.py): the off-ball players make the runs and
call for the ball; the carrier leads them along the route they called; the
Team page's arrows bias where they run.

The user, 2026-11-08: "the off ball players make the runs and signal the ball
carrier to pass to them ... higher the attack run slider, the more players
make such runs ... arrows to specify where individual players can run to. They
are not strict but players will "mostly" run in those routes."
"""
import math
import os

os.environ.setdefault("FB_INERTIA", "1")
os.environ.setdefault("FB_GRIP", "1")

import numpy as np
import pytest

from app.engine import game_loop
from app.engine.decisions import runs as R
from app.engine.decisions.candidates import build_candidates
from app.engine.factory import build_test_state
from app.engine.models import TeamTactics
from app.engine.signals import AttackCall, expire_attack_calls

pytestmark = pytest.mark.skipif(not R.RUNNER_CALLS, reason="FB_RUNNER_CALLS=0")


def _play(state, ticks, each=None):
    for _ in range(ticks):
        game_loop.tick(state)
        if each is not None:
            each(state)


def _runners(team):
    return [p for p in team.players if p.attack_call is not None and p.attack_call.spot is not None]


def test_runners_call_for_themselves_and_stay_within_the_budget():
    seen = {"max": {1: 0, 2: 0}, "ticks": 0}
    st = build_test_state(seed=3, home_tactics=TeamTactics(attack_call=0.5),
                          away_tactics=TeamTactics(attack_call=2.0))

    def check(s):
        for team in (s.home_team, s.away_team):
            runners = _runners(team)
            assert all(p.attack_call.sender_id == p.player_id for p in runners)
            assert all(p.position != "GK" for p in runners)
            seen["max"][team.team_id] = max(seen["max"][team.team_id], len(runners))
    _play(st, 2500, check)
    # Budget = int(2 x Attack runs + 0.5): 1 at 0.5, 4 at 2.0.
    assert seen["max"][1] <= 1
    assert 2 <= seen["max"][2] <= 4


def test_the_slider_sets_how_many_run():
    def mean_runners(setting):
        st = build_test_state(seed=5, home_tactics=TeamTactics(attack_call=setting),
                              away_tactics=TeamTactics(attack_call=setting))
        n = [0, 0]

        def count(s):
            team, _ = R.team_in_possession(s)
            if team is not None:
                n[0] += len(_runners(team)); n[1] += 1
        _play(st, 2000, count)
        return n[0] / max(1, n[1])
    low, high = mean_runners(0.5), mean_runners(2.0)
    assert high > low + 0.8


def test_no_runs_for_the_side_without_the_ball():
    st = build_test_state(seed=7)
    bad = [0]

    def check(s):
        # As the next decisions will see it: possession changes mid-tick, and
        # the expiry runs first thing in the next one (the measurement trap in
        # signals.expire_attack_calls -- never judge calls at end-of-tick).
        expire_attack_calls(s)
        owner = s.get_ball_owner()
        if owner is None:
            return
        other = s.away_team if owner.team_id == s.home_team.team_id else s.home_team
        bad[0] += len(_runners(other))
    _play(st, 2000, check)
    assert bad[0] == 0


def test_the_carrier_leads_a_caller_along_his_route_from_a_standstill():
    st = build_test_state(seed=1)
    carrier = st.home_team.players[6]
    runner = st.home_team.players[9]
    st.ball.pos = carrier.pos.copy(); st.ball.owner_id = carrier.player_id
    carrier.has_ball = True
    runner.velocity = np.zeros(2)
    spot = runner.pos + np.array([15.0, -8.0])
    runner.attack_call = AttackCall(sender_id=runner.player_id, team_id=runner.team_id,
                                    emitted_tick=st.tick, spot=spot, best_tick=st.tick)
    leads = [c for c in build_candidates(carrier, st)
             if c.recipient_id == runner.player_id and c.is_runway and not c.is_cross]
    assert leads, "a standing caller still gets runway balls along his route"
    # Toward his spot as held onside (signals.join_spot_now).
    aim = R.calling_spot(runner, st)
    d = (aim - runner.pos) / np.linalg.norm(aim - runner.pos)
    for c in leads:
        off = c.target - runner.pos
        assert abs(off[0] * d[1] - off[1] * d[0]) < 0.5    # on the route line
        assert off @ d > 0.0


def test_an_arrow_makes_him_mostly_run_that_way():
    def share_near_arrow(with_arrow):
        tactics = TeamTactics(attack_call=1.5)
        if with_arrow:
            tactics.custom_runs = ((10, 18.0, 22.0),)        # CF slot: out to the right flank
        st = build_test_state(seed=11, home_tactics=tactics)
        team = st.home_team
        cf = team.players[10]
        near = [0, 0]

        def look(s):
            call = cf.attack_call
            if call is None or call.spot is None or call.emitted_tick != s.tick - 1:
                return
            start, end = R.arrow_segment(cf, team, s, (18.0 * team.direction, 22.0 * team.direction))
            d = R._segment_distance(call.spot[None, :], start, end)[0]
            near[0] += d <= 7.0; near[1] += 1
        _play(st, 4000, look)
        return near[0] / max(1, near[1]), near[1]
    free, n_free = share_near_arrow(False)
    told, n_told = share_near_arrow(True)
    assert n_told >= 5
    assert told > free + 0.2


def test_arrows_are_stored_shown_and_cleared():
    from app.api.routes import tournament as routes
    from app.db.schemas import TournamentCreate, TournamentTacticsUpdate
    from app.engine.formations import FORMATIONS
    from fastapi import HTTPException

    dto = routes.create(TournamentCreate(seed=4, user_team_index=2))
    uid = dto.user_team_id
    me = next(t for t in dto.teams if t.is_user)
    p = me.squad[9]
    dto = routes.set_tactics(TournamentTacticsUpdate(
        team_id=uid, set_run={"slot": 9, "x": p.x + 12.0, "y": p.y - 5.0}))
    me = next(t for t in dto.teams if t.is_user)
    assert me.squad[9].run_dx == pytest.approx(12.0, abs=0.05)
    assert me.squad[9].run_dy == pytest.approx(-5.0, abs=0.05)
    assert me.tactics.custom_runs == [[9.0, 12.0, -5.0]]
    # A tiny drag removes it; the keeper makes no runs.
    dto = routes.set_tactics(TournamentTacticsUpdate(
        team_id=uid, set_run={"slot": 9, "x": p.x + 0.5, "y": p.y}))
    assert next(t for t in dto.teams if t.is_user).squad[9].run_dx is None
    with pytest.raises(HTTPException):
        routes.set_tactics(TournamentTacticsUpdate(
            team_id=uid, set_run={"slot": 0, "x": 30.0, "y": 34.0}))
    # Clear one, and a new shape clears them all.
    routes.set_tactics(TournamentTacticsUpdate(
        team_id=uid, set_run={"slot": 9, "x": p.x + 12.0, "y": p.y}))
    dto = routes.set_tactics(TournamentTacticsUpdate(team_id=uid, clear_run=9))
    assert next(t for t in dto.teams if t.is_user).tactics.custom_runs == []
    routes.set_tactics(TournamentTacticsUpdate(
        team_id=uid, set_run={"slot": 9, "x": p.x + 12.0, "y": p.y}))
    other = next(f for f in FORMATIONS if f != me.tactics.formation)
    dto = routes.set_tactics(TournamentTacticsUpdate(team_id=uid, formation=other))
    assert next(t for t in dto.teams if t.is_user).tactics.custom_runs == []


def test_an_arrow_turns_round_with_the_team():
    st = build_test_state(seed=2, home_tactics=TeamTactics(custom_runs=((9, 10.0, 4.0),)),
                          away_tactics=TeamTactics(custom_runs=((9, 10.0, 4.0),)))
    home = R.arrows_of(st.home_team)[st.home_team.players[9].player_id]
    away = R.arrows_of(st.away_team)[st.away_team.players[9].player_id]
    assert home == (10.0, 4.0) and away == (-10.0, -4.0)
