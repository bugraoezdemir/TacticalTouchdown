"""Goal kicks and throw-ins taken on the run (restart_runs).

The user, 2026-11-08: "when game stops via goal kick, all players must rush
to their positions while gk rushes to start the game. But gk only does the
kick when there is no danger - nobody is too close to him to interrupt. So he
can wait. With touch in it is the same principle. It of course takes some
time for a player to go and get the ball to use touch in. In that period, all
players rush to their locations."
"""
import os

os.environ.setdefault("FB_INERTIA", "1")
os.environ.setdefault("FB_GRIP", "1")

import numpy as np
import pytest

from app.engine import restart_runs as RR
from app.engine.constants import DEAD_BALL_TICKS
from app.engine.factory import build_test_state
from app.engine.game_loop import tick
from app.engine.physics import in_penalty_area, resolve_possession

pytestmark = pytest.mark.skipif(not RR.RESTART_RUNS, reason="FB_RESTART_RUNS=0")


def _out(state, team_id, pos):
    state.ball.owner_id = None
    for p in state.all_players():
        p.has_ball = False
    state.ball.last_toucher_team_id = team_id
    state.ball.pos = np.array(pos, dtype=float)
    resolve_possession(state)
    for _ in range(DEAD_BALL_TICKS):
        tick(state)


def _play_until_live(state, limit=RR.RESTART_MAX_WAIT_TICKS + 10):
    """Tick through the setup; return the largest step anybody made in one tick."""
    biggest = 0.0
    for _ in range(limit):
        if state.restart_setup is None:
            break
        before = {p.player_id: p.pos.copy() for p in state.all_players()}
        tick(state)
        for p in state.all_players():
            biggest = max(biggest, float(np.hypot(*(p.pos - before[p.player_id]))))
    return biggest


def test_goal_kick_keeper_runs_to_the_ball_and_waits_for_his_box_to_clear():
    st = build_test_state(seed=0)
    # Away attacks leftward; three of them are camped in home's box when it goes out.
    away = st.away_team.players
    for p, y in zip(away[8:11], (26.0, 34.0, 42.0)):
        p.pos = np.array([7.0, y])
    keeper = next(p for p in st.home_team.players if p.position == "GK")
    keeper.pos = np.array([12.0, 45.0])            # off his line when it went out
    _out(st, st.away_team.team_id, [-1.0, 20.0])
    setup = st.restart_setup
    assert setup is not None and setup.kind == "goal_kick" and setup.taker_id == keeper.player_id
    # Nobody is teleported: the keeper is where he was and runs to the ball.
    assert float(np.hypot(*(keeper.pos - np.array([12.0, 45.0])))) < 1e-6
    biggest = _play_until_live(st)
    fastest = max(p.speed for p in st.all_players())
    assert biggest <= fastest + 0.35            # a run (+ a body push at most), never a jump
    assert st.restart_setup is None
    kind, took, forced = st.restart_waits[-1]
    assert kind == "goal_kick" and not forced
    # He kicks it from the spot, and only once his box is clear.
    assert st.ball.owner_id == keeper.player_id
    assert float(np.hypot(*(keeper.pos - setup.spot))) < 1e-6
    assert not any(in_penalty_area(p.pos, 0.0) for p in away)


def test_the_keeper_waits_while_anyone_is_in_his_box():
    st = build_test_state(seed=0)
    _out(st, st.away_team.team_id, [-1.0, 20.0])
    setup = st.restart_setup
    intruder = st.away_team.players[10]
    intruder.pos = np.array([10.0, 34.0])
    assert not RR.safe(st, setup)
    intruder.pos = np.array([30.0, 34.0])
    for p in st.away_team.players:
        p.pos = RR.out_of_box(p.pos, 0.0)
    assert RR.safe(st, setup)


def test_throw_in_nearest_outfielder_fetches_it_while_everyone_runs():
    st = build_test_state(seed=1)
    for _ in range(300):
        tick(st)
    _out(st, st.away_team.team_id, [60.0, -1.0])
    setup = st.restart_setup
    assert setup is not None and setup.kind == "throw_in"
    taker = st.get_player(setup.taker_id)
    assert taker.position != "GK" and taker.team_id == st.home_team.team_id
    start = {p.player_id: p.pos.copy() for p in st.all_players()}
    biggest = _play_until_live(st)
    assert biggest <= max(p.speed for p in st.all_players()) + 0.35
    assert st.ball.owner_id == taker.player_id
    assert np.allclose(st.ball.pos, setup.spot)
    assert st.restart_waits[-1][1] > DEAD_BALL_TICKS + RR.RESTART_SETTLE_TICKS
    # Everyone else went toward his place: most moved, nobody was set down.
    moved = sum(float(np.hypot(*(p.pos - start[p.player_id]))) > 1.0
                for p in st.all_players() if p is not taker)
    assert moved >= 10


def test_half_time_ends_a_restart_in_progress():
    from app.engine.constants import HALF_LENGTH_TICKS

    st = build_test_state(seed=2)
    _out(st, st.away_team.team_id, [-1.0, 20.0])
    st.tick = HALF_LENGTH_TICKS
    tick(st)
    assert st.restart_setup is None and st.half == 2
