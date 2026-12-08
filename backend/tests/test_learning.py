"""Players who learn by trying (learning.py): the through-ball tendency.

A through ball as football means it (forward, into a run, landing behind a
defender who was goal-side of the receiver); each player has a tendency per
situation that scales it, moved by how the ball did against the best option
he passed up."""
import os

os.environ.setdefault("FB_INERTIA", "1")
os.environ.setdefault("FB_GRIP", "1")

import math

import numpy as np
import pytest

from app.engine import learning as L
from app.engine import physics
from app.engine.decisions.candidates import Candidate
from app.engine.factory import build_test_state

pytestmark = pytest.mark.skipif(L.FROZEN, reason="FB_LEARN_FROZEN=1")


def test_a_squad_has_22_german_names_unique_and_traits_in_range():
    squad = L.make_squad(3)
    names = [p.name for p in squad]
    assert len(squad) == 22 and len(set(names)) == 22
    assert all(" " in n for n in names)
    assert all(0.05 <= p.learning_rate <= 0.20 and 0.6 <= p.start <= 1.6 for p in squad)
    assert [p.name for p in L.make_squad(3)] == names          # seeded


def _attack_state():
    """Home attacks; the passer in midfield, a runner ahead of him with one
    defender between the runner and goal, everyone else far away."""
    st = build_test_state(seed=0)
    home, away = st.home_team, st.away_team
    d = home.direction
    own = 0.0 if d == 1 else 105.0
    x = lambda m: own + d * m
    for p in st.all_players():
        p.pos = np.array([x(5.0), 2.0 + p.player_id])
    passer, runner, defender = home.players[6], home.players[9], away.players[3]
    passer.pos = np.array([x(45.0), 34.0])
    runner.pos = np.array([x(55.0), 30.0])
    defender.pos = np.array([x(62.0), 32.0])
    return st, passer, runner, defender, x


def _ball(target, runner):
    return Candidate(kind="pass", target=np.array(target), speed=0.6, friction=0.01,
                     recipient_id=runner.player_id, is_runway=True)


def test_a_proper_through_ball_is_forward_and_lands_behind_a_defender():
    st, passer, runner, defender, x = _attack_state()
    assert L.is_proper_through(_ball([x(70.0), 30.0], runner), passer, st)       # behind him
    assert not L.is_proper_through(_ball([x(60.0), 30.0], runner), passer, st)   # short of him
    assert not L.is_proper_through(_ball([x(48.0), 30.0], runner), passer, st)   # not 5 m forward
    sideways = _ball([x(70.0), 30.0], runner); sideways.is_runway = False
    assert not L.is_proper_through(sideways, passer, st)                          # to feet


def test_cells_by_zone_and_pressure():
    st, passer, runner, defender, x = _attack_state()
    assert L.through_cell(passer, None, st) == "mid|free"
    st.away_team.players[4].pos = passer.pos + np.array([2.0, 0.0])
    assert L.through_cell(passer, None, st) == "mid|pressed"


def test_his_tendency_scales_the_option_and_starts_at_his_habit():
    st, passer, runner, defender, x = _attack_state()
    passer.profile = L.PlayerProfile("Test Spieler", start=1.4)
    c = _ball([x(70.0), 30.0], runner)
    c.p, c.v, c.context, c.learn_cell = 0.5, 0.2, 1.0, "mid|free"
    L.adjust(c, passer, "through_ball_judgement", training=True)
    assert (c.p, c.v, c.raw_p, c.raw_v) == (0.5, 0.2, 0.5, 0.2)
    assert c.context == pytest.approx(1.4)


def _attempt(player, cell, ok, gain=0.0, cost=0.0, alt=0.05):
    return L.Attempt("through_ball_judgement", player.player_id, 9, player.team_id, cell,
                     raw_p=0.5, raw_v=0.2, struck_tick=0, from_pos=player.pos.copy(),
                     outcome="runner" if ok else "opponent", success=ok, gain=gain, cost=cost, alt=alt)


def test_better_than_the_alternative_raises_it_worse_lowers_it():
    st, passer, runner, defender, x = _attack_state()
    passer.profile = prof = L.PlayerProfile("Test Spieler", learning_rate=0.1, start=1.0)
    L._learn(st, _attempt(passer, "mid|free", True, gain=0.15, alt=0.05))
    up = prof.tendency["mid|free"][0]
    assert up == pytest.approx(math.exp(0.1 * L.ETA * 0.10))
    L._learn(st, _attempt(passer, "final|pressed", False, cost=0.06, alt=0.04))
    assert prof.tendency["final|pressed"][0] == pytest.approx(math.exp(0.1 * L.ETA * -0.10))
    assert prof.tendency["mid|free"][1] == 1.0


def test_tendencies_stay_within_the_slider_range():
    st, passer, runner, defender, x = _attack_state()
    passer.profile = prof = L.PlayerProfile("Test Spieler", learning_rate=0.2, start=1.0)
    for _ in range(500):
        L._learn(st, _attempt(passer, "mid|free", True, gain=0.5, alt=0.0))
    assert prof.tendency["mid|free"][0] == L.TENDENCY_MAX


def test_an_attempt_is_settled_when_the_runner_gets_it():
    st, passer, runner, defender, x = _attack_state()
    passer.profile = L.PlayerProfile("Test Spieler")
    st.learn_open.append(L.Attempt("through_ball_judgement", passer.player_id, runner.player_id,
                                   passer.team_id, "mid|free", raw_p=0.5, raw_v=0.1,
                                   struck_tick=st.tick, from_pos=passer.pos.copy(), through=False, alt=0.02))
    st.tick += 5
    physics._give_possession(st, st.ball, runner)
    L.observe(st)
    assert not st.learn_open and st.learn_done[-1].outcome == "runner" and st.learn_done[-1].gain > 0.0
    assert passer.profile.tendency["mid|free"][1] == 1.0
