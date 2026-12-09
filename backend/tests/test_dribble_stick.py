"""The user's note, 2026-11-05: carriers spin round on the ball. A dribble
doubling back on his last one has its C divided (on_ball.DRIBBLE_STICK)."""
import numpy as np

import app.engine.decisions.on_ball as ob
from app.engine.decisions.candidates import build_candidates
from app.engine.factory import build_test_state


def test_only_a_fresh_reversal_is_held_back():
    assert ob.DRIBBLE_STICK
    state = build_test_state()
    team = state.home_team
    carrier = next(p for p in team.players if p.position == "CM")
    for p in state.all_players():
        p.has_ball = False
    carrier.pos = np.array([52.5, 34.0])
    carrier.has_ball = True
    state.ball.pos = carrier.pos.copy()
    state.ball.owner_id = carrier.player_id
    dribbles = [c for c in build_candidates(carrier, state) if c.kind == "dribble"]
    base = [ob.score_candidate(c, carrier, state).context for c in dribbles]
    forward = np.array([float(team.direction), 0.0])
    carrier.dribble_heading = (forward, state.tick - 1)
    held = [ob.score_candidate(c, carrier, state).context for c in dribbles]
    back = 0
    for c, a, b in zip(dribbles, base, held):
        way = c.target - carrier.pos
        if float(np.dot(way, forward)) < 0.0 and np.hypot(*way) > 1e-9:
            back += 1
            assert np.isclose(b, a / ob.DRIBBLE_STICK_FACTOR)
        else:
            assert np.isclose(b, a)
    assert back >= 1
    # An old heading (another spell, a while ago) is forgotten.
    carrier.dribble_heading = (forward, state.tick - ob.DRIBBLE_STICK_TICKS - 1)
    assert [ob.score_candidate(c, carrier, state).context for c in dribbles] == base
