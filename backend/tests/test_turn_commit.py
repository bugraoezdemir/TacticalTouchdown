"""The user's notes, 2026-11-05: a carrier who turns for a kick plays it rather
than turning for another (on_ball.TURN_COMMIT), and a clear run at goal stops
being worth more than the shot once he is close enough (on_ball.CLEAR_PATH_FADE)."""
import numpy as np

import app.engine.decisions.on_ball as ob
from app.engine.decisions.candidates import build_candidates
from app.engine.decisions.value import clear_path_bonus, shot_value
from app.engine.factory import build_test_state


def _carrier(state, x_from_goal, y=34.0, position="CM"):
    team = state.home_team
    carrier = next(p for p in team.players if p.position == position)
    gx = 105.0 if team.direction == 1 else 0.0
    for p in state.all_players():
        p.has_ball = False
    carrier.pos = np.array([gx - team.direction * x_from_goal, y])
    carrier.has_ball = True
    state.ball.pos = carrier.pos.copy()
    state.ball.owner_id = carrier.player_id
    return carrier, gx


def test_the_kick_he_turns_for_is_kept_and_nothing_else():
    assert ob.TURN_COMMIT
    state = build_test_state()
    carrier, _ = _carrier(state, 45.0)
    cands = build_candidates(carrier, state)
    aim = next(c for c in cands if c.kind == "pass" and c.recipient_id is not None)
    base = [ob.score_candidate(c, carrier, state).context for c in cands]
    carrier.turn_aim = ob.aim_of(aim) + (state.tick - 1,)
    kept = [ob.score_candidate(c, carrier, state).context for c in cands]
    hit = 0
    for c, a, b in zip(cands, base, kept):
        if ob._is_aim(c, carrier, state):
            hit += 1
            assert np.isclose(b, a * ob.TURN_COMMIT_STICK)
        else:
            assert np.isclose(b, a)
    assert hit >= 1
    # An old aim (he has not turned for it lately) is forgotten.
    carrier.turn_aim = ob.aim_of(aim) + (state.tick - 5,)
    assert not any(ob._is_aim(c, carrier, state) for c in cands)


def test_a_shot_aim_is_not_another_post():
    state = build_test_state()
    carrier, _ = _carrier(state, 16.0)
    shots = [c for c in build_candidates(carrier, state) if c.kind == "shot" and c.vz == 0.0]
    assert len(shots) >= 2
    carrier.turn_aim = ob.aim_of(shots[0]) + (state.tick,)
    assert ob._is_aim(shots[0], carrier, state)
    far = [c for c in shots if np.hypot(*(c.target - shots[0].target)) > ob.TURN_AIM_SHOT_M]
    assert far and not any(ob._is_aim(c, carrier, state) for c in far)


def test_the_clear_path_bonus_fades_as_the_shot_gets_good():
    assert ob.CLEAR_PATH_FADE
    state = build_test_state()
    far, gx = _carrier(state, 40.0)
    assert np.isclose(ob._clear_path(far, [], gx), clear_path_bonus(far.pos, [], gx), atol=0.01)
    near, gx = _carrier(state, 9.0)
    assert shot_value(near.pos, gx) >= ob.CLEAR_PATH_FADE_SV
    assert ob._clear_path(near, [], gx) == 1.0
    mid, gx = _carrier(state, 15.0)
    full = clear_path_bonus(mid.pos, [], gx)
    assert 1.0 < ob._clear_path(mid, [], gx) < full
