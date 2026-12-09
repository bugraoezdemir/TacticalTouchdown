"""Situation and option features (app/engine/situations.py, WP8 task 8.3)."""
import numpy as np

import app.engine.game_loop as gl
from app.engine import situations as SI
from app.engine.decisions.candidates import build_candidates
from app.engine.decisions.on_ball import score_candidate
from app.engine.factory import build_test_state


def _state_with_carrier(seed=3):
    st = build_test_state(seed=seed)
    for _ in range(400):
        gl.tick(st)
        if st.get_ball_owner() is not None and st.get_ball_owner().position != "GK":
            return st, st.get_ball_owner()
    return st, st.home_team.players[5]


def test_sizes_and_finite():
    st, p = _state_with_carrier()
    s = SI.situation_features(p, st)
    assert s.shape == (len(SI.SITUATION_NAMES),) and np.isfinite(s).all()
    cands = build_candidates(p, st)[:20]
    for c in cands:
        score_candidate(c, p, st)
    f = SI.option_features(cands, p, st)
    assert f.shape == (len(cands), len(SI.OPTION_NAMES)) and np.isfinite(f).all()
    assert (f[:, :len(SI.KINDS)].sum(1) == 1).all()          # one kind each


def test_frame_is_his_own_end():
    """Near the goal he attacks, whichever way that is, the goal is close."""
    st = build_test_state(seed=1)
    for team in (st.home_team, st.away_team):
        p = team.players[9]
        goal_x = 105.0 if team.direction == 1 else 0.0
        p.pos = np.array([goal_x - 10.0 * team.direction, 34.0])
        s = SI.situation_features(p, st)
        names = SI.SITUATION_NAMES
        assert abs(s[names.index("goal_dist")] - 10.0) < 1e-4
        assert abs(s[names.index("x")] - 95.0) < 1e-4
        assert abs(s[names.index("y")]) < 1e-4


def test_the_defending_pool_changes_nothing_and_is_described():
    """Built in full (DEF_POOL_HOOK) or not, the rules pick the same action;
    every option of the full pool is described in DEF_NAMES."""
    from app.engine.decisions import off_ball as OFF
    seen = []

    def hook(player, state, pool, chosen):
        rows = SI.defend_features(pool, player, state)
        assert rows.shape == (len(pool), len(SI.DEF_NAMES)) and np.isfinite(rows).all()
        assert chosen in pool and chosen.rule_order < 99
        seen.append(chosen.kind)

    def positions(with_hook):
        OFF.DEF_POOL_HOOK = hook if with_hook else None
        try:
            st = build_test_state(seed=7)
            for _ in range(300):
                gl.tick(st)
            return np.array([p.pos for p in st.all_players()])
        finally:
            OFF.DEF_POOL_HOOK = None

    assert np.array_equal(positions(False), positions(True))
    assert seen and set(seen) <= {"press", "loose", "mark", "hold"}
