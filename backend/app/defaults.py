"""The game's default switches, v0.1.0 (2026-12-07, Workplan task 6.6; the user: "We can accept the version I am
playing as the new default", and on how: "Default on, old paths kept").

DEFAULTS is everything the H2 game's launcher (run_ladder_live.py --h2, the game play_h2) set on 2026-12-07 evening,
except its game folder and its Rust engine path: the engine installed in this venv is built with the H2 constants by
default (fb_engine/Cargo.toml). apply() puts each one into the environment only where it is not set already, before
any module reads it (app/__init__.py, and the ladder modules import app first), so:
  - nothing set: the game plays as play_h2 does;
  - a switch set explicitly wins: TL_BLAME=0, FB_PASS_RACE=0, FB_H2=0 ... give the old behaviour of that switch back;
  - FB_DEFAULTS=0 applies none of them: the engine's own old defaults (the test suite runs this way, conftest.py).
Worker processes inherit the environment, so they play the same game.

The old engine constants (momentum 1, facing and the blind strike on) need FB_H2=0 AND an engine built without the
H2 feature (maturin develop --release --no-default-features --features decisions): arena refuses a mismatch.
"""
import os

# The game's rules: luck on and keyed, dice 2, smooth pace, inertia and grip, both engines on Rust, the ladder.
GAME = {"FB_LUCK_SCALE": "1", "FB_DICE2": "1", "FB_KEYED_RNG": "1", "FB_SMOOTH_PACE": "1", "FB_INERTIA": "1",
        "FB_GRIP": "1", "FB_RUST": "1", "FB_ARENA_RUST": "1", "FB_LADDER": "1"}
# The learning (run_ladder_live OPEN_XG, 2026-12-02): keepers own their settings, goals conceded blamed and counted
# twice, the keeper's settings within x0.5 .. 2, steps by evidence, the census, the open chance and its value floor,
# off-ball credit, the restart and end-of-half rules, clearances, learning speed by form, the pull to the best state.
LEARNING = {"TL_KEEPER_OWN": "1", "TL_BLAME": "1.5", "TL_GA_EXTRA": "2", "TL_KEEPER_LIM": "1", "TL_EVIDENCE": "0.105",
            "TL_CENSUS": "1", "TL_XG_OPEN": "1", "TL_VALUE_FLOOR": "1", "TL_OFFBALL": "1", "FB_RULES_RESTART": "1",
            "FB_RULES_END": "1", "TL_CLEAR": "1", "TL_FORM": "1", "TL_BEST_PULL": "0.01"}
# The strategy functions at half the result's weight (2026-12-03).
STRATEGY = {"TL_STRATEGY": "1", "TL_STRATEGY_SHARE": "0.5"}
# The new pass decision, the user's match on Rust, 8 training games a club, the aerial physics (2026-12-06).
PASSRACE = {"FB_PASS_RACE": "1", "FB_LIVE_RUST": "1", "TL_TRAIN": "8", "FB_AERIAL": "1"}
# H2: momentum 0.6, facing off, the blind strike off (2026-12-06).
H2 = {"FB_H2": "1", "FB_MOMENTUM_SCALE": "0.6", "FB_FACING": "0", "FB_STRIKE_BLIND": "0"}
# The five more strategy parts, AI club profiles, the managers' season reviews without moving strategy weights
# (2026-12-07, decision D-38 a).
MORE = {"TL_STRAT_MORE": "1", "TL_PROFILES": "1", "TL_REVIEW": "1", "TL_REVIEW_KEEP_STRAT": "1"}
# v0.1.0 (2026-12-07): players learn at their club's speed by form (task 10.46); a club in the bottom half for 3
# seasons moves its strategy a small step: to defence if its goals conceded fell further short of its division's
# average than its goals scored, to attack in the other case, half each way when the two are close (10.47); the
# player statistics and ratings are recorded in league games (6.12, app/ladder/pstats.py); the transfer window with
# money at every season end (6.11, app/ladder/transfers.py): sales, at most 5 bought and 5 sold a club a window; a
# new game's clubs start with 28 players (TL_SQUAD, 3 keepers, 10 defenders, 9 midfielders, 6 forwards) and stay
# between 22 and 32 (a game saved before keeps its 24 until transfers change them).
# The posts and the bar stop the ball (2026-12-08, FB_WOODWORK; one matchday of 204 games: goals 70 -> 67, 3 results
# changed).
# A new game starts from the minds of a played game (2026-12-08, task 6.8, app/ladder/startminds.py): the user's
# play_h2 after season 15 (Ladder: all 24 clubs where they finished; League: its Leagues 1 to 3).
# The player rating comes from matches against other clubs (2026-12-08, task 6.16, app/ladder/prating.py): the club's
# level (a club rating from its league games), his standing in his club from training, and his league statistics
# against his position; the releases, the draft's parents and the market use it. The training games record player
# statistics for it (no measurable cost: 102-104 s a matchday either way).
V010 = {"TL_FORM_TEAM": "1", "TL_FAIL3": "1", "TL_PSTATS": "1", "TL_TRANSFERS": "1", "TL_SQUAD": "28", "FB_WOODWORK": "1",
        "TL_START_MINDS": "1", "TL_RATING2": "1"}

DEFAULTS = {**GAME, **LEARNING, **STRATEGY, **PASSRACE, **H2, **MORE, **V010}


def apply():
    """Set every default that is not set already (FB_DEFAULTS=0: none)."""
    if os.environ.get("FB_DEFAULTS", "1") == "0":
        return
    for k, v in DEFAULTS.items():
        os.environ.setdefault(k, v)
