"""The training league (2026-11-30): the test season for release 0.1.0.

The user: one league of 18 clubs, each plays each other home and away (34 matchdays); between matchdays every club
trains: 15 quarter-length games (2,500 ticks) of its squad against itself, half against half, the players shuffled
between the halves every game; an AI manager with a style chooses the line-ups, formation and tactics. All clubs
start with mediocre minds and improve by training and league games. Squads of 22-36 players (here 24 each).

THE MINDS. A player's mind = his club's part + his personal part, both "wide minds" in u units (night/arena.py,
night/learn.py: 36 judgement numbers + one number per gene of the engine, 0 = the engine, -1..1 = the allowed range).
The club part also sets the team's own values (the 14 genes the engine reads for the side as a whole), which the
personal part does not carry.
THE LEARNING (selection, as learn.py: mirrored variants, the Adam rule). In each training game the club part plays
+sigma e on one half and -sigma e on the other (a fresh e every game): the game itself compares the two. Every player
carries his personal +-sigma eta (eta fixed for the session, the sign changing at each of his games); the reward of
each player is his half's result, as the user decided on 2026-11-22 (the side's outcome goes to every player of it,
no interpretation of who caused it). League games teach the club part too (its variant +-sigma e_L over two
matchdays, the result less the club's running average). Score of a game = goals 1 + expected goals 2 + final-third
time 1, for minus against (the lesson of 2026-11-28).
THE TEST IN IT: three ways of learning, 6 clubs each (styles spread over them): "club" (only the club part learns),
"personal" (only the personal parts), "both".
THE EXAM (the quality curve, apart from the learning): after every matchday each club's league XI, centres only, plays
12 quarter games against the engine on the same 12 seeds every time.

usage (cwd = backend, game venv):
  python -m app.ladder.tleague calibrate WORKERS            how bad are random starts of a given size
  python -m app.ladder.tleague run NAME SIGMA0 WORKERS [matchdays=34] [reward=half|credit] [lam=0.25]
                                      [seed=11 (start minds)] [lp=0|1 (league games teach the personal parts)]
  python -m app.ladder.tleague final NAME WORKERS [n=8]     start and end XIs against the engine, full matches
Output: <saves>/runs/<NAME>/ (FB_RUNS_DIR) (state.pkl, report.log, summary.log); resumes; a file STOP ends it after a
matchday.
"""
import math
import os
import pickle
import random
import sys
import time

sys.path.insert(0, os.getcwd())
import app  # noqa: E402,F401  v0.1.0: the game's default switches first (app/defaults.py)
os.environ["FB_ARENA_RUST"] = "1"
from app.ladder import arena as A  # noqa: E402
from app.ladder import SAVES  # noqa: E402
from app.ladder import pstats as PS  # noqa: E402
from app.ladder import prating as PR  # noqa: E402
from app.ladder import transfers as TR  # noqa: E402

TEAM_GENES = ("run_gain", "run_risk", "race_sureness", "rest_defence", "box_from", "box_depth", "box_spread",
              "box_numbers", "cut_back", "zone_size", "funnel", "narrow_call", "line_drop", "gk_advance")
CLUBS = ["Aachen", "Augsburg", "Berlin", "Bielefeld", "Bochum", "Bonn", "Bremen", "Dortmund", "Dresden", "Erfurt",
         "Essen", "Freiburg", "Hamburg", "Hannover", "Kassel", "Kiel", "Leipzig", "Mainz"]
SQUAD = ["G"] * 3 + ["D"] * 8 + ["M"] * 8 + ["F"] * 5
# SQUADS OF THEIR OWN (v0.1.0, 2026-12-07; the user: "Squads should be larger, like 30 or so, maybe like real football
# limits ... You cannot drop your squad below a specific number, maybe 22 so that training games can be played. You
# also cannot grow above a specific limit."). c["squad"] = the club's players' positions, in the order of its arrays
# (pu, fsum, ids ...); a club without it has SQUAD (every game before v0.1.0: unchanged). TL_SQUAD=n: a new game's
# clubs start with n players (START_SHAPES); transfers (transfers.py) then move squads between SQUAD_MIN and
# SQUAD_MAX, with at least KEEPERS_MIN keepers and OUTFIELD_MIN outfield players (a training game is 11 against 11).
SQUAD_START = int(os.environ.get("TL_SQUAD", "0") or 0)
START_SHAPES = {26: {"G": 3, "D": 9, "M": 9, "F": 5}, 28: {"G": 3, "D": 10, "M": 9, "F": 6},
                30: {"G": 3, "D": 10, "M": 10, "F": 7}}
SQUAD_MIN, SQUAD_MAX, KEEPERS_MIN, OUTFIELD_MIN = 22, 32, 2, 20
POS_MIN = {"G": KEEPERS_MIN, "D": 6, "M": 6, "F": 3}     # no club sells its whole attack
POSITIONS = ("G", "D", "M", "F")


def start_squad():
    """A new club's positions: SQUAD, or with TL_SQUAD=n the shape of n players."""
    if SQUAD_START in (0, len(SQUAD)):
        return list(SQUAD)
    if SQUAD_START not in START_SHAPES:
        raise RuntimeError(f"TL_SQUAD={SQUAD_START}: a start squad of {sorted(START_SHAPES)} players")
    return [p for p in POSITIONS for _ in range(START_SHAPES[SQUAD_START][p])]


def squad(c):
    """The club's players' positions (SQUAD for a club from before v0.1.0)."""
    return c.get("squad") or SQUAD
STYLES = ["default", "433_high_press", "532_low_block", "4231_possession", "352_wings"]
SCHEMES = ("club", "personal", "both")
WEIGHTS = {"goals": 1.0, "xg": 2.0, "final_third": 1.0}
QUARTER = int(os.environ.get("TL_QUARTER", "2500"))             # TL_*: smaller numbers for a smoke test only
TRAIN_GAMES = int(os.environ.get("TL_TRAIN", "15"))
EXAM_GAMES = int(os.environ.get("TL_EXAM", "12"))
LEAGUE_TICKS = int(os.environ["TL_LEAGUE_TICKS"]) if os.environ.get("TL_LEAGUE_TICKS") else None   # None = full
SIGMA, ADAM, B1, B2, GCOM = 0.2, 0.06, 0.9, 0.97, 2.0
ADAM_PERSONAL = 0.03         # a player's signal is far weaker than his club's; the step rule moves noise as far as signal
REFIT_EVERY = 4             # matchdays between re-measurements of the values (reward=credit)
LEAGUE_W = 4.0              # a league game counts as four quarter games in the club part's step
SEED0, EXAM_SEED0, FINAL_SEED0, CAL_SEED0 = 180_000_000, 181_000_000, 182_000_000, 183_000_000
FALLBACK = {"G": "DMF", "D": "MFG", "M": "DFG", "F": "MDG"}
HERE = os.path.dirname(os.path.abspath(__file__))     # the package: its data files (value_engine.json, xg_open.json)
RUNS = os.environ.get("FB_RUNS_DIR") or os.path.join(SAVES, "runs")  # headless runs

# THE LEARNING OF 2026-12-01 (Workplan 10.16 to 10.20; the user's decisions D-21 a and D-22 b). Every switch is off
# by default, and off the game and the learning are exactly as before (the live ladder plays with none of them set).
# TL_KEEPER_OWN=1   the keeper's four settings are his own (D-21 a): his personal part carries them, the club part
#                   neither varies nor learns them, and the side's keeper spot reads the keeper's value, not the club's.
# TL_BLAME=B        a goal conceded costs B goals of credit, shared among the conceding players by their part in the
#                   chance (D-22 b: 30% the whole side, 70% who lost the ball, who was beaten near it, the keeper's stance).
# TL_GA_EXTRA=x     the clubs' learning score counts every goal conceded x more (the judgement keeps the old score).
# TL_GENE_LIM=l     every engine setting within 2^-l .. 2^l (1 = the engine's own 0.5 .. 2; the arena allows 3).
# TL_KEEPER_LIM=k   the keeper's four settings within 2^-k .. 2^k, whatever TL_GENE_LIM allows the rest (1: the keeper
#                   at most 4 m off his line), the one bound football itself gives (the user 2026-12-01: loosen the
#                   range, the other mechanisms cope with wide deviations).
# TL_EVIDENCE=c     a step only as far as its evidence: the momentum shrunk by max(0, 1 - c / (m^2 / v)).
# TL_DECAY=k        every step pulls each setting back toward the engine's by the share k.
# TL_DRAFT_CHILD=1  a drafted player is the child of a good player of his position in League 1 (his whole mind plus
#                   a small change), not a random new one.
# TL_CENSUS=1       every league and judgement match records its shots and goals (Workplan 10.20).
# TL_XG_OPEN=1      the chance of a shot from distance, angle and openness together (tleague/xg_open.json, fitted by
#                   fit_xg_open.py; Workplan 10.21 / 10.22) in the clubs' learning score and in the players' shot credit
#                   and the value of the ball; the judgement keeps the old chance so the seasons stay comparable.
# TL_VALUE_FLOOR=1  (with TL_XG_OPEN) the value of the ball at a gain near goal is never below the open chance of
#                   shooting from there: a pass back or a loss from an open moment costs what the moment was worth.
# TL_OFFBALL=1      (with TL_XG_OPEN) play off the ball in the credit (Workplan 10.23): a receiver shares the value a
#                   pass created by the opponents he got beyond and how open his shot is where he received it; every
#                   defender earns the open chance he denies at shots and at gains near goal (chokes, blocks); the men
#                   who closed a player who lost the ball share the credit for winning it.
# TL_CLEAR=1        (2026-12-02, the user's point 8) a clearance from a player's own final third is not a lost ball: it
#                   earns by the danger it took away and where the ball went (value.clearance); a lost ball never earns.
# TL_FORM=1         (point 1) the learning rate by success: a club's (or a player's) recent results against its own
#                   usual set how far its trials reach and how far it steps -- a club out of form explores and moves
#                   more, a club in form changes little (x0.5 .. x1.5).
# TL_BEST_PULL=k    (point 3) every step pulls the club part toward the club's best saved state of its last
#                   BEST_KEEP matchdays (best by its average league result over the games it played), and each player's
#                   personal part toward his own best by his own rewards, by the share k -- the club's own memory, not
#                   the engine.
# TL_FORM_TEAM=1    (2026-12-07, task 10.46; the user: "The players in the more successful teams will have the slower
#                   learning speed those teams have") with TL_FORM: every player learns at his club's scale (its last
#                   FORM_GAMES league results), not by his own rewards; a player's own success comes with v0.1.1 (10.45).
KEEPER_OWN = os.environ.get("TL_KEEPER_OWN") == "1"
BLAME = float(os.environ.get("TL_BLAME", "0") or 0)
GA_EXTRA = float(os.environ.get("TL_GA_EXTRA", "0") or 0)
GENE_LIM = float(os.environ.get("TL_GENE_LIM", "0") or 0)
KEEPER_LIM = float(os.environ.get("TL_KEEPER_LIM", "0") or 0)
BOUNDED = GENE_LIM > 0 or KEEPER_LIM > 0
EVIDENCE = float(os.environ.get("TL_EVIDENCE", "0") or 0)
DECAY = float(os.environ.get("TL_DECAY", "0") or 0)
DRAFT_CHILD = os.environ.get("TL_DRAFT_CHILD") == "1"
CENSUS = os.environ.get("TL_CENSUS") == "1"
XG_OPEN = os.environ.get("TL_XG_OPEN") == "1"
VALUE_FLOOR = os.environ.get("TL_VALUE_FLOOR") == "1"
if VALUE_FLOOR and not XG_OPEN:
    raise RuntimeError("TL_VALUE_FLOOR=1 needs TL_XG_OPEN=1 (the floor is the open chance of shooting)")
OFFBALL = os.environ.get("TL_OFFBALL") == "1"
if OFFBALL and not XG_OPEN:
    raise RuntimeError("TL_OFFBALL=1 needs TL_XG_OPEN=1 (the denial and the run's share are measured in open chance)")
CLEAR = os.environ.get("TL_CLEAR") == "1"
FORM = os.environ.get("TL_FORM") == "1"
FORM_TEAM = os.environ.get("TL_FORM_TEAM") == "1"
BEST_PULL = float(os.environ.get("TL_BEST_PULL", "0") or 0)
FORM_GAIN = 0.5             # scale = clip(1 - FORM_GAIN x form, 0.5, 1.5); form = recent results in z, about -2 .. 2
FORM_GAMES = 4              # a club's form: its last FORM_GAMES league results
BEST_KEEP = 12              # saved states: the last BEST_KEEP matchdays
BEST_GAMES = 3              # a state's quality: the results of the next BEST_GAMES matchdays (those it played)
XG_MODEL = None
if XG_OPEN:
    import json as _json
    XG_MODEL = _json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "xg_open.json")))
KEEPER_GENES = ("gk_advance", "gk_sweep", "gk_safe_pass", "gk_hold")
# The genes the engine holds at the truth (2026-12-03, mind.TRUTH: touch_jump, cross_blind, cross_pace, pass_react):
# nothing to learn, so no noise on them, no step, and their u is held at 0 (a state saved before keeps loading; its
# old values are cleared at its next learning step and never reach a game).
def truth_ix():
    from app.engine.decisions import mind as _M
    names = A.gene_names()
    # intercept_guess (2026-12-06) only means something on the new pass decision: held at the engine's value elsewhere
    held = set(_M.TRUTH) | (set() if os.environ.get("FB_PASS_RACE") == "1" else {"intercept_guess"})
    return [A.JM_DIM + names.index(g) for g in names if g in held]

# TL_STRATEGY=1 (2026-12-03, Workplan; the user: "Strategy should be a general large formula taking weights for style.
#   One can specify things like press, wing attacks, central attacks, through balls, possession, counter attack and
#   more. Then the formula takes weights for those specifications. Then this formula is evaluated together with the
#   current judgement, which focuses more on wins. The idea is that teams can be guided to win with instructions ...
#   to prevent teams from getting trapped in local pits ... to speed up the learning by giving such a guidance").
#   A club's strategy is a set of weights on STRATEGY_PARTS (like tactics, piece by piece: c["strategy"], else the
#   preset its manager's style stands for). Each match's figure for a part is put in units of that part's spread
#   (running over the league's matches); the strategy score is their weighted mean. A club learns from its match
#   score plus TL_STRATEGY_SHARE x its strategy score (both standardised, -2 .. 2): in training the two halves'
#   difference (as the result), in the league the club's score against its own running average. The judgement
#   against the engine keeps the old score.
STRATEGY = os.environ.get("TL_STRATEGY") == "1"
STRATEGY_SHARE = float(os.environ.get("TL_STRATEGY_SHARE", "0.5") or 0)
STRATEGY_PARTS = {
    "press": "winning the ball in the opponents' half (gains a match)",
    "counter": "fast attacks: spells begun by winning the ball in its own half that reach the final third within 10 s",
    "possession": "time on the ball (thousand ticks a match)",
    "wing": "completed crosses",
    "central": "balls received in the middle of the final third (x > 70 m, within 11 m of the middle)",
    "through": "completed through balls (passes to a runner's spot)",
    "direct": "few passes per attack (minus completed passes per spell of possession)",
}
STRATEGIES = {                                     # the presets (the user: "For now the 5 category is fine")
    "press": {"press": 1.0},
    "counter": {"counter": 1.0},
    "possession": {"possession": 1.0},
    "crosses": {"wing": 1.0},
    "direct": {"through": 0.5, "direct": 0.5},
}
STYLE_STRATEGY = {"433_high_press": "press", "532_low_block": "counter", "4231_possession": "possession",
                  "352_wings": "crosses", "default": "direct"}
COUNTER_TICKS = 300                                # 10 s
HALF_M, FINAL_M, CENTRAL_M = 52.5, 70.0, 11.0
BASE_PARTS = tuple(STRATEGY_PARTS)

# TL_STRAT_MORE=1 (2026-12-07; the user's five terms of 12-06 and the answers of 12-07: "safe" judged by the outcome,
#   behind the ball only while the opponents have it in our half, new presets; Workplan 10.31, 10.32, 10.35, 10.39,
#   10.40): five more strategy parts and two more presets. They enter a game at its next season start
#   (tladder.season_start sets L["strat_more"]): a game restarted mid-season keeps its season's parts until then.
#   box, shoot and behind are measured by arena.Observer (want["strat"]); territory and defence from the match stats.
STRAT_MORE = os.environ.get("TL_STRAT_MORE") == "1"
MORE_PARTS = {
    "box": "shots from the penalty area: +1 for an attack with a shot from inside the box, -1 for an attack that had "
           "the ball in the box and ended without a shot (a match)",
    "shoot": "shooting when open: minus the share of the open chance wasted (in an attack, a moment worth 0.08 or "
             "more minus the best the attack reached afterwards before losing the ball, over the attacks' best "
             "moments; a shot is never charged)",
    "behind": "staying behind the ball: outfield players between the ball and their own goal, on average, while the "
              "opponents have the ball in our half",
    "territory": "possession in the opponents' final third (thousand ticks a match)",
    "defence": "heavy defence: minus the opponents' time on the ball in our final third and 0.3 x their time in our "
               "half (thousand ticks a match)",
}
MORE_PRESETS = {"attack": {"box": 0.4, "shoot": 0.3, "territory": 0.3},
                "low block": {"behind": 0.4, "defence": 0.3, "counter": 0.3}}
if STRAT_MORE:
    STRATEGY_PARTS.update(MORE_PARTS)
    STRATEGIES.update(MORE_PRESETS)


def more_on(L):
    """The five more parts are measured in this league now (TL_STRAT_MORE, from the season start after it was set)."""
    return STRAT_MORE and bool(L.get("strat_more"))


def parts_on(L):
    return BASE_PARTS + (tuple(MORE_PARTS) if more_on(L) else ())


# TL_PROFILES=1 (2026-12-07; the user: "we need a more diverse repertoire of strategies and formations for the AI
#   teams"; Workplan 10.41): at the next season start (tladder.season_start) every AI club gets its own profile: one of
#   ARCHETYPES (one per formation, all 14), spread over the clubs in a shuffled order; its 22 sliders around the
#   archetype's (x 2^N(0, PROFILE_SPREAD), within the game's 0.5 .. 2); its strategy weights the archetype's
#   x U(0.7, 1.3), and for a third of the clubs one more part at 0.2 .. 0.5. The club plays it in every game:
#   c["tac"] (formation and sliders, the fields of the user's own tactics), c["pstrategy"], c["arch"]. The user's club
#   keeps the user's tactics and strategy. Off, every club plays its style as before (a profile is kept, unused).
PROFILES = os.environ.get("TL_PROFILES") == "1"
PROFILE_SPREAD = 0.2
SLIDERS = ("shoot", "pass_", "dribble", "pressing", "roaming", "offensiveness", "defensive_depth", "offensive_depth",
           "direct", "one_two", "attack_call", "pass_range", "breadth", "compactness", "possession", "crossing",
           "lofted", "risk", "tempo", "press_aggression", "man_marking", "wing_attacks")
SLIDER_MIN, SLIDER_MAX = 0.5, 2.0
ARCHETYPES = {
    "442_balanced": dict(words="4-4-2 balanced", formation="4-4-2", tac={},
                         strategy={"counter": 0.4, "central": 0.3, "possession": 0.3}),
    "433_high_press": dict(words="4-3-3 high press", formation="4-3-3",
                           tac=dict(pressing=1.6, press_aggression=1.5, defensive_depth=1.4, offensive_depth=1.3,
                                    tempo=1.3), strategy={"press": 1.0}),
    "532_low_block": dict(words="5-3-2 low block", formation="5-3-2",
                          tac=dict(defensive_depth=0.7, pressing=0.7, compactness=1.4, pass_range=1.5, direct=1.4,
                                   possession=0.8, lofted=1.3), strategy={"counter": 0.7, "behind": 0.3}),
    "4231_possession": dict(words="4-2-3-1 possession", formation="4-2-3-1",
                            tac=dict(possession=1.6, pass_range=0.7, risk=0.7, tempo=0.8, breadth=1.2, crossing=0.7),
                            strategy={"possession": 0.7, "territory": 0.3}),
    "352_wings": dict(words="3-5-2 wings", formation="3-5-2",
                      tac=dict(wing_attacks=1.6, crossing=1.6, breadth=1.3, attack_call=1.4, roaming=1.3),
                      strategy={"wing": 1.0}),
    "4141_control": dict(words="4-1-4-1 control", formation="4-1-4-1",
                         tac=dict(possession=1.3, compactness=1.2, tempo=0.9, risk=0.8, pressing=1.1),
                         strategy={"possession": 0.5, "central": 0.5}),
    "343_attack": dict(words="3-4-3 all-out attack", formation="3-4-3",
                       tac=dict(offensiveness=1.4, offensive_depth=1.4, attack_call=1.3, roaming=1.3, risk=1.3,
                                shoot=1.3, defensive_depth=1.2),
                       strategy={"box": 0.3, "shoot": 0.3, "central": 0.2, "press": 0.2}),
    "41212_diamond": dict(words="4-1-2-1-2 diamond", formation="4-1-2-1-2",
                          tac=dict(one_two=1.5, breadth=0.8, pass_range=0.8, possession=1.2, dribble=1.2),
                          strategy={"central": 0.6, "possession": 0.4}),
    "541_park": dict(words="5-4-1 park the bus", formation="5-4-1",
                     tac=dict(defensive_depth=0.6, offensiveness=0.7, compactness=1.5, pressing=0.8, man_marking=1.3,
                              direct=1.3, lofted=1.2), strategy={"behind": 0.4, "defence": 0.3, "counter": 0.3}),
    "4411_counter": dict(words="4-4-1-1 counter", formation="4-4-1-1",
                         tac=dict(defensive_depth=0.8, tempo=1.4, direct=1.4, pass_range=1.4, risk=1.2, pressing=0.9),
                         strategy={"counter": 0.6, "through": 0.4}),
    "4222_narrow_press": dict(words="4-2-2-2 narrow press", formation="4-2-2-2",
                              tac=dict(breadth=0.75, pressing=1.4, press_aggression=1.3, tempo=1.2, compactness=1.2),
                              strategy={"press": 0.5, "central": 0.5}),
    "3412_runners": dict(words="3-4-1-2 runners", formation="3-4-1-2",
                         tac=dict(attack_call=1.5, roaming=1.2, pass_range=1.2, wing_attacks=1.2, offensive_depth=1.2),
                         strategy={"through": 0.6, "wing": 0.4}),
    "4321_tree": dict(words="4-3-2-1 christmas tree", formation="4-3-2-1",
                      tac=dict(one_two=1.3, dribble=1.3, compactness=1.2, breadth=0.85),
                      strategy={"central": 0.5, "possession": 0.3, "box": 0.2}),
    "451_shell": dict(words="4-5-1 shell", formation="4-5-1",
                      tac=dict(compactness=1.3, possession=1.1, risk=0.7, tempo=0.8, offensiveness=0.85),
                      strategy={"possession": 0.4, "counter": 0.3, "defence": 0.3}),
}
FORMATIONS = tuple(a["formation"] for a in ARCHETYPES.values())

# TL_REVIEW=1 (2026-12-07; the user: "every season, they should review what they achieved and possibly update their
#   strategies incrementally - so they also have the same sliders Freiburg has and incrementally gauge them per season
#   based on the results of the past season"; Workplan 10.42; needs TL_PROFILES). Through the season every AI club
#   tries its sliders in its own training games: in a game of its own tactics on both halves, half A plays every slider
#   x 2^(+REVIEW_DELTA s) and half B x 2^(-REVIEW_DELTA s) (s = +-1 per slider, fresh every game), so the game itself
#   compares the two; in REVIEW_FORM_SHARE of those games half B plays the club's sliders in its candidate formation
#   instead (another of the 14, drawn at the season start). At the season's end its manager reviews (review_club): a
#   slider moves only where the season's evidence is clear (|t| >= 2), by REVIEW_STEP x t / 2 in log2 units, at most
#   REVIEW_MAX; the season's place sets how bold the review is (x1.5 after the bottom two of its league, x0.5 after the
#   top two); the formation becomes the candidate when the candidate's halves won by a clear margin (t >= 2, at least
#   6 games); each strategy weight moves by REVIEW_STRAT x the correlation, over the season's training games, between
#   the halves' difference in that part and the result, where it is clear (|r| >= 2.5 / sqrt(n)), within 0 .. 2.
REVIEW = os.environ.get("TL_REVIEW") == "1" and PROFILES
REVIEW_DELTA = 0.15
REVIEW_FORM_SHARE = 0.25
REVIEW_STEP, REVIEW_MAX = 0.1, 0.15
REVIEW_STRAT = 0.2
REVIEW_T, REVIEW_R = 2.0, 2.5    # clear evidence: a slider's |t|, a strategy part's |r| x sqrt(n)
# TL_REVIEW_KEEP_STRAT=1 (2026-12-07, decision D-38 a; the user: "I mostly agree to your suggestions"): the season review
#   leaves the club's strategy weights as its profile set them and changes only sliders and the formation. Found in
#   play_h2's first reviews (season 5 start): 156 weights moved up, none down, every club added final-third possession
#   and heavy defence -- the training halves cannot show whether a weight helps (a weight steers what the minds learn
#   over many matchdays, not how one game is played), only which parts go with winning, and almost all do.
REVIEW_KEEP_STRAT = os.environ.get("TL_REVIEW_KEEP_STRAT") == "1"


def arch_tac(name):
    a = ARCHETYPES[name]
    return dict(formation=a["formation"], **a["tac"])


def club_tac(c):
    """What a club plays: its profile's tactics (TL_PROFILES, a dict of TeamTactics fields) or its style's name."""
    if PROFILES and c.get("tac") is not None:
        return c["tac"]
    return c["style"]


def style_words(c):
    if PROFILES and c.get("arch") in ARCHETYPES:
        return ARCHETYPES[c["arch"]]["words"]
    return None


def vary(tac, s, delta):
    """tac with every slider x 2^(delta s_k), within the game's range."""
    out = dict(tac)
    for k, sk in zip(SLIDERS, s):
        out[k] = round(min(SLIDER_MAX, max(SLIDER_MIN, float(tac.get(k, 1.0)) * 2.0 ** (delta * sk))), 4)
    return out


def new_rev():
    n = np()
    return dict(g=n.zeros(len(SLIDERS)), gg=n.zeros(len(SLIDERS)), n=0, fz=[], sp=[])


def assign_profiles(L):
    """TL_PROFILES: every AI club without a profile gets one (at a season start). Returns lines for the log."""
    n = np()
    names = list(ARCHETYPES)
    order = [names[k] for k in n.random.default_rng([int(L.get("seed", 13)), 1207]).permutation(len(names))]
    ai = [ci for ci in range(len(L["clubs"])) if ci != L.get("user")]
    lines = []
    for j, ci in enumerate(ai):
        c = L["clubs"][ci]
        if c.get("tac") is not None:
            continue
        rng = n.random.default_rng([int(L.get("seed", 13)), 1207, ci])
        name = order[j % len(order)]
        a = ARCHETYPES[name]
        tac = dict(formation=a["formation"])
        for k in SLIDERS:
            v = float(a["tac"].get(k, 1.0)) * 2.0 ** float(rng.normal(0.0, PROFILE_SPREAD))
            tac[k] = round(min(SLIDER_MAX, max(SLIDER_MIN, v)), 2)
        w = {k: round(v * float(rng.uniform(0.7, 1.3)), 2) for k, v in a["strategy"].items() if k in STRATEGY_PARTS}
        rest = [k for k in STRATEGY_PARTS if k not in w]
        if rest and rng.random() < 1.0 / 3.0:
            w[rest[int(rng.integers(len(rest)))]] = round(float(rng.uniform(0.2, 0.5)), 2)
        c["tac"], c["arch"], c["pstrategy"] = tac, name, w
        c["smean"], c["ssd_t"] = None, None              # the strategy averages belonged to the old weights
        c.setdefault("profile_log", []).append((L.get("season", 0) + 1, "start", dict(tac), dict(w)))
        lines.append(f"{c['name']}: {a['words']}, strategy " + ", ".join(f"{k} {v:g}" for k, v in w.items()))
    return lines


def review_start(L):
    """TL_REVIEW, at a season start: every AI club with a profile draws its candidate formation and starts a new
    record of its trials."""
    n = np()
    for ci, c in enumerate(L["clubs"]):
        if ci == L.get("user") or c.get("tac") is None:
            continue
        rng = n.random.default_rng([int(L.get("seed", 13)), 1208, ci, int(L.get("season", 0))])
        others = [f for f in FORMATIONS if f != c["tac"].get("formation")]
        c["cand_form"] = others[int(rng.integers(len(others)))]
        c["rev"] = new_rev()


def review_club(L, c, pos, size):
    """TL_REVIEW, at a season end: the AI manager's review of the season (pos 0 = top of its league). Returns the
    changes (or None without a record)."""
    n = np()
    rv = c.get("rev")
    if rv is None or c.get("tac") is None:
        return None
    bold = 1.5 if pos >= size - 2 else 0.5 if pos < 2 else 1.0
    out = dict(bold=bold, sliders={}, formation=None, strategy={}, games=rv["n"], form_games=len(rv["fz"]))
    if rv["n"] >= 6:
        m = rv["g"] / rv["n"]
        se = n.sqrt(n.maximum(rv["gg"] / rv["n"] - m * m, 1e-12) / rv["n"])
        t = m / se
        for k, name in enumerate(SLIDERS):
            if abs(t[k]) < REVIEW_T:
                continue
            step = float(n.clip(REVIEW_STEP * t[k] / 2.0, -REVIEW_MAX, REVIEW_MAX)) * bold
            old = float(c["tac"].get(name, 1.0))
            new = round(min(SLIDER_MAX, max(SLIDER_MIN, old * 2.0 ** step)), 2)
            if new != old:
                c["tac"][name] = new
                out["sliders"][name] = (old, new, round(float(t[k]), 2))
    fz = rv["fz"]
    if len(fz) >= 6 and c.get("cand_form"):
        m = float(n.mean(fz))
        se = float(n.std(fz, ddof=1)) / len(fz) ** 0.5
        if se > 0 and m / se >= 2.0:
            out["formation"] = (c["tac"]["formation"], c["cand_form"], round(m / se, 2))
            c["tac"]["formation"] = c["cand_form"]
            c["tac"].pop("custom_slots", None)
            c["tac"].pop("custom_runs", None)
    sp = rv["sp"]
    if len(sp) >= 10 and not REVIEW_KEEP_STRAT:
        w = dict(c.get("pstrategy") or {})
        for k in parts_on(L):
            pairs = [(d[k], z) for d, z in sp if d.get(k) is not None]
            if len(pairs) < 10:
                continue
            a = n.array(pairs)
            if a[:, 0].std() < 1e-9 or a[:, 1].std() < 1e-9:
                continue
            r = float(n.corrcoef(a[:, 0], a[:, 1])[0, 1])
            if abs(r) < REVIEW_R / len(pairs) ** 0.5:
                continue
            old = float(w.get(k, 0.0))
            new = round(min(2.0, max(0.0, old + REVIEW_STRAT * r * bold)), 2)
            if new != old:
                out["strategy"][k] = (old, new, round(r, 2))
                if new > 0:
                    w[k] = new
                else:
                    w.pop(k, None)
        if w:
            c["pstrategy"] = w
    c.setdefault("profile_log", []).append((L.get("season", 0) + 1, "review", dict(c["tac"]),
                                            dict(c.get("pstrategy") or {}), out))
    c["rev"] = None
    return out


def club_strategy(c):
    """The club's strategy weights: its own (c["strategy"], the user's club when set) or its style's preset; None =
    the result alone."""
    s = c.get("strategy")
    if s is None and PROFILES and c.get("pstrategy") is not None:
        s = c["pstrategy"]
    if s is None:
        s = STRATEGIES.get(STYLE_STRATEGY.get(c.get("style")))
    return s or None


def strategy_parts(r, side, more=False):
    """One side's figure for every strategy part in one match, a match long (10,000 ticks); more: the five more parts
    too (TL_STRAT_MORE; None where the match has no figure for a part)."""
    t = 1 if side == "h" else 2
    f = r[side]
    per = 10000.0 / max(1, r["ticks"])
    ev, sh = r.get("ev") or [], r.get("sh") or []
    press = central = counter = 0.0
    spells = 0
    start, fast = None, False                      # the current spell of team t: begun in its own half at `start`
    prev_team = None
    for e in ev:
        tk, team, xt, lat = e[0], e[2], e[3], e[4]
        if team == t:
            if prev_team != t:
                spells += 1
                won = prev_team is not None
                if won and xt > HALF_M:
                    press += 1.0
                start, fast = (tk if won and xt <= HALF_M else None), False
            elif xt > FINAL_M and lat < CENTRAL_M:
                central += 1.0
            if start is not None and not fast and xt > FINAL_M and tk - start <= COUNTER_TICKS:
                counter += 1.0
                fast = True
        prev_team = team
    out = {"press": press * per, "counter": counter * per,
           "possession": f["possession_ticks"] * per / 1000.0, "wing": f.get("crosses_completed", 0) * per,
           "central": central * per, "through": f.get("run_passes_completed", 0) * per,
           "direct": -f["passes_completed"] / max(1, spells)}
    if more:
        fo = r["a" if side == "h" else "h"]
        out["territory"] = f["possession_final_third_ticks"] * per / 1000.0
        out["defence"] = -(fo["possession_final_third_ticks"]
                           + 0.3 * (fo["possession_ticks"] - fo["possession_own_half_ticks"])) * per / 1000.0
        st = (r.get("strat") or {}).get(side)
        out["box"] = None if st is None else (st["box_shot"] - st["box_none"]) * per
        # the share of the open chance wasted (12-07: the amount grows with the open moments a side creates, so the
        # engine "wasted" more than random minds; the share does not reward staying away from goal)
        out["shoot"] = (None if st is None or not st.get("open_sum") else -st["waste"] / st["open_sum"])
        out["behind"] = None if st is None or not st["behind_n"] else st["behind_sum"] / st["behind_n"]
    return out


def strategy_score(L, w, parts):
    """The weighted mean of the parts, each in units of its spread over the league's matches."""
    mu, sd = L["strat_mu"], L["strat_sd"]
    w = {k: v for k, v in w.items() if k in parts and k in mu}       # a part not measured (yet) counts for nothing
    tot = sum(abs(v) for v in w.values()) or 1.0
    return sum(v * (parts[k] - mu[k]) / max(sd[k], 1e-9) for k, v in w.items() if parts[k] is not None) / tot


def strategy_z(L, tr, lg, lgp, keep=None):
    """TL_STRATEGY: each training game's and each league entry's strategy score of its club, standardised (-2 .. 2):
    the training halves' difference against its spread (per club), a league game's score against the club's own
    running average (spread over the league). The parts' scales are updated from this matchday's matches first."""
    n = np()
    clubs = L["clubs"]
    more = more_on(L)
    trp = [(strategy_parts(r, "h", more), strategy_parts(r, "a", more)) for _, _, r in tr]
    if keep is not None:
        keep["trp"] = trp
    pool = [p for a, b in trp for p in (a, b)] + [p for p in lgp if p is not None]
    for k in parts_on(L):
        vs = n.array([p[k] for p in pool if p.get(k) is not None])
        if len(vs) == 0:
            continue
        mu, sd = float(vs.mean()), float(vs.std())
        if "strat_mu" not in L:
            L["strat_mu"], L["strat_sd"] = {}, {}
        L["strat_mu"][k] = mu if k not in L["strat_mu"] else 0.7 * L["strat_mu"][k] + 0.3 * mu
        L["strat_sd"][k] = sd if k not in L["strat_sd"] else 0.7 * L["strat_sd"][k] + 0.3 * sd
    zt = [0.0] * len(tr)
    by = {}
    for j, ((mt, _, _), (a, b)) in enumerate(zip(tr, trp)):
        w = club_strategy(clubs[mt[1]])
        if w:
            by.setdefault(mt[1], []).append((j, strategy_score(L, w, a) - strategy_score(L, w, b)))
    for ci, rows in by.items():
        c = clubs[ci]
        sd = float(n.sqrt(n.mean([d * d for _, d in rows])))
        c["ssd_t"] = sd if c.get("ssd_t") is None else 0.7 * c["ssd_t"] + 0.3 * sd
        for j, d in rows:
            zt[j] = float(n.clip(d / max(c["ssd_t"], 1e-9), -2, 2))
    zl = [0.0] * len(lg)
    dev = []
    for j, ((ci, _, _, _, _), p) in enumerate(zip(lg, lgp)):
        c = clubs[ci]
        w = club_strategy(c)
        if w and p is not None:
            s = strategy_score(L, w, p)
            m = c.get("smean")
            dev.append((j, 0.0 if m is None else s - m, m is None))     # a club's first game: no average yet
            c["smean"] = s if m is None else 0.8 * m + 0.2 * s
            c.setdefault("strat_log", []).append((L.get("season", 0) + 1, L.get("md", 0) + 1, p))
    dev = [(j, d) for j, d, first in dev if not first]
    if dev:
        sd = float(n.sqrt(n.mean([d * d for _, d in dev])))
        L["ssd_l"] = sd if L.get("ssd_l") is None else 0.7 * L["ssd_l"] + 0.3 * sd
        for j, d in dev:
            zl[j] = float(n.clip(d / max(L["ssd_l"], 1e-9), -2, 2))
    return zt, zl


def switches():
    return dict(keeper_own=KEEPER_OWN, blame=BLAME, ga_extra=GA_EXTRA, gene_lim=GENE_LIM, keeper_lim=KEEPER_LIM,
                evidence=EVIDENCE,
                decay=DECAY, draft_child=DRAFT_CHILD, census=CENSUS, xg_open=XG_OPEN, value_floor=VALUE_FLOOR,
                offball=OFFBALL, clear=CLEAR, form=FORM, best_pull=BEST_PULL, strategy=STRATEGY,
                strategy_share=STRATEGY_SHARE if STRATEGY else 0.0, strat_more=STRAT_MORE, profiles=PROFILES,
                review=REVIEW, **({"review_keep_strat": True} if REVIEW_KEEP_STRAT else {}),
                **({"form_team": True} if FORM_TEAM else {}))


def form_scale(f):
    """x0.5 .. x1.5 by form f (in z): out of form (f < 0) more, in form less."""
    return min(1.5, max(0.5, 1.0 - FORM_GAIN * f))


def club_scale(c):
    """The club's scale from its last FORM_GAMES league results (1 without TL_FORM)."""
    if not FORM or not c.get("formz"):
        return 1.0
    zs = c["formz"][-FORM_GAMES:]
    return form_scale(sum(zs) / len(zs))


def player_scales(c):
    """Each squad player's scale from his own recent rewards (an average that forgets: c["pform"]); ones without TL_FORM.
    TL_FORM_TEAM: every player at his club's scale."""
    n = np()
    if FORM and FORM_TEAM:
        return n.full(len(squad(c)), club_scale(c))
    if not FORM or c.get("pform") is None:
        return n.ones(len(squad(c)))
    return n.clip(1.0 - FORM_GAIN * c["pform"], 0.5, 1.5)


def want_for(L):
    """The `want` of a league or training game (None when nothing is recorded)."""
    if L.get("reward") != "credit" and not (CENSUS or BLAME > 0 or XG_OPEN or CLEAR):
        return None
    w = {"events": True, "table": L["table"]} if L.get("reward") == "credit" else {"events": True}
    if CENSUS or BLAME > 0:
        w["goals"] = True
    if BLAME > 0:
        w["blame"] = BLAME
    if XG_OPEN:
        w["xg_open"] = XG_MODEL
    if VALUE_FLOOR:
        w["floor"] = True
    if OFFBALL:
        w["offball"] = True
    if CLEAR:
        w["clear"] = True
    if more_on(L):
        w["strat"] = True
    return w


def np():
    import numpy
    return numpy


def dims():
    """(D, scale, personal mask)."""
    n = np()
    lo, hi = A.wide_bounds()
    scale = (n.array(hi) - n.array(lo)) / 2.0
    mask = n.ones(len(lo))
    for k, g in enumerate(A.gene_names()):
        if g in TEAM_GENES:
            mask[A.JM_DIM + k] = 0.0
    mask[truth_ix()] = 0.0
    return len(lo), scale, mask


def keeper_ix():
    names = A.gene_names()
    return [A.JM_DIM + names.index(g) for g in KEEPER_GENES]


def pmask(sq=None):
    """Each squad player's personal mask (len(sq) x D; sq = a club's positions, default SQUAD): the personal mask, and
    under TL_KEEPER_OWN the keeper's settings are the keepers' alone (on for keepers, off for everyone else)."""
    n = np()
    sq = SQUAD if sq is None else sq
    D, scale, mask = dims()
    M = n.tile(mask, (len(sq), 1))
    if KEEPER_OWN:
        for i, role in enumerate(sq):
            M[i, keeper_ix()] = 1.0 if role == "G" else 0.0
    return M


def cmask():
    """The club part's mask: all on, but under TL_KEEPER_OWN the keeper's settings are not the club's to learn."""
    n = np()
    D, scale, mask = dims()
    m = n.ones(D)
    if KEEPER_OWN:
        m[keeper_ix()] = 0.0
    m[truth_ix()] = 0.0
    return m


def ulim():
    """The bound on u per number: 1, and under TL_GENE_LIM l / 3 for the engine settings (theta = u x 3 there), under
    TL_KEEPER_LIM k / 3 for the keeper's four."""
    n = np()
    D, scale, mask = dims()
    b = n.ones(D)
    if GENE_LIM > 0:
        b[A.JM_DIM:] = n.minimum(1.0, GENE_LIM / scale[A.JM_DIM:])
    if KEEPER_LIM > 0:
        ix = keeper_ix()
        b[ix] = n.minimum(b[ix], KEEPER_LIM / scale[ix])
    return b


def roles(preset):
    from app.engine.factory import formation_slots
    tac = preset if isinstance(preset, dict) else A.TACTICS[preset]
    form = tac.get("formation", "4-4-2")
    return [("G" if p == "GK" else p[1]) for p, _, _ in formation_slots(form, ())]


def direction(rng, n, D):
    E = rng.standard_normal((n, D))
    nk = A.NK
    E[:, :A.JM_DIM] = (E[:, :A.JM_DIM] + GCOM * np().repeat(rng.standard_normal((n, 4)), nk, axis=1)) / (1 + GCOM ** 2) ** 0.5
    return E


def score(r, side):
    m = A.measures(r, side)
    return sum(w * m[k] for k, w in WEIGHTS.items())


def fill(slots, pool, squad_roles, pick):
    """Players (squad indices) for the slot roles, from `pool`; pick(candidates) chooses one."""
    pool = list(pool)
    out = []
    for role in slots:
        cands = [i for i in pool if squad_roles[i] == role]
        for alt in FALLBACK[role]:
            if cands:
                break
            cands = [i for i in pool if squad_roles[i] == alt]
        i = pick(cands)
        out.append(i)
        pool.remove(i)
    return out


def form(c, i):
    return c["fsum"][i] / (c["fn"][i] + 10.0)


def league_xi(c):
    sq = squad(c)
    return fill(roles(club_tac(c)), range(len(sq)), sq, lambda cands: max(cands, key=lambda i: form(c, i)))


def to_theta(u, scale):
    if BOUNDED:
        b = ulim()
        t = np().clip(u, -b, b) * scale
    else:
        t = np().clip(u, -1.0, 1.0) * scale
    t[..., truth_ix()] = 0.0        # held at the truth (mind.TRUTH)
    return t


def side_spec(c, xi, scale, cu_shift=None, pshift=None):
    """("per", 11 x D theta, team theta): club part (+ its shift) + each player's personal part (+ his shift)."""
    n = np()
    cu = c["cu"] + (0.0 if cu_shift is None else cu_shift)
    TH = n.stack([to_theta(cu + c["pu"][i] + (0.0 if pshift is None else pshift.get(i, 0.0)), scale) for i in xi])
    team = to_theta(cu, scale)
    if KEEPER_OWN:
        # the side's keeper spot (read from the team's mind) is the keeper's own value
        k = next((k for k, i in enumerate(xi) if squad(c)[i] == "G"), 0)
        ix = keeper_ix()
        team[ix] = TH[k][ix]
    return ("per", TH, team)


def new_league(sigma0, seed=11, reward="half", lam=0.25, lp=False):
    """reward = "half": a player's personal reward is his half's result (season s1); "credit" (2026-11-30, step 3):
    lam x his half's result + (1 - lam) x the value of his own actions in goals (value.py), against what his role
    usually earns. The club part learns from the side's result either way.
    lp (season s3, the user 2026-11-30: "the personal minds should credit a bit more from the overall game
    performance ... fully personal teams therefore still should calculate the team scores"): league games teach the
    personal parts too (clubs "personal" and "both"), each player +-sigma eta_L over two matchdays as the club part,
    his reward = lam x the side's league result + (1 - lam) x his own credit in the match against his role's."""
    n = np()
    D, scale, mask = dims()
    rng = n.random.default_rng(seed)
    styles = [STYLES[k % len(STYLES)] for k in range(18)]
    schemes = [SCHEMES[k % 3] for k in range(18)]          # clubs 0,3,6.. club; 1,4,.. personal; 2,5,.. both
    clubs = []
    for k, name in enumerate(CLUBS):
        cu = n.clip(rng.normal(0.0, sigma0, D), -1, 1)
        pu = n.clip(rng.normal(0.0, sigma0 / 2.0, (len(SQUAD), D)), -1, 1) * mask
        cu[truth_ix()] = 0.0
        clubs.append(dict(name=name, style=styles[k], spar=0.25 if k % 2 == 0 else 0.6, scheme=schemes[k],
                          cu=cu, pu=pu, cu0=cu.copy(), pu0=pu.copy(),
                          am_c=n.zeros(D), av_c=n.zeros(D), am_p=n.zeros_like(pu), av_p=n.zeros_like(pu), t=0,
                          fsum=n.zeros(len(SQUAD)), fn=n.zeros(len(SQUAD)), eL=None, lmean=0.0, ln=0,
                          P=0, W=0, Dr=0, L=0, GF=0, GA=0, exam=[]))
    for c in clubs:
        c["csum"], c["cn"] = n.zeros(len(SQUAD)), n.zeros(len(SQUAD))        # each player's credit (display)
    from app.ladder import value as VAL
    table = VAL.load(os.path.join(HERE, "value_engine.json")) if reward == "credit" else None
    return dict(clubs=clubs, md=0, sigma0=sigma0, sd_train=None, sd_league=None, fixtures=fixtures(18), log=[],
                reward=reward, lam=lam, table=table, vsamples=[], cbase={}, csd=None, lp=lp, cbaseL={}, csdL=None,
                seed=seed)


def fixtures(nc):
    """Double round robin by the circle method: 2 (nc - 1) matchdays of nc / 2 games (home, away)."""
    ids = list(range(nc))
    rounds = []
    for r in range(nc - 1):
        pairs = []
        for k in range(nc // 2):
            a, b = ids[k], ids[nc - 1 - k]
            pairs.append((a, b) if (r + k) % 2 == 0 else (b, a))
        rounds.append(pairs)
        ids = [ids[0]] + [ids[-1]] + ids[1:-1]
    return rounds + [[(b, a) for a, b in rd] for rd in rounds]


def matchday_jobs(L, md, rng):
    """All games of matchday md: the league fixtures, every club's training session, every club's exam."""
    n = np()
    D, scale, mask = dims()
    jobs, meta = [], []
    credit_mode = L.get("reward") == "credit"
    PM, CM = pmask(), cmask()
    for h, a in L["fixtures"][md - 1]:                       # league games first (they are the longest)
        sides, apps = [], {}
        sg = 1.0 if md % 2 == 1 else -1.0
        for ci, base in ((h, 1), (a, 12)):
            c = L["clubs"][ci]
            sc, ps = club_scale(c), player_scales(c)          # TL_FORM: trials by form (1 without)
            shift, pshift = None, None
            if c["scheme"] != "personal":
                if md % 2 == 1 or c["eL"] is None:
                    c["eL"] = direction(rng, 1, D)[0] * CM
                shift = sg * (SIGMA * sc) * c["eL"]
            xi = league_xi(c)
            if L.get("lp") and c["scheme"] != "club":
                if md % 2 == 1 or c.get("etaL") is None:
                    PMc = PM if "squad" not in c else pmask(c["squad"])
                    c["etaL"] = {i: direction(rng, 1, D)[0] * PMc[i] for i in range(len(squad(c)))}
                pshift = {i: sg * (SIGMA * float(ps[i])) * c["etaL"][i] for i in xi}
            # (squad index, slot's player id in the match, slot's role)
            apps[ci] = [(i, base + k, role) for k, (i, role) in enumerate(zip(xi, roles(club_tac(c))))]
            sides.append(side_spec(c, xi, scale, cu_shift=shift, pshift=pshift))
        want = (want_for(L) if ((credit_mode and L.get("lp")) or CENSUS or BLAME > 0 or XG_OPEN or CLEAR or STRATEGY)
                else None)
        if PS.PSTATS:                                         # task 6.12: the player statistics (reads only)
            want = dict(want or {"events": True}, pstats=True, goals=True)
        jobs.append((SEED0 + md * 100_000 + h * 100 + a, sides[0], sides[1], LEAGUE_TICKS,
                     (club_tac(L["clubs"][h]), club_tac(L["clubs"][a])), want))
        meta.append(("league", h, a, sg, apps))
    for ci, c in enumerate(L["clubs"]):
        prng = random.Random(md * 1000 + ci)
        sc, ps = club_scale(c), player_scales(c)              # TL_FORM: trials by form (1 without)
        sq = squad(c)
        PMc = PM if "squad" not in c else pmask(sq)
        eta = {i: direction(rng, 1, D)[0] * PMc[i] for i in range(len(sq))} if c["scheme"] != "club" else {}
        sign = {i: 1.0 for i in range(len(sq))}
        E = direction(rng, TRAIN_GAMES, D) * CM if c["scheme"] != "personal" else n.zeros((TRAIN_GAMES, D))
        own = club_tac(c)
        trials = REVIEW and isinstance(own, dict) and ci != L.get("user") and c.get("rev") is not None
        trng = random.Random(md * 1000 + ci + 7_000_000)
        for g in range(TRAIN_GAMES):
            if isinstance(own, dict):
                # TL_PROFILES: the sparring half plays another archetype
                other = (own if prng.random() >= c["spar"]
                         else arch_tac(prng.choice([a for a in ARCHETYPES if a != c.get("arch")])))
            else:
                other = c["style"] if prng.random() >= c["spar"] else prng.choice([s for s in STYLES if s != c["style"]])
            tac_a, tac_b, trial = own, other, None
            if trials and other is own:
                # TL_REVIEW: this game tries the sliders (A +delta s, B -delta s) or the candidate formation (B)
                if c.get("cand_form") and trng.random() < REVIEW_FORM_SHARE:
                    tac_b, trial = dict(own, formation=c["cand_form"]), ("form",)
                    tac_b.pop("custom_slots", None)
                    tac_b.pop("custom_runs", None)
                else:
                    sv = [1 if trng.random() < 0.5 else -1 for _ in SLIDERS]
                    tac_a, tac_b, trial = vary(own, sv, REVIEW_DELTA), vary(own, sv, -REVIEW_DELTA), ("sl", sv)
            outfield = [i for i in range(len(sq)) if sq[i] != "G"]
            # the outfield players beyond 20 rest (the 24 of SQUAD: 1, as always; the keepers not picked sit out)
            rest = set(prng.sample(outfield, max(len(outfield) - 20, 0)))
            pool = [i for i in range(len(sq)) if i not in rest]
            pick = lambda cands: prng.choice(cands)  # noqa: E731  shuffled halves
            xa = fill(roles(tac_a), pool, sq, pick)
            xb = fill(roles(tac_b), [i for i in pool if i not in xa], sq, pick)
            shiftA = {i: sign[i] * (SIGMA * float(ps[i])) * eta[i] for i in xa} if eta else None
            shiftB = {i: sign[i] * (SIGMA * float(ps[i])) * eta[i] for i in xb} if eta else None
            # (squad index, sign, half, slot's player id in the match, slot's role)
            ra, rb = roles(tac_a), roles(tac_b)
            app = ([(i, sign[i], 1.0, k + 1, ra[k]) for k, i in enumerate(xa)]
                   + [(i, sign[i], -1.0, 12 + k, rb[k]) for k, i in enumerate(xb)])
            for i in xa + xb:
                sign[i] = -sign[i]
            e = E[g]
            want = want_for(L)
            if PS.PSTATS and PR.RATING2:                      # task 6.16: training statistics (reads only)
                want = dict(want or {"events": True}, pstats=True, goals=True)
            jobs.append((SEED0 + md * 100_000 + 50_000 + ci * 100 + g,
                         side_spec(c, xa, scale, cu_shift=(SIGMA * sc) * e, pshift=shiftA),
                         side_spec(c, xb, scale, cu_shift=-(SIGMA * sc) * e, pshift=shiftB), QUARTER, (tac_a, tac_b),
                         want))
            meta.append(("train", ci, e, app, eta) + ((trial,) if trial is not None else ()))
        xi = league_xi(c)
        spec = side_spec(c, xi, scale)
        for j in range(EXAM_GAMES):
            home = j % 2 == 0
            jobs.append((EXAM_SEED0 + j, spec if home else ("engine",), ("engine",) if home else spec, QUARTER,
                         (club_tac(c), "default") if home else ("default", club_tac(c))))
            meta.append(("exam", ci, "h" if home else "a"))
    return jobs, meta


def adam_step(m, v, g, t, lr=ADAM):
    n = np()
    m = B1 * m + (1 - B1) * g
    v = B2 * v + (1 - B2) * g * g
    step = lr * (m / (1 - B1 ** t)) / (n.sqrt(v / (1 - B2 ** t)) + 1e-9)
    if EVIDENCE > 0:
        # a step only as far as its evidence (TL_EVIDENCE): for pure noise m^2 / v is about 0.05, so the step mostly
        # vanishes; a steady signal keeps most of it (positive-part James-Stein shrinkage of the momentum)
        mh, vh = m / (1 - B1 ** t), v / (1 - B2 ** t)
        r = mh * mh / (vh + 1e-12)
        step = step * n.maximum(0.0, 1.0 - EVIDENCE / n.maximum(r, 1e-12))
    return m, v, step


def lscore(r, side):
    """The score the clubs learn from: the score, and under TL_GA_EXTRA every goal conceded counted that much more."""
    x = score(r, side)
    if XG_OPEN and "xg_open" in r[side]:
        # the chance term on the open chance instead of the old one
        o = "a" if side == "h" else "h"
        per = 1000.0 / max(1, r["ticks"]) * 10.0
        x += WEIGHTS["xg"] * per * ((r[side]["xg_open"] - r[o]["xg_open"]) - (r[side]["xg"] - r[o]["xg"]))
    if GA_EXTRA > 0:
        o = "a" if side == "h" else "h"
        x -= GA_EXTRA * r[o]["goals"] * 1000.0 / max(1, r["ticks"]) * 10.0
    return x


def learn(L, meta, results, md):
    n = np()
    D, scale, mask = dims()
    clubs = L["clubs"]
    tr = [(mt, lscore(r, "h"), r) for mt, r in zip(meta, results) if mt[0] == "train"]
    credit_mode = L.get("reward") == "credit"
    if credit_mode:
        # each player's credit against what his role earned in this session (and before): standardised, held in -2..2
        rows = [(role, r.get("credit", {}).get(pid, 0.0)) for mt, _, r in tr for (_, _, _, pid, role) in mt[3]]
        by = {}
        for role, v in rows:
            by.setdefault(role, []).append(v)
        for role, vs in by.items():
            m = float(n.mean(vs))
            L["cbase"][role] = m if role not in L["cbase"] else 0.7 * L["cbase"][role] + 0.3 * m
        sdc = float(n.sqrt(n.mean([(v - L["cbase"][role]) ** 2 for role, v in rows])))
        L["csd"] = sdc if L["csd"] is None else 0.7 * L["csd"] + 0.3 * sdc
        from app.ladder import value as VAL
        samples = []
        for mt, _, r in tr:
            for e, v in zip(r.get("ev", []), VAL.targets(r.get("ev", []), r.get("sh", []))):
                samples.append((e[3], e[4], e[5], v))
        L["vsamples"] = (L["vsamples"] + [samples])[-REFIT_EVERY:]
    sd = float(n.sqrt(n.mean([x * x for _, x, _ in tr])))
    L["sd_train"] = sd if L["sd_train"] is None else 0.7 * L["sd_train"] + 0.3 * sd
    lg, lgp = [], []
    for mt, r in zip(meta, results):
        if mt[0] != "league":
            continue
        for ci, side in ((mt[1], "h"), (mt[2], "a")):
            c = clubs[ci]
            x = lscore(r, side)
            lg.append((ci, x - c["lmean"], mt[3], r, mt[4][ci] if len(mt) > 4 else []))
            lgp.append(strategy_parts(r, side, more_on(L)) if STRATEGY and r.get("ev") is not None else None)
            c["ln"] += 1
            c["lmean"] += (x - c["lmean"]) / c["ln"]
    lp = bool(L.get("lp"))
    if lp and credit_mode:
        # league credits against their own role baselines (a full match, not a quarter)
        rowsL = [(role, r.get("credit", {}).get(pid, 0.0)) for _, _, _, r, app in lg for (_, pid, role) in app]
        byL = {}
        for role, v in rowsL:
            byL.setdefault(role, []).append(v)
        for role, vs in byL.items():
            m = float(n.mean(vs))
            L["cbaseL"][role] = m if role not in L["cbaseL"] else 0.7 * L["cbaseL"][role] + 0.3 * m
        sdc = float(n.sqrt(n.mean([(v - L["cbaseL"][role]) ** 2 for role, v in rowsL])))
        L["csdL"] = sdc if L["csdL"] is None else 0.7 * L["csdL"] + 0.3 * sdc
    sdl = float(n.sqrt(n.mean([d * d for _, d, _, _, _ in lg])))
    L["sd_league"] = sdl if L["sd_league"] is None else 0.7 * L["sd_league"] + 0.3 * sdl
    # TL_STRATEGY: the strategy's standardised score joins each game's z (x STRATEGY_SHARE)
    keep = {}
    zst, zsl = strategy_z(L, tr, lg, lgp, keep) if STRATEGY else ([0.0] * len(tr), [0.0] * len(lg))
    gc = {ci: [n.zeros(D), 0.0] for ci in range(len(clubs))}
    gp = {ci: (n.zeros((len(squad(c)), D)), n.zeros(len(squad(c)))) for ci, c in enumerate(clubs)}
    # TL_FORM / TL_BEST_PULL: this matchday's league results (z) per club and rewards per player
    lzs = {ci: [] for ci in range(len(clubs))}
    prw = {ci: (n.zeros(len(squad(c))), n.zeros(len(squad(c)))) for ci, c in enumerate(clubs)}
    lam = L.get("lam", 1.0)
    for j, (mt, x, r) in enumerate(tr):
        ci, e, app, eta = mt[1:5]
        z = float(n.clip(x / max(L["sd_train"], 1e-9), -2, 2)) + STRATEGY_SHARE * zst[j]
        if REVIEW and clubs[ci].get("rev") is not None:
            # TL_REVIEW: the season's record of the club's trials, judged by the result (half A's side)
            rv, zr = clubs[ci]["rev"], float(n.clip(x / max(L["sd_train"], 1e-9), -2, 2))
            trial = mt[5] if len(mt) > 5 else None
            if trial is not None and trial[0] == "sl":
                gk = zr * n.array(trial[1], dtype=float)
                rv["g"] += gk
                rv["gg"] += gk * gk
                rv["n"] += 1
            elif trial is not None and trial[0] == "form":
                rv["fz"].append(-zr)                     # the candidate formation played half B
            if "trp" in keep and "strat_mu" in L:
                pa, pb = keep["trp"][j]
                d = {k: (None if pa.get(k) is None or pb.get(k) is None
                         else (pa[k] - pb[k]) / max(L["strat_sd"].get(k, 1.0), 1e-9)) for k in parts_on(L)}
                rv["sp"].append((d, zr))
        gc[ci][0] += z * e
        gc[ci][1] += 1.0
        c = clubs[ci]
        for i, s, half, pid, role in app:
            c["fsum"][i] += z * half
            c["fn"][i] += 1
            reward = z * half
            if credit_mode:
                own = float(n.clip((r.get("credit", {}).get(pid, 0.0) - L["cbase"][role]) / max(L["csd"], 1e-9), -2, 2))
                c["csum"][i] += own
                c["cn"][i] += 1
                reward = lam * z * half + (1.0 - lam) * own
            prw[ci][0][i] += reward
            prw[ci][1][i] += 1.0
            if eta:
                gp[ci][0][i] += s * reward * eta[i]
                gp[ci][1][i] += 1.0
    for j, (ci, d, s, r, app) in enumerate(lg):
        z = float(n.clip(d / max(L["sd_league"], 1e-9), -2, 2)) + STRATEGY_SHARE * zsl[j]
        lzs[ci].append(z)
        if clubs[ci]["scheme"] != "personal" and clubs[ci]["eL"] is not None:
            gc[ci][0] += LEAGUE_W * s * z * clubs[ci]["eL"]
            gc[ci][1] += LEAGUE_W
        etaL = clubs[ci].get("etaL")
        if lp and clubs[ci]["scheme"] != "club" and etaL is not None:
            for i, pid, role in app:
                reward = z
                if credit_mode:
                    own = float(n.clip((r.get("credit", {}).get(pid, 0.0) - L["cbaseL"][role])
                                       / max(L["csdL"], 1e-9), -2, 2))
                    reward = lam * z + (1.0 - lam) * own
                prw[ci][0][i] += LEAGUE_W * reward
                prw[ci][1][i] += LEAGUE_W
                gp[ci][0][i] += LEAGUE_W * s * reward * etaL[i]
                gp[ci][1][i] += LEAGUE_W
    if FORM or BEST_PULL > 0:
        for ci, c in enumerate(clubs):
            mean_r = n.where(prw[ci][1] > 0, prw[ci][0] / n.maximum(prw[ci][1], 1e-9), n.nan)
            if FORM:
                c["formz"] = (c.get("formz", []) + lzs[ci])[-3 * FORM_GAMES:]
                pf = c.get("pform")
                pf = n.zeros(len(squad(c))) if pf is None else pf
                played = ~n.isnan(mean_r)
                pf[played] = 0.8 * pf[played] + 0.2 * mean_r[played]
                c["pform"] = pf
            if BEST_PULL > 0:
                # the results of this matchday belong to the states saved before it (each is credited with the next
                # BEST_GAMES matchdays it played into)
                for snap in c.get("snaps", []):
                    if len(snap["zs"]) < BEST_GAMES:
                        snap["zs"] += lzs[ci]
                        snap["pr"].append(mean_r)
    PM, CM = pmask(), cmask()
    b = ulim() if BOUNDED else 1.0
    for ci, c in enumerate(clubs):
        c["t"] += 1
        best_cu, best_pu = best_states(c) if BEST_PULL > 0 else (None, None)
        if c["scheme"] != "personal":
            g = gc[ci][0] / max(gc[ci][1], 1.0)
            c["am_c"], c["av_c"], step = adam_step(c["am_c"], c["av_c"], g, c["t"])
            if FORM:
                step = step * club_scale(c)
            if KEEPER_OWN:
                step = step * CM
            cu = c["cu"] + step
            if DECAY > 0:
                cu = cu - DECAY * cu * (CM if KEEPER_OWN else 1.0)
            if best_cu is not None:
                cu = cu + BEST_PULL * (best_cu - cu) * (CM if KEEPER_OWN else 1.0)
            c["cu"] = n.clip(cu, -b, b) if BOUNDED else n.clip(cu, -1, 1)
            c["cu"][truth_ix()] = 0.0
        if c["scheme"] != "club":
            G = gp[ci][0] / n.maximum(gp[ci][1], 1.0)[:, None]
            c["am_p"], c["av_p"], step = adam_step(c["am_p"], c["av_p"], G, c["t"], ADAM_PERSONAL)
            if FORM:
                step = step * player_scales(c)[:, None]
            pu = c["pu"] + step * ((PM if "squad" not in c else pmask(c["squad"])) if KEEPER_OWN else mask)
            if DECAY > 0:
                pu = pu - DECAY * pu
            if best_pu is not None:
                pu = pu + BEST_PULL * (best_pu - pu)
            c["pu"] = n.clip(pu, -b, b) if BOUNDED else n.clip(pu, -1, 1)
            c["pu"][:, truth_ix()] = 0.0
        if BEST_PULL > 0:
            c["snaps"] = (c.get("snaps", []) + [dict(cu=c["cu"].copy(), pu=c["pu"].copy(), zs=[], pr=[])])[-BEST_KEEP:]
    if credit_mode and md % REFIT_EVERY == 0:
        # the values re-measured from the last REFIT_EVERY matchdays' training games (the minds as they are now)
        from app.ladder import value as VAL
        L["table"] = VAL.fit([s for day in L["vsamples"] for s in day])


PER_PLAYER = ("pu", "pu0", "am_p", "av_p", "fsum", "fn", "csum", "cn", "pform")


def add_player(c, pos, pu_row, pid):
    """A new player at the end of the club's squad (position pos, personal part pu_row, id pid); his learning's
    memory starts empty (as a drafted player's). Returns his index."""
    n = np()
    if "squad" not in c:
        c["squad"] = list(SQUAD)
    D = c["pu"].shape[1]
    for k in PER_PLAYER:
        a = c.get(k)
        if a is None:
            continue
        row = pu_row if k in ("pu", "pu0") else (n.zeros(D) if a.ndim == 2 else 0.0)
        c[k] = n.concatenate([a, n.asarray(row, dtype=a.dtype).reshape((1,) + a.shape[1:])], axis=0)
    if c.get("s0") is not None:
        c["s0"] = tuple(n.append(a, 0.0) for a in c["s0"])
    for snap in c.get("snaps", []):
        snap["pu"] = n.vstack([snap["pu"], pu_row[None, :]])
        snap["pr"] = [n.append(row, n.nan) for row in snap["pr"]]
    c["squad"].append(pos)
    c["ids"].append(int(pid))
    c["etaL"] = None                                  # the league's trial directions are drawn again
    return len(c["squad"]) - 1


def remove_player(c, i):
    """Player i leaves the club's squad (every array loses his row)."""
    n = np()
    if "squad" not in c:
        c["squad"] = list(SQUAD)
    for k in PER_PLAYER:
        a = c.get(k)
        if a is not None:
            c[k] = n.delete(a, i, axis=0)
    if c.get("s0") is not None:
        c["s0"] = tuple(n.delete(a, i) for a in c["s0"])
    for snap in c.get("snaps", []):
        snap["pu"] = n.delete(snap["pu"], i, axis=0)
        snap["pr"] = [n.delete(row, i) for row in snap["pr"]]
    del c["squad"][i]
    del c["ids"][i]
    c["etaL"] = None


def best_states(c):
    """TL_BEST_PULL: the club part of the club's best saved state, and per squad player the personal part of his own
    best saved state (rows of the current personal part where he has none yet); a state's quality is its average over
    the matchdays it played into (at least two)."""
    n = np()
    snaps = [s for s in c.get("snaps", []) if len(s["zs"]) >= 2]
    if not snaps:
        return None, None
    best = max(snaps, key=lambda s: sum(s["zs"]) / len(s["zs"]))
    pu = c["pu"].copy()
    q = n.full((len(snaps), len(squad(c))), -n.inf)
    for k, s in enumerate(snaps):
        P = n.array(s["pr"])                                 # matchdays x squad, nan where he did not play
        cnt = (~n.isnan(P)).sum(axis=0)
        mean = n.where(cnt >= 2, n.nansum(P, axis=0) / n.maximum(cnt, 1), -n.inf)
        q[k] = mean
    for i in range(len(squad(c))):
        k = int(n.argmax(q[:, i]))
        if n.isfinite(q[k, i]):
            pu[i] = snaps[k]["pu"][i]
    return best["cu"], pu


def play_all(pool, jobs):
    order = sorted(range(len(jobs)), key=lambda k: -(jobs[k][3] or 10 ** 9))       # long games first
    res = [None] * len(jobs)
    for k, r in zip(order, pool.map(A.play, [jobs[k] for k in order], chunksize=1)):
        res[k] = r
    return res


def run(name, sigma0, workers, matchdays=34, reward="half", lam=0.25, seed=11, lp=False):
    n = np()
    out = os.path.join(RUNS, name)
    os.makedirs(out, exist_ok=True)
    spath = os.path.join(out, "state.pkl")
    L = (pickle.load(open(spath, "rb")) if os.path.exists(spath)
         else new_league(sigma0, seed=seed, reward=reward, lam=lam, lp=lp))
    log = open(os.path.join(out, "report.log"), "a", encoding="utf-8")
    summ = open(os.path.join(out, "summary.log"), "a", encoding="utf-8")

    def say(x="", short=None):
        log.write(x + "\n")
        log.flush()
        if short is not None:
            summ.write(short + "\n")
            summ.flush()
            print(short, flush=True)

    A.keep_awake()
    say(f"training league {name}: reward {L.get('reward', 'half')} (lam {L.get('lam')}, league teaches personal parts "
        f"{bool(L.get('lp'))}, start seed {L.get('seed', 11)}), sigma0 {L['sigma0']}, 18 clubs, {TRAIN_GAMES} training games of {QUARTER} ticks, "
        f"exam {EXAM_GAMES}; from matchday {L['md'] + 1}, {time.strftime('%Y-%m-%d %H:%M')}")
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while L["md"] < matchdays:
            if os.path.exists(os.path.join(out, "STOP")):
                say("stopped by the STOP file", "STOPPED")
                break
            t0 = time.time()
            md = L["md"] + 1
            rng = n.random.default_rng(1000 + md)
            jobs, meta = matchday_jobs(L, md, rng)
            res = play_all(pool, jobs)
            errors = sum(1 for r in res if r.get("error"))
            clubs = L["clubs"]
            lines = []
            for mt, r in zip(meta, res):
                if mt[0] != "league":
                    continue
                h, a = clubs[mt[1]], clubs[mt[2]]
                gh, ga = r["h"]["goals"], r["a"]["goals"]
                for c, f, g in ((h, gh, ga), (a, ga, gh)):
                    c["GF"] += f
                    c["GA"] += g
                    c["W" if f > g else "Dr" if f == g else "L"] += 1
                    c["P"] += 3 if f > g else 1 if f == g else 0
                lines.append(f"  {h['name']} {gh}-{ga} {a['name']}  (xG {r['h']['xg']:.2f}-{r['a']['xg']:.2f})")
            ex = {ci: [] for ci in range(len(clubs))}
            exg = {ci: [0, 0] for ci in range(len(clubs))}
            for mt, r in zip(meta, res):
                if mt[0] == "exam":
                    side, o = mt[2], "a" if mt[2] == "h" else "h"
                    ex[mt[1]].append(score(r, side))
                    exg[mt[1]][0] += r[side]["goals"]
                    exg[mt[1]][1] += r[o]["goals"]
            for ci, c in enumerate(clubs):      # the exam is of the minds as they were before this matchday's learning
                c["exam"].append((md - 1, float(n.mean(ex[ci])), exg[ci][0] / EXAM_GAMES * 4, exg[ci][1] / EXAM_GAMES * 4))
            learn(L, meta, res, md)
            L["md"] = md
            pickle.dump(L, open(spath + ".tmp", "wb"))
            os.replace(spath + ".tmp", spath)
            # report
            say(f"MATCHDAY {md} ({time.time() - t0:.0f} s, {len(jobs)} games, errors {errors})")
            for x in lines:
                say(x)
            table = sorted(clubs, key=lambda c: (-c["P"], -(c["GF"] - c["GA"]), -c["GF"]))
            say("  table: " + "; ".join(f"{k + 1} {c['name']} ({c['scheme']}) {c['P']} pts {c['GF']}-{c['GA']}"
                                        for k, c in enumerate(table)))
            by = {}
            for s in SCHEMES:
                cs = [c for c in clubs if c["scheme"] == s]
                now = n.array([c["exam"][-1][1] for c in cs])
                first = n.array([c["exam"][0][1] for c in cs])
                recent = n.array([n.mean([e[1] for e in c["exam"][-4:]]) for c in cs])
                gd = n.mean([c["exam"][-1][2] - c["exam"][-1][3] for c in cs])
                drift_c = n.mean([n.linalg.norm(c["cu"] - c["cu0"]) for c in cs])
                drift_p = n.mean([n.mean(n.linalg.norm(c["pu"] - c["pu0"], axis=1)) for c in cs])
                pts = n.mean([c["P"] for c in cs])
                by[s] = (float(now.mean()), float(now.std(ddof=1) / len(cs) ** 0.5), float(first.mean()),
                         float(recent.mean()), float(gd), float(drift_c), float(drift_p), float(pts))
                say(f"  exam {s}: score {by[s][0]:+.2f} +- {by[s][1]:.2f} against the engine (start {by[s][2]:+.2f}, "
                    f"last 4 exams {by[s][3]:+.2f}), goals a match {gd:+.2f}; club part moved {drift_c:.2f}, personal "
                    f"parts {drift_p:.2f}; points a club {pts:.1f}")
            short = (f"MD {md}/{matchdays} ({time.time() - t0:.0f} s): leader {table[0]['name']} ({table[0]['scheme']}) "
                     f"{table[0]['P']} pts; exam vs engine (score, last 4 exams; start) "
                     + ", ".join(f"{s} {by[s][3]:+.2f} ({by[s][2]:+.2f})" for s in SCHEMES)
                     + "; points a club " + ", ".join(f"{s} {by[s][7]:.1f}" for s in SCHEMES)
                     + (f"; ERRORS {errors}" if errors else ""))
            say(short=short)
    say(f"ended at matchday {L['md']}, {time.strftime('%H:%M')}", f"ENDED at matchday {L['md']}")


def calibrate(workers, levels=(0.15, 0.25, 0.35), clubs=6, games=4):
    """Random starts of each size (club part sigma0, personal parts sigma0 / 2) against the engine, full matches."""
    n = np()
    from concurrent.futures import ProcessPoolExecutor
    jobs, key = [], []
    for li, s0 in enumerate(levels):
        L = new_league(s0, seed=500 + li)
        D, scale, mask = dims()
        for ci in range(clubs):
            c = L["clubs"][ci * 3 + 2]          # "both" clubs, styles vary
            c["style"] = "default"
            spec = side_spec(c, league_xi(c), scale)
            for j in range(games):
                home = j % 2 == 0
                jobs.append((CAL_SEED0 + 100 * ci + j, spec if home else ("engine",), ("engine",) if home else spec, None))
                key.append((s0, "h" if home else "a"))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        res = list(pool.map(A.play, jobs, chunksize=1))
    for s0 in levels:
        rs = [(r, side) for (lv, side), r in zip(key, res) if lv == s0]
        gd = [r[side]["goals"] - r["a" if side == "h" else "h"]["goals"] for r, side in rs]
        sc = [score(r, side) for r, side in rs]
        print(f"sigma0 {s0}: goals a match {n.mean(gd):+.2f} +- {n.std(gd, ddof=1) / len(gd) ** 0.5:.2f}, score "
              f"{n.mean(sc):+.2f} +- {n.std(sc, ddof=1) / len(sc) ** 0.5:.2f} ({len(rs)} full matches against the engine; "
              f"errors {sum(1 for r, _ in rs if r.get('error'))})", flush=True)


def final(name, workers, nm=8):
    """Every club's start XI and end XI (centres) against the engine, nm full matches each on the same seeds."""
    n = np()
    from concurrent.futures import ProcessPoolExecutor
    L = pickle.load(open(os.path.join(RUNS, name, "state.pkl"), "rb"))
    D, scale, mask = dims()
    jobs, key = [], []
    for ci, c in enumerate(L["clubs"]):
        xi = league_xi(c)
        for when, cu, pu in (("start", c["cu0"], c["pu0"]), ("end", c["cu"], c["pu"])):
            cc = dict(c, cu=cu, pu=pu)
            spec = side_spec(cc, xi, scale)
            for j in range(nm):
                home = j % 2 == 0
                jobs.append((FINAL_SEED0 + j, spec if home else ("engine",), ("engine",) if home else spec, None,
                             (c["style"], "default") if home else ("default", c["style"])))
                key.append((ci, when, "h" if home else "a"))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        res = play_all(pool, jobs)
    out = open(os.path.join(RUNS, name, "final.log"), "a", encoding="utf-8")
    R = {}
    for (ci, when, side), r in zip(key, res):
        o = "a" if side == "h" else "h"
        R.setdefault((ci, when), []).append((r[side]["goals"] - r[o]["goals"], r[side]["xg"] - r[o]["xg"], score(r, side)))
    for s in SCHEMES:
        for k, lab in ((0, "goals"), (1, "xG"), (2, "score")):
            d = [R[(ci, "end")][j][k] - R[(ci, "start")][j][k] for ci, c in enumerate(L["clubs"]) if c["scheme"] == s
                 for j in range(nm)]
            st = n.mean([R[(ci, "start")][j][k] for ci, c in enumerate(L["clubs"]) if c["scheme"] == s for j in range(nm)])
            en = n.mean([R[(ci, "end")][j][k] for ci, c in enumerate(L["clubs"]) if c["scheme"] == s for j in range(nm)])
            line = (f"{s}: {lab} against the engine a match: start {st:+.2f}, end {en:+.2f}, change {n.mean(d):+.2f} +- "
                    f"{n.std(d, ddof=1) / len(d) ** 0.5:.2f} ({len(d)} paired full matches)")
            print(line, flush=True)
            out.write(line + "\n")


if __name__ == "__main__":
    cmd = sys.argv[1]
    kv = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
    pos = [a for a in sys.argv[2:] if "=" not in a]
    if cmd == "calibrate":
        calibrate(int(pos[0]))
    elif cmd == "run":
        run(pos[0], float(pos[1]), int(pos[2]), int(kv.get("matchdays", "34")), kv.get("reward", "half"),
            float(kv.get("lam", "0.25")), int(kv.get("seed", "11")), kv.get("lp", "0") == "1")
    elif cmd == "final":
        final(pos[0], int(pos[1]), int(kv.get("n", "8")))
