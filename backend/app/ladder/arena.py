"""The night of 2026-11-28: one place to play matches between sides of different kinds of mind.

The user: "Understand why intelligent and non-intelligent teams are not separable. Make games more natural in the
sense that better decisions lead to better-playing teams more clearly. Eventually, make sure teams can learn to play
more intelligently and make better decisions via GA or any other selection algorithms."

Kinds of side (a "spec", a tuple that can be sent to a worker):
  ("engine",)            the engine's own judgement
  ("taste", minds)       the old minds (judge_params: 11 x 32; a shift of the chance and a scale of the worth per kind
                         of option, 14 genes)
  ("dial", level)        the engine's intelligence dial (judgement.py): every player's intelligence set to `level`
                         (50 = the engine, 0 = he sees chance and worth through heavy noise)
  ("jm", theta)          a JUDGEMENT MIND (new tonight).  Per kind of option k (judge_params.KINDS, 9 kinds):
                             chance he sees   logit p' = a_k + b_k x logit p        (p = the engine's chance)
                             worth he sees    v' = 2^d_k x v^c_k                   (v = the engine's worth)
                         b_k = how much he heeds the chance, c_k = how much he heeds the worth; a_k, d_k = the old
                         tastes.  theta = the DEVIATIONS from the engine, 36 numbers [a, b - 1, c - 1, d] (all 0 = the
                         engine exactly), shared by the 11 players (shape 36) or one line per player (11 x 36).
                         A side with b = c = 0 is blind: every option looks equally likely and equally worthy.
  ("wide", theta)        a WIDE MIND: the judgement mind's 36 numbers, then one number per gene of the engine's own
                         mind (decisions/mind.py, 83 genes: on the ball, off the ball, defending, keeper, first touch,
                         crossing, runs) as log2 of the gene.  The engine keeps a gene within 0.5 .. 2; here it may go
                         from 1/8 to 8 (WIDE_LOG2 = 3), so a mind can be really wrong about pressing, marking, runs ...
                         All 0 = the engine exactly.  Shape WIDE_DIM, shared by the side's 11 players.
Game settings: the league's game (luck on, keyed) by default; ARENA_DET=1 = the deterministic game (det.py).
FB_ARENA_RUST=1 (2026-11-30): every match is played by the Rust engine (fb_engine, WP11), the same game bit for bit
(fb_engine/parity/check_arena.py) about ten times faster; ladder.py and learn.py inherit it. It refuses ARENA_DET,
ARENA_ENV and ARENA_KEEP (the Rust engine has the arena's game only).
play(job) -> one match (or its first `ticks` ticks) with the per-side statistics.
"""
import math
import os
import sys
import time

import app  # noqa: F401  v0.1.0: the game's default switches before setup() reads them (app/defaults.py)

N = 11
NK = 9
JM_DIM = 4 * NK
JM_LO = [-3.0] * NK + [-2.0] * NK + [-2.0] * NK + [-1.5] * NK
JM_HI = [3.0] * NK + [2.0] * NK + [2.0] * NK + [1.5] * NK
WIDE_LOG2 = 3.0
JM = {}            # player_id -> (a, b, c, d) lists
_ST = {"ready": False}
# FB_H2=1: the luck test's setting H2 (FB_MOMENTUM_SCALE 0.6, FB_FACING 0, FB_STRIKE_BLIND 0); the same three as
# fb_engine/parity/gen_consts.py's H2
H2 = {"FB_MOMENTUM_SCALE": "0.6", "FB_FACING": "0", "FB_STRIKE_BLIND": "0"}


def setup():
    """Before the engine is imported (it reads the settings at import)."""
    if _ST["ready"]:
        return
    det = os.environ.get("ARENA_DET") == "1"
    env = {"FB_LUCK_SCALE": "0" if det else "1", "FB_DICE2": "1", "FB_KEYED_RNG": "1", "FB_SMOOTH_PACE": "1",
           "FB_INERTIA": "1", "FB_GRIP": "1", "FB_RUST": "1"}
    for k, v in env.items():
        os.environ[k] = v
    for k in ("FB_SOFT_CARRIER", "FB_SOFT_SPOT", "FB_SOFT_BRANCH", "FB_DECIDE_EVERY", "FB_MOMENTUM_SCALE",
              "FB_TAU_SCALE", "FB_GRIP_SCALE", "FB_FACE_SCALE", "FB_BALL_DECEL_SCALE", "FB_FACING", "FB_STRIKE_BLIND"):
        if k not in os.environ.get("ARENA_KEEP", "").split(","):
            os.environ.pop(k, None)
    for kv in os.environ.get("ARENA_ENV", "").split(","):          # extra engine switches for a test: A=1,B=2
        if "=" in kv:
            k, v = kv.split("=", 1)
            os.environ[k] = v
    if os.environ.get("FB_H2") == "1":
        # the H2 game (2026-12-06, the user: "build the H2 setting for a new game"): momentum 0.6, facing and the
        # blind strike off, in the Python engine here; the Rust engine must be the build on the same constants
        # (cargo feature h2), which _rust_ready checks
        os.environ.update(H2)
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)     # below normal
    except Exception:
        pass
    from app.engine.decisions import judgement
    from app.ladder import judge_params as J
    J.install()
    prev = judgement.seen                                         # the taste wrapper (and under it the dial)
    ix = J._IX

    def seen(cand, player):
        th = JM.get(player.player_id)
        if th is None:
            return prev(cand, player)
        p, v = prev(cand, player)
        k = J.kind_of(cand, player)
        if k is None:
            return p, v
        i = ix[k]
        a, b, c, d = th[0][i], th[1][i], th[2][i], th[3][i]
        if 0.0 < p < 1.0 and (a != 0.0 or b != 1.0):
            z = a + b * math.log(p / (1.0 - p))
            p = 1.0 / (1.0 + math.exp(-z)) if z > -700.0 else 0.0
        if v > 0.0 and (c != 1.0 or d != 0.0):
            v = (v ** c) * (2.0 ** d)
        return p, v

    judgement.seen = seen
    from app.engine.decisions import mind as M
    M.GENE_MIN, M.GENE_MAX = 2.0 ** -WIDE_LOG2, 2.0 ** WIDE_LOG2       # only minds given here go beyond 0.5 .. 2
    _ST["genes"] = list(M.GENE_NAMES)
    _ST["ready"] = True


def gene_names():
    setup()
    return list(_ST["genes"])


def wide_dim():
    return JM_DIM + len(gene_names())


def wide_bounds():
    n = len(gene_names())
    return JM_LO + [-WIDE_LOG2] * n, JM_HI + [WIDE_LOG2] * n


def clip_jm(theta):
    import numpy as np
    return np.clip(np.asarray(theta, float), JM_LO, JM_HI)


def apply(state, home, away):
    from app.engine.constants import INTEL_REFERENCE
    from app.ladder import judge_params as J
    import numpy as np
    by_id = {}
    JM.clear()
    for first, spec in ((1, home), (1 + N, away)):
        kind = spec[0]
        for k in range(N):
            pid = first + k
            p = state.get_player(pid)
            p.intelligence = INTEL_REFERENCE
            if kind == "taste":
                by_id[pid] = [float(x) for x in spec[1][k]]
            elif kind == "dial":
                p.intelligence = float(spec[1])
            elif kind in ("jm", "wide", "per"):
                th = np.asarray(spec[1], float)
                th = th if th.ndim == 1 else th[k]
                JM[pid] = ([float(x) for x in th[0:NK]], [1.0 + float(x) for x in th[NK:2 * NK]],
                           [1.0 + float(x) for x in th[2 * NK:3 * NK]], [float(x) for x in th[3 * NK:4 * NK]])
    J.apply(state, by_id)
    for first, spec in ((1, home), (1 + N, away)):
        if spec[0] == "wide":
            from app.engine.decisions import mind as M
            th = np.asarray(spec[1], float)
            names = _ST["genes"]
            mind = M.Mind({g: 2.0 ** float(x) for g, x in zip(names, th[JM_DIM:]) if abs(float(x)) > 1e-12})
            for k in range(N):
                state.get_player(first + k).mind = mind
            # 2026-11-29: the side's mind is its team's mind too.  Until then only the players carried it, so every
            # value the engine reads for the team as a whole (mind.of(team) without a player: when a run is made, how
            # many stay back, the box, the line, the zones, the keeper's spot) stayed the engine's own in every run of
            # 2026-11-28.  FB_ARENA_TEAM_MIND=0 plays as those runs did (needed to replay a mind learned then).
            if os.environ.get("FB_ARENA_TEAM_MIND", "1") != "0":
                (state.home_team if first == 1 else state.away_team).mind = mind
        elif spec[0] == "per":
            # ("per", TH, team_theta) (2026-11-30, the training league): a WIDE MIND PER PLAYER, TH of shape 11 x
            # WIDE_DIM (slot order), and the team's own mind team_theta (the values the engine reads for the side as a
            # whole: its genes only).
            from app.engine.decisions import mind as M
            names = _ST["genes"]

            def wide_mind(th):
                d = {g: 2.0 ** float(x) for g, x in zip(names, th[JM_DIM:]) if abs(float(x)) > 1e-12}
                return M.Mind(d) if d else None

            TH = np.asarray(spec[1], float)
            for k in range(N):
                state.get_player(first + k).mind = wide_mind(TH[k])
            (state.home_team if first == 1 else state.away_team).mind = wide_mind(np.asarray(spec[2], float))


STAT_KEYS = ("goals", "shots", "shots_on_target", "shots_off_target", "shots_blocked", "saves", "possession_ticks",
             "possession_final_third_ticks", "possession_own_half_ticks", "passes", "passes_completed", "interceptions",
             "crosses", "corners", "crosses_completed", "run_passes", "run_passes_completed")   # the last 3: 2026-12-03
                                                                                         # (TL_STRATEGY)


# CONDITIONS (2026-11-29, the user: "The current results all reflect one formation and one set of tactics. It would be
# great to test the learner with a different combination of formation and tactical settings ... Maybe the dead genes
# turn out to be useful under different conditions.")  FB_ARENA_TACTICS = one of these names; both sides play it.
# "default" (or unset) = TeamTactics() as every run before, unchanged.  All sliders within the game's 0.5 .. 2.
TACTICS = {
    "default": {},
    "433_high_press": dict(formation="4-3-3", pressing=1.6, press_aggression=1.5, defensive_depth=1.4, offensive_depth=1.3,
                           tempo=1.3),
    "532_low_block": dict(formation="5-3-2", defensive_depth=0.7, pressing=0.7, compactness=1.4, pass_range=1.5, direct=1.4,
                          possession=0.8, lofted=1.3),
    "4231_possession": dict(formation="4-2-3-1", possession=1.6, pass_range=0.7, risk=0.7, tempo=0.8, breadth=1.2,
                            crossing=0.7),
    "352_wings": dict(formation="3-5-2", wing_attacks=1.6, crossing=1.6, breadth=1.3, attack_call=1.4, roaming=1.3),
}


def tactics():
    """The TeamTactics both sides play under FB_ARENA_TACTICS (a fresh one for each side)."""
    from app.engine.models import TeamTactics
    name = os.environ.get("FB_ARENA_TACTICS", "default") or "default"
    return TeamTactics(**TACTICS[name])


def rust_on():
    """FB_ARENA_RUST=1 (2026-11-30, WP11): the matches are played by the Rust engine (WS-FB_next38/backend/fb_engine,
    the same game bit for bit: fb_engine/parity/check_arena.py), with the same sides, lenses and measures."""
    return os.environ.get("FB_ARENA_RUST") == "1"


def _rust_ready():
    """The Rust engine for this process: the grip table, the gene range, the state export; refuses what it cannot play."""
    if _ST.get("fe") is not None:
        return _ST["fe"], _ST["io"]
    bad = [k for k in ("ARENA_DET", "ARENA_ENV", "ARENA_KEEP") if os.environ.get(k, "") not in ("", "0")]
    if bad:
        raise RuntimeError(f"FB_ARENA_RUST=1 cannot play with {bad}: the Rust engine has the arena's game only "
                           "(luck on and keyed, dice 2, smooth pace) and no extra engine switches; unset FB_ARENA_RUST")
    import fb_engine as fe
    want = os.environ.get("FB_H2") == "1"
    if bool(getattr(fe, "H2", False)) != want:
        raise RuntimeError(f"FB_H2={'1' if want else 'unset'} but fb_engine from {fe.__file__} is "
                           f"{'the H2 build' if getattr(fe, 'H2', False) else 'the normal build'}: the Python and "
                           "Rust engines would play different physics")
    if want:
        from app.engine import constants as _C, kinematics as _K
        if not (_C.MOMENTUM_SCALE == 0.6 and not _K.FACING):
            raise RuntimeError("FB_H2=1 but the Python engine was imported before arena.setup(): not on H2")
    from app.engine import state_io as io
    from app.engine import kinematics as K
    from app.engine.decisions import mind as M
    K.grip_table()
    fe.k_set_grip_table(K._grip_np_flat)
    fe.set_gene_range(float(M.GENE_MIN), float(M.GENE_MAX))
    _ST["fe"], _ST["io"] = fe, io
    return fe, io


def rust_match(s):
    """The Rust match for the Python state `s` after apply(): the state, then every player's lens (judge_params.JUDGE
    and JM, read by the wrappers of judgement.seen in Python)."""
    fe, io = _rust_ready()
    from app.ladder import judge_params as J
    m = fe.Match("arena", io.export(s))
    for p in s.all_players():
        pid = p.player_id
        th = J.JUDGE.get(pid)
        taste = [float(th[i]) for i in range(2 * len(J.KINDS))] if th is not None else None
        jm = [[float(x) for x in r] for r in JM[pid]] if pid in JM else None
        if taste is not None or jm is not None:
            m.set_lens(pid, taste, jm)
    return m


def team_tactics(t):
    """A side's TeamTactics from a job: a name in TACTICS, or (2026-11-30, the playable ladder) a dict of TeamTactics
    fields (the user's own tactics)."""
    from app.engine.models import TeamTactics
    return TeamTactics(**(t if isinstance(t, dict) else TACTICS[t]))


def prepare(job, **build):
    """The Python state of a job's match, kicked off, both sides' minds applied (build: extra build_test_state
    arguments, e.g. names and kits for the live game)."""
    seed, home, away = job[:3]
    # optional (2026-11-30): job[4] = (home tactics, away tactics), names from TACTICS (or dicts); else tactics()
    tac = job[4] if len(job) > 4 and job[4] else None
    setup()
    from app.engine.factory import build_test_state
    build.setdefault("match_id", f"night-{seed}")
    if tac is None:
        s = build_test_state(seed=seed, home_tactics=tactics(), away_tactics=tactics(), **build)
    else:
        s = build_test_state(seed=seed, home_tactics=team_tactics(tac[0]), away_tactics=team_tactics(tac[1]), **build)
    # the rules of 2026-12-02 (models.GameState.rules_restart / rules_end): off unless switched on
    s.rules_restart = os.environ.get("FB_RULES_RESTART") == "1"
    s.rules_end = os.environ.get("FB_RULES_END") == "1"
    # one pass formula (2026-12-03 evening, models.GameState.one_pass): off unless FB_ONE_PASS=1
    s.one_pass = os.environ.get("FB_ONE_PASS") == "1"
    # headers, volleys and the keeper's high ball (2026-12-03 night, models.GameState.aerial): off unless FB_AERIAL=1
    s.aerial = os.environ.get("FB_AERIAL") == "1"
    # the posts and the bar stop the ball (2026-12-08, models.GameState.woodwork): off unless FB_WOODWORK=1
    s.woodwork = os.environ.get("FB_WOODWORK") == "1"
    # the new pass decision (2026-12-05, models.GameState.pass_race, Workplan 10.30): off unless FB_PASS_RACE=1
    s.pass_race = os.environ.get("FB_PASS_RACE") == "1"
    # the yardstick of 2026-12-06 (models.GameState.pass_race_old_team): job[5]["old_pass"] = "h" or "a", that side
    # plays the old pass decision (the engine on the old decision, against the clubs on the new one)
    old_side = (job[5] or {}).get("old_pass") if len(job) > 5 and isinstance(job[5], dict) else None
    if old_side in ("h", "a"):
        s.pass_race_old_team = (s.home_team if old_side == "h" else s.away_team).team_id
    # reaction time and anticipation (2026-12-02 evening, Workplan 1.15; app/engine/perception.py): off unless
    # FB_REACTION=1; anticipation the same for every player (FB_ANTICIPATION, default perception.ANTICIPATION)
    s.reaction = os.environ.get("FB_REACTION") == "1"
    if s.reaction:
        from app.engine import perception as _perc
        a = float(os.environ.get("FB_ANTICIPATION", _perc.ANTICIPATION))
        # the delays in ticks (2026-12-03, the user: "a reaction time of 0.2"): FB_REACT_PLAYER, FB_REACT_BALL
        s.react_player_ticks = int(os.environ.get("FB_REACT_PLAYER", _perc.REACT_PLAYER_TICKS))
        s.react_ball_ticks = int(os.environ.get("FB_REACT_BALL", _perc.REACT_BALL_TICKS))
        if not (0 <= s.react_player_ticks < _perc.KEEP and 0 <= s.react_ball_ticks < _perc.KEEP):
            raise ValueError(f"FB_REACT_PLAYER / FB_REACT_BALL: 0 .. {_perc.KEEP - 1} ticks")
        for p in s.all_players():
            p.anticipation = a
    apply(s, home, away)
    return s


class Observer:
    """What play() measures, followed tick by tick (2026-11-30: taken out of play() so the live game can follow the
    user's match with the same code): xG per attack, reach, and with `want` every gain of the ball and every shot.
    after_tick() after every tick; result() at the end.  rm = the Rust match playing the state, or None (Python)."""

    def __init__(self, s, want=None, rm=None):
        import numpy as np
        from app.engine.constants import PITCH_LENGTH, PITCH_WIDTH
        from app.engine.decisions.value import shot_value
        from app.engine.personal.shots import Calibration
        self.np, self.PL, self.PW, self.shot_value = np, PITCH_LENGTH, PITCH_WIDTH, shot_value
        cal = _ST.get("cal") or Calibration()
        _ST["cal"] = cal
        self.cal = cal
        self.s, self.rm, self.want = s, rm, want
        self.team_of = {p.player_id: p.team_id for p in s.all_players()}
        self.seen, self.att, self.cur = {1: 0, 2: 0}, {1: 0.0, 2: 0.0}, {1: [], 2: []}
        self.teams = {1: s.home_team, 2: s.away_team}
        # REACH (2026-11-28, the new target): per attack (a spell of a side's control, ended when the other side has
        # the ball) the best scoring position the side had the ball in, as the calibrated chance of a shot from there
        # minus the chance from far out (so a spell that never came near counts 0), whether or not a shot was taken.
        self.peak, self.reach, self.far = {1: 0.0, 2: 0.0}, {1: 0.0, 2: 0.0}, float(cal(0.0))
        self.ev, self.sh = [], []
        self.keepers = {p.player_id for p in s.all_players() if p.position == "GK"}
        self.last_owner = None
        self.error = None
        self.t0 = time.time()
        # GOALS (2026-12-01, Workplan 10.18 / 10.20; only when `want` has "goals"): every shot's geometry at the strike
        # (distance, peak height, the defending keeper's distance off his line, the defenders), every goal tied to its
        # shot, and with want["blame"] = B each conceding player's share of B goals of blame (decision D-22 b).
        self.track = bool(want) and bool(want.get("goals"))
        self.shotrec, self.goals, self.blame, self.prev_score = [], [], {}, (0, 0)
        # OPEN SHOOTING MOMENTS (2026-12-01, Workplan 10.22; only when `want` has "cone"): every 5 ticks while a player
        # has the ball within CONE_ZONE_M of the goal he attacks, how open the cone to the goal is (openness()).
        self.cone = bool(want) and bool(want.get("cone"))
        self.moments = []
        # THE OPEN CHANCE MEASURE (2026-12-01, Workplan 10.21 / 10.22; only when `want` has "xg_open" = the fitted
        # weights, tleague/xg_open.json): every shot's chance from distance, angle and openness together (xg_open());
        # it replaces the old chance in the shot list (so in the credit and the value of the ball) and is summed per
        # side as "xg_open" beside the old "xg". With want["floor"] too, the value of the ball at every gain near the
        # goal is never below the open chance of shooting from there (self.floor, one per gain, 0 elsewhere).
        self.xgo = want.get("xg_open") if want else None
        self.floor_on = bool(want) and bool(want.get("floor")) and self.xgo is not None
        self.floor = []
        self.att_open, self.cur_open = {1: 0.0, 2: 0.0}, {1: [], 2: []}
        # PLAY OFF THE BALL (2026-12-02, Workplan 10.23; only with want["offball"] and the open chance): per gain, the
        # opponents a receiver got beyond and who forced a loss (self.evx, one per gain); per defender, the open chance
        # he denied at shots and at gains near goal (self.denial).
        self.offball = bool(want) and bool(want.get("offball")) and self.xgo is not None
        self.evx, self.denial = [], {}
        self.deny_cur = {}          # this attack's largest denial per defender, counted once when the attack ends
        # CLEARANCES (2026-12-02, want["clear"]): per gain also the distance of the nearest opponent (self.evx "press")
        self.clear = bool(want) and bool(want.get("clear"))
        # PLAYER STATISTICS (2026-12-07, v0.1.0 task 6.12; only with want["pstats"], the league games): per shot who
        # struck it (the engine's last shooter, also for a header that was never "owned") and whether it came from a
        # cross (the engine's own cross_shots count rose); at the end each player's engine counters (passes, shots,
        # goals, touches ...) by his player id. The rest (assists, chances made, balls won) comes from ev afterwards.
        self.pstats = bool(want) and bool(want.get("pstats"))
        self.psh, self.xshots = [], {1: 0, 2: 0}
        # THE MORE STRATEGY PARTS (2026-12-07, Workplan 10.31, 10.32, 10.39; only with want["strat"]; tleague
        # TL_STRAT_MORE). Per attack (a side's spell on the ball, ended when the other side has it): whether it had the
        # ball in the penalty area, whether it shot from there, and every 5 ticks near goal the chance of shooting now
        # (the open chance with want["xg_open"], else the old one); the shot's own chance closes the series. Per side:
        # attacks with a shot from the box, attacks that had the ball in the box and ended without a shot, the open
        # chance wasted (per attack the largest drop from a moment >= STRAT_FLOOR to the best it reached afterwards) and
        # the open chance the attacks had (per attack with such a moment, its best: open_sum),
        # and every 5 ticks while the other side has the ball in this side's half, its outfield players between the
        # ball and its own goal.
        self.strat = bool(want) and bool(want.get("strat"))
        self.sa = None
        self.slast = {1: None, 2: None}
        self.sres = {t: dict(box_shot=0, box_none=0, waste=0.0, wasted=0, open_sum=0.0, behind_sum=0.0, behind_n=0)
                     for t in (1, 2)}

    def deny_flush(self):
        for p, x in self.deny_cur.items():
            self.denial[p] = self.denial.get(p, 0.0) + x
        self.deny_cur = {}

    def close(self, t):
        if self.cur[t]:
            q = 1.0
            for x in self.cur[t]:
                q *= 1.0 - x
            self.att[t] += 1.0 - q
            self.cur[t] = []
        if self.cur_open[t]:
            q = 1.0
            for x in self.cur_open[t]:
                q *= 1.0 - x
            self.att_open[t] += 1.0 - q
            self.cur_open[t] = []

    def open_chance(self, bx, by, gx, t):
        """xg_open() of a shot from (bx, by) by side t now."""
        sv = float(self.shot_value(self.np.array([bx, by]), gx))
        return xg_open(sv, self.open_now(bx, by, gx, t), self.xgo)

    def look(self):
        """(finished, tick, ball owner id, ball x, ball y, shots by side, direction by side) after the tick."""
        s, rm, teams = self.s, self.rm, self.teams
        if rm is None:
            b = s.ball
            return (s.finished, s.tick, b.owner_id, float(b.pos[0]), float(b.pos[1]),
                    {1: s.stats.home.shots, 2: s.stats.away.shots}, {1: teams[1].direction, 2: teams[2].direction})
        tk, fin, oid, bx, by, hs, as_, hd, ad = rm.glance()
        return fin, tk, oid, bx, by, {1: hs, 2: as_}, {1: hd, 2: ad}

    def gained(self, tk, oid, bx, by, direction):
        """A player gained the ball: (tick, pid, team, x along his attack, |y| from the middle, outfield opponents
        goal-side of the ball, outfield team-mates goal-side of it toward their own goal)."""
        if self.rm is None:
            where = {p.player_id: (float(p.pos[0]), float(p.pos[1])) for p in self.s.all_players()}
        else:
            where = {q[0]: (float(q[1][0]), float(q[1][1])) for q in self.rm.frame()[2]}
        team_of, keepers = self.team_of, self.keepers
        t = team_of[oid]
        d = direction[t]
        ahead = sum(1 for pid, (x, _) in where.items() if team_of[pid] != t and pid not in keepers and (x - bx) * d > 0)
        behind = sum(1 for pid, (x, _) in where.items() if team_of[pid] == t and pid not in keepers and (x - bx) * d < 0)
        xt = bx if d == 1 else self.PL - bx
        prev = self.ev[-1] if self.ev else None
        self.ev.append((int(tk), int(oid), int(t), float(xt), abs(float(by) - self.PW / 2.0), ahead, behind))
        gx = self.PL if d == 1 else 0.0
        near = math.hypot(bx - gx, by - self.PW / 2.0) <= CONE_ZONE_M
        if self.floor_on:
            self.floor.append(self.open_chance(bx, by, gx, t) if near else None)     # None: no floor there
        if self.offball or self.clear:
            x = {}
            if self.offball:
                if prev is not None and prev[2] != t:
                    self.deny_flush()                            # the other side's attack is over
                if prev is not None and prev[2] == t and prev[1] != oid:
                    x["beaten"] = int(prev[5]) - int(ahead)      # opponents he got beyond since the pass was played
                elif prev is not None and prev[2] != t and prev[1] in where:
                    lx, ly = where[prev[1]]                      # who closed the man who lost it
                    x["forcers"] = [p for p, (px, py) in where.items() if team_of.get(p) == t and p != oid
                                    and p not in keepers and math.hypot(px - lx, py - ly) <= 3.0]
            if self.clear:
                # how closely he was pressed when he got it (the danger a clearance of his takes away)
                x["press"] = min((math.hypot(px - bx, py - by) for p, (px, py) in where.items()
                                  if team_of.get(p) != t and p not in keepers), default=99.0)
            self.evx.append(x)
            if self.offball and near:
                self.deny(bx, by, gx, t)

    def deny(self, bx, by, gx, t):
        """Each defender's share of the open chance from (bx, by): how much it would rise without him (chokes and
        blocks graded by the chance they take away)."""
        snap = self.snapshot()
        o = 3 - t
        defs = [(p, v) for p, v in snap.items() if self.team_of.get(p) == o and p not in self.keepers]
        kp = next((snap[p] for p in self.keepers if self.team_of.get(p) == o and p in snap), None)
        sv = float(self.shot_value(self.np.array([bx, by]), gx))
        base = xg_open(sv, openness(bx, by, gx, [v for _, v in defs], kp), self.xgo)
        for j, (p, v) in enumerate(defs):
            # only a man between the ball and the goal can take any of it away
            if (v[0] - bx) * (gx - bx) <= 0.0 or abs(v[0] - bx) >= abs(gx - bx) + 1.0:
                continue
            without = xg_open(sv, openness(bx, by, gx, [w for i, (_, w) in enumerate(defs) if i != j], kp), self.xgo)
            if without - base > self.deny_cur.get(p, 0.0):
                self.deny_cur[p] = without - base

    def player_shot(self, now, t, xg):
        """want["pstats"]: (tick, shooter id, side, chance, from a cross) of the shot side t just struck."""
        if self.rm is None:
            shooter = self.s.ball.last_shooter_id
            cs = int((self.s.stats.home if t == 1 else self.s.stats.away).cross_shots)
        else:
            fr = self.rm.frame()
            shooter = fr[1][8]
            cs = int(fr[3][0 if t == 1 else 1].get("cross_shots", 0))
        cross = cs > self.xshots[t]
        self.xshots[t] = cs
        if shooter is None:                       # the engine had already let go of it (5 of 59 shots): the last owner
            shooter = self.last_owner
        self.psh.append((int(now), None if shooter is None else int(shooter), int(t), round(float(xg), 4), bool(cross)))

    def player_counts(self, sd):
        """want["pstats"]: {player id: the engine's counters} from a stats dump (the engine keys them by squad slot)."""
        out = {}
        for key, t in (("home_players", 1), ("away_players", 2)):
            players = self.teams[t].players
            for slot, v in sd.get(key, []):
                if 0 <= int(slot) < len(players):
                    out[int(players[int(slot)].player_id)] = {k: int(x) for k, x in dict(v).items()}
        return out

    def after_tick(self):
        """Returns (finished, tick)."""
        np, cal, peak, far = self.np, self.cal, self.peak, self.far
        finished, now, owner_id, bx, by, shots, direction = self.look()
        if self.want is not None and owner_id is not None and owner_id != self.last_owner and owner_id in self.team_of:
            self.last_owner = owner_id
            self.gained(now, owner_id, bx, by, direction)
        owner = self.team_of.get(owner_id) if owner_id is not None else None
        if owner in (1, 2):
            self.close(3 - owner)
            o = 3 - owner
            if peak[o] > 0.0:
                self.reach[o] += float(cal(peak[o])) - far
                peak[o] = 0.0
            gx = self.PL if direction[owner] == 1 else 0.0
            sv = float(self.shot_value(np.array([bx, by]), gx))
            if sv > peak[owner]:
                peak[owner] = sv
        for t in self.teams:
            while self.seen[t] < shots[t]:
                self.seen[t] += 1
                gx = self.PL if direction[t] == 1 else 0.0
                xg = float(cal(float(self.shot_value(np.array([bx, by]), gx))))
                self.cur[t].append(xg)
                xgo = None
                if self.xgo is not None:
                    xgo = self.open_chance(bx, by, gx, t)
                    self.cur_open[t].append(xgo)
                    if self.offball:
                        self.deny(bx, by, gx, t)                 # blocks: the lanes they closed at the strike
                if self.want is not None:
                    self.sh.append((int(now), self.last_owner, t, xg if xgo is None else xgo))
                if self.pstats:
                    self.player_shot(now, t, xg if xgo is None else xgo)
                if self.track:
                    self.shot_detail(now, t, xg, gx)
                if self.strat:
                    self.strat_shot(t, xg if xgo is None else xgo)
        if self.strat:
            self.strat_tick(now, owner, bx, by, direction)
        if self.cone and owner in (1, 2) and now % 5 == 0:
            gx = self.PL if direction[owner] == 1 else 0.0
            if math.hypot(bx - gx, by - self.PW / 2.0) <= CONE_ZONE_M:
                self.moments.append((int(now), owner_id, owner) + self.open_now(bx, by, gx, owner))
        if self.track:
            sc = self.s.home_score, self.s.away_score
            if self.rm is not None:
                sc = tuple(self.rm.score)
            for t in (1, 2):
                for _ in range(int(sc[t - 1]) - int(self.prev_score[t - 1])):
                    self.goal(now, t)
            self.prev_score = sc
        return finished, now

    def in_box(self, bx, by, d):
        """The ball at (bx, by) in the penalty area of the goal a side attacking in direction d attacks."""
        from app.engine.constants import PENALTY_AREA_DEPTH, PENALTY_AREA_WIDTH
        xt = bx if d == 1 else self.PL - bx
        return xt >= self.PL - PENALTY_AREA_DEPTH and abs(by - self.PW / 2.0) <= PENALTY_AREA_WIDTH / 2.0

    def strat_shot(self, t, chance):
        """A shot by side t (want["strat"]): its attack shot, from the box if the shooter had the ball there."""
        a = self.sa
        if a is None or a["t"] != t:
            return
        a["shot"] = True
        a["ch"].append(float(chance))
        a["last_shot"] = len(a["ch"])
        p = self.slast[t]
        if p is not None and self.in_box(p[0], p[1], p[2]):
            a["box_shot"] = True

    def strat_tick(self, now, owner, bx, by, direction):
        if owner not in (1, 2):
            return                                       # a loose ball: the attack goes on
        a = self.sa
        if a is None or a["t"] != owner:
            if a is not None:
                self.strat_close(a)
            a = self.sa = dict(t=owner, box=False, box_shot=False, shot=False, ch=[], last_shot=0)
        d = direction[owner]
        self.slast[owner] = (bx, by, d)
        if not a["box"] and self.in_box(bx, by, d):
            a["box"] = True
        if now % 5 != 0:
            return
        gx = self.PL if d == 1 else 0.0
        if math.hypot(bx - gx, by - self.PW / 2.0) <= CONE_ZONE_M:
            if self.xgo is not None:
                c = self.open_chance(bx, by, gx, owner)
            else:
                c = float(self.cal(float(self.shot_value(self.np.array([bx, by]), gx))))
            a["ch"].append(float(c))
        xt = bx if d == 1 else self.PL - bx
        if xt > self.PL / 2.0:                           # the attackers have the ball in the defenders' half
            t = 3 - owner
            dt = direction[t]
            where = self.positions()[0]
            n = sum(1 for p, (x, _) in where.items()
                    if self.team_of.get(p) == t and p not in self.keepers and (x - bx) * dt < 0)
            self.sres[t]["behind_sum"] += n
            self.sres[t]["behind_n"] += 1

    def strat_close(self, a):
        t, r = a["t"], self.sres[a["t"]]
        if a["box_shot"]:
            r["box_shot"] += 1
        elif a["box"] and not a["shot"]:
            r["box_none"] += 1
        # the moments up to the attack's last shot (all of them when it never shot): the largest drop from a moment
        # worth shooting to the best the attack reached afterwards (a shot is never charged, whatever its outcome)
        ch = a["ch"][:a["last_shot"]] if a["shot"] else a["ch"]
        if ch and max(ch) >= STRAT_FLOOR:
            r["open_sum"] += max(ch)                     # the open chance the attack had (the share's base)
        best_after, worst = 0.0, 0.0
        if a["shot"]:                                    # the last shot is what the moments before it reached
            best_after, ch = ch[-1], ch[:-1]
        for c in reversed(ch):
            if c >= STRAT_FLOOR and c - best_after > worst:
                worst = c - best_after
            best_after = max(best_after, c)
        if worst > 0.0:
            r["waste"] += worst
            r["wasted"] += 1

    def positions(self):
        """{pid: (x, y)}, and the ball's (x, y, height, vz) now."""
        if self.rm is None:
            b = self.s.ball
            return ({p.player_id: (float(p.pos[0]), float(p.pos[1])) for p in self.s.all_players()},
                    (float(b.pos[0]), float(b.pos[1]), float(b.height), float(b.vz)))
        _, b, players, _ = self.rm.frame()
        return ({q[0]: (float(q[1][0]), float(q[1][1])) for q in players},
                (float(b[0][0]), float(b[0][1]), float(b[2][0]), float(b[2][1])))

    def snapshot(self):
        """{pid: (x, y, speed m/tick)} now."""
        if self.rm is None:
            return {p.player_id: (float(p.pos[0]), float(p.pos[1]), float(p.speed)) for p in self.s.all_players()}
        return {q[0]: (float(q[1][0]), float(q[1][1]), float(q[7])) for q in self.rm.frame()[2]}

    def open_now(self, bx, by, gx, t):
        """openness() of the ball at (bx, by) for side t attacking the goal at gx, from the players' positions now."""
        snap = self.snapshot()
        o = 3 - t
        opps = [v for p, v in snap.items() if self.team_of.get(p) == o and p not in self.keepers]
        kp = next((snap[p] for p in self.keepers if self.team_of.get(p) == o and p in snap), None)
        return openness(bx, by, gx, opps, kp)

    def shot_detail(self, now, t, xg, gx):
        from app.engine.constants import BALL_GRAVITY
        where, (bx, by, h, vz) = self.positions()
        o = 3 - t
        kp = next((where[p] for p in self.keepers if self.team_of.get(p) == o and p in where), None)
        dist = math.hypot(bx - gx, by - self.PW / 2.0)
        self.shotrec.append(dict(
            tick=int(now), team=t, shooter=self.last_owner, xg=xg, dist=dist,
            peak=h + (max(vz, 0.0) ** 2) / (2.0 * BALL_GRAVITY),
            off=abs(kp[0] - gx) if kp is not None else None, bx=bx, by=by, gx=gx,
            defs=[(p, x, y) for p, (x, y) in where.items() if self.team_of.get(p) == o and p not in self.keepers],
            keeper=next((p for p in self.keepers if self.team_of.get(p) == o), None), goal=False,
            open=self.open_now(bx, by, gx, t) if self.cone else None,
            sv=float(self.shot_value(self.np.array([bx, by]), gx)) if self.cone else None))

    def goal(self, now, t):
        """A goal for side t at tick `now`: tied to t's last shot (within 5 s); the blame shared out on the other side."""
        rec = next((r for r in reversed(self.shotrec) if r["team"] == t and now - r["tick"] <= 150 and not r["goal"]), None)
        if rec is not None:
            rec["goal"] = True
        self.goals.append(dict(tick=int(now), team=t, shot=rec))
        B = float(self.want.get("blame") or 0.0)
        if B <= 0.0:
            return
        o = 3 - t
        side = [p for p, tm in self.team_of.items() if tm == o]
        w = {}
        # who lost the ball: the last of side o to have it, when side t then kept it to the goal (within 20 s)
        j = next((k for k in range(len(self.ev) - 1, -1, -1) if self.ev[k][2] == o and self.ev[k][0] <= now), None)
        if j is not None and j + 1 < len(self.ev) and self.ev[j + 1][2] == t and now - self.ev[j + 1][0] <= 600:
            w[self.ev[j][1]] = w.get(self.ev[j][1], 0.0) + 1.0
        if rec is not None:
            gx = rec["gx"]
            for p, x, y in rec["defs"]:                    # beaten: near the ball and not goal-side of it at the strike
                if math.hypot(x - rec["bx"], y - rec["by"]) <= 20.0 and abs(x - gx) >= abs(rec["bx"] - gx):
                    w[p] = w.get(p, 0.0) + 1.0
            k = rec["keeper"]
            if k is not None and rec["off"] is not None:   # the keeper's stance: off his line, beaten from far out
                w[k] = w.get(k, 0.0) + 0.5 + min(max((rec["off"] - 2.0) / 2.0, 0.0), 3.0) + (1.0 if rec["dist"] > 20.0 else 0.0)
        W = sum(w.values())
        for p in side:
            self.blame[p] = self.blame.get(p, 0.0) + (0.3 if W > 0 else 1.0) * B / len(side)
        for p, x in w.items():
            self.blame[p] = self.blame.get(p, 0.0) + 0.7 * B * x / W

    def result(self, seed):
        s, rm, cal = self.s, self.rm, self.cal
        error = self.error
        now = s.tick if rm is None else rm.glance()[0]          # after an abandoned tick too, as before
        self.close(1)
        self.close(2)
        for t in (1, 2):
            if self.peak[t] > 0.0:
                self.reach[t] += float(cal(self.peak[t])) - self.far
        pl = None
        if rm is None:
            final = {"h": {k: getattr(s.stats.home, k) for k in STAT_KEYS},
                     "a": {k: getattr(s.stats.away, k) for k in STAT_KEYS}}
            if self.pstats:
                import dataclasses
                pl = self.player_counts({k: [(slot, dataclasses.asdict(v)) for slot, v in getattr(s.stats, k).items()]
                                         for k in ("home_players", "away_players")})
        else:
            try:
                sd = rm.state()["stats"]
                final = {"h": {k: sd["home"][k] for k in STAT_KEYS}, "a": {k: sd["away"][k] for k in STAT_KEYS}}
                if self.pstats:
                    pl = self.player_counts(sd)
            except BaseException as ex:                  # after a panic mid-tick the Rust state may not dump
                if isinstance(ex, (KeyboardInterrupt, SystemExit)):
                    raise
                final = {"h": {k: 0 for k in STAT_KEYS}, "a": {k: 0 for k in STAT_KEYS}}
                error = (error or "") + f"; stats lost: {type(ex).__name__}"
        out = dict(seed=seed, ticks=int(now), seconds=round(time.time() - self.t0, 1), error=error)
        for side, t in (("h", 1), ("a", 2)):
            out[side] = final[side]
            out[side]["xg"] = round(self.att[t], 4)
            out[side]["reach"] = round(self.reach[t], 4)
            if self.xgo is not None:
                out[side]["xg_open"] = round(self.att_open[t], 4)
        if self.want is not None:
            out["ev"], out["sh"] = self.ev, self.sh
            if self.pstats:
                out["psh"], out["pl"] = self.psh, pl or {}
            if self.floor_on:
                out["floor"] = self.floor
            if self.offball:
                self.deny_flush()
            if self.want.get("table") is not None:
                from app.ladder import value as VAL
                out["credit"] = VAL.credit(self.ev, self.sh, self.want["table"],
                                           floor=self.floor if self.floor_on else None,
                                           extra=self.evx if (self.offball or self.clear) else None,
                                           clear=self.clear)
                for p, x in self.denial.items():         # the chance each defender took away
                    out["credit"][p] = out["credit"].get(p, 0.0) + x
                if self.offball:
                    out["denial"], out["evx"] = self.denial, self.evx
                for p, b in self.blame.items():          # a goal conceded costs its players (D-22 b)
                    out["credit"][p] = out["credit"].get(p, 0.0) - b
            if self.track:
                # (side, distance m, peak height m, keeper off his line m, xG, goal) per shot; the blame per player
                out["shots"] = [(r["team"], round(r["dist"], 1), round(r["peak"], 2),
                                 None if r["off"] is None else round(r["off"], 1), round(r["xg"], 4), r["goal"])
                                for r in self.shotrec]
                out["goal_ticks"] = [(g["tick"], g["team"], g["shot"] is not None) for g in self.goals]
                out["blame"] = self.blame
            if self.strat:
                if self.sa is not None:
                    self.strat_close(self.sa)
                    self.sa = None
                out["strat"] = {"h": dict(self.sres[1]), "a": dict(self.sres[2])}
            if self.cone:
                out["spells"] = self.spells_open()
                if self.track:
                    # per shot: (side, distance, openness focused, openness now, open share, distance, opponents in
                    # the cone, the distance-and-angle chance shot_value, peak height, keeper off his line, goal)
                    out["shots_open"] = [(r["team"], round(r["dist"], 1)) + tuple(r["open"])
                                         + (r["sv"], r["peak"], r["off"], r["goal"])
                                         for r in self.shotrec if r["open"] is not None]
        return out

    def spells_open(self):
        """Every spell on the ball with a sampled moment near goal: (side, its best moment's openness focused, now,
        open share, distance, opponents in the cone, shot taken in the spell, goal from it)."""
        out = []
        for k, (t0, pid, team, *_r) in enumerate(self.ev):
            t1 = self.ev[k + 1][0] if k + 1 < len(self.ev) else 10 ** 9
            ms = [m for m in self.moments if m[1] == pid and t0 <= m[0] < t1]
            if not ms:
                continue
            best = max(ms, key=lambda m: m[3])
            shot = next((r for r in self.shotrec if r["shooter"] == pid and t0 <= r["tick"] < t1), None)
            if shot is None:
                shot_any = any(s[1] == pid and t0 <= s[0] < t1 for s in self.sh)
            # how the spell went on from its best moment (the user, 2026-12-01: "sometimes it is worth running on
            # rather than shooting ... What I observe however is not that players run on, the worse: they turn
            # away and pass back"): closest he got to goal after it, and how the spell ended
            after = [m for m in ms if m[0] >= best[0]]
            closest = min(m[6] for m in after)
            took = shot is not None or shot_any
            if took:
                end = "shot"
            elif k + 1 >= len(self.ev):
                end = "other"
            else:
                _, pid2, team2, x2, y2, *_ = self.ev[k + 1]
                if team2 != team:
                    end = "lost"
                else:
                    d2 = math.hypot(self.PL - x2, y2)          # the receiver's distance to the goal
                    end = "pass forward" if d2 < closest - 2.0 else "pass back"
            out.append((team, round(best[3], 3), round(best[4], 3), round(best[5], 3), round(best[6], 1), best[7],
                        took, bool(shot is not None and shot["goal"]), end, round(best[6] - closest, 1)))
        return out


CONE_ZONE_M = 35.0          # moments sampled within this of the goal
STRAT_FLOOR = 0.08          # want["strat"]: a moment is worth shooting from this open chance on (the user, 2026-12-07)
CONE_LANES = 9              # shot lanes across the goal mouth


def openness(bx, by, gx, opps, kp):
    """How open the shot is from the ball at (bx, by) to the goal line at gx (2026-12-01, the user: "how free is the
    cone from the player towards the goal and how unlikely it is for blockers to reach the shot. If nobody is able to
    reach any of the possible shots, this is the most valuable. If some of the shot options can be possibly blocked,
    that's less valuable because they force a specific shot and then GK can choose to specifically close that shot
    lane."). opps = [(x, y, speed)] outfield opponents, kp = the keeper's (x, y, speed) or None.
    For CONE_LANES lanes across the goal (posts inset 0.3 m): free = the chance no outfield opponent reaches the lane
    before the ball (the engine's own rule, scoring._opponent_risk, at the shot speed). The keeper may cover the open
    part: placed at the centre of the open lanes (weighted by how open), beat = the chance he does not reach a lane.
    Returns (focused, now, open share, distance, opponents in the cone): focused = the best lane's free x beat against
    the focused keeper; now = the same against the keeper where he stands; open share = the mean of free."""
    from app.engine.constants import GOAL_TOP_Y, GOAL_BOTTOM_Y, SHOT_SPEED, SHOT_FRICTION_COEFF, GK_SPEED
    from app.engine.decisions.scoring import _ball_travel_ticks, _opponent_risk
    ys = [GOAL_TOP_Y + 0.3 + (GOAL_BOTTOM_Y - GOAL_TOP_Y - 0.6) * k / (CONE_LANES - 1) for k in range(CONE_LANES)]
    free, tt = [], []
    for y in ys:
        dx, dy = gx - bx, y - by
        d = math.hypot(dx, dy)
        ux, uy = dx / d, dy / d
        t_total = _ball_travel_ticks(SHOT_SPEED, SHOT_FRICTION_COEFF, d)
        q = 1.0
        for ox, oy, sp in opps:
            proj = (ox - bx) * ux + (oy - by) * uy
            if proj <= 0.0 or proj >= d:
                continue
            perp = abs((ox - bx) * uy - (oy - by) * ux)
            q *= 1.0 - _opponent_risk(perp, sp, _ball_travel_ticks(SHOT_SPEED, SHOT_FRICTION_COEFF, proj))
        free.append(q)
        tt.append(t_total)
    w = sum(free)
    ky_focus = sum(f * y for f, y in zip(free, ys)) / w if w > 1e-9 else (GOAL_TOP_Y + GOAL_BOTTOM_Y) / 2.0

    def best(ky):
        return max(f * (1.0 - _opponent_risk(abs(y - ky), GK_SPEED, t)) for f, y, t in zip(free, ys, tt))

    focused = best(ky_focus)
    now = best(kp[1]) if kp is not None else max(free)
    # opponents inside the triangle ball - posts
    def inside(ox, oy):
        if (ox - bx) * (gx - bx) <= 0 or abs(ox - bx) >= abs(gx - bx):
            return False
        f = (ox - bx) / (gx - bx)
        lo, hi = by + (GOAL_TOP_Y - by) * f, by + (GOAL_BOTTOM_Y - by) * f
        return lo <= oy <= hi
    n_cone = sum(1 for ox, oy, _ in opps if inside(ox, oy))
    return (focused, now, sum(free) / len(free), math.hypot(bx - gx, by - (GOAL_TOP_Y + GOAL_BOTTOM_Y) / 2.0), n_cone)


def xg_open(sv, op, model):
    """The chance of a shot from distance, angle and openness together (2026-12-01, the user: "xG should combine angle,
    distance and the openness all together"): the logistic model fitted by tleague/fit_xg_open.py on census shots
    (model = its json: "model" names the features, "w" the weights, intercept first). sv = shot_value (the old
    distance-and-angle chance), op = openness() of the shot."""
    def lg(p):
        p = min(max(float(p), 1e-3), 1.0 - 1e-3)
        return math.log(p / (1.0 - p))
    focused, _now, share = op[0], op[1], op[2]
    name = model["model"]
    if name.startswith("M6"):
        f = (lg(sv), share, share * lg(sv), lg(focused))
    elif name.startswith("M5"):
        f = (lg(sv), share, share * lg(sv))
    elif name.startswith("M3"):
        f = (lg(sv), share, lg(focused))
    elif name.startswith("M1"):
        f = (lg(sv), share)
    else:
        raise ValueError(f"xg_open: unknown model {name}")
    w = model["w"]
    z = w[0] + sum(a * b for a, b in zip(w[1:], f))
    return 1.0 / (1.0 + math.exp(-z)) if z > -700.0 else 0.0


def play(job):
    """job = (seed, home spec, away spec, ticks or None).  One match of the league's game (FB_ARENA_RUST=1: played by
    the Rust engine; the measures are worked out by the same code either way, Observer)."""
    seed, ticks = job[0], job[3]
    # optional (2026-11-30, the training league): job[5] = {"events": True} records every moment a player gains the
    # ball and every shot (tleague/value.py); with "table": a value table, also each player's credit in goals
    want = job[5] if len(job) > 5 and job[5] else None
    if want is not None and "old_pass" in want:                  # a setting of the match (prepare), not a measure
        want = {k: v for k, v in want.items() if k != "old_pass"} or None
    s = prepare(job)
    from app.engine.game_loop import tick
    rm = rust_match(s) if rust_on() else None
    ob = Observer(s, want, rm)
    finished, now = ob.look()[:2]
    while not finished and (ticks is None or now < ticks):
        try:
            if rm is None:
                tick(s)
            else:
                rm.play(1)
        except Exception as ex:                      # an extreme mind broke the engine: the match is abandoned here
            ob.error = f"{type(ex).__name__}: {ex}"[:200]
            break
        except BaseException as ex:                  # a Rust panic (pyo3's PanicException is not an Exception)
            if rm is None or isinstance(ex, (KeyboardInterrupt, SystemExit)):
                raise
            ob.error = f"{type(ex).__name__}: {ex}"[:200]
            break
        finished, now = ob.after_tick()
    return ob.result(seed)


def measures(r, side):
    """For-minus-against figures of one match for `side` ('h' or 'a')."""
    f, o = r[side], r["a" if side == "h" else "h"]
    d = lambda k: f[k] - o[k]  # noqa: E731
    per = 1000.0 / max(1, r["ticks"]) * 10.0          # per 10,000 ticks (one match)
    return dict(goals=d("goals") * per, xg=d("xg") * per, shots=d("shots") * per,
                reach=(f.get("reach", 0.0) - o.get("reach", 0.0)) * per,
                on_target=d("shots_on_target") * per, final_third=d("possession_final_third_ticks") * per / 1000.0,
                possession=d("possession_ticks") * per / 1000.0, passes=d("passes_completed") * per,
                points=(3 if d("goals") > 0 else 1 if d("goals") == 0 else 0)
                - (3 if d("goals") < 0 else 1 if d("goals") == 0 else 0))


def keep_awake():
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # continuous + system required
    except Exception:
        pass
