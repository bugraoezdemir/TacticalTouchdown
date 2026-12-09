"""The playable training ladder (2026-11-30).

The user: "build the ladder in a way that I become a player and watch and play also to have an idea of how games look
now. Since we are playing against engine anyways, we don't need a yardstick in the game. Playing against engine by the
end of seasons can be automated and no need to watch it. Just getting and seeing the results for all teams in a table
is enough."  DECIDED: fresh starts for all 24 clubs; the user's club (Freiburg) learns and drafts like every club; the
user's role is tactics only (its training sessions are run by its AI manager, the user's tactics on its own half).

The ladder is tladder.py's (24 clubs, 4 leagues of 6, 2 up / 2 down, training between matchdays, the draft at the
season's end, the judgement against the engine at the start and after every season).  This module is its server side
for the game (FB_LADDER=1, app/api/routes/tournament.py calls it): the game's view of the ladder L["tournament"]
(app.engine.tournament.Tournament: teams, leagues, fixtures, past seasons), the user's live match (built from the
matchday's plan, played by the Python engine in the training game's rules, followed by arena.Observer), the rest of
the matchday on worker processes behind it, the learning when everything is in, the season's end.
State: <folder>/state.pkl (folder = FB_LADDER_DIR, default <saves>/ladder: app/ladder/__init__.py SAVES).
"""
import os
import pickle
import random
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
USER = "Freiburg"
SEED = 13
WORKERS = int(os.environ.get("FB_LADDER_WORKERS", "11"))
_POOL = {}
_LIVE = {}                  # the user's match on show: state id, observer, plan index


def _mods():
    from app.ladder import tleague as T
    from app.ladder import tladder as TL
    T.A.setup()
    return T, TL


def default_dir():
    from app.ladder import SAVES
    from app.ladder import tladder as TL
    return os.environ.get("FB_LADDER_DIR") or os.path.join(SAVES, TL.MODE)      # saves/ladder or saves/league


def save(L):
    folder = L["folder"]
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "state.pkl")
    with open(path + ".tmp", "wb") as f:
        pickle.dump(L, f)
    os.replace(path + ".tmp", path)


def log(L, line):
    with open(os.path.join(L["folder"], "games.log"), "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M')}] {line}\n")


def _below_normal():
    """Worker start (2026-12-06; the user: "The game keeps getting interrupted"): the background games at below-normal
    priority, so the user's live match (the server's own process, the Python engine) keeps a fast core."""
    try:
        import ctypes
        from ctypes import wintypes
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = wintypes.HANDLE           # a 64-bit handle: untyped, the call fails silently
        k.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)       # BELOW_NORMAL_PRIORITY_CLASS
    except Exception:
        pass


def pool():
    if "pool" not in _POOL:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        _POOL["pool"] = ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context("spawn"),
                                            initializer=_below_normal)
    return _POOL["pool"]


# -- the state ---------------------------------------------------------------------------------------------------

def _tactics_dict(tt):
    import dataclasses
    return {f.name: getattr(tt, f.name) for f in dataclasses.fields(tt) if f.init}


def sync_user(L):
    """The user's stored tactics are the user's club's style (arena.TACTICS["user"]) for everything played from now."""
    T, TL = _mods()
    T.A.TACTICS[TL.USER_STYLE] = _tactics_dict(L["tournament"].team(L["user"] + 1).tactics)


def _division_of(L, ci):
    return next(d for d, div in enumerate(L["divs"]) if ci in div) + 1


def _fixtures(L):
    """The season's fixtures in the game's form, the same pairs as the ladder's (tladder.season_start)."""
    from app.engine.tournament import Fixture
    T, TL = _mods()
    out = []
    for r, rd in enumerate(T.fixtures(TL.size(L))):
        for d, div in enumerate(L["divs"]):
            for h, a in rd:
                out.append(Fixture(matchday=r + 1, home_id=div[h] + 1, away_id=div[a] + 1, division=d + 1))
    return out


def _club_words(c):
    """An AI club's manager in words: its profile's archetype (TL_PROFILES) or its style."""
    T, TL = _mods()
    return T.style_words(c) or _style_words(c["style"])


def _profiles_to_page(L):
    """After a season start (2026-12-07, Workplan 10.41 / 10.42): every AI club's profile (its formation and sliders,
    as its manager plays them now) on its Team page, and the season start's notes (the profiles drawn, the reviews) in
    the game's log."""
    T, TL = _mods()
    from app.engine.models import TeamTactics
    from app.engine.tournament import TacticsPreset
    t = L["tournament"]
    for ci, c in enumerate(L["clubs"]):
        tac = T.club_tac(c)
        if ci == L["user"] or not isinstance(tac, dict):
            continue
        team = t.team(ci + 1)
        team.preset = TacticsPreset(name=_club_words(c), tactics=TeamTactics(**tac))
        team.mind_label = f"AI manager: {_club_words(c)}"
    for line in L.pop("notes_new", []):
        log(L, line)


def _style_words(style):
    return {"default": "4-4-2", "433_high_press": "4-3-3 high press", "532_low_block": "5-3-2 low block",
            "4231_possession": "4-2-3-1 possession", "352_wings": "3-5-2 wings", "user": "the user's"}.get(style, style)


def user_name(L):
    return L["clubs"][L["user"]]["name"]


def _hand_over(L, ui, start):
    """A game from start minds managed by another club than the source's (2026-12-08, the user: "one can only play
    with freiburg"): the source's user club gets an AI manager who goes on playing the tactics its minds were trained
    under (the user's last ones); the chosen club becomes the user's, its first tactics those its AI manager played
    (as adopt does), its strategy weights the manager's until the user sets them."""
    T, TL = _mods()
    old = L["user"]
    if ui == old:
        return
    co, cn = L["clubs"][old], L["clubs"][ui]
    co["style"] = "default"
    co["tac"] = dict(start["user_tactics"])
    co.pop("arch", None)
    tac = T.club_tac(cn)
    start["user_tactics"] = dict(tac) if isinstance(tac, dict) else dict(T.A.TACTICS[tac])
    for k in ("tac", "arch", "cand_form", "rev"):
        cn.pop(k, None)
    cn["style"] = TL.USER_STYLE
    L["user"] = ui


def start_clubs(mode):
    """The clubs a new game of this mode can be managed with, in their leagues: [(name, league)]."""
    T, TL = _mods()
    from app.ladder import startminds
    L = startminds.load(mode)
    if L is None:
        from app.ladder.tladder import NAMES
        return [(name, None) for name in NAMES] if mode == "ladder" else None
    return [(L["clubs"][ci]["name"], d + 1) for d, div in enumerate(L["divs"]) for ci in div]


def create(folder, seed=SEED, user=None):
    """A new game, managed by the club named user (default Freiburg)."""
    T, TL = _mods()
    from app.engine.models import TeamTactics
    from app.engine.tournament import TacticsPreset, Tournament, TournamentTeam
    from app.ladder import startminds
    user = user or USER
    L = startminds.load(TL.MODE)                       # TL_START_MINDS: the minds of a played game (task 6.8)
    start = None if L is None else L["start_minds"]
    if L is None:
        L = TL.new_ladder(0.2, seed, "credit", 0.5, True, user=user)
    else:
        L["seed"] = seed
        names = [c["name"] for c in L["clubs"]]
        if user not in names:
            raise ValueError(f"{user} does not play in this mode")
        _hand_over(L, names.index(user), start)
    teams = []
    for ci, c in enumerate(L["clubs"]):
        d = _division_of(L, ci)
        style = "default" if ci == L["user"] else c["style"]
        # with start minds the user's club starts on the tactics its minds were trained under
        tac = start["user_tactics"] if start and ci == L["user"] else T.A.TACTICS[style]
        teams.append(TournamentTeam(
            team_id=ci + 1, name=c["name"], is_user=ci == L["user"],
            preset=TacticsPreset(name="Default", tactics=TeamTactics(**tac)),
            division=d, division_history=[d], mind={},
            mind_label="learning minds" if ci == L["user"] else f"AI manager: {_style_words(c['style'])}",
            mind_how="Club part + a personal part per player; learns in training and in league games; drafts."))
    L["tournament"] = Tournament(seed=seed, teams=teams, fixtures=[], user_team_id=L["user"] + 1, season=1, history=[])
    L.update(folder=folder, names={}, pending=None, created=time.time(), ladder_version=1)
    sync_user(L)
    TL.season_start(L)
    L["tournament"].fixtures = _fixtures(L)
    _profiles_to_page(L)
    save(L)
    log(L, f"new ladder: seed {seed}, {user_name(L)} in League {_division_of(L, L['user'])}"
           + (f", start minds of {os.path.basename(os.path.dirname(start['source']))} after season {start['season']}"
              if start else ""))
    return L


def adopt(src, folder, user=USER):
    """A playable game from a headless ladder's state between seasons (2026-12-02, the user: "build a game for me to
    watch with the new xG ... Start from where your run already reached"): the user's club takes the user's style, its
    first tactics those its AI manager played (the minds trained under them); the finished seasons' tables go into the
    history from the clubs' records; the next season's fixtures are drawn."""
    T, TL = _mods()
    from app.engine.models import TeamTactics
    from app.engine.tournament import SeasonRecord, TableRow, TacticsPreset, Tournament, TournamentTeam
    with open(src, "rb") as f:
        L = pickle.load(f)
    if L["md"] != 0 or L["started"] == L["season"]:
        raise ValueError("adopt: the source ladder must be between seasons")
    ui = [c["name"] for c in L["clubs"]].index(user)
    first = L["clubs"][ui]["style"]
    L["clubs"][ui]["style"] = TL.USER_STYLE
    L["user"] = ui
    teams = []
    for ci, c in enumerate(L["clubs"]):
        d = _division_of(L, ci)
        style = first if ci == ui else c["style"]
        teams.append(TournamentTeam(
            team_id=ci + 1, name=c["name"], is_user=ci == ui,
            preset=TacticsPreset(name="Default", tactics=TeamTactics(**T.A.TACTICS[style])),
            division=d, division_history=[h["div"] for h in c["hist"]] + [d], mind={},
            mind_label="learning minds" if ci == ui else f"AI manager: {_style_words(c['style'])}",
            mind_how="Club part + a personal part per player; learns in training and in league games; drafts."))
    history = []
    for s in range(L["season"]):
        tables = {}
        for d in range(1, TL.ndivs(L) + 1):
            rows = sorted(((c["hist"][s]["pos"], ci) for ci, c in enumerate(L["clubs"]) if c["hist"][s]["div"] == d))
            tables[d] = [TableRow(ci + 1, L["clubs"][ci]["name"], played=TL.mds(L), won=L["clubs"][ci]["hist"][s]["W"],
                                  drawn=L["clubs"][ci]["hist"][s]["Dr"], lost=L["clubs"][ci]["hist"][s]["L"],
                                  goals_for=L["clubs"][ci]["hist"][s]["GF"], goals_against=L["clubs"][ci]["hist"][s]["GA"])
                         for _, ci in rows]
        moved = [(ci + 1, c["hist"][s]["div"], c["hist"][s]["next_div"]) for ci, c in enumerate(L["clubs"])]
        history.append(SeasonRecord(season=s + 1, tables=tables, promoted=[t for t, a, b in moved if b < a],
                                    relegated=[t for t, a, b in moved if b > a], changes={}, notes={}))
    L["tournament"] = Tournament(seed=L["seed"], teams=teams, fixtures=[], user_team_id=ui + 1, season=L["season"] + 1,
                                 history=history)
    L.update(folder=folder, names={}, pending=None, created=time.time(), ladder_version=1, adopted_from=src)
    sync_user(L)
    TL.season_start(L)
    L["tournament"].fixtures = _fixtures(L)
    _profiles_to_page(L)
    save(L)
    log(L, f"adopted from {src} after season {L['season']}: {user} in League {_division_of(L, ui)}, its tactics "
           f"start as its AI manager's ({_style_words(first)})")
    return L


def load_or_create(folder=None):
    folder = folder or default_dir()
    path = os.path.join(folder, "state.pkl")
    if os.path.exists(path):
        _mods()
        with open(path, "rb") as f:
            L = pickle.load(f)
        L["folder"] = folder
        widen(L)
        sync_user(L)
        T, _ = _mods()
        if T.TR.upgrade_window(L):                     # a window opened before the days (task 6.18) starts them
            log(L, "the open transfer window starts its days (day 1)")
            save(L)
        return L
    os.makedirs(folder, exist_ok=True)                 # a fresh install: saves/ladder does not exist yet
    return create(folder)


def widen(L):
    """A game saved before a gene was added (2026-12-02 evening: pass_react, appended last): every array of the old
    vector length gets the new places as 0 (the engine's value; log2 of the gene). The league's trial directions get
    the new gene at their next draw."""
    import numpy as np
    from app.ladder import arena as A
    new = A.wide_dim()
    old = int(np.asarray(L["clubs"][0]["cu"]).shape[-1])
    if old >= new:
        return 0
    n = [0]

    def pad(o):
        if isinstance(o, np.ndarray) and o.dtype.kind == "f" and o.ndim >= 1 and o.shape[-1] == old:
            n[0] += 1
            w = [(0, 0)] * (o.ndim - 1) + [(0, new - old)]
            return np.pad(o, w)
        if isinstance(o, dict):
            for k in list(o):
                o[k] = pad(o[k])
            return o
        if isinstance(o, list):
            for k in range(len(o)):
                o[k] = pad(o[k])
            return o
        if isinstance(o, tuple):
            return tuple(pad(v) for v in o)
        return o

    for k in list(L):
        L[k] = pad(L[k])
    L.setdefault("widened", []).append((old, new, n[0]))
    return n[0]


# -- names and ratings -------------------------------------------------------------------------------------------

def name_for(L, ci, pid):
    key = (ci, int(pid))
    nm = L["names"].get(key)
    if nm is None:
        from app.engine.personal.league import FIRST, LAST
        rng = random.Random(L["seed"] * 1_000_003 + ci * 10_007 + int(pid))
        used = set(L["names"].values())
        for _ in range(1000):
            nm = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
            if nm not in used:
                break
        L["names"][key] = nm
    return nm


def season_ratings(L, ci):
    """Each squad player's rating this season, as the draft measures it: lam x his halves' results + (1 - lam) x his
    own credit against his position's (None before his first training game)."""
    T, TL = _mods()
    from app.ladder import prating as PR
    if PR.RATING2:                                    # task 6.16: the rating anchored in matches against other clubs
        return PR.club_scores(L, ci)
    n = T.np()
    c = L["clubs"][ci]
    fs0, fn0, cs0, cn0 = c["s0"]
    games = c["fn"] - fn0
    form = (c["fsum"] - fs0) / n.maximum(games, 1.0)
    cred = (c["csum"] - cs0) / n.maximum(c["cn"] - cn0, 1.0)
    lam = L.get("lam", 0.5)
    # <= 0: a player drafted or moved at the season's end has his counts reset before the next season's start
    return [None if games[i] <= 0 else float(lam * form[i] + (1.0 - lam) * cred[i]) for i in range(len(games))]


STRATEGY_MAX = 2.0


def strategy_view(L):
    """The strategy functions on the page (2026-12-03; the user: "add a strategy setting to the game"): whether this
    game learns with them (TL_STRATEGY), the result's share, the parts with their words, the presets and every club's
    weights ({} = the result alone)."""
    T, TL = _mods()
    return dict(enabled=bool(T.STRATEGY), share=float(T.STRATEGY_SHARE), parts=dict(T.STRATEGY_PARTS),
                presets={k: dict(v) for k, v in T.STRATEGIES.items()}, max_weight=STRATEGY_MAX,
                clubs={ci + 1: dict(T.club_strategy(c) or {}) for ci, c in enumerate(L["clubs"])})


def set_strategy(L, weights):
    """The user's club's strategy weights, each 0 .. STRATEGY_MAX; all 0 = the result alone. The club's running
    strategy averages are cleared, since they belonged to the old weights (the next league game starts them again)."""
    T, TL = _mods()
    w = {}
    for k, v in (weights or {}).items():
        if k not in T.STRATEGY_PARTS:
            raise ValueError(f"unknown strategy part {k!r}")
        v = min(STRATEGY_MAX, max(0.0, float(v)))
        if v > 0:
            w[k] = round(v, 2)
    c = L["clubs"][L["user"]]
    old = T.club_strategy(c) or {}
    c["strategy"] = w
    if w != old:
        c["smean"], c["ssd_t"] = None, None
        words = ", ".join(f"{k} {v:g}" for k, v in w.items()) or "none (the result alone)"
        log(L, f"season {L['tournament'].season} matchday {L['tournament'].current_matchday}: "
               f"{user_name(L)}'s strategy set to {words}")
    return w


def squad_view(L, team_id):
    """{slot: (name, position in the squad, rating)} for the XI the club fields (league_xi, slot order)."""
    T, TL = _mods()
    ci = team_id - 1
    c = L["clubs"][ci]
    if ci == L["user"]:
        sync_user(L)
    xi = T.league_xi(c)
    rates = season_ratings(L, ci)
    words = {"G": "keeper", "D": "defender", "M": "midfielder", "F": "forward"}
    return {k: (name_for(L, ci, c["ids"][i]), words[T.squad(c)[i]], None if rates[i] is None else round(rates[i], 2))
            for k, i in enumerate(xi)}


def player_ratings(L):
    out = {}
    T, TL = _mods()
    from app.ladder import prating as PR
    allp = PR.parts(L) if PR.RATING2 else None
    for ci, c in enumerate(L["clubs"]):
        for i, r in enumerate(PR.club_scores(L, ci, allp) if allp is not None else season_ratings(L, ci)):
            if r is not None:
                out[name_for(L, ci, c["ids"][i])] = round(r, 2)
    return out


# -- a matchday --------------------------------------------------------------------------------------------------

def needs_start_judgement(L):
    T, TL = _mods()
    return TL.YARDSTICK and not L["clubs"][0]["judge"]


def busy_total(L):
    T, TL = _mods()
    return len(L["clubs"]) * TL.JUDGE_GAMES * (2 if TL.YARD_OLD else 1)


def run_judgement(L, label, lock, job, on_done):
    """Every club's XI against the engine (background thread); job counts the matches."""
    T, TL = _mods()
    from concurrent.futures import as_completed
    with lock:
        jobs, key = TL.judge_jobs(L)
        n_new = len(jobs)
        if TL.YARD_OLD:                     # the second yardstick: the engine on the old pass decision, same seeds
            jobs2, key2 = TL.judge_jobs(L, old_pass=True)
            jobs = jobs + jobs2
    res = [None] * len(jobs)
    futs = {pool().submit(T.A.play, j): k for k, j in enumerate(jobs)}
    for fut in as_completed(futs):
        res[futs[fut]] = fut.result()
        with job.lock:
            job.done += 1
    with lock:
        err = TL.judged(L, key, res[:n_new], label)
        if TL.YARD_OLD:
            err += TL.judged(L, key2, res[n_new:], label, field="judge_old")
        save(L)
        log(L, f"judged against the engine ({label}){' and the old-pass engine' if TL.YARD_OLD else ''}: errors {err}")
    on_done()


def plan_matchday(L):
    """The matchday's plan (made when the user starts his match; kept until everything of it is in)."""
    T, TL = _mods()
    if L.get("pending") is None:
        sync_user(L)
        p = TL.matchday_plan(L)
        u = L["user"]
        p["user_k"] = next(k for k, mt in enumerate(p["meta"]) if mt[0] == "league" and u in (mt[1], mt[2]))
        p["res"] = [None] * len(p["jobs"])
        L["pending"] = p
        save(L)
    return L["pending"]


def live_state(L, fixture):
    """The user's match from the plan: the Python engine in the training game's rules, the minds of the plan (with
    the learning's variants), the user's tactics and per-player overrides as they are now, names and kits."""
    T, TL = _mods()
    from app.engine.kits import match_kits
    from app.engine.tournament import _apply_player_biases
    p = L["pending"]
    k = p["user_k"]
    job = list(p["jobs"][k])
    t = L["tournament"]
    home, away = t.team(fixture.home_id), t.team(fixture.away_id)
    sync_user(L)
    u = T.A.TACTICS[TL.USER_STYLE]
    job[4] = tuple(u if (tid == t.user_team_id) else tac for tid, tac in zip((fixture.home_id, fixture.away_id), job[4]))
    hk, ak = match_kits(home.name, away.name)
    s = T.A.prepare(tuple(job), match_id=f"md{fixture.matchday}-{home.name}-v-{away.name}", home_name=home.name,
                    away_name=away.name, home_kit=hk, away_kit=ak)
    mine = s.home_team if fixture.home_id == t.user_team_id else s.away_team
    _apply_player_biases(mine, t.team(t.user_team_id).preset)
    apps = p["meta"][k][4]
    for ci, first in ((fixture.home_id - 1, 1), (fixture.away_id - 1, 12)):
        c = L["clubs"][ci]
        for i, pid, role in apps[ci]:
            s.get_player(pid).name = name_for(L, ci, c["ids"][i])
    want = job[5] if len(job) > 5 else None
    _LIVE.clear()
    _LIVE.update(state_id=id(s), observer=T.A.Observer(s, want), seed=job[0], k=k, fixture=(fixture.home_id, fixture.away_id))
    return s


# -- the user's match on the Rust engine (FB_LIVE_RUST=1, 2026-12-06) ------------------------------------------
# The user: "this is way too slow and not watchable as it is now" (the new pass decision in the Python engine: about
# 37 ms a tick with the workers busy, against 33 ms for 1x). Each tick is played by the Rust engine (the same game:
# fb_engine/parity) and its state loaded back into the SAME GameState (state_io.load_into inplace), so the page, the
# observer, the recorder and the reactive manager read it as before. Anything that changes the match from outside
# (the user's tactics and player settings, the manager's changes) is seen by its signature and loaded into the Rust
# match (Match.reload, which keeps the match's memory across ticks); a new match (Reset) gets a new Rust match. A Rust failure falls back to the Python engine for the rest of the match.
_LIVE_RUST = {}


def _live_sig(state):
    from app.engine.state_io import BIAS
    sig = [repr(t.tactics) for t in (state.home_team, state.away_team)]
    for p in state.all_players():
        sig.append(tuple(getattr(p, "bias_" + b) for b in BIAS))
        sig.append(p.mind)
    return sig


def _live_lens(state):
    """Every player's lens as apply() left it for this match (arena.rust_match reads the same)."""
    T, TL = _mods()
    from app.ladder import judge_params as J
    lens = {}
    for p in state.all_players():
        pid = p.player_id
        th = J.JUDGE.get(pid)
        taste = [float(th[i]) for i in range(2 * len(J.KINDS))] if th is not None else None
        jm = [[float(x) for x in r] for r in T.A.JM[pid]] if pid in T.A.JM else None
        if taste is not None or jm is not None:
            lens[pid] = (taste, jm)
    return lens


_RUST_THREAD = {}


def _live_thread_first():
    """On the live match's thread (2026-12-06, the jams): out of Windows 11's power throttling for this process (a
    console in the background is otherwise put on the efficiency cores), and this thread above normal, so the 11
    background workers (below normal) never hold it up."""
    try:
        import ctypes
        from ctypes import wintypes

        class Throttle(ctypes.Structure):
            _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.GetCurrentThread.restype = wintypes.HANDLE
        k.SetProcessInformation.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
        k.SetThreadPriority.argtypes = (wintypes.HANDLE, ctypes.c_int)
        t = Throttle(1, 1, 0)           # PROCESS_POWER_THROTTLING_EXECUTION_SPEED: controlled, and off
        k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(t), ctypes.sizeof(t))   # ProcessPowerThrottling
        k.SetThreadPriority(k.GetCurrentThread(), 1)                                            # ABOVE_NORMAL
    except Exception:
        pass


def _on_rust_thread(fn):
    """Run fn on the one thread that owns the live Rust match. fb_engine.Match is unsendable (pyo3): it must be made,
    used and dropped on one thread, while the server answers each /tick on whichever of its threads is free -- on the
    first request from another thread the match panicked and the Python engine took over (found 2026-12-06: the jams)."""
    ex = _RUST_THREAD.get("ex")
    if ex is None:
        from concurrent.futures import ThreadPoolExecutor
        ex = _RUST_THREAD["ex"] = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-rust",
                                                     initializer=_live_thread_first)
        import atexit
        atexit.register(lambda: ex.submit(_LIVE_RUST.clear).result())     # at shutdown too, on its own thread
    return ex.submit(fn).result()


def live_tick(state):
    from app.engine.game_loop import tick
    r = _LIVE_RUST
    if r.get("state_id") != id(state):
        _on_rust_thread(r.clear)                    # the last match's Rust object dropped on its own thread
        r.update(state_id=id(state), lens=_live_lens(state), failed=False)
    if r["failed"]:
        return tick(state)
    T, TL = _mods()
    fe, io = T.A._rust_ready()
    loading = False
    try:
        sig = _live_sig(state)
        fresh = r.get("m") is None or r.get("tick") != state.tick        # a new match, or one moved on without us
        changed = r.get("sig") != sig
        canon = io.export(state) if (fresh or changed) else None

        def step():
            if fresh:
                r["m"] = None
                m = fe.Match("arena", canon)
                for pid, (taste, jm) in r["lens"].items():
                    m.set_lens(pid, taste, jm)
                r["m"] = m
            elif changed:
                # changed from outside: the new state into the same Rust match, which keeps its memory across ticks
                # (the carrier's views) as Python keeps its own; a new match would forget it and play on differently
                r["m"].reload(canon)
            r["m"].play(1)
            return r["m"].state()
        c = _on_rust_thread(step)
        loading = True
        io.load_into(state, c, inplace=True)
        loading = False
        r["tick"], r["sig"] = state.tick, _live_sig(state)
    except BaseException as ex:                      # a Rust panic is not an Exception
        if isinstance(ex, (KeyboardInterrupt, SystemExit)):
            raise
        r["failed"] = True
        _on_rust_thread(lambda: r.update(m=None))
        msg = (f"the live match on the Rust engine failed at tick {state.tick}: {type(ex).__name__}: {ex}; the Python "
               f"engine plays on (slowly)")
        print("!!! " + msg, flush=True)
        try:
            log(_LIVE.get("L") or {"folder": default_dir()}, msg)
        except Exception:
            pass
        if loading:                                  # the state may be half loaded: nothing to go on from
            raise
        return tick(state)
    return state


def after_tick(state):
    if _LIVE.get("state_id") == id(state):
        _LIVE["observer"].after_tick()


def finish_user(L, state):
    """The user's match is over: its result into the plan (the learning takes it like any other league game)."""
    if _LIVE.get("state_id") != id(state) or L.get("pending") is None:
        return
    r = _LIVE["observer"].result(_LIVE["seed"])
    L["pending"]["res"][_LIVE["k"]] = r
    _LIVE.clear()
    log(L, f"season {L['season'] + 1} matchday {L['pending']['md']}: the user's match {r['h']['goals']}-{r['a']['goals']}")


def _fixture(L, md, h, a):
    t = L["tournament"]
    return next(f for f in t.fixtures_for(md) if (f.home_id, f.away_id) == (h + 1, a + 1))


def run_matchday(L, lock, job, on_done):
    """Background thread: the matchday's other games on the workers, their league results into the tables as they
    land; when the user's match is in too, the learning; after the season's last matchday the judgement."""
    T, TL = _mods()
    from concurrent.futures import as_completed
    p = L["pending"]
    try:
        todo = [k for k in range(len(p["jobs"])) if k != p["user_k"] and p["res"][k] is None]
        todo.sort(key=lambda k: -(p["jobs"][k][3] or 10 ** 9))          # league games (full length) first
        futs = {pool().submit(T.A.play, p["jobs"][k]): k for k in todo}
        for fut in as_completed(futs):
            k = futs[fut]
            r = fut.result()
            with lock:
                p["res"][k] = r
                mt = p["meta"][k]
                if mt[0] == "league":
                    L["tournament"].record(_fixture(L, p["md"], mt[1], mt[2]), r["h"]["goals"], r["a"]["goals"])
            with job.lock:
                job.done += 1
        while p["res"][p["user_k"]] is None:                 # the user's match
            time.sleep(0.5)
        with job.lock:
            job.done += 1
        with lock:
            errors = sum(1 for r in p["res"] if r.get("error"))
            TL.matchday_done(L, p, p["res"])
            L["pending"] = None
            save(L)
            log(L, f"season {L['season'] + 1} matchday {p['md']} learned ({len(p['res'])} games, errors {errors})")
        if L["md"] == TL.mds(L) and TL.yard_due(L):       # v0.1.0: the judgement only in the development games
            with job.lock:
                job.total += busy_total(L)
            run_judgement(L, f"season {L['season'] + 1}", lock, job, lambda: None)
    except Exception as exc:
        with job.lock:
            job.error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        on_done()


def matchday_total(L):
    return len(L["pending"]["jobs"])


def next_season(L):
    """Promotion and relegation, the draft, the new season's fixtures."""
    T, TL = _mods()
    from app.engine.tournament import SeasonRecord
    t = L["tournament"]
    w = L.get("window")
    if w and w.get("open") and w["season"] == L["season"] - 1:
        # the second step (TL_TRANSFERS): the user closes the transfer window, the new season begins
        T.TR.close_window(L)
        _season_begins(L)
        return
    if L["md"] != TL.mds(L) or (TL.yard_due(L) and not TL.yard_done(L)):
        raise ValueError("the season or its judgement against the engine is not over")
    tables = {d: t.table(d) for d in range(1, TL.ndivs(L) + 1)}
    before = {ci: _division_of(L, ci) for ci in range(len(L["clubs"]))}
    TL.season_end(L)
    L["season"] += 1
    L["md"] = 0
    promoted, relegated, notes = [], [], {}
    for ci, c in enumerate(L["clubs"]):
        d = _division_of(L, ci)
        team = t.team(ci + 1)
        team.division = d
        team.division_history.append(d)
        if d < before[ci]:
            promoted.append(ci + 1)
        elif d > before[ci]:
            relegated.append(ci + 1)
        out = c["hist"][-1]["released"]
        if out:
            notes[ci + 1] = "released " + ", ".join(f"{name_for(L, ci, pid)} ({pos})" for pos, pid, _ in out)
    for m in (L.get("transfers") or []):
        if m["season"] == L["season"] - 1 and m["by"].startswith("AI"):
            for club, words in ((m["to"], f"bought {m['name']} ({m['position']}) from {m['frm']}"),
                                (m["frm"], f"sold {m['name']} ({m['position']}) to {m['to']}")):
                tid = next(k + 1 for k, c in enumerate(L["clubs"]) if c["name"] == club)
                notes[tid] = (notes[tid] + "; " if tid in notes else "") + words
    t.history.append(SeasonRecord(season=t.season, tables=tables, promoted=promoted, relegated=relegated, changes={},
                                  notes=notes))
    t.season += 1
    if (L.get("window") or {}).get("open"):
        log(L, f"season {t.season - 1} is over; the transfer window is open")
        save(L)
        return
    _season_begins(L)


def _season_begins(L):
    """The new season's fixtures (after the transfer window, if one is open)."""
    T, TL = _mods()
    t = L["tournament"]
    TL.season_start(L)
    t.fixtures = _fixtures(L)
    log(L, f"season {t.season} begins; {user_name(L)} in League {_division_of(L, L['user'])}")
    _profiles_to_page(L)
    save(L)


# -- the table against the engine -------------------------------------------------------------------------------

def ladder_view(L):
    T, TL = _mods()
    def rows(c):
        # the second yardstick (tladder.YARD_OLD) shown as its own column before each judgement against the engine,
        # so the latest column (the one the page sorts by) stays the main yardstick
        out = []
        old = c.get("judge_old") or []
        for k, j in enumerate(c["judge"]):
            if k < len(old):
                out.append((old[k][0] + TL.YARD_OLD_SUFFIX,) + tuple(old[k][1:]))
            out.append(j)
        return out
    labels = [j[0] for j in rows(L["clubs"][0])]
    clubs = []
    for ci, c in enumerate(L["clubs"]):
        drafts = [dict(season=h["season"], released=[dict(position=pos, name=name_for(L, ci, pid), rating=round(r, 2))
                                                      for pos, pid, r in h["released"]])
                  for h in c["hist"] if h["released"]]
        clubs.append(dict(team_id=ci + 1, name=c["name"], is_user=ci == L["user"], division=_division_of(L, ci),
                          style=_club_words(c), divisions=[h["div"] for h in c["hist"]],
                          judge=[dict(label=j[0], score=round(j[1], 2), goals=round(j[2], 2), xg=round(j[3], 2))
                                 for j in rows(c)],
                          drafted=c["drafted"], drafts=drafts))
    return dict(season=L["season"] + 1, matchday=L["md"], matchdays=TL.mds(L), labels=labels, judge_games=TL.JUDGE_GAMES,
                clubs=clubs)
