"""The personal-minds league (WP10): one state on disk, played live (the game's server, the user controls
Freiburg's tactics) or headlessly (scratch/personal/run_headless.py). Never both at once (a lock file).

STATE (state.pkl in the league folder): the Tournament (24 sides, six leagues of four, fixtures by matchday, the
tables, Freiburg's tactics) and the personal part: 264 players (a German name, his side and slot for good, the same
generic skills, his own mind, {} = the base mind, the engine's own), every result with its credits, the seasons'
ratings and changes, and Freiburg's tactical history.

RULES (the user, 2026-11-19; trials since 2026-11-20). All sides a neutral 4-4-2; Freiburg is the user's side and the
baseline control: its players keep the base mind (rated, never tried), only its tactics change, by the user.
Rating: a player's credits per match over the season, standardised within his role across the league (shown, but no
longer used to pick or reset players: over a 6-match season it is almost all luck). After a season: one up and one
down between neighbouring leagues.
Trials: after every matchday, players of Leagues 4-6 try a new mind (a random variation of their own: 3-5 values
moved 25-50 % up or down). Each side of League 6 gets 6 trials a season, League 5 four, League 4 two, Leagues 1-3
none; its players take turns. A trial replays up to 40 moments of the side's own recent matches where the player was
near the ball, 15 s each, once with his current mind and once with the new one, everything else the same; the new mind
is kept only if his side gained on average and clearly (mean at least one standard error above zero, and at least 4
moments where it made a difference). Otherwise he keeps his mind. No resets."""
import glob
import json
import math
import os
import pickle
import random
import time
from dataclasses import asdict, replace

import numpy as np

USER = "Freiburg"
SEED = 2026
ROLES = ("keeper", "full-back", "centre-back", "centre-back", "full-back", "wide midfielder", "central midfielder",
         "central midfielder", "wide midfielder", "forward", "forward")
VARY = {6: 3, 5: 2, 4: 1}            # version 1 (variation by rating): division -> players varied per side
TRIALS = {6: 6, 5: 4, 4: 2}          # version 2 (trials): division -> trials per side a season
VALUES_MOVED = (3, 5)
STEP_LOG2 = (math.log2(1.25), math.log2(1.5))
BAD_QUANTILE, BAD_SEASONS = 0.25, 3
INERT = ("restart_fear", "loss_fear", "clear_worth", "second_ball_read")
FIRST = ("Lukas", "Leon", "Finn", "Jonas", "Paul", "Elias", "Noah", "Felix", "Luis", "Maximilian", "Ben", "Tim",
         "Niklas", "Julian", "Moritz", "David", "Jan", "Tom", "Philipp", "Simon", "Fabian", "Tobias", "Florian",
         "Sebastian", "Daniel", "Alexander", "Matthias", "Michael", "Thomas", "Stefan", "Andreas", "Markus", "Christian",
         "Martin", "Johannes", "Benedikt", "Dominik", "Marcel", "Patrick", "Kevin", "Dennis", "Sven", "Jens", "Lars",
         "Oliver", "Jakob", "Anton", "Emil", "Karl", "Friedrich", "Konstantin", "Valentin", "Vincent", "Henrik", "Till",
         "Malte", "Hannes", "Lennart", "Mats", "Ole", "Bastian", "Torsten", "Ralf", "Jürgen", "Uwe", "Dirk", "Holger",
         "Kai", "Robin", "Marvin", "Nico", "Erik", "Carsten", "Björn", "Steffen", "Volker", "Rüdiger", "Gerd")
LAST = ("Müller", "Schmidt", "Schneider", "Fischer", "Weber", "Meyer", "Wagner", "Becker", "Schulz", "Hoffmann",
        "Schäfer", "Koch", "Bauer", "Richter", "Klein", "Wolf", "Schröder", "Neumann", "Schwarz", "Zimmermann",
        "Braun", "Krüger", "Hofmann", "Hartmann", "Lange", "Schmitt", "Werner", "Schmitz", "Krause", "Meier",
        "Lehmann", "Schmid", "Schulze", "Maier", "Köhler", "Herrmann", "König", "Walter", "Mayer", "Huber", "Kaiser",
        "Fuchs", "Peters", "Lang", "Scholz", "Möller", "Weiß", "Jung", "Hahn", "Schubert", "Vogel", "Friedrich",
        "Keller", "Günther", "Frank", "Berger", "Winkler", "Roth", "Beck", "Lorenz", "Baumann", "Franke", "Albrecht",
        "Schuster", "Simon", "Ludwig", "Böhm", "Winter", "Kraus", "Martin", "Schumacher", "Krämer", "Vogt", "Stein",
        "Jäger", "Otto", "Sommer", "Groß", "Seidel", "Heinrich", "Brandt", "Haas", "Schreiber", "Graf", "Dietrich",
        "Ziegler", "Kuhn", "Kühn", "Pohl", "Engel", "Horn", "Busch", "Bergmann", "Thomas", "Voigt", "Sauer", "Arnold")


def default_dir():
    here = os.path.dirname(os.path.abspath(__file__))
    backend = os.path.dirname(os.path.dirname(os.path.dirname(here)))
    return os.environ.get("FB_PERSONAL_DIR", os.path.join(backend, "scratch", "personal", "league"))


# -- the state ---------------------------------------------------------------------------------------------------

SYSTEM = "transfers"       # new leagues: version 3 (app/engine/personal/squads.py)


def _v3(st):
    return st.get("system") == "transfers"


def new_state(seed=SEED, system=None):
    if (system or SYSTEM) == "transfers":
        from . import squads as S
        st = S.new_state(seed, FIRST, LAST, USER)
        log_tactics(st, "start")
        return st
    from ..models import TeamTactics
    from ..tournament import CITY_NAMES, DIVISIONS, DIVISION_SIZE, Tournament, TournamentTeam, TacticsPreset, season_fixtures
    rng = random.Random(seed)
    order = list(CITY_NAMES)
    rng.shuffle(order)
    division = {name: 1 + i // DIVISION_SIZE for i, name in enumerate(order)}
    teams = [TournamentTeam(team_id=i + 1, name=name, is_user=name == USER,
                            preset=TacticsPreset(name="Default", tactics=TeamTactics()),
                            division=division[name], division_history=[division[name]], mind={},
                            mind_label="personal minds", mind_how="Every player has his own mind.")
             for i, name in enumerate(CITY_NAMES)]
    tournament = Tournament(seed=seed, teams=teams, fixtures=season_fixtures(teams, seed, 1),
                            user_team_id=next(t.team_id for t in teams if t.is_user), season=1, history=[])
    pairs = [(f, l) for f in FIRST for l in LAST]
    rng.shuffle(pairs)
    players = {}
    for t in teams:
        for slot in range(11):
            pid = (t.team_id - 1) * 11 + slot + 1
            players[pid] = dict(pid=pid, name=f"{pairs[pid - 1][0]} {pairs[pid - 1][1]}", team_id=t.team_id,
                                slot=slot, role=ROLES[slot], mind={}, streak=0, ratings=[], changes=[], trials=[])
    st = dict(tournament=tournament, players=players, results={}, seasons=[], tactics_log=[], created=time.time(),
              version=2, system="trials", trial_log=[])
    log_tactics(st, "start")
    return st


def load(folder=None):
    folder = folder or default_dir()
    return pickle.load(open(os.path.join(folder, "state.pkl"), "rb"))


def save(st, folder=None):
    folder = folder or default_dir()
    os.makedirs(folder, exist_ok=True)
    tmp = os.path.join(folder, "state.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(st, f)
    os.replace(tmp, os.path.join(folder, "state.pkl"))


def load_or_create(folder=None):
    folder = folder or default_dir()
    if os.path.exists(os.path.join(folder, "state.pkl")):
        return load(folder)
    st = new_state()
    save(st, folder)
    what = {"transfers": "version 3: squads of 22, line-ups by rating, money and transfers",
            "trials": "version 2: trials by replayed moments"}.get(st.get("system"), "version 1")
    log(folder, f"A new evolution of personal minds (WP10, {what}), "
                f"{time.strftime('%Y-%m-%d %H:%M')}: 24 sides, {len(st['players'])} players, "
                f"every mind the base, neutral 4-4-2; {USER} the user's side and the control. Leagues: " +
        " | ".join(f"{d}: {', '.join(t.name for t in st['tournament'].teams if t.division == d)}" for d in range(1, 7)))
    return st


def lock(folder, mode):
    """One mode at a time. Returns False if another live process holds it."""
    path = os.path.join(folder, "RUNNING")
    if os.path.exists(path):
        try:
            other = json.load(open(path))
        except Exception:
            other = None
        if other is not None and other.get("pid") != os.getpid() and _alive(other.get("pid")):
            return False
    os.makedirs(folder, exist_ok=True)
    json.dump(dict(mode=mode, pid=os.getpid(), since=time.strftime("%Y-%m-%d %H:%M:%S")), open(path, "w"))
    return True


def _alive(pid):
    if not pid:
        return False
    try:
        if os.name == "nt":
            import ctypes
            h = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
            if not h:
                return False
            code = ctypes.c_ulong()
            ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
            ctypes.windll.kernel32.CloseHandle(h)
            return code.value == 259           # STILL_ACTIVE
        os.kill(int(pid), 0)
        return True
    except Exception:
        return False


def unlock(folder):
    try:
        os.remove(os.path.join(folder, "RUNNING"))
    except OSError:
        pass


def log(folder, msg):
    with open(os.path.join(folder, "seasons.log"), "a", encoding="utf-8") as f:
        f.write(msg + "\n")


# -- matches -----------------------------------------------------------------------------------------------------

def key(season, fixture):
    return f"s{season:04d}_md{fixture.matchday:02d}_{fixture.home_id:02d}_{fixture.away_id:02d}"


def minds_of(st, team_id):
    if _v3(st):
        from . import squads as S
        P = st["players"]
        return {slot: dict(P[pid]["mind"]) for slot, pid in enumerate(S.lineup(st, team_id)) if P[pid]["mind"]}
    return {p["slot"]: dict(p["mind"]) for p in st["players"].values() if p["team_id"] == team_id and p["mind"]}


def names_of(st, team_id):
    if _v3(st):
        from . import squads as S
        return {slot: st["players"][pid]["name"] for slot, pid in enumerate(S.lineup(st, team_id))}
    return {p["slot"]: p["name"] for p in st["players"].values() if p["team_id"] == team_id}


def window_report(st, season=None):
    """The transfer window after a season (version 3 leagues only)."""
    if not _v3(st):
        return dict(season=None, seasons=[], moves=[], teams=[])
    from . import squads as S
    return S.window_report(st, season)


def squad_view(st, team_id):
    """The team page: {slot: (name, role, rating)} of the players a match would field now."""
    if _v3(st):
        from . import squads as S
        return S.squad_view(st, team_id)
    rates = current_ratings(st)
    return {p["slot"]: (p["name"], p["role"], round(rates[pid][0], 2) if pid in rates and rates[pid][0] is not None
                        else None)
            for pid, p in st["players"].items() if p["team_id"] == team_id}


def apply_personal(state, st, home_id, away_id):
    """Names and minds onto a freshly built match (the live one, or a headless one)."""
    from ..decisions import mind as M
    for team, tid in ((state.home_team, home_id), (state.away_team, away_id)):
        names, minds = names_of(st, tid), minds_of(st, tid)
        team.mind = None
        for slot, player in enumerate(team.players):
            player.name = names.get(slot, player.name)
            player.mind = M.make(minds[slot]) if minds.get(slot) else None


def job_for(st, fixture, folder=None):
    t = st["tournament"]
    home, away = t.team(fixture.home_id), t.team(fixture.away_id)
    k = key(t.season, fixture)
    snaps = os.path.join(folder or default_dir(), "snaps", f"s{t.season:04d}", f"{k}.pkl") \
        if st.get("system") == "trials" else None
    lineups = None
    if _v3(st):
        from . import squads as S
        lineups = [S.lineup(st, home.team_id), S.lineup(st, away.team_id)]
    return dict(key=k, season=t.season, matchday=fixture.matchday, division=fixture.division, snaps_out=snaps,
                lineups=lineups,
                seed=t.match_seed(fixture), home_id=home.team_id, away_id=away.team_id, home=home.name, away=away.name,
                home_preset=home.preset.copy(), away_preset=away.preset.copy(),
                home_minds=minds_of(st, home.team_id), away_minds=minds_of(st, away.team_id),
                home_names=names_of(st, home.team_id), away_names=names_of(st, away.team_id),
                out=os.path.join(folder or default_dir(), "rec", f"s{t.season:04d}", f"{k}_{home.name}_{away.name}.npz"))


def build_from_job(job):
    """The match, as Tournament.build_match would build it, with every player's name and mind."""
    from ..decisions import mind as M
    from ..factory import build_test_state
    from ..kits import match_kits
    from ..tournament import _apply_player_biases
    home_kit, away_kit = match_kits(job["home"], job["away"])
    state = build_test_state(match_id=f"md{job['matchday']}-{job['home']}-v-{job['away']}", seed=job["seed"],
                             home_name=job["home"], away_name=job["away"],
                             home_tactics=replace(job["home_preset"].tactics), away_tactics=replace(job["away_preset"].tactics),
                             home_kit=home_kit, away_kit=away_kit)
    _apply_player_biases(state.home_team, job["home_preset"])
    _apply_player_biases(state.away_team, job["away_preset"])
    for team, names, minds in ((state.home_team, job["home_names"], job["home_minds"]),
                               (state.away_team, job["away_names"], job["away_minds"])):
        team.mind = None
        for slot, player in enumerate(team.players):
            player.name = names.get(slot, player.name)
            player.mind = M.make(minds[slot]) if minds.get(slot) else None
    return state


def play_job(job, low=True, max_ticks=200_000):
    """A worker: play one match headlessly with recording and credits. Returns the summary."""
    os.environ.setdefault("FB_INERTIA", "1")
    os.environ.setdefault("FB_GRIP", "1")
    os.environ.setdefault("FB_RUST", "1")
    if low and os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
        except Exception:
            pass
    from .. import game_loop
    from ..game_loop import tick
    from .recorder import Recorder
    if os.environ.get("PL_HALF_TICKS"):                       # testing only: shorter halves
        game_loop.HALF_LENGTH_TICKS = int(os.environ["PL_HALF_TICKS"])
    from . import trials as TR
    t0 = time.time()
    state = build_from_job(job)
    rec = Recorder.attach(state)
    snaps = [] if job.get("snaps_out") else None
    from . import rust_league as RL
    if RL.on():                       # the Rust engine, unless FB_LEAGUE_RUST=0; recorded the same (rust_league.py)
        RL.play(state, rec, max_ticks, snaps, TR.SNAP_EVERY, TR.snapshot)
    n = 0
    while not RL.on() and not state.finished and n < max_ticks:
        tick(state)
        rec.after_tick(state)
        n += 1
        if snaps is not None and state.tick % TR.SNAP_EVERY == 0 and not state.finished:
            snaps.append(TR.snapshot(state))
    if snaps:
        TR.save_snapshots(job["snaps_out"], {k: job[k] for k in ("key", "season", "matchday", "home_id", "away_id")},
                          snaps)
    return finish_match(job, state, rec, seconds=time.time() - t0, source="headless")


def finish_match(job, state, rec, seconds=0.0, source="live"):
    summary = rec.finish(state)
    meta = {k: job[k] for k in ("key", "season", "matchday", "division", "seed", "home_id", "away_id", "home", "away",
                                "home_minds", "away_minds", "home_names", "away_names")}
    meta.update(source=source, score=[state.home_score, state.away_score], lineups=job.get("lineups"),
                home_tactics=asdict(job["home_preset"].tactics), away_tactics=asdict(job["away_preset"].tactics))
    rec.save(job["out"], meta)
    return dict(key=job["key"], season=job["season"], matchday=job["matchday"], home_id=job["home_id"],
                away_id=job["away_id"], score=[state.home_score, state.away_score], stats=state.stats,
                credit=summary["credit"], by_kind=summary["by_kind"], xg=summary["xg"], source=source,
                seconds=seconds, ticks=state.tick, lineups=job.get("lineups"))


def record(st, result):
    """A finished match into the season: the table and the credits (and, version 3, the players who played)."""
    t = st["tournament"]
    fx = next((f for f in t.fixtures_for(result["matchday"])
               if (f.home_id, f.away_id) == (result["home_id"], result["away_id"])), None)
    if fx is None or result["season"] != t.season:
        return False
    t.record(fx, result["score"][0], result["score"][1], result.get("stats"))
    new = result["key"] not in st["results"]
    st["results"][result["key"]] = {k: v for k, v in result.items() if k != "stats"}
    if new and _v3(st) and result.get("lineups"):
        from . import squads as S
        S.record(st, result)
    return True


def tactics_dict(tactics):
    d = asdict(tactics)
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()}


def log_tactics(st, source):
    """Freiburg's tactics, logged whenever they differ from the last entry."""
    t = st["tournament"]
    user = t.team(t.user_team_id)
    now = dict(tactics=tactics_dict(user.preset.tactics),
               player_biases={str(k): v for k, v in user.preset.player_biases.items()})
    if st["tactics_log"] and st["tactics_log"][-1]["value"] == now:
        return False
    st["tactics_log"].append(dict(season=t.season, matchday=t.current_matchday, time=time.strftime("%Y-%m-%d %H:%M:%S"),
                                  source=source, value=now))
    return True


# -- ratings and the season's end ------------------------------------------------------------------------------

def season_credits(st, season):
    per = {pid: dict(credit=0.0, matches=0, kinds={}) for pid in st["players"]}
    by_slot = {(p["team_id"], p["slot"]): pid for pid, p in st["players"].items()}
    for r in st["results"].values():
        if r["season"] != season:
            continue
        for side, tid in ((0, r["home_id"]), (1, r["away_id"])):
            for slot in range(11):
                pid = by_slot[(tid, slot)]
                per[pid]["credit"] += r["credit"][side][slot]
                per[pid]["matches"] += 1
                for k, v in r["by_kind"].items():
                    per[pid]["kinds"][k] = per[pid]["kinds"].get(k, 0.0) + v[side][slot]
    return per


def ratings(st, season):
    """{pid: (rating within his role, credits per match, matches)} for a season (so far)."""
    per = season_credits(st, season)
    cpm = {pid: per[pid]["credit"] / per[pid]["matches"] for pid in per if per[pid]["matches"]}
    out = {}
    for role in set(ROLES):
        ids = [pid for pid in cpm if st["players"][pid]["role"] == role]
        if len(ids) < 2:
            continue
        v = np.array([cpm[pid] for pid in ids])
        mu, sd = v.mean(), v.std() + 1e-9
        for pid, x in zip(ids, v):
            out[pid] = (float((x - mu) / sd), float(x), per[pid]["matches"])
    return out


_CACHE: dict = {}


def current_ratings(st):
    """The rating to show now: this season's so far, else the last season's (cached until a result or a season
    changes it)."""
    t = st["tournament"]
    k = (id(st), t.season, len(st["results"]), len(st["seasons"]), len(st.get("transfers", ())))
    if _CACHE.get("key") == k:
        return _CACHE["value"]
    if _v3(st):
        from . import squads as S
        now = S.current_ratings(st)
        _CACHE.update(key=k, value=now)
        return now
    now = ratings(st, t.season)
    if not now:
        now = {pid: (p["ratings"][-1][1], p["ratings"][-1][2], p["ratings"][-1][3])
               for pid, p in st["players"].items() if p["ratings"] and p["ratings"][-1][1] is not None}
    _CACHE.update(key=k, value=now)
    return now


def season_end(st, folder=None):
    """Close the season (every fixture played) and open the next."""
    from ..decisions import mind as M
    from ..tournament import PROMOTED, SeasonRecord, season_fixtures
    folder = folder or default_dir()
    if _v3(st):
        from . import squads as S
        return S.season_end(st, folder, log)
    t = st["tournament"]
    if not t.finished:
        raise ValueError("the season is not over")
    s = t.season
    rates = ratings(st, s)
    per = season_credits(st, s)
    # one up, one down
    lowest = t.divisions
    tables = {d: t.table(d) for d in range(1, lowest + 1)}
    promoted, relegated = [], []
    for d, rows in tables.items():
        for i, row in enumerate(rows):
            team = t.team(row.team_id)
            if i < PROMOTED and d > 1:
                team.division = d - 1
                promoted.append(team.team_id)
            elif i >= len(rows) - PROMOTED and d < lowest:
                team.division = d + 1
                relegated.append(team.team_id)
    # streaks, resets, variation (version 1 only; version 2 changes minds by trials during the season)
    trials_on = st.get("system") == "trials"
    for role in set(ROLES):
        ids = [pid for pid in rates if st["players"][pid]["role"] == role]
        cut = np.quantile([rates[pid][1] for pid in ids], BAD_QUANTILE)
        for pid in ids:
            p = st["players"][pid]
            p["streak"] = p["streak"] + 1 if rates[pid][1] <= cut else 0
    for pid, p in st["players"].items():
        r = rates.get(pid)
        p["ratings"].append((s, r[0] if r else None, r[1] if r else None, r[2] if r else 0))
    from .squads import league_genes
    genes = league_genes()              # all 102 varied genes since 2026-11-30 (squads.LEAGUE_GENE_COUNT)
    rng = random.Random(s * 7919 + 1)
    reset, varied = [], []
    user_id = t.user_team_id
    for pid, p in st["players"].items():
        if trials_on:
            break
        if p["team_id"] != user_id and p["streak"] >= BAD_SEASONS:
            p["streak"] = 0
            if p["mind"]:
                p["mind"] = {}
                p["changes"].append((s, "reset", {}))
                reset.append(pid)
    for team in t.teams:
        n = 0 if trials_on else VARY.get(team.division, 0)
        if not n or team.team_id == user_id:
            continue
        ids = sorted((pid for pid, p in st["players"].items() if p["team_id"] == team.team_id and pid not in reset),
                     key=lambda pid: rates.get(pid, (0.0,))[0])[:n]
        for pid in ids:
            p = st["players"][pid]
            moved = {}
            for g in rng.sample(genes, rng.randint(*VALUES_MOVED)):
                f = 2.0 ** (rng.choice((-1, 1)) * rng.uniform(*STEP_LOG2))
                moved[g] = M._clip(p["mind"].get(g, 1.0) * f)
            p["mind"] = {**p["mind"], **moved}
            p["changes"].append((s, "vary", moved))
            varied.append(pid)
    notes = {}
    for pid in varied + reset:
        tid = st["players"][pid]["team_id"]
        notes[tid] = notes.get(tid, "") + ("" if tid not in notes else ", ") + \
            f"{st['players'][pid]['name']} {'varied' if pid in varied else 'reset to the base mind'}"
    t.history.append(SeasonRecord(season=s, tables=tables, promoted=promoted, relegated=relegated, changes={}, notes=notes))
    # the log
    name = lambda tid: t.team(tid).name
    lines = [f"\n=== season {s} ==="]
    for d, rows in tables.items():
        lines.append(f"League {d}: " + "; ".join(f"{r.name} {r.points} pts ({r.won}-{r.drawn}-{r.lost}, "
                                                 f"{r.goals_for}:{r.goals_against})" for r in rows))
    lines.append("up: " + ", ".join(name(i) for i in promoted) + " | down: " + ", ".join(name(i) for i in relegated))
    res = [r for r in st["results"].values() if r["season"] == s]
    tc = np.array([(sum(r["credit"][0]) - sum(r["credit"][1]), r["score"][0] - r["score"][1]) for r in res], float)
    corr = float(np.corrcoef(tc[:, 0], tc[:, 1])[0, 1]) if len(tc) > 2 and tc[:, 0].std() > 0 and tc[:, 1].std() > 0 else float("nan")
    lines.append(f"{len(res)} matches ({sum(1 for r in res if r.get('source') == 'live')} live), "
                 f"{int(sum(sum(r['score']) for r in res))} goals; credit difference against goal difference a match: "
                 f"correlation {corr:+.2f}")
    for role in ("keeper", "centre-back", "full-back", "central midfielder", "wide midfielder", "forward"):
        ids = sorted((pid for pid in rates if st["players"][pid]["role"] == role), key=lambda pid: -rates[pid][0])
        lines.append(f"  best {role}s: " + ", ".join(
            f"{st['players'][pid]['name']} ({name(st['players'][pid]['team_id'])}) {rates[pid][1]:+.2f}" for pid in ids[:2]))
    if trials_on:
        tl = [x for x in st.get("trial_log", []) if x["season"] == s]
        kept = [x for x in tl if x["keep"]]
        lines.append(f"trials {len(tl)}, kept {len(kept)}" + (
            f" (mean gain of the kept {np.mean([x['mean'] for x in kept]):+.3f} a moment)" if kept else "") +
            f"; minds off the base: {sum(1 for p in st['players'].values() if p['mind'])} of {len(st['players'])}")
        by_team = {}
        for x in kept:
            by_team[x["team"]] = by_team.get(x["team"], 0) + 1
        if by_team:
            lines.append("  kept by side: " + ", ".join(f"{k} {v}" for k, v in sorted(by_team.items(), key=lambda kv: -kv[1])))
        import shutil
        for old in glob.glob(os.path.join(folder, "snaps", "s*")):       # keep this season's and the last one's
            try:
                if int(os.path.basename(old)[1:]) < s:
                    shutil.rmtree(old, ignore_errors=True)
            except ValueError:
                pass
    else:
        lines.append(f"varied {len(varied)}, reset {len(reset)}; minds off the base: "
                     f"{sum(1 for p in st['players'].values() if p['mind'])} of {len(st['players'])}")
    log(folder, "\n".join(lines))
    st["seasons"].append(dict(season=s, promoted=promoted, relegated=relegated, varied=varied, reset=reset, corr=corr,
                              kinds={str(pid): v["kinds"] for pid, v in per.items()}))
    t.season = s + 1
    for team in t.teams:
        team.division_history.append(team.division)
    t.fixtures = season_fixtures(t.teams, t.seed, t.season)
    return dict(season=s, varied=len(varied), reset=len(reset), corr=corr)


# -- trials (version 2) -------------------------------------------------------------------------------------------

MIN_MOMENTS = 8           # a player with fewer moments near the ball keeps his turn for later


def trial_plan(st, matchday, folder=None):
    """After a matchday: the trials it is due. Every side of Leagues 4-6 (but the user's) gets its share of TRIALS
    spread over the season; its players take turns (longest without a trial first). The candidate is a random
    variation of the player's own mind; the moments come from his side's matches this season and the last one."""
    from ..decisions import mind as M
    from . import trials as TR
    if st.get("system") != "trials":
        return []
    folder = folder or default_dir()
    t = st["tournament"]
    rng = random.Random(t.season * 100003 + matchday * 1009 + 17)
    from .squads import league_genes
    genes = league_genes()
    plan = []
    for team in sorted(t.teams, key=lambda x: x.team_id):
        q = TRIALS.get(team.division, 0)
        if not q or team.team_id == t.user_team_id:
            continue
        due = q * matchday // t.matchdays - q * (matchday - 1) // t.matchdays
        if due <= 0:
            continue
        moments = TR.team_moments(folder, (t.season - 1, t.season), team.team_id)
        queue = sorted((p for p in st["players"].values() if p["team_id"] == team.team_id),
                       key=lambda p: (p["trials"][-1]["order"] if p.get("trials") else -1, p["slot"]))
        for p in queue:
            if due <= 0:
                break
            mom = TR.moments_for(moments, p["slot"], TR.MOMENTS, rng)
            if len(mom) < MIN_MOMENTS:
                continue
            moved = {}
            for g in rng.sample(genes, rng.randint(*VALUES_MOVED)):
                f = 2.0 ** (rng.choice((-1, 1)) * rng.uniform(*STEP_LOG2))
                moved[g] = M._clip(p["mind"].get(g, 1.0) * f)
            plan.append(dict(pid=p["pid"], team=team.name, team_id=team.team_id, slot=p["slot"], matchday=matchday,
                             current=dict(p["mind"]), candidate={**p["mind"], **moved}, moved=moved, moments=mom))
            due -= 1
    return plan


def replay_trials(plan, pool):
    """Replay every planned trial's moments on the pool (touches no state). {trial index: [replay results]}"""
    from concurrent.futures import as_completed
    from . import trials as TR
    futs = {}
    for i, tr in enumerate(plan):
        for _, _, side, blob in tr["moments"]:
            futs[pool.submit(TR.replay_pair, blob, side, tr["slot"], tr["current"], tr["candidate"])] = i
    res = {i: [] for i in range(len(plan))}
    for f in as_completed(futs):
        res[futs[f]].append(f.result())
    return res


def apply_trials(st, plan, res):
    from . import trials as TR
    return [apply_trial(st, tr, TR.decide(res[i]), res[i]) for i, tr in enumerate(plan)]


def run_trials(st, plan, pool):
    """Replay, decide and apply. Returns the trial entries."""
    return apply_trials(st, plan, replay_trials(plan, pool))


def apply_trial(st, tr, d, replays=()):
    t = st["tournament"]
    p = st["players"][tr["pid"]]
    st["trial_seq"] = st.get("trial_seq", 0) + 1
    entry = dict(season=t.season, matchday=tr["matchday"], order=st["trial_seq"], pid=tr["pid"], name=p["name"],
                 team=tr["team"], role=p["role"], moved=tr["moved"], keep=d["keep"] and p["mind"] == tr["current"],
                 mean=d["mean"], se=d["se"], t=d["t"], n=d["n"], parted=d["parted"],
                 mean_xg=float(np.mean([r["gain_xg"] for r in replays])) if replays else 0.0)
    p.setdefault("trials", []).append(entry)
    st.setdefault("trial_log", []).append(entry)
    if entry["keep"]:
        p["mind"] = dict(tr["candidate"])
        p["changes"].append((t.season, "kept", dict(tr["moved"])))
    return entry


# -- the evolution tab -----------------------------------------------------------------------------------------

ZONES = {
    "own_flank": "his own third of the pitch, on a flank (outside the width of the penalty box)",
    "own_mid": "his own third of the pitch, in the central channel (the width of the penalty box)",
    "mid_flank": "the middle third, on a flank",
    "mid_mid": "the middle third, in the central channel",
    "fin_flank": "the final third (the third he attacks), on a flank",
    "fin_mid": "the final third, in the central channel",
}
MOMENTS = {
    "won": "the first seconds after his side has won the ball (3 s, fading over the last second)",
    "lost": "the first seconds after his side has lost the ball (3 s, fading over the last second)",
}


def evolution(st):
    from ..decisions import mind as M
    t = st["tournament"]
    genes = [dict(name=g, group=spec[0], text=spec[1], moment=M.MOMENT_OF.get(g), inert=g in INERT)
             for g, spec in M.GENES.items()]
    if _v3(st):
        from . import squads as S
        return S.evolution(st, genes, ZONES, MOMENTS)
    now = current_ratings(st)
    teams = []
    for team in sorted(t.teams, key=lambda x: (x.division, x.name)):
        players = []
        for pid, p in sorted(((pid, p) for pid, p in st["players"].items() if p["team_id"] == team.team_id),
                             key=lambda x: x[1]["slot"]):
            r = now.get(pid)
            players.append(dict(pid=pid, name=p["name"], slot=p["slot"], role=p["role"],
                                mind={g: float(v) for g, v in p["mind"].items()}, streak=p["streak"],
                                rating=r[0] if r else None, credit_per_match=r[1] if r else None,
                                ratings=[dict(season=x[0], rating=x[1], credit_per_match=x[2], matches=x[3])
                                         for x in p["ratings"]],
                                changes=[dict(season=c[0], kind=c[1], values={g: float(v) for g, v in c[2].items()})
                                         for c in p["changes"]],
                                trials=[dict(season=x["season"], matchday=x["matchday"], keep=x["keep"],
                                             mean=x["mean"], t=x["t"], n=x["n"], parted=x["parted"],
                                             moved={g: float(v) for g, v in x["moved"].items()})
                                        for x in p.get("trials", [])]))
        teams.append(dict(team_id=team.team_id, name=team.name, division=team.division, is_user=team.is_user,
                          players=players))
    return dict(season=t.season, genes=genes, zones=ZONES, moments=MOMENTS, teams=teams,
                system=st.get("system", "variation"),
                rules=__doc__.split("RULES", 1)[1].strip(),
                tactics_log=st["tactics_log"][-50:])
