"""The training ladder with a draft (2026-11-30, the user's idea after season s3).

The user: back to the ladder of the earlier game (24 clubs in 4 leagues of 6, each plays each home and away; the top 2
go up, the bottom 2 go down, the middle 2 stay), with the learner and the training of the training league. "Players in
the bottom leagues will lay off their poorest players and replace them with new ones who will have new minds. This is
the randomisation, which is more realistic."

THE SEASON: 10 matchdays; between them every club trains as in tleague.py (15 quarter games, half against half, the
players shuffled; club part and personal parts both learn; league games teach both). The value of the ball is
refitted every 4 matchdays from the training games.
THE DRAFT, at each season end: clubs that will play in League 4 next season release their 4 poorest players, in
League 3 their 2; each is replaced in the same position by a new player with a fresh personal part (drawn as at the
start, sigma0 / 2). Poorest = the season's mean of lam x his halves' results + (1 - lam) x his own credit against his
position's (as the learning measures him). The club part is never re-drawn.
THE JUDGEMENT: at the start and at every season end each club's league XI plays JUDGE_GAMES full matches against the
engine on the same seeds every time.

usage (cwd = backend, game venv):
  python -m app.ladder.tladder run NAME SEASONS WORKERS [sigma0=0.2] [seed=13] [reward=credit] [lam=0.5] [lp=1]
                                      [mode=ladder|league (default TL_MODE)]
Output: <saves>/runs/<NAME>/ (FB_RUNS_DIR) (state.pkl, report.log, summary.log); resumes; a file STOP ends it after a
matchday.
"""
import os
import pickle
import random
import sys
import time

sys.path.insert(0, os.getcwd())
from app.ladder import tleague as T  # noqa: E402

NAMES = ["Aachen", "Augsburg", "Berlin", "Bielefeld", "Bochum", "Bonn", "Bremen", "Dortmund", "Dresden", "Erfurt",
         "Essen", "Freiburg", "Hamburg", "Hannover", "Karlsruhe", "Kassel", "Kiel", "Leipzig", "Lubeck", "Mainz",
         "Munster", "Nurnberg", "Rostock", "Stuttgart"]          # the game's 24 cities (app/engine/tournament.py), kits
USER_STYLE = "user"         # the playable ladder: the user's club plays the user's tactics (arena.TACTICS["user"])
DIVS, SIZE, MOVE = 4, 6, 2
LAYOFF = {3: 2, 4: 4}                       # league (1 = top) -> players replaced per club at the season's end
JUDGE_GAMES = int(os.environ.get("TL_JUDGE", "6"))
JUDGE_SEED0 = 310_000_000
# THE SECOND YARDSTICK (2026-12-06; the user: "Also implement a new yardstick to compare against"): in a game on the new
# pass decision (FB_PASS_RACE=1, GameState.pass_race) each club is ALSO judged against the engine playing the OLD pass
# decision (lane x reception, the old paces and spots: arena job[5] {"old_pass": side}, GameState.pass_race_old_team),
# on the same seeds; stored in c["judge_old"], one entry per judgement like c["judge"]. TL_YARD_OLD=1 turns it on.
YARD_OLD = os.environ.get("TL_YARD_OLD", "0") == "1" and os.environ.get("FB_PASS_RACE", "0") == "1"
YARD_OLD_SUFFIX = " vs old passes"
T.SEED0 = 300_000_000                       # the ladder's games on their own seeds
# THE YARDSTICK IN THE PLAYED GAME (2026-12-07, v0.1.0, decision D-41 a; the user: "do we need the long matches with
# yardstick in the real game or is it only good for the dev version locally?"): the judgement against the engine
# (at a new game's start and every season end) is our measuring instrument, not part of the game -- the learning, the
# draft and the reviews never read it -- and almost all of the wait at a season end. In the playable game it runs
# only with TL_YARDSTICK=1 (the development games); the headless runs (run) always judge.
YARDSTICK = os.environ.get("TL_YARDSTICK") == "1"
# EVERY THIRD SEASON (2026-12-08; the user: "maybe reduce the end of game matches with the engine also locally to every 3
# seasons rather than every season"): in the played game the judgement at a season's end runs only after every
# YARD_EVERY-th season (3, 6, 9 ...; 1 = every season, as before); a new game's start is still judged. The headless runs
# (run) judge every season (their curves need it).
YARD_EVERY = max(1, int(os.environ.get("TL_YARD_EVERY", "3")))


def yard_due(L):
    """Whether the played game judges at this season's end."""
    return YARDSTICK and (L["season"] + 1) % YARD_EVERY == 0


def yard_done(L):
    """Whether this season's end has been judged."""
    label = f"season {L['season'] + 1}"
    return any(j[0] == label for j in L["clubs"][0]["judge"])
MDS = 2 * (SIZE - 1)
# LEAGUE MODE (v0.1.0, 2026-12-07, Workplan task 6.7; the user: "we should add two modes of game: ladder and league",
# decision D-35 a: 18 clubs; "league mode learns too"). TL_MODE=league: a new game is ONE league of LEAGUE_SIZE clubs
# (the user's club and 17 others drawn from the 24 cities), 34 matchdays, no promotion or relegation; at the season's
# end the bottom LEAGUE_LAYOFF[0] clubs each replace their LEAGUE_LAYOFF[1] poorest players (the draft, as League 3
# does in the ladder). Everything else (the learning, the managers, the transfers) as in the ladder. The game's mode
# is L["mode"]; the league's shape is read from the game (size, ndivs, mds), so a ladder plays as before.
MODE = os.environ.get("TL_MODE", "ladder")
LEAGUE_SIZE = 18
LEAGUE_LAYOFF = (3, 2)


def is_league(L):
    return L.get("mode") == "league"


def size(L):
    """Clubs in each of the game's leagues."""
    return len(L["divs"][0])


def ndivs(L):
    return len(L["divs"])


def mds(L):
    """Matchdays in a season (double round robin)."""
    return 2 * (size(L) - 1)


def layoff(L, d, pos):
    """Players replaced at the season's end by a club that ends at place pos (0 = first) and plays next in league d
    (0 = top)."""
    if is_league(L):
        return LEAGUE_LAYOFF[1] if pos >= size(L) - LEAGUE_LAYOFF[0] else 0
    return LAYOFF.get(d + 1, 0)


def new_ladder(sigma0, seed, reward, lam, lp, user=None, mode=None):
    """user = the name of the user's club (the playable ladder): it learns and drafts like every club, its tactics are
    the user's (style USER_STYLE). mode = "ladder" (4 leagues of 6) or "league" (one league of 18); default TL_MODE."""
    n = T.np()
    D, scale, mask = T.dims()
    rng = n.random.default_rng(seed)
    mode = mode or MODE
    names = list(NAMES)
    if mode == "league":
        # 18 of the 24 cities, the user's club always among them, in the cities' order
        others = [x for x in NAMES if x != user]
        keep = set(random.Random(seed * 7 + 18).sample(others, LEAGUE_SIZE - (1 if user else 0))) | ({user} if user else set())
        names = [x for x in NAMES if x in keep]
    elif mode != "ladder":
        raise ValueError(f"TL_MODE={mode}: ladder or league")
    sq = T.start_squad()
    S = len(sq)
    PM = T.pmask(sq)
    clubs = []
    for k, name in enumerate(names):
        cu = n.clip(rng.normal(0.0, sigma0, D), -1, 1)
        pu = n.clip(rng.normal(0.0, sigma0 / 2.0, (S, D)), -1, 1) * PM
        if T.KEEPER_OWN:
            # the club's keeper settings move into its keepers' own parts: every keeper starts where he did before
            ix = T.keeper_ix()
            for i, role in enumerate(sq):
                if role == "G":
                    pu[i, ix] = n.clip(pu[i, ix] + cu[ix], -1, 1)
            cu[ix] = 0.0
        style = USER_STYLE if name == user else T.STYLES[k % len(T.STYLES)]
        clubs.append(dict(name=name, style=style, spar=0.25 if k % 2 == 0 else 0.6,
                          scheme="both", cu=cu, pu=pu, cu0=cu.copy(), pu0=pu.copy(),
                          am_c=n.zeros(D), av_c=n.zeros(D), am_p=n.zeros_like(pu), av_p=n.zeros_like(pu), t=0,
                          fsum=n.zeros(S), fn=n.zeros(S), csum=n.zeros(S), cn=n.zeros(S),
                          eL=None, lmean=0.0, ln=0, P=0, W=0, Dr=0, L=0, GF=0, GA=0, exam=[],
                          ids=list(range(S)), next_id=S, drafted=0, hist=[], judge=[]))
        if sq != T.SQUAD:
            clubs[-1]["squad"] = list(sq)
    order = list(range(len(names)))
    random.Random(seed).shuffle(order)
    from app.ladder import value as VAL
    table = VAL.load(os.path.join(T.HERE, "value_engine.json")) if reward == "credit" else None
    divs = [order] if mode == "league" else [order[d * SIZE:(d + 1) * SIZE] for d in range(DIVS)]
    return dict(clubs=clubs, divs=divs, mode=mode, season=0, md=0, g=0,
                started=-1, sigma0=sigma0, sd_train=None, sd_league=None, fixtures=[], log=[], reward=reward, lam=lam,
                table=table, vsamples=[], cbase={}, csd=None, lp=lp, cbaseL={}, csdL=None, seed=seed, moves=[],
                user=names.index(user) if user else None, switches=T.switches())


def resolve(jobs):
    """Jobs for the workers: the user's tactics (style USER_STYLE, known only in this process as
    arena.TACTICS[USER_STYLE]) sent as a dict of TeamTactics fields."""
    u = T.A.TACTICS.get(USER_STYLE)
    if u is None:
        return jobs
    out = []
    for j in jobs:
        if len(j) > 4 and j[4] and USER_STYLE in j[4]:
            j = tuple(j[:4]) + (tuple(u if t == USER_STYLE else t for t in j[4]),) + tuple(j[5:])
        out.append(j)
    return out


def judge_jobs(L, old_pass=False):
    """old_pass: the second yardstick (YARD_OLD): the engine side plays the old pass decision."""
    D, scale, mask = T.dims()
    jobs, key = [], []
    for ci, c in enumerate(L["clubs"]):
        spec = T.side_spec(c, T.league_xi(c), scale)
        for j in range(JUDGE_GAMES):
            home = j % 2 == 0
            job = (JUDGE_SEED0 + j, spec if home else ("engine",), ("engine",) if home else spec, T.LEAGUE_TICKS,
                   (T.club_tac(c), "default") if home else ("default", T.club_tac(c)))
            extra = {"events": True, "goals": True} if T.CENSUS else {}     # the census only: the game is the same
            if old_pass:
                extra["old_pass"] = "a" if home else "h"                    # the engine's side
            if extra:
                job = job + (extra,)
            jobs.append(job)
            key.append((ci, "h" if home else "a"))
    return resolve(jobs), key


def judged(L, key, res, label, field="judge"):
    """Store a judgement's results: every club's (label, score, goals, xG) a match against the engine (field
    "judge_old": against the engine on the old pass decision, the second yardstick)."""
    n = T.np()
    per = {}
    for (ci, side), r in zip(key, res):
        o = "a" if side == "h" else "h"
        per.setdefault(ci, []).append((T.score(r, side), r[side]["goals"] - r[o]["goals"], r[side]["xg"] - r[o]["xg"]))
    for ci, c in enumerate(L["clubs"]):
        m = n.array(per[ci]).mean(axis=0)
        c.setdefault(field, []).append((label, float(m[0]), float(m[1]), float(m[2])))
    # each side's own figures (Workplan 10.21: goals and chances for and against, not only the difference), and the
    # census of shots when recorded: (club, side, goals for, goals against, xG for, xG against, shots)
    L.setdefault("judge_detail", []).append((label + (YARD_OLD_SUFFIX if field == "judge_old" else ""), [
        (ci, side, r[side]["goals"], r["a" if side == "h" else "h"]["goals"], r[side]["xg"],
         r["a" if side == "h" else "h"]["xg"], r.get("shots")) for (ci, side), r in zip(key, res)]))
    return sum(1 for r in res if r.get("error"))


def judge(L, pool, label):
    """Every club's league XI against the engine, JUDGE_GAMES full matches on fixed seeds: (label, score, goals, xG)."""
    jobs, key = judge_jobs(L)
    err = judged(L, key, T.play_all(pool, jobs), label)
    if YARD_OLD:
        jobs, key = judge_jobs(L, old_pass=True)
        err += judged(L, key, T.play_all(pool, jobs), label, field="judge_old")
    return err


def standings(L, div):
    C = L["clubs"]
    return sorted(div, key=lambda ci: (-C[ci]["P"], -(C[ci]["GF"] - C[ci]["GA"]), -C[ci]["GF"], C[ci]["name"]))


def season_start(L):
    base = T.fixtures(size(L))
    L["fixtures"] += [[(div[h], div[a]) for div in L["divs"] for h, a in rd] for rd in base]
    for c in L["clubs"]:
        c["s0"] = (c["fsum"].copy(), c["fn"].copy(), c["csum"].copy(), c["cn"].copy())
        c["P"] = c["W"] = c["Dr"] = c["L"] = c["GF"] = c["GA"] = 0
    # 2026-12-07 (Workplan 10.39 to 10.42): the five more strategy parts, the AI clubs' profiles and their season
    # reviews enter a game here, at a season start (lines for the game's log in L["notes_new"])
    notes = []
    if T.STRAT_MORE and not L.get("strat_more"):
        L["strat_more"] = L["season"] + 1
        notes.append(f"the five more strategy parts are measured from season {L['season'] + 1} on")
    if T.PROFILES:
        notes += T.assign_profiles(L)
    if T.REVIEW:
        T.review_start(L)
    if notes:
        L.setdefault("notes_new", []).extend(notes)
    L["started"] = L["season"]


def season_end(L):
    """Promotion and relegation, then the draft in the bottom leagues (recorded in each club's hist)."""
    n = T.np()
    D, scale, mask = T.dims()
    C = L["clubs"]
    rng = n.random.default_rng(L["seed"] * 7919 + L["season"])
    stand = [standings(L, div) for div in L["divs"]]
    new = []
    nD, nS = ndivs(L), size(L)
    for d in range(nD):
        keep = stand[d][(MOVE if d > 0 else 0):(nS - MOVE if d < nD - 1 else nS)]
        new.append((stand[d - 1][-MOVE:] if d > 0 else []) + keep + (stand[d + 1][:MOVE] if d < nD - 1 else []))
    for d in range(nD):
        for pos, ci in enumerate(stand[d]):
            c = C[ci]
            # TL_REVIEW: the AI manager reviews the season (its sliders, formation and strategy weights)
            rv = T.review_club(L, c, pos, nS) if T.REVIEW and ci != L.get("user") else None
            if rv is not None:
                L.setdefault("notes_new", []).append(review_words(c, rv))
            nd = next(k for k in range(nD) if ci in new[k])
            c["hist"].append(dict(season=L["season"] + 1, div=d + 1, pos=pos + 1, P=c["P"], W=c["W"], Dr=c["Dr"],
                                  L=c["L"], GF=c["GF"], GA=c["GA"], next_div=nd + 1, released=[]))
            if rv is not None:
                c["hist"][-1]["review"] = rv
            if nd != d:                                    # a new league: its own running average starts again
                c["lmean"], c["ln"] = 0.0, 0
            else:
                c["ln"] = min(c["ln"], 5)
    # task 6.16 (TL_RATING2): the releases and the draft's parents go by the rating anchored in matches against other
    # clubs, taken before the season's statistics move into the players' careers
    R2 = T.PR.parts(L) if (T.PR.RATING2 and T.PS.PSTATS) else None
    if T.TR.TRANSFERS:
        T.TR.snapshot(L)                                   # the ratings the window's prices use, before the draft
    if T.PS.PSTATS:
        T.PS.season_end(L)                                 # the players' season lines, before the draft (task 6.12)
    if FAIL3:
        strategy_after_failure(L)
    lam = L.get("lam", 0.5)
    index_of = {id(c): ci for ci, c in enumerate(C)}

    def season_rating(c):
        if R2 is not None:                                 # no data yet (None): at the bottom
            sc = T.PR.club_scores(L, index_of[id(c)], R2)
            return n.array([-9.0 if v is None else v for v in sc])
        fs0, fn0, cs0, cn0 = c["s0"]
        form = (c["fsum"] - fs0) / n.maximum(c["fn"] - fn0, 1.0)
        cred = (c["csum"] - cs0) / n.maximum(c["cn"] - cn0, 1.0)
        return lam * form + (1.0 - lam) * cred

    # TL_DRAFT_CHILD: the parents are the best player of each position in this season's League 1
    parents = {}
    if T.DRAFT_CHILD:
        for ci in L["divs"][0]:
            rt = season_rating(C[ci])
            for i, role in enumerate(T.squad(C[ci])):
                if role not in parents or rt[i] > parents[role][0]:
                    parents[role] = (float(rt[i]), ci, i)
    place = {ci: pos for d in range(nD) for pos, ci in enumerate(stand[d])}
    for d in range(nD):
        for ci in new[d]:
            c = C[ci]
            k = layoff(L, d, place[ci])
            if k == 0:
                continue
            sq = T.squad(c)
            PM = T.pmask(sq)
            rating = season_rating(c)
            out = [int(i) for i in n.argsort(rating)[:k]]
            for i in out:
                c["hist"][-1]["released"].append((sq[i], c["ids"][i], float(rating[i])))
                fresh = n.clip(rng.normal(0.0, L["sigma0"] / 2.0, D), -1, 1) * PM[i]
                par = parents.get(sq[i])
                if par is not None:
                    # the child plays like the parent (the parent's club part + personal part, against this club's
                    # club part), with a quarter of a new player's spread on top
                    pc, pi = C[par[1]], par[2]
                    fresh = n.clip(pc["cu"] + pc["pu"][pi] - c["cu"] + 0.25 * fresh, -1, 1) * PM[i]
                    c["hist"][-1].setdefault("parents", []).append((c["ids"][i], pc["name"], pc["ids"][pi]))
                c["pu"][i] = fresh
                c["am_p"][i] = 0.0
                c["av_p"][i] = 0.0
                c["fsum"][i] = c["fn"][i] = c["csum"][i] = c["cn"][i] = 0.0
                # a new man: no form yet, and the saved states hold him as he comes (no memory of the one he replaces)
                if c.get("pform") is not None:
                    c["pform"][i] = 0.0
                for snap in c.get("snaps", []):
                    snap["pu"][i] = fresh
                    for row in snap["pr"]:
                        row[i] = n.nan
                c["ids"][i] = c["next_id"]
                c["next_id"] += 1
                c["drafted"] += 1
    L["moves"].append((L["season"] + 1, [list(s) for s in stand], new))
    L["divs"] = new
    if T.TR.TRANSFERS:
        T.TR.open_window(L)                                # money and the AI clubs' transfers (task 6.11)


# THREE BAD SEASONS (2026-12-07, Workplan 10.47; the user: "If a team shows clearly low success for 3 seasons, they
# change their strategy ... The change can depend on what went wrong. If the team is conceding too many goals, they
# change the defense strategy. If they score too few goals, they can move offensive sliders. Still, changes should be
# incremental and not drastic."). TL_FAIL3=1: an AI club with a profile that finished in the bottom half of its league
# in each of its last FAIL_SEASONS seasons (and has not changed this way within them) moves FAIL_STEP of strategy weight
# toward what went wrong: goals conceded and scored in those seasons against the averages of the leagues it played
# in; the bigger shortfall decides (within FAIL_BOTH of each other: half the step each way). The weight comes from the
# club's other parts in proportion (the total stays the same); into the group's parts the club has, in proportion, or
# its first part (behind the ball / shots from the box) when it has none. Strategy weights only; sliders stay with the
# yearly review. Possession is in neither group.
FAIL3 = os.environ.get("TL_FAIL3") == "1"
FAIL_SEASONS, FAIL_STEP, FAIL_BOTH = 3, 0.2, 1.25
FAIL_GROUPS = {"defence": ("behind", "defence", "press"),
               "attack": ("box", "shoot", "territory", "through", "wing", "central", "counter", "direct")}


def strategy_after_failure(L):
    """TL_FAIL3 at a season end (after this season's history is written): the changes, also in L["notes_new"]."""
    C = L["clubs"]
    if not (T.PROFILES and T.STRATEGY):
        return []
    avg = {}                                           # (season, league) -> (mean goals for, mean goals against)
    for c in C:
        for h in c["hist"]:
            avg.setdefault((h["season"], h["div"]), []).append((h["GF"], h["GA"]))
    avg = {k: (sum(a for a, _ in v) / len(v), sum(b for _, b in v) / len(v)) for k, v in avg.items()}
    parts = set(T.parts_on(L))
    out = []
    for ci, c in enumerate(C):
        if ci == L.get("user") or c.get("tac") is None or len(c["hist"]) < FAIL_SEASONS:
            continue
        last = c["hist"][-FAIL_SEASONS:]
        if not all(h["pos"] > size(L) // 2 for h in last):
            continue
        if c.get("fail3_at") is not None and last[0]["season"] <= c["fail3_at"]:
            continue                                   # changed within these seasons: its new strategy gets its time
        short_d = sum(h["GA"] - avg[(h["season"], h["div"])][1] for h in last)     # goals conceded above average
        short_a = sum(avg[(h["season"], h["div"])][0] - h["GF"] for h in last)     # goals scored below average
        if short_d <= 0 and short_a <= 0:
            continue
        if short_d > FAIL_BOTH * short_a:
            moves = {"defence": FAIL_STEP}
        elif short_a > FAIL_BOTH * short_d:
            moves = {"attack": FAIL_STEP}
        else:
            moves = {"defence": FAIL_STEP / 2, "attack": FAIL_STEP / 2}
        w = {k: float(v) for k, v in (c.get("pstrategy") or {}).items()}
        old = dict(w)
        for grp, amount in moves.items():
            into = [k for k in FAIL_GROUPS[grp] if k in parts]
            mine = [k for k in into if w.get(k, 0.0) > 0]
            src = [k for k in w if k not in FAIL_GROUPS[grp] and w[k] > 0]
            tot_src = sum(w[k] for k in src)
            take = min(amount, tot_src) if src else 0.0
            for k in src:                              # the total stays the same where there is weight to move
                w[k] -= take * w[k] / tot_src
            give = take if take > 0 else amount
            if mine:
                tot_mine = sum(w[k] for k in mine)
                for k in mine:
                    w[k] = min(2.0, w[k] + give * w[k] / tot_mine)
            elif into:
                w[into[0]] = min(2.0, w.get(into[0], 0.0) + give)
        w = {k: round(v, 2) for k, v in w.items() if round(v, 2) > 0}
        c["pstrategy"] = w
        c["smean"], c["ssd_t"] = None, None            # the strategy averages belonged to the old weights
        c["fail3_at"] = L["season"] + 1
        why = (f"conceded {short_d:+.0f} goals and scored {-short_a:+.0f} against its leagues' averages over "
               f"{FAIL_SEASONS} seasons in the bottom half")
        line = (f"{c['name']} changes its strategy after {FAIL_SEASONS} bad seasons ({why}): "
                + ", ".join(f"{k} {old.get(k, 0):g}->{w.get(k, 0):g}" for k in sorted(set(old) | set(w))
                            if old.get(k, 0) != w.get(k, 0)))
        c.setdefault("profile_log", []).append((L["season"] + 1, "fail3", dict(c["tac"]), dict(w), dict(moves)))
        c["hist"][-1]["fail3"] = dict(old=old, new=w, moves=moves, short_d=short_d, short_a=short_a)
        L.setdefault("notes_new", []).append(line)
        out.append(line)
    return out


def review_words(c, rv):
    """One line for the game's log: what an AI manager changed at its season review."""
    parts = []
    if rv["sliders"]:
        parts.append("sliders " + ", ".join(f"{k.rstrip('_')} {a:g}->{b:g}" for k, (a, b, _) in rv["sliders"].items()))
    if rv["formation"]:
        parts.append(f"formation {rv['formation'][0]} -> {rv['formation'][1]}")
    if rv["strategy"]:
        parts.append("strategy " + ", ".join(f"{k} {a:g}->{b:g}" for k, (a, b, _) in rv["strategy"].items()))
    return (f"{c['name']} reviews its season ({rv['games']} slider trials, {rv['form_games']} formation trials, "
            f"boldness x{rv['bold']:g}): " + ("; ".join(parts) if parts else "no change"))


def tally(L, meta, res):
    C = L["clubs"]
    for mt, r in zip(meta, res):
        if mt[0] != "league":
            continue
        h, a = C[mt[1]], C[mt[2]]
        gh, ga = r["h"]["goals"], r["a"]["goals"]
        for c, f, g in ((h, gh, ga), (a, ga, gh)):
            c["GF"] += f
            c["GA"] += g
            c["W" if f > g else "Dr" if f == g else "L"] += 1
            c["P"] += 3 if f > g else 1 if f == g else 0


def matchday_plan(L):
    """The next matchday's games (league fixtures and every club's training session), for the workers."""
    n = T.np()
    g = L["g"] + 1
    rng = n.random.default_rng(L["seed"] * 100_000 + g)
    jobs, meta = T.matchday_jobs(L, g, rng)
    keep = [k for k, mt in enumerate(meta) if mt[0] != "exam"]
    return dict(g=g, md=L["md"] + 1, jobs=resolve([jobs[k] for k in keep]), meta=[meta[k] for k in keep])


def matchday_done(L, plan, res):
    """The matchday's results in: the tables, then the learning."""
    tally(L, plan["meta"], res)
    if T.CENSUS:
        # the league games' shots: (season, matchday, home club, away club, shots)
        L.setdefault("census", []).extend((L["season"] + 1, plan["md"], mt[1], mt[2], r.get("shots"))
                                          for mt, r in zip(plan["meta"], res) if mt[0] == "league")
    if T.PS.PSTATS:
        T.PS.record(L, plan["meta"], res)
    T.learn(L, plan["meta"], res, plan["g"])
    L["g"], L["md"] = plan["g"], plan["md"]


def season_report(L):
    C = L["clubs"]
    s = L["season"] + 1
    out = [f"SEASON {s} ENDED"]
    for d in range(ndivs(L)):
        out.append(f"  League {d + 1}:")
        for pos, ci in enumerate(standings(L, L["divs"][d])):
            c = C[ci]
            j0, jn = c["judge"][0], c["judge"][-1]
            out.append(f"    {pos + 1} {c['name']} {c['P']} pts {c['GF']}-{c['GA']}; vs engine (full matches) score "
                       f"{jn[1]:+.2f} (start {j0[1]:+.2f}), goals {jn[2]:+.2f}; drafted so far {c['drafted']}")
    return out


def run(name, seasons, workers, sigma0=0.2, seed=13, reward="credit", lam=0.5, lp=True, mode=None):
    n = T.np()
    out = os.path.join(T.RUNS, name)
    os.makedirs(out, exist_ok=True)
    spath = os.path.join(out, "state.pkl")
    L = (pickle.load(open(spath, "rb")) if os.path.exists(spath)
         else new_ladder(sigma0, seed, reward, lam, lp, mode=mode))
    log = open(os.path.join(out, "report.log"), "a", encoding="utf-8")
    summ = open(os.path.join(out, "summary.log"), "a", encoding="utf-8")

    def say(x="", short=None):
        log.write(x + "\n")
        log.flush()
        if short is not None:
            summ.write(short + "\n")
            summ.flush()
            print(short, flush=True)

    def save():
        pickle.dump(L, open(spath + ".tmp", "wb"))
        os.replace(spath + ".tmp", spath)

    T.A.keep_awake()
    shape = (f"one league of {size(L)}, draft {LEAGUE_LAYOFF}" if is_league(L)
             else f"{len(L['clubs'])} clubs, {ndivs(L)} leagues of {size(L)}, draft {LAYOFF}")
    say(f"training ladder {name}: {shape}, reward {L['reward']} (lam {L['lam']}, "
        f"league teaches personal parts {L['lp']}), sigma0 {L['sigma0']}, seed {L['seed']}; season {L['season'] + 1} "
        f"matchday {L['md'] + 1}, {time.strftime('%Y-%m-%d %H:%M')}", "STARTED")
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers) as pool:
        if not L["clubs"][0]["judge"]:
            t0 = time.time()
            err = judge(L, pool, "start")
            save()
            say(f"judgement at the start ({time.time() - t0:.0f} s, errors {err}): mean score vs engine "
                f"{n.mean([c['judge'][-1][1] for c in L['clubs']]):+.2f}", "JUDGED start")
        while L["season"] < seasons:
            if L["started"] != L["season"]:
                season_start(L)
                save()
            while L["md"] < mds(L):
                if os.path.exists(os.path.join(out, "STOP")):
                    say("stopped by the STOP file", "STOPPED")
                    return
                t0 = time.time()
                plan = matchday_plan(L)
                jobs, md = plan["jobs"], plan["md"]
                res = T.play_all(pool, jobs)
                errors = sum(1 for r in res if r.get("error"))
                matchday_done(L, plan, res)
                save()
                lead = "; ".join(f"L{d + 1} {L['clubs'][standings(L, div)[0]]['name']} "
                                 f"{L['clubs'][standings(L, div)[0]]['P']}" for d, div in enumerate(L["divs"]))
                say(f"season {L['season'] + 1} matchday {md}/{mds(L)} ({time.time() - t0:.0f} s, {len(jobs)} games, "
                    f"errors {errors}): leaders {lead}",
                    f"S{L['season'] + 1} MD {md}/{mds(L)} ({time.time() - t0:.0f} s): {lead}"
                    + (f"; ERRORS {errors}" if errors else ""))
            t0 = time.time()
            err = judge(L, pool, f"season {L['season'] + 1}")
            for x in season_report(L):
                say(x)
            season_end(L)
            L["season"] += 1
            L["md"] = 0
            save()
            say(f"season {L['season']} judged and drafted ({time.time() - t0:.0f} s, errors {err})",
                f"SEASON {L['season']} ENDED ({time.strftime('%H:%M')})")
    say(f"ended after season {L['season']}, {time.strftime('%H:%M')}", f"ENDED after season {L['season']}")


if __name__ == "__main__":
    kv = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
    pos = [a for a in sys.argv[2:] if "=" not in a]
    if sys.argv[1] == "run":
        run(pos[0], int(pos[1]), int(pos[2]), float(kv.get("sigma0", "0.2")), int(kv.get("seed", "13")),
            kv.get("reward", "credit"), float(kv.get("lam", "0.5")), kv.get("lp", "1") == "1", kv.get("mode"))
