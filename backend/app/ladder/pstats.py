"""Player statistics and ratings (v0.1.0, 2026-12-07, Workplan task 6.12; the user: "player-based statistics and
ratings in a list"). TL_PSTATS=1 (a default in app/defaults.py).

Every league game records, per player on the pitch (arena.Observer with want["pstats"]; it only reads):
  the engine's own counters  passes, passes completed, shots, shots on target, goals, touches, dribbles (lost) ...
  per shot                   who struck it, its chance (the open chance, else the old one), whether it came from a cross
  every gain of the ball     who got it and from whom (ev, which the learning records already)
and here, after the game:
  assists        the team-mate who last had the ball before the scorer (the pass that set the goal up)
  chances made   the same for every shot, goal or not; "crosses to a shot" those of them the engine counts as crosses
  balls won      every time a player got the ball when the other side had it last (tackles, interceptions, loose balls,
                 a keeper's catch)
  clean sheets   league games without a goal against, for everyone on the pitch (shown for keepers and defenders)
  goals against  while he was on the pitch (every league game is played in full by its eleven)
  blame          his share of the goals conceded, as the learning measures it (TL_BLAME)
A player is (club index, his id in that club): the key of his name (ladder_live.name_for). His season's totals move
into his career at the season's end (before the draft), with the season's line kept: L["pstats"][(ci, id)].
The rating is the one the draft uses (his halves' results and his own credit this season), shown as a rank among
the players of his position in the whole ladder, in words.
"""
import os

PSTATS = os.environ.get("TL_PSTATS") == "1"
TICK_RATE = 30
PASS_TO_SHOT = 10 * TICK_RATE      # a chance is made when the shot comes within 10 s of the receiver getting the ball
HOLD = 20 * TICK_RATE              # ... and the passer had had it for at most 20 s
GOAL_AFTER_SHOT = 5 * TICK_RATE    # a goal belongs to its team's last shot within 5 s before it
MINUTES = 90                       # a league game is played in full; there are no substitutions
COUNTS = ("apps", "minutes", "goals", "assists", "shots", "on_target", "xg", "chances", "cross_chances", "passes",
          "passes_completed", "won", "clean_sheets", "conceded", "blame", "touches", "dribbles", "dribbles_lost")


def blank():
    return {k: 0 for k in COUNTS}


def game_lines(r, apps):
    """One league game's lines: {player id in the match: counts}. r = its result, apps = {club: [(squad index, player
    id, role)]} (the game's meta)."""
    ev, psh = r.get("ev") or [], r.get("psh") or []
    pl = r.get("pl") or {}
    side_of = {pid: (1 if pid < 12 else 2) for lst in apps.values() for _, pid, _ in lst}
    lines = {pid: blank() for pid in side_of}
    goals = {1: int(r["h"]["goals"]), 2: int(r["a"]["goals"])}
    for pid, t in side_of.items():
        x = lines[pid]
        x["apps"], x["minutes"] = 1, MINUTES
        x["conceded"] = goals[3 - t]
        x["clean_sheets"] = 1 if goals[3 - t] == 0 else 0
        c = pl.get(pid) or {}
        x["goals"] = int(c.get("goals", 0))
        x["shots"] = int(c.get("shots", 0))
        x["on_target"] = int(c.get("shots_on_target", 0))
        x["passes"] = int(c.get("passes", 0))
        x["passes_completed"] = int(c.get("passes_completed", 0))
        x["touches"] = int(c.get("touches", 0))
        x["dribbles"] = int(c.get("dribbles", 0))
        x["dribbles_lost"] = int(c.get("dribbles_lost", 0))
        x["blame"] = float((r.get("blame") or {}).get(pid, 0.0))
    for k in range(1, len(ev)):                                  # balls won
        if ev[k][2] != ev[k - 1][2] and ev[k][1] in lines:
            lines[ev[k][1]]["won"] += 1
    makers = []                                                  # per shot: who made the chance (or None)
    ticks = [e[0] for e in ev]
    for tk, shooter, t, xg, cross in psh:
        if shooter in lines:
            lines[shooter]["xg"] += float(xg)
        maker = None
        j = max((k for k in range(len(ticks)) if ticks[k] <= tk), default=-1)
        recv = tk                                                # when the shooter got it (a header: at the shot)
        while j >= 0 and ev[j][1] == shooter:
            recv = ev[j][0]
            j -= 1
        if j >= 0 and ev[j][2] == t and ev[j][1] != shooter and tk - recv <= PASS_TO_SHOT and recv - ev[j][0] <= HOLD:
            maker = ev[j][1]
        makers.append(maker)
        if maker in lines:
            lines[maker]["chances"] += 1
            if cross:
                lines[maker]["cross_chances"] += 1
    for gt, t, from_shot in r.get("goal_ticks") or []:          # assists: the goal's shot's chance maker
        if not from_shot:
            continue
        k = max((k for k, s in enumerate(psh) if s[2] == t and s[0] <= gt and gt - s[0] <= GOAL_AFTER_SHOT),
                default=None)
        if k is not None and makers[k] in lines:
            lines[makers[k]]["assists"] += 1
    return lines


def _rec(P, key, role):
    return P.setdefault(key, dict(season=blank(), career=blank(), seasons=[], role=role))


def record(L, meta, res):
    """A matchday's league games into the season's totals (L["pstats"]). With TL_RATING2 (task 6.16) also the
    training games, into each player's training totals (rec["train"], kept apart from the league's), and the league
    results into the club ratings (prating.elo_game)."""
    from app.ladder import prating as PR
    P = L.setdefault("pstats", {})
    for mt, r in zip(meta, res):
        if PR.RATING2 and mt[0] == "train" and not r.get("error") and "psh" in r:
            ci, app = mt[1], mt[3]
            c = L["clubs"][ci]
            lines = game_lines(r, {ci: [(i, pid, role) for i, _, _, pid, role in app]})
            for i, _, _, pid, role in app:
                t = _rec(P, (ci, int(c["ids"][i])), role).setdefault("train", blank())
                for k, v in lines[pid].items():
                    t[k] += v
            continue
        if mt[0] != "league" or r.get("error"):
            continue
        club_game(L, mt[1], mt[2], r)
        if PR.RATING2:
            PR.elo_game(L, mt[1], mt[2], int(r["h"]["goals"]), int(r["a"]["goals"]))
        if "psh" not in r:
            continue
        apps = mt[4]
        lines = game_lines(r, apps)
        for ci, lst in apps.items():
            c = L["clubs"][ci]
            for i, pid, role in lst:
                key = (ci, int(c["ids"][i]))
                rec = _rec(P, key, role)
                rec["role"] = role
                for k, v in lines[pid].items():
                    rec["season"][k] += v


CLUB_COUNTS = ("games", "goals", "conceded", "shots", "shots_against", "on_target", "xg", "xg_against", "possession",
               "possession_against", "final_third", "final_third_against", "passes", "passes_completed", "crosses",
               "corners", "clean_sheets")


def club_blank():
    return {k: 0 for k in CLUB_COUNTS}


def club_game(L, h, a, r):
    """One league game into both clubs' season totals (L["cstats"], task 6.17: the club page's statistics; possession
    and the final third in ticks, so a share is own / (own + against))."""
    C = L.setdefault("cstats", {})
    for ci, me, them in ((h, r["h"], r["a"]), (a, r["a"], r["h"])):
        x = C.setdefault(ci, dict(season=club_blank(), seasons=[]))["season"]
        x["games"] += 1
        x["goals"] += int(me.get("goals", 0))
        x["conceded"] += int(them.get("goals", 0))
        x["clean_sheets"] += 1 if int(them.get("goals", 0)) == 0 else 0
        x["shots"] += int(me.get("shots", 0))
        x["shots_against"] += int(them.get("shots", 0))
        x["on_target"] += int(me.get("shots_on_target", 0))
        x["xg"] += float(me.get("xg", 0.0))
        x["xg_against"] += float(them.get("xg", 0.0))
        x["possession"] += int(me.get("possession_ticks", 0))
        x["possession_against"] += int(them.get("possession_ticks", 0))
        x["final_third"] += int(me.get("possession_final_third_ticks", 0))
        x["final_third_against"] += int(them.get("possession_final_third_ticks", 0))
        x["passes"] += int(me.get("passes", 0))
        x["passes_completed"] += int(me.get("passes_completed", 0))
        x["crosses"] += int(me.get("crosses", 0))
        x["corners"] += int(me.get("corners", 0))


def ranks(values):
    """{key: share of the others below him (0 .. 1)} within one group."""
    keys = sorted(values, key=lambda k: values[k])
    n = len(keys)
    return {k: (j / (n - 1) if n > 1 else 0.5) for j, k in enumerate(keys)}


WORDS = ((0.9, "outstanding"), (0.7, "very good"), (0.3, "steady"), (0.1, "below his level"), (-1.0, "struggling"))


def words(share):
    return next(w for lim, w in WORDS if share >= lim)


def ratings(L):
    """{(ci, id): (rating, share of his position's players below him, words)} for every squad player now (None
    before his first game this season)."""
    from app.ladder import ladder_live as LL
    from app.ladder import prating as PR
    T, _ = LL._mods()
    allp = PR.parts(L) if PR.RATING2 else None
    raw = {}
    for ci, c in enumerate(L["clubs"]):
        for i, rt in enumerate(PR.club_scores(L, ci, allp) if allp is not None else LL.season_ratings(L, ci)):
            if rt is not None:
                raw.setdefault(T.squad(c)[i], {})[(ci, int(c["ids"][i]))] = rt
    out = {}
    for pos, vals in raw.items():
        for key, share in ranks(vals).items():
            out[key] = (vals[key], share, words(share))
    return out


def season_end(L):
    """At the season's end, before the draft: each player's season line (his club, league, position, rating) into
    his career, and a new season."""
    from app.ladder import prating as PR
    P = L.get("pstats") or {}
    rt = ratings(L)
    allp = PR.parts(L) if PR.RATING2 else {}
    div_of = {ci: d + 1 for d, div in enumerate(L["divs"]) for ci in div}
    for (ci, pid), rec in P.items():
        if rec["season"]["apps"] == 0 and (ci, pid) not in rt and not rec.get("train", {}).get("apps"):
            continue
        r = rt.get((ci, pid))
        line = dict(season=L["season"] + 1, club=L["clubs"][ci]["name"], div=div_of.get(ci), role=rec.get("role"),
                    rating=None if r is None else round(r[0], 3), rank=None if r is None else round(r[1], 3),
                    words=None if r is None else r[2], **rec["season"])
        pp = allp.get((ci, pid))
        if pp is not None:                       # task 6.16: the score (next season's prior) and its parts
            line.update(score=pp["score"], parts={k: pp[k] for k in ("club", "standing", "stats", "prev", "elo")})
        if rec.get("train"):
            line["train"] = rec["train"]
            tc = rec.setdefault("train_career", blank())
            for k, v in rec["train"].items():
                tc[k] += v
            rec["train"] = blank()
        rec["seasons"].append(line)
        for k, v in rec["season"].items():
            rec["career"][k] += v
        rec["season"] = blank()
    for ci, cs in (L.get("cstats") or {}).items():          # the clubs' season totals (task 6.17)
        if cs["season"]["games"]:
            cs["seasons"].append(dict(season=L["season"] + 1, div=div_of.get(ci), **cs["season"]))
        cs["season"] = club_blank()


def table(L, scope="season"):
    """The list page: one line per current squad player (scope "season" or "career")."""
    from app.ladder import ladder_live as LL
    T, _ = LL._mods()
    from app.ladder import prating as PR
    P = L.get("pstats") or {}
    rt = ratings(L)
    allp = PR.parts(L) if PR.RATING2 else {}
    div_of = {ci: d + 1 for d, div in enumerate(L["divs"]) for ci in div}
    rows = []
    for ci, c in enumerate(L["clubs"]):
        for i, pos in enumerate(T.squad(c)):
            key = (ci, int(c["ids"][i]))
            rec = P.get(key)
            x = dict(blank() if rec is None else rec["season"])
            if scope == "career" and rec is not None:
                for k, v in rec["career"].items():
                    x[k] += v
            r = rt.get(key)
            x.update(club=c["name"], club_index=ci, id=key[1], name=LL.name_for(L, ci, key[1]), position=pos,
                     role=None if rec is None else rec.get("role"), league=div_of.get(ci),
                     user=ci == L.get("user"), rating=None if r is None else round(r[0], 3),
                     rank=None if r is None else round(r[1], 3), words=None if r is None else r[2],
                     seasons=[] if rec is None else rec["seasons"],
                     rating_parts=allp.get(key))
            x["xg"], x["blame"] = round(x["xg"], 2), round(x["blame"], 2)
            rows.append(x)
    return rows
