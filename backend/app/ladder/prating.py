"""A player rating anchored in matches against other clubs (Workplan task 6.16, v0.1.1; TL_RATING2=1).

The user (2026-12-08): "the player page should contain the player's statistics and we will derive the rating from
those statistics in a proper way. Right now, the ratings look a bit weird. The attacker for instance seems to have
scored many goals and assists but gets evaluated to be within top 90 percent. Team losses while he is on the pitch
might have affected his rating a bit too much." and "it is also weird that the training results do not correlate
with real matches at all."

Today's rating (ladder_live.season_ratings without this switch) is half his training halves' results and half his own
credit, from training games only. A training game is a club against itself, so that rating says how a player compares
with his clubmates and nothing about his club; ranked across all clubs it mixes scales.

This rating has three parts, each a z-score (0 = the middle, 1 = one spread above):
  club       the club's level from its league games: a club rating (Elo) that counts each result by the opponent's
             strength and is carried across seasons, so a promoted club keeps what it earned. A new game starts each
             league ELO_STEP below the one above it (measured on the user's play_h2 save, seasons 1 to 14: about 35
             points once the regression to the mean is taken out; the leagues are close).
  standing   his standing within his club, from training, where there is plenty of data (8 games a matchday): his
             training statistics per game and his own credit (the learning's measure of what he did himself), each
             against his clubmates of the same position.
  stats      his league statistics per game against the players of his position in his league (goals, xG,
             assists, chances made, balls won, passes, his share of the goals conceded); goals beyond xG (finishing
             luck) count only partly, since xG carries a part of the weight.
The team's result is not in it: no goals conceded, clean sheets or half results.
  now   = 0.2 x club + 0.3 x standing + 0.5 x stats x g / (g + 3)      (g = his league games; W_* below)
  score = (f x now + PRIOR x last season's score) / (f + PRIOR)     (f = the share of the season played)
so few games pull a player toward his position's middle, and an early season toward his last one. The score is
shown as a rank among his position's players in the whole game (pstats.ratings), as before.

Used, with the switch on, by everything that used the old one: the player list and squads, the season releases and
the draft's parents (tladder.season_end), the transfer market (pstats.ratings). The learning keeps its own signal
(task 6.19 decides whether it moves to this one).
"""
import math
import os

RATING2 = os.environ.get("TL_RATING2") == "1"

# Measured on the user's play_h2 save (seasons 10 to 14, players with 4+ league games in two seasons running): his
# league output carries over to the next season (correlation F 0.28, M 0.21, D 0.39, G 0.15), the old training rating
# hardly predicts it (F 0.14, M -0.08, D 0.12, G 0.02) nor itself (F 0.25, M -0.08, D 0.09). So the league statistics
# weigh most. The training statistics are new (this task); to be measured the same way once a season of them exists.
W_CLUB, W_STANDING, W_STATS = 0.2, 0.3, 0.5
SHRINK_GAMES = 3.0          # league games: g / (g + 3), so 3 games count half, 10 (a Ladder season) 77 %
PRIOR = 0.3                 # last season's score counts as 0.3 of a season
ELO_START, ELO_STEP, ELO_K = 1500.0, 35.0, 16.0
CREDIT_SHARE = 0.5          # within the standing: training statistics and own credit, half each

# per position: (statistic, weight); a statistic per game, "pass_rate" = passes completed / passes
WEIGHTS = {
    "F": (("goals", 0.25), ("xg", 0.25), ("assists", 0.2), ("chances", 0.15), ("on_target", 0.05), ("won", 0.05),
          ("passes_completed", 0.05)),
    "M": (("chances", 0.25), ("passes_completed", 0.2), ("won", 0.2), ("assists", 0.15), ("goals", 0.1),
          ("xg", 0.1)),
    "D": (("won", 0.4), ("blame", -0.4), ("passes_completed", 0.15), ("chances", 0.05)),
    "G": (("blame", -0.7), ("won", 0.3)),
}


# -- the club's level ----------------------------------------------------------------------------------------------

def elo(L):
    """{club index: rating}; a club without one starts by its league (ELO_STEP below the league above)."""
    E = L.setdefault("elo", {})
    for d, div in enumerate(L["divs"]):
        for ci in div:
            E.setdefault(ci, ELO_START - ELO_STEP * d)
    return E


def elo_game(L, h, a, gh, ga):
    """One league game into the club ratings (no home advantage: the engine has none)."""
    E = elo(L)
    exp = 1.0 / (1.0 + 10.0 ** ((E[a] - E[h]) / 400.0))
    res = 1.0 if gh > ga else 0.5 if gh == ga else 0.0
    d = abs(gh - ga)
    mult = 1.0 if d <= 1 else 1.5 if d == 2 else (11.0 + d) / 8.0
    step = ELO_K * mult * (res - exp)
    E[h] += step
    E[a] -= step


# -- helpers ---------------------------------------------------------------------------------------------------------

def _z(vals):
    """{key: z} over one group ({} for fewer than 2, 0 for no spread)."""
    if len(vals) < 2:
        return {k: 0.0 for k in vals}
    m = sum(vals.values()) / len(vals)
    sd = math.sqrt(sum((v - m) ** 2 for v in vals.values()) / len(vals))
    return {k: (0.0 if sd < 1e-12 else (v - m) / sd) for k, v in vals.items()}


def _per_game(x, stat):
    g = max(x.get("apps", 0), 1)
    return x.get(stat, 0.0) / g


def composite(rows, pos):
    """{key: z of the weighted statistics} for one group of players of one position ({key: counts})."""
    out = {k: 0.0 for k in rows}
    for stat, w in WEIGHTS[pos]:
        for k, z in _z({k: _per_game(x, stat) for k, x in rows.items()}).items():
            out[k] += w * z
    return _z(out)


# -- the rating ------------------------------------------------------------------------------------------------------

def parts(L):
    """{(ci, id): dict(score, club, standing, stats, games, train_games, prev)} for every squad player now; score None
    when there is nothing to judge him by (no training game, no league game and no earlier season)."""
    from app.ladder import ladder_live as LL
    T, _ = LL._mods()
    n = T.np()
    P = L.get("pstats") or {}
    lg_of = {ci: d for d, div in enumerate(L["divs"]) for ci in div}
    E = elo(L)
    club_z = _z({ci: E[ci] for ci in range(len(L["clubs"]))})
    who = {}
    train_rows, cred = {}, {}
    league_rows = {}
    for ci, c in enumerate(L["clubs"]):
        sq = T.squad(c)
        cs0, cn0 = (c["s0"][2], c["s0"][3]) if c.get("s0") is not None else (0.0, 0.0)
        cn = c["cn"] - cn0
        cr = (c["csum"] - cs0) / n.maximum(cn, 1.0)
        for i, pos in enumerate(sq):
            key = (ci, int(c["ids"][i]))
            who[key] = (ci, pos)
            rec = P.get(key)
            if rec is not None and rec.get("train", {}).get("apps", 0) > 0:
                train_rows.setdefault((ci, pos), {})[key] = rec["train"]
            if cn[i] > 0:
                cred.setdefault((ci, pos), {})[key] = float(cr[i])
            if rec is not None and rec["season"]["apps"] > 0:
                league_rows.setdefault((lg_of.get(ci), pos), {})[key] = rec["season"]
    # the standing: against his clubmates of his position, put on one scale by the spread over all clubs
    def within(groups, value):
        dev = {}
        for rows in groups.values():
            vals = {k: value(rows, k) for k in rows}
            if len(vals) < 2:
                continue
            m = sum(vals.values()) / len(vals)
            for k, v in vals.items():
                dev[k] = v - m
        out = {}
        for pos in "GDMF":
            grp = {k: v for k, v in dev.items() if who[k][1] == pos}
            sd = math.sqrt(sum(v * v for v in grp.values()) / len(grp)) if grp else 0.0
            out.update({k: (0.0 if sd < 1e-12 else v / sd) for k, v in grp.items()})
        return out
    tcomp = {}
    for (ci, pos), rows in train_rows.items():
        raw = {k: 0.0 for k in rows}
        for stat, w in WEIGHTS[pos]:
            for k in rows:
                raw[k] += w * _per_game(rows[k], stat)
        tcomp[(ci, pos)] = raw
    tz = within(tcomp, lambda rows, k: rows[k])
    cz = within(cred, lambda rows, k: rows[k])
    stats_z, games = {}, {}
    for (lg, pos), rows in league_rows.items():
        stats_z.update(composite(rows, pos))
        games.update({k: x["apps"] for k, x in rows.items()})
    f = min(max(L.get("md", 0) / max(len(L.get("fixtures") or [1]), 1), 0.0), 1.0)
    out = {}
    for key, (ci, pos) in who.items():
        rec = P.get(key)
        prev = next((ln.get("score") for ln in reversed(rec["seasons"]) if ln.get("score") is not None), None) \
            if rec is not None else None
        has_t, has_c = key in tz, key in cz
        standing = (CREDIT_SHARE * cz[key] + (1 - CREDIT_SHARE) * tz[key] if has_t and has_c
                    else cz.get(key, tz.get(key)))
        g = games.get(key, 0)
        st = stats_z.get(key, 0.0) * g / (g + SHRINK_GAMES)
        tg = 0 if rec is None else rec.get("train", {}).get("apps", 0)
        if standing is None and g == 0:
            now = None
        else:
            now = W_CLUB * club_z[ci] + W_STANDING * (standing or 0.0) + W_STATS * st
        if now is None:
            score = prev
        elif prev is None or f <= 0:
            score = now if f > 0 or prev is None else prev
        else:
            score = (f * now + PRIOR * prev) / (f + PRIOR)
        out[key] = dict(score=None if score is None else float(score), club=round(club_z[ci], 3),
                        standing=None if standing is None else round(standing, 3), stats=round(st, 3), games=g,
                        train_games=tg, prev=None if prev is None else round(prev, 3), elo=round(E[ci], 1))
    return out


def club_scores(L, ci, allp=None):
    """[score or None] by squad index for one club (the form of ladder_live.season_ratings)."""
    allp = parts(L) if allp is None else allp
    c = L["clubs"][ci]
    return [allp.get((ci, int(pid)), {}).get("score") for pid in c["ids"]]
