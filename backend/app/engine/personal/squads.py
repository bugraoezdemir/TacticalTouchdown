"""Personal minds, version 3 (WP10, decided 2026-11-20): whole-match evolution with squads, line-ups by rating,
reputation, money and transfers. Design: workplan/learning_to_decide/PERSONAL_MINDS.md section 8.

RULES (the user, 2026-11-20; the numbers marked proposed in the plan). 24 sides of 22 players (528, every mind the
base, German names), a neutral 4-4-2 for all. Every player has a fixed position group (keeper, full-back,
centre-back, wide midfielder, central midfielder, forward) and plays either side of it. Freiburg is the user's side
and the control: its players keep the base mind and it takes no part in transfers.
Ratings: a match rating is a player's credits in the match standardised within his group; his career rating is the
sum of his match ratings over every match he has played divided by (matches + 30), so a player with few matches sits
near the group's average. Line-ups: before every match a side fields, position by position, the player of the group
with the best career rating (search within the season).
Reputation: after every season each side gets its global rank (1-24: the leagues in order, then the table); its
reputation is its average global rank over all seasons (lower is better).
Money (in millions, no wages): income at each season's start by the league it plays in (League 1 12, 2 9, 3 7, 4 5,
5 4, 6 3), plus 2 for winning a league and 1 for second place; unspent money is saved. A player's value is the league
factor of his side (League 1 3.0, 2 2.2, 3 1.6, 4 1.2, 5 0.9, 6 0.7) times 2 e^(4 x his career rating); a side asks its
value times (1 + 0.5 x how far its money is below the average side's), and 1.5 times that for a player of its line-up.
Transfer window, between seasons: every side but Freiburg bids, round by round, for the best affordable player of
another side whose career rating is at least 0.2 above its weakest starter in a group (the most urgent group first);
a player wanted by several sides goes to the one with the best reputation; at most 3 purchases a side; squads stay
within 15-29 and at least 2 a group. Sides with 27 or more players list their surplus at value for sides below 18.
Credits (2026-11-20 evening, on top of the value-based ones): a goal's luck (1 minus its chance) goes to the scorer
in full, the assister half, the player before him a quarter; a player who loses the ball is charged twice the value
lost, and if he lost it within 1 s of getting it the passer is charged half of it as a bad pass; at full time the
keeper and the back four get +0.3 for a clean sheet, or -0.1 for every goal let in. Ratings compare a player's credits
with his group's mean and spread in this league's own matches.
Variation (2026-11-20 evening), once before season 1 and after every window, by the league a side plays in next:
League 6 every player of its line-up in every context, League 5 every player of the line-up in half the contexts,
League 4 the 6 lowest-rated of the line-up in half the contexts. A context is one of the six pitch zones or the moment
just after the ball is won or lost; in each, 3-5 values move by 50-100 % (League 6), 30-70 % (League 5) or 25-50 %
(League 4), up or down. From the end of season 3 on, of those only the players rated below their group's average
that season are varied: an above-average player keeps his mind. A side just promoted is not varied (it has earned its minds); sides staying in Leagues 4-6
and sides relegated into them are. Leagues 1-3 and Freiburg are never varied. A player in the bottom quarter of his group's
season ratings for 3 successive seasons gets the base mind back (not also varied that season)."""
import math
import random
import time

import numpy as np

GROUP_OF_SLOT = ("keeper", "full-back", "centre-back", "centre-back", "full-back", "wide midfielder",
                 "central midfielder", "central midfielder", "wide midfielder", "forward", "forward")
GROUPS = ("keeper", "full-back", "centre-back", "wide midfielder", "central midfielder", "forward")
PER_SLOT = 2                       # players a slot at the start: 22 a side
SQUAD_MIN, SQUAD_MAX, GROUP_MIN = 15, 29, 2
K_SHRINK = 30.0
# a group's credits per match (mean, SD), measured on the 1176 matches of version 1
REF = {"keeper": (-0.446, 0.602), "centre-back": (0.108, 0.318), "full-back": (0.134, 0.227),
       "central midfielder": (0.311, 0.419), "wide midfielder": (0.156, 0.408), "forward": (0.493, 0.515)}
INCOME = {1: 12.0, 2: 9.0, 3: 7.0, 4: 5.0, 5: 4.0, 6: 3.0}
PRIZE = (2.0, 1.0)                 # league winner, runner-up
LEAGUE_FACTOR = {1: 3.0, 2: 2.2, 3: 1.6, 4: 1.2, 5: 0.9, 6: 0.7}
VALUE_SCALE, VALUE_SLOPE = 2.0, 4.0     # value = scale x league factor x e^(slope x career)
POVERTY_MARKUP = 0.5
STARTER_MARKUP = 0.5      # a side asks 1.5 x for a player of its current line-up
MARGIN, MAX_BUYS, MAX_ROUNDS = 0.2, 3, 20
LIST_AT, LIST_TO, DEPTH_BELOW = 27, 26, 18
VARY = {6: 6, 5: 4, 4: 2}          # (before 2026-11-20 evening; no longer used)
VARY_RULE = {6: (11, 1.0), 5: (11, 0.5), 4: (6, 0.5)}   # league -> (players of the line-up, share of the contexts)
STEPS = {6: (0.5, 1.0), 5: (0.3, 0.7), 4: (0.25, 0.5)}
VALUES_MOVED = (3, 5)
BAD_QUANTILE, BAD_SEASONS = 0.25, 3


# -- the state -------------------------------------------------------------------------------------------------------

def new_state(seed, first, last, user):
    from ..models import TeamTactics
    from ..tournament import CITY_NAMES, DIVISION_SIZE, Tournament, TournamentTeam, TacticsPreset, season_fixtures
    rng = random.Random(seed)
    order = list(CITY_NAMES)
    rng.shuffle(order)
    division = {name: 1 + i // DIVISION_SIZE for i, name in enumerate(order)}
    teams = [TournamentTeam(team_id=i + 1, name=name, is_user=name == user,
                            preset=TacticsPreset(name="Default", tactics=TeamTactics()),
                            division=division[name], division_history=[division[name]], mind={},
                            mind_label="personal minds", mind_how="Every player has his own mind.")
             for i, name in enumerate(CITY_NAMES)]
    tournament = Tournament(seed=seed, teams=teams, fixtures=season_fixtures(teams, seed, 1),
                            user_team_id=next(t.team_id for t in teams if t.is_user), season=1, history=[])
    pairs = [(f, l) for f in first for l in last]
    rng.shuffle(pairs)
    players, pid = {}, 0
    for t in teams:
        for slot in range(11):
            for _ in range(PER_SLOT):
                pid += 1
                players[pid] = dict(pid=pid, name=f"{pairs[pid - 1][0]} {pairs[pid - 1][1]}", team_id=t.team_id,
                                    group=GROUP_OF_SLOT[slot], role=GROUP_OF_SLOT[slot], mind={}, streak=0,
                                    career=[0.0, 0, 0.0], seasons={}, ratings=[], changes=[], moves=[], trials=[])
    start_rank = {name: i + 1 for i, name in enumerate(order)}
    st = dict(tournament=tournament, players=players, results={}, seasons=[], tactics_log=[],
              created=time.time(), version=4, system="transfers",
              money={t.team_id: INCOME[t.division] for t in teams}, ranks={t.team_id: [] for t in teams},
              start_rank={t.team_id: start_rank[t.name] for t in teams}, transfers=[],
              career_at_start={}, gstats={g: [0, 0.0, 0.0] for g in GROUPS})
    st["varied_at_start"] = variation_round(st, 0)       # the first round before season 1 (recorded as season 0)
    return st


_REFS = dict(REF)          # each group's credits a match (mean, SD): from the league's own matches once it has 20
REF_MIN = 20


def refresh(st):
    for g, (n, s1, s2) in st.get("gstats", {}).items():
        if n >= REF_MIN:
            mu = s1 / n
            _REFS[g] = (mu, max(math.sqrt(max(s2 / n - mu * mu, 0.0)), 1e-6))


def _z(group, sum_c, n):
    mu, sd = _REFS[group]
    return (sum_c - n * mu) / sd


def career(p):
    """Sum of his match ratings (credits against his group's mean, in its SDs) over (matches + K)."""
    return _z(p["group"], p["career"][2], p["career"][1]) / (p["career"][1] + K_SHRINK)


def season_rating(p, s):
    acc = p["seasons"].get(s)
    return _z(p["group"], acc[2], acc[1]) / acc[1] if acc and acc[1] else None


def reputation(st, tid):
    r = st["ranks"][tid]
    return float(np.mean(r)) if r else float(st["start_rank"][tid])


def squad(st, tid):
    return [pid for pid, p in st["players"].items() if p["team_id"] == tid]


def lineup(st, tid):
    """The 11 by slot: per group, the best career ratings (ties: fewer matches first, then the lower id)."""
    P = st["players"]
    refresh(st)
    by_group = {}
    for pid in squad(st, tid):
        by_group.setdefault(P[pid]["group"], []).append(pid)
    for g in by_group:
        by_group[g].sort(key=lambda pid: (-career(P[pid]), P[pid]["career"][1], pid))
    used = {g: 0 for g in by_group}
    out = []
    for slot in range(11):
        g = GROUP_OF_SLOT[slot]
        out.append(by_group[g][used[g]])
        used[g] += 1
    return out


def price(division, rating):
    return VALUE_SCALE * LEAGUE_FACTOR[division] * math.exp(VALUE_SLOPE * rating)


def value(st, pid, division=None):
    p = st["players"][pid]
    d = division if division is not None else st["tournament"].team(p["team_id"]).division
    return price(d, career(p))


# -- recording -------------------------------------------------------------------------------------------------------

def record(st, result):
    """A recorded match's credits onto the players who played it."""
    s = result["season"]
    P = st["players"]
    gs = st.setdefault("gstats", {g: [0, 0.0, 0.0] for g in GROUPS})
    for side in (0, 1):
        for slot, pid in enumerate(result["lineups"][side]):
            p = P[pid]
            c = float(result["credit"][side][slot])
            g = gs[p["group"]]
            g[0] += 1
            g[1] += c
            g[2] += c * c
            p["career"][1] += 1
            p["career"][2] += c
            acc = p["seasons"].setdefault(s, [0.0, 0, 0.0])
            acc[1] += 1
            acc[2] += c
    refresh(st)


def current_ratings(st):
    """{pid: (career rating, this season's rating or None, career matches)}."""
    refresh(st)
    s = st["tournament"].season
    return {pid: (career(p), season_rating(p, s), p["career"][1]) for pid, p in st["players"].items()}


def squad_view(st, tid):
    """The team page: {slot: (name, group, career rating)} of the side's line-up now."""
    P = st["players"]
    return {slot: (P[pid]["name"], P[pid]["group"], round(career(P[pid]), 2)) for slot, pid in enumerate(lineup(st, tid))}


# -- the season's end ------------------------------------------------------------------------------------------------

def season_end(st, folder, log):
    from ..decisions import mind as M
    from ..tournament import PROMOTED, SeasonRecord, season_fixtures
    t = st["tournament"]
    if not t.finished:
        raise ValueError("the season is not over")
    s = t.season
    P = st["players"]
    user = t.user_team_id
    lowest = t.divisions
    tables = {d: t.table(d) for d in range(1, lowest + 1)}
    money_start = dict(st["money"])
    # global ranks (by this season's leagues), prizes
    for d, rows in tables.items():
        for i, row in enumerate(rows):
            st["ranks"][row.team_id].append((d - 1) * len(rows) + i + 1)
            if i < len(PRIZE):
                st["money"][row.team_id] += PRIZE[i]
    # one up, one down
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
    # season ratings, streaks, the check of the career rating
    refresh(st)
    season_z = {pid: season_rating(p, s) for pid, p in P.items() if p["seasons"].get(s) and p["seasons"][s][1]}
    for g in GROUPS:
        ids = [pid for pid in season_z if P[pid]["group"] == g and P[pid]["seasons"][s][1] >= 2]
        if len(ids) < 4:
            continue
        cut = np.quantile([season_z[pid] for pid in ids], BAD_QUANTILE)
        for pid in ids:
            P[pid]["streak"] = P[pid]["streak"] + 1 if season_z[pid] <= cut else 0
    for pid, p in P.items():
        acc = p["seasons"].get(s)
        p["ratings"].append(dict(season=s, rating=season_z.get(pid), career=career(p),
                                 matches=acc[1] if acc else 0, team=p["team_id"]))
    pred = [(st["career_at_start"][pid][0], season_z[pid]) for pid in season_z
            if pid in st["career_at_start"] and st["career_at_start"][pid][1] >= 3 and P[pid]["seasons"][s][1] >= 3]
    predict = float(np.corrcoef(np.array(pred).T)[0, 1]) if len(pred) > 10 and np.std([a for a, _ in pred]) > 0 \
        else float("nan")
    # resets
    reset = []
    for pid, p in P.items():
        if p["team_id"] != user and p["streak"] >= BAD_SEASONS:
            p["streak"] = 0
            if p["mind"]:
                p["mind"] = {}
                p["changes"].append((s, "reset", {}))
                reset.append(pid)
    # income for the next season, by the league it plays in
    for team in t.teams:
        st["money"][team.team_id] += INCOME[team.division]
    # the transfer window
    money_before = dict(st["money"])
    moves = window(st, s)
    # variation, by the league it plays in next (after the window: the line-up it has now)
    varied = variation_round(st, s, exclude=set(reset), promoted=set(promoted))
    st.setdefault("windows", {})[s] = dict(money_start=money_start, money_before=money_before,
                                          money_after=dict(st["money"]), varied=list(varied), reset=list(reset),
                                          promoted=list(promoted), relegated=list(relegated))
    name = lambda tid: t.team(tid).name
    notes = {}
    for pid in varied + reset:
        tid = P[pid]["team_id"]
        notes[tid] = notes.get(tid, "") + ("" if tid not in notes else ", ") + \
            f"{P[pid]['name']} {'varied' if pid in varied else 'reset to the base mind'}"
    t.history.append(SeasonRecord(season=s, tables=tables, promoted=promoted, relegated=relegated, changes={},
                                  notes=notes))
    # the log
    res = [r for r in st["results"].values() if r["season"] == s]
    tc = np.array([(sum(r["credit"][0]) - sum(r["credit"][1]), r["score"][0] - r["score"][1]) for r in res], float)
    corr = float(np.corrcoef(tc[:, 0], tc[:, 1])[0, 1]) if len(tc) > 2 and tc[:, 0].std() > 0 and tc[:, 1].std() > 0 \
        else float("nan")
    lines = [f"\n=== season {s} ==="]
    for d, rows in tables.items():
        lines.append(f"League {d}: " + "; ".join(f"{r.name} {r.points} pts ({r.won}-{r.drawn}-{r.lost}, "
                                                 f"{r.goals_for}:{r.goals_against})" for r in rows))
    lines.append("up: " + ", ".join(name(i) for i in promoted) + " | down: " + ", ".join(name(i) for i in relegated))
    lines.append(f"{len(res)} matches ({sum(1 for r in res if r.get('source') == 'live')} live), "
                 f"{int(sum(sum(r['score']) for r in res))} goals; credit difference against goal difference a match: "
                 f"correlation {corr:+.2f}; career rating at the season's start against the season's rating: "
                 f"{predict:+.2f} (n={len(pred)})")
    for g in GROUPS:
        ids = sorted((pid for pid in P if P[pid]["group"] == g and P[pid]["career"][1]), key=lambda pid: -career(P[pid]))
        lines.append(f"  best {g}s (career): " + ", ".join(
            f"{P[pid]['name']} ({name(P[pid]['team_id'])}) {career(P[pid]):+.2f} in {P[pid]['career'][1]}" for pid in ids[:2]))
    spent = sum(m["price"] for m in moves)
    lines.append(f"transfers {len(moves)} for {spent:.1f}" + ("".join(
        f"\n  {m['name']} ({m['group']}, {m['career']:+.2f}) {name(m['from'])} -> {name(m['to'])} {m['price']:.1f}"
        + (" (depth)" if m.get("depth") else "") for m in moves)))
    rich = sorted(t.teams, key=lambda x: -st["money"][x.team_id])
    lines.append("money: " + ", ".join(f"{x.name} {st['money'][x.team_id]:.1f}" for x in rich))
    lines.append("reputation: " + ", ".join(f"{x.name} {reputation(st, x.team_id):.1f}"
                                            for x in sorted(t.teams, key=lambda x: reputation(st, x.team_id))[:8]))
    lines.append("squads: " + ", ".join(f"{x.name} {len(squad(st, x.team_id))}" for x in sorted(t.teams, key=lambda x: x.name)))
    lines.append(f"varied {len(varied)}, reset {len(reset)}; minds off the base: "
                 f"{sum(1 for p in P.values() if p['mind'])} of {len(P)}")
    log(folder, "\n".join(lines))
    st["seasons"].append(dict(season=s, promoted=promoted, relegated=relegated, varied=varied, reset=reset, corr=corr,
                              predict=predict, transfers=len(moves), spent=spent))
    t.season = s + 1
    for team in t.teams:
        team.division_history.append(team.division)
    t.fixtures = season_fixtures(t.teams, t.seed, t.season)
    st["career_at_start"] = {pid: (career(p), p["career"][1]) for pid, p in P.items()}
    return dict(season=s, varied=len(varied), reset=len(reset), corr=corr, transfers=len(moves))


INERT = ("restart_fear", "loss_fear", "clear_worth", "second_ball_read")
# The genes a league varies. Until 2026-11-30 the league evolved 83 genes (WS-FB_next37); the user then let the
# through-ball and run genes added in next38 (2026-11-28/29, mind.GENE_NAMES[83:], 23 of them) join its evolution.
# A mind carrying one of them can no longer be played by next37 (mind.make refuses unknown genes).
# LEAGUE_GENE_COUNT = 83 would vary the old 83 only, exactly as next37 does.
LEAGUE_GENE_COUNT = None


def league_genes():
    from ..decisions import mind as M
    return [g for g in M.GENE_NAMES[:LEAGUE_GENE_COUNT] if g not in INERT]


def contexts():
    from ..decisions import mind as M
    return tuple(M.SLOTS) + ("won", "lost")


def vary_contexts(p, rng, lo, hi, ctxs):
    """3-5 values moved in each of the given contexts (a pitch zone, or the moment just after the ball is won /
    lost), by lo-hi up or down; the values of a moment are those that have it."""
    from ..decisions import mind as M
    moved = {}
    for ctx in ctxs:
        pool = [g for g in league_genes() if ctx in M.SLOTS or M.MOMENT_OF[g] == ctx]
        for g in rng.sample(pool, min(len(pool), rng.randint(*VALUES_MOVED))):
            k = f"{g}:{ctx}"
            u = rng.uniform(lo, hi)
            f = (1.0 + u) if rng.random() < 0.5 else 1.0 / (1.0 + u)
            moved[k] = M._clip(p["mind"].get(k, 1.0) * f)
    return moved


def below_average(p, s):
    """His rating in season s against his group's average (0): the season's if he played 2+ matches in it, else
    his career rating."""
    r = season_rating(p, s) if p["seasons"].get(s) and p["seasons"][s][1] >= 2 else career(p)
    return r < 0.0


def variation_round(st, s, exclude=(), promoted=()):
    """The user's rule (2026-11-20), by the league each side plays in next: League 6 every player of the line-up in
    every context, League 5 every player of the line-up in half the contexts, League 4 the 6 lowest-rated of the
    line-up in half the contexts (each player his own random half). A side just promoted has earned its minds and
    is not varied; sides staying and sides relegated into Leagues 4-6 are. Freiburg never. Returns the varied ids."""
    t = st["tournament"]
    P = st["players"]
    ctx_all = contexts()
    rng = random.Random(s * 7919 + 3)
    varied = []
    for team in sorted(t.teams, key=lambda x: x.team_id):
        rule = VARY_RULE.get(team.division)
        if rule is None or team.team_id == t.user_team_id or team.team_id in promoted:
            continue
        n_players, share = rule
        lo, hi = STEPS[team.division]
        ids = [pid for pid in lineup(st, team.team_id) if pid not in exclude]
        ids = sorted(ids, key=lambda pid: (career(P[pid]), pid))[:n_players]
        if s > 0:   # (the user, 2026-11-20 evening) only the below-average are varied: a good mind is kept
            ids = [pid for pid in ids if below_average(P[pid], s)]
        for pid in ids:
            p = P[pid]
            ctxs = rng.sample(ctx_all, max(1, round(len(ctx_all) * share)))
            moved = vary_contexts(p, rng, lo, hi, ctxs)
            p["mind"] = {**p["mind"], **moved}
            p["changes"].append((s, "vary", moved))
            varied.append(pid)
    return varied


# -- the transfer window ---------------------------------------------------------------------------------------------

def window(st, s):
    t = st["tournament"]
    P = st["players"]
    user = t.user_team_id
    money = st["money"]
    div = {x.team_id: x.division for x in t.teams}
    rep = {x.team_id: reputation(st, x.team_id) for x in t.teams}
    cr = {pid: career(p) for pid, p in P.items()}
    buys = {x.team_id: 0 for x in t.teams}
    moved, moves = set(), []
    sizes = {x.team_id: len(squad(st, x.team_id)) for x in t.teams}
    gcount = {}
    for p in P.values():
        gcount[(p["team_id"], p["group"])] = gcount.get((p["team_id"], p["group"]), 0) + 1

    def ask(pid):
        seller = P[pid]["team_id"]
        mean_money = float(np.mean(list(money.values())))
        poverty = min(1.0, max(0.0, 1.0 - money[seller] / mean_money)) if mean_money > 0 else 0.0
        return price(div[seller], cr[pid]) * (1.0 + POVERTY_MARKUP * poverty) * (1.0 + STARTER_MARKUP * (pid in starters))

    def can_sell(pid):
        seller = P[pid]["team_id"]
        return (seller != user and pid not in moved and sizes[seller] > SQUAD_MIN
                and gcount[(seller, P[pid]["group"])] > GROUP_MIN)

    def move(pid, buyer, cost, depth=False):
        seller = P[pid]["team_id"]
        money[buyer] -= cost
        money[seller] += cost
        P[pid]["team_id"] = buyer
        sizes[buyer] += 1
        sizes[seller] -= 1
        g = P[pid]["group"]
        gcount[(seller, g)] -= 1
        gcount[(buyer, g)] = gcount.get((buyer, g), 0) + 1
        moved.add(pid)
        m = dict(season=s, pid=pid, name=P[pid]["name"], group=g, career=cr[pid], matches=P[pid]["career"][1],
                 **{"from": seller}, to=buyer, price=round(cost, 3), depth=depth)
        P[pid]["moves"].append(m)
        st["transfers"].append(m)
        moves.append(m)

    starters = set()
    for _ in range(MAX_ROUNDS):
        starters = {pid for x in t.teams for pid in lineup(st, x.team_id)}
        bids = {}
        for x in sorted(t.teams, key=lambda x: x.team_id):
            tid = x.team_id
            if tid == user or buys[tid] >= MAX_BUYS or sizes[tid] >= SQUAD_MAX:
                continue
            lu = lineup(st, tid)
            options = []
            for g in GROUPS:
                mine = [pid for slot, pid in enumerate(lu) if GROUP_OF_SLOT[slot] == g]
                weakest = min(cr[pid] for pid in mine)
                cands = [pid for pid, p in P.items() if p["group"] == g and p["team_id"] not in (tid, user)
                         and cr[pid] >= weakest + MARGIN and can_sell(pid) and ask(pid) <= money[tid]]
                if cands:
                    best = max(cands, key=lambda pid: (cr[pid], -ask(pid), -pid))
                    options.append((weakest, g, best))
            if options:
                weakest, g, best = min(options)
                bids.setdefault(best, []).append(tid)
        if not bids:
            break
        for pid in sorted(bids):
            winner = min(bids[pid], key=lambda b: (rep[b], -money[b], b))
            cost = ask(pid)
            if can_sell(pid) and money[winner] >= cost and sizes[winner] < SQUAD_MAX:
                move(pid, winner, cost)
                buys[winner] += 1
    # depth: big squads list their surplus at value, small squads buy
    listed = []
    for x in t.teams:
        tid = x.team_id
        if tid == user or sizes[tid] < LIST_AT:
            continue
        lu = set(lineup(st, tid))
        spare = sorted((pid for pid in squad(st, tid) if pid not in lu and pid not in moved), key=lambda pid: cr[pid])
        listed.extend(spare[:sizes[tid] - LIST_TO])
    for x in sorted(t.teams, key=lambda x: rep[x.team_id]):
        tid = x.team_id
        n = 0
        while tid != user and sizes[tid] < DEPTH_BELOW and n < MAX_BUYS:
            thin = sorted(GROUPS, key=lambda g: gcount.get((tid, g), 0))
            pick = None
            for g in thin:
                c = [pid for pid in listed if P[pid]["group"] == g and can_sell(pid)
                     and price(div[P[pid]["team_id"]], cr[pid]) <= money[tid]]
                if c:
                    pick = max(c, key=lambda pid: cr[pid])
                    break
            if pick is None:
                break
            move(pick, tid, price(div[P[pick]["team_id"]], cr[pick]), depth=True)
            listed.remove(pick)
            n += 1
    return moves


# -- the transfer window report ----------------------------------------------------------------------------------------

def window_report(st, season=None):
    """The window after a season: every move with its price, and each side's money (before the window and after it,
    for windows recorded since 2026-11-20; else money now), and who was varied or reset after it."""
    t = st["tournament"]
    P = st["players"]
    closed = sorted({m["season"] for m in st["transfers"]} | set(st.get("windows", {})) |
                    {x["season"] for x in st["seasons"]})
    if not closed:
        return dict(season=None, seasons=[], moves=[], teams=[])
    s = season if season in closed else closed[-1]
    name = {x.team_id: x.name for x in t.teams}
    rec = st.get("windows", {}).get(s)
    moves = [dict(name=m["name"], group=m["group"], career=round(m["career"], 3), matches=m.get("matches", 0),
                  frm=name[m["from"]], to=name[m["to"]], price=round(m["price"], 2), depth=m.get("depth", False))
             for m in st["transfers"] if m["season"] == s]
    changed = {}
    for pid, p in P.items():
        for c in p["changes"]:
            if c[0] == s:
                changed.setdefault(c[1], []).append(pid)
    teams = []
    for x in sorted(t.teams, key=lambda x: (x.division, x.name)):
        tid = x.team_id
        bought = [m for m in moves if m["to"] == x.name]
        sold = [m for m in moves if m["frm"] == x.name]
        row = dict(team_id=tid, name=x.name, division=x.division, is_user=x.is_user,
                   division_before=x.division_history[s - 1] if len(x.division_history) >= s else x.division,
                   bought=len(bought), sold=len(sold), spent=round(sum(m["price"] for m in bought), 2),
                   earned=round(sum(m["price"] for m in sold), 2),
                   money_now=round(st["money"][tid], 2), squad=len(squad(st, tid)))
        if rec:
            row.update(money_before=round(rec["money_before"][tid], 2), money_after=round(rec["money_after"][tid], 2),
                       varied=sum(1 for pid in rec["varied"] if P[pid]["team_id"] == tid),
                       reset=sum(1 for pid in rec["reset"] if P[pid]["team_id"] == tid))
        else:
            row.update(varied=sum(1 for pid in changed.get("vary", []) if P[pid]["team_id"] == tid),
                       reset=sum(1 for pid in changed.get("reset", []) if P[pid]["team_id"] == tid))
        teams.append(row)
    return dict(season=s, seasons=closed, recorded=bool(rec), moves=moves, teams=teams,
                total=round(sum(m["price"] for m in moves), 2))


# -- the evolution tab -----------------------------------------------------------------------------------------------

def evolution(st, genes, zones, moments):
    t = st["tournament"]
    P = st["players"]
    now = current_ratings(st)
    name = {x.team_id: x.name for x in t.teams}
    teams = []
    for team in sorted(t.teams, key=lambda x: (x.division, x.name)):
        lu = lineup(st, team.team_id)
        slot_of = {pid: slot for slot, pid in enumerate(lu)}
        players = []
        for pid in sorted(squad(st, team.team_id), key=lambda pid: (GROUPS.index(P[pid]["group"]),
                                                                     slot_of.get(pid, 99), -career(P[pid]))):
            p = P[pid]
            players.append(dict(
                pid=pid, name=p["name"], slot=slot_of.get(pid), role=p["group"],
                mind={g: float(v) for g, v in p["mind"].items()}, streak=p["streak"],
                rating=now[pid][0], season_rating=now[pid][1], matches=p["career"][1],
                credit_per_match=p["career"][2] / p["career"][1] if p["career"][1] else None,
                value=round(value(st, pid), 2),
                ratings=[dict(season=r["season"], rating=r["rating"], career=r["career"], matches=r["matches"],
                              team=name.get(r["team"], "")) for r in p["ratings"]],
                changes=[dict(season=c[0], kind=c[1], values={g: float(v) for g, v in c[2].items()})
                         for c in p["changes"]],
                moves=[dict(season=m["season"], frm=name[m["from"]], to=name[m["to"]], price=m["price"],
                            depth=m.get("depth", False)) for m in p["moves"]],
                trials=[]))
        teams.append(dict(team_id=team.team_id, name=team.name, division=team.division, is_user=team.is_user,
                          money=round(st["money"][team.team_id], 2), reputation=round(reputation(st, team.team_id), 2),
                          ranks=st["ranks"][team.team_id], players=players))
    transfers = [dict(season=m["season"], name=m["name"], group=m["group"], career=m["career"], frm=name[m["from"]],
                      to=name[m["to"]], price=m["price"], depth=m.get("depth", False)) for m in st["transfers"][-300:]]
    return dict(season=t.season, genes=genes, zones=zones, moments=moments, teams=teams, system="transfers",
                rules=__doc__.split("RULES", 1)[1].strip(), tactics_log=st["tactics_log"][-50:], transfers=transfers)
