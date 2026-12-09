"""A page for every player and every club (Workplan task 6.17, 2026-12-08). The user: "I feel like each team and each
player should be clickable on the interface anywhere, and each should have their own page." On the skills: "Show
skills. They are uniform now but this will change in the future. So we can already prepare the interface. Regarding
the minds: we can have a mental skills sub-section. When clicked, it can show the minds grouped as you suggested."

  roster(L)          every name the page can link: players (club index, id) and clubs (index)
  player(L, ci, id)  his club, position, rating with its parts, skills (the body's, the same for everyone today), his
                     mind grouped as in the Minds tracker (mind_groups.json), his statistics and past seasons
  club(L, ci)        its league, place, manager, formation, money, rating; this season's statistics (possession, the
                     final third, shots, xG ...) and every past season's; the squad
"""
import functools
import json
import os

KIND_WORDS = {"pass_short": "Short pass", "pass_long": "Long pass", "pass_air": "Pass in the air",
              "pass_space": "Pass into space", "cross": "Cross", "dribble_walk": "Dribble at walking pace",
              "dribble_run": "Dribble at running pace", "dribble_sprint": "Dribble at full speed", "shot": "Shot"}
# the four judgements of an option kind (fb_engine judgement.rs seen_lens: chance p, worth v)
JUDGEMENTS = (("confidence", "How likely he thinks it comes off (above 0: more than it is)"),
              ("sharpness", "How sharply he tells a good chance from a poor one"),
              ("contrast", "How much he tells a big reward from a small one"),
              ("appetite", "How much he wants it, whatever it is worth"))
POSITIONS = {"G": "Goalkeeper", "D": "Defender", "M": "Midfielder", "F": "Forward"}


@functools.lru_cache(maxsize=1)
def _groups():
    with open(os.path.join(os.path.dirname(__file__), "mind_groups.json"), encoding="utf-8") as f:
        return json.load(f)


@functools.lru_cache(maxsize=2)
def _body(keeper):
    """The body and the technique every player has today (the engine's defaults), as qualities 0 .. 100."""
    from app.engine import factory as F
    from app.engine.constants import PLAYER_BASE_SPEED, PLAYER_SPEED_SCALE
    s = F.build_test_state()
    p = next(q for q in s.all_players() if (q.position == "GK") == keeper)
    pace = 50.0 + (p.speed - PLAYER_BASE_SPEED) / PLAYER_SPEED_SCALE
    return [dict(group="Physical", name="Pace", value=round(pace)),
            dict(group="Physical", name="Strength", value=round(p.strength)),
            dict(group="Technical", name="Passing", value=round(p.passing)),
            dict(group="Technical", name="Shooting", value=round(p.shooting)),
            dict(group="Technical", name="Dribbling", value=round(p.dribbling)),
            dict(group="Technical", name="Goalkeeping", value=round(p.goalkeeping)),
            dict(group="Mental", name="Decision-making", value=round(p.intelligence))]


def _mods():
    from app.ladder import ladder_live as LL
    T, TL = LL._mods()
    return LL, T, TL


def _div_of(L):
    return {ci: d + 1 for d, div in enumerate(L["divs"]) for ci in div}


def _place(L, ci):
    d = next(k for k, div in enumerate(L["divs"]) if ci in div)
    C = L["clubs"]
    order = sorted(L["divs"][d], key=lambda k: (-C[k]["P"], -(C[k]["GF"] - C[k]["GA"]), -C[k]["GF"], C[k]["name"]))
    return order.index(ci) + 1, len(order)


def _formation(L, ci):
    LL, T, TL = _mods()
    c = L["clubs"][ci]
    if ci == L.get("user"):
        return L["tournament"].team(ci + 1).tactics.formation
    tac = T.club_tac(c)
    tac = tac if isinstance(tac, dict) else T.A.TACTICS.get(tac, {})
    return tac.get("formation")


def roster(L):
    LL, T, TL = _mods()
    players, seen = [], set()
    for ci, c in enumerate(L["clubs"]):
        for pid in c["ids"]:
            key = (ci, int(pid))
            seen.add(key)
            players.append([LL.name_for(L, ci, key[1]), ci, key[1]])
    for key in (L.get("pstats") or {}):                 # past players with a record: their page stays
        if key not in seen and key in L.get("names", {}):
            players.append([L["names"][key], key[0], key[1]])
    return {"players": players, "clubs": [[c["name"], ci] for ci, c in enumerate(L["clubs"])]}


def _mind(L, ci, i):
    """His mind's values grouped: the nine option kinds' four judgements, then the named settings by the Minds
    tracker's tree. u is on the learning's scale (-1 .. 1, 0 = the engine's own), split into the club's part and his."""
    LL, T, TL = _mods()
    n = T.np()
    c = L["clubs"][ci]
    D, scale, mask = T.dims()
    held = set(int(k) for k in T.truth_ix())
    cu = n.asarray(c["cu"], float)
    pu = n.asarray(c["pu"][i], float)
    PM = T.pmask(T.squad(c))[i]
    lim = T.ulim() if T.BOUNDED else n.ones(D)

    def val(k):
        # u, club, own: shares of how far this value may go (its bound), so a full bar is the furthest it can be
        b = float(lim[k])
        tot = float(n.clip(cu[k] + pu[k], -b, b))
        return dict(u=round(tot / b, 3), club=round(float(n.clip(cu[k], -b, b)) / b, 3),
                    own=round(float(pu[k]) / b if PM[k] else 0.0, 3),
                    theta=round(tot * float(scale[k]), 3), held=k in held, own_part=bool(PM[k]))
    from app.ladder import judge_params as J
    nk = len(J.KINDS)
    kinds = []
    for j, kind in enumerate(J.KINDS):
        kinds.append(dict(kind=kind, name=KIND_WORDS.get(kind, kind),
                          values=[dict(name=w, note=note, **val(r * nk + j)) for r, (w, note) in enumerate(JUDGEMENTS)]))
    G = _groups()
    names = T.A.gene_names()
    ix = {g: T.A.JM_DIM + k for k, g in enumerate(names)}
    notes = G["notes"]
    nodes = []
    for node in G["tree"]:
        genes = G["gene_nodes"].get(node["id"], [])
        nodes.append(dict(id=node["id"], parent=node["parent"], title=node["title"], blurb=node["blurb"],
                          settings=[dict(gene=g, name=g.replace("_", " "), note=(notes.get(g) or {}).get("text", ""),
                                         term=(notes.get(g) or {}).get("term", ""), **val(ix[g]))
                                    for g in genes if g in ix]))
    flat = [(s["name"], s) for nd in nodes for s in nd["settings"] if not s["held"]]
    flat += [(f"{k['name']}: {v['name']}", v) for k in kinds for v in k["values"]]
    own = sorted((x for x in flat if x[1]["own_part"]), key=lambda x: -abs(x[1]["own"]))[:6]
    far = sorted(flat, key=lambda x: -abs(x[1]["u"]))[:6]
    return dict(kinds=kinds, nodes=nodes,
                his_own=[dict(name=nm, own=v["own"], u=v["u"]) for nm, v in own],
                farthest=[dict(name=nm, u=v["u"], club=v["club"]) for nm, v in far])


def player(L, ci, pid):
    LL, T, TL = _mods()
    from app.ladder import prating as PR
    from app.ladder import pstats as PS
    if not 0 <= ci < len(L["clubs"]):
        raise KeyError("no such club")
    c = L["clubs"][ci]
    ids = [int(x) for x in c["ids"]]
    rec = (L.get("pstats") or {}).get((ci, pid))
    if pid not in ids and rec is None:
        raise KeyError("no such player")
    i = ids.index(pid) if pid in ids else None
    pos = T.squad(c)[i] if i is not None else None
    rt = PS.ratings(L).get((ci, pid))
    parts = PR.parts(L).get((ci, pid)) if PR.RATING2 else None
    blank = PS.blank()
    out = dict(name=LL.name_for(L, ci, pid), club=c["name"], club_index=ci, id=pid, at_club=i is not None,
               position=pos, position_words=POSITIONS.get(pos), role=None if rec is None else rec.get("role"),
               league=_div_of(L).get(ci), user=ci == L.get("user"), season=L["season"] + 1,
               rating=None if rt is None else dict(score=round(rt[0], 3), rank=round(rt[1], 3), words=rt[2]),
               rating_parts=parts,
               skills=_body(pos == "G") if i is not None else [],
               skills_note="Every player has the same body and technique in this version; they will differ later.",
               mind=_mind(L, ci, i) if i is not None else None,
               season_stats=dict(blank if rec is None else rec["season"]),
               career=dict(blank if rec is None else rec["career"]),
               train=dict(blank if rec is None else rec.get("train", blank)),
               train_career=dict(blank if rec is None else rec.get("train_career", blank)),
               seasons=[] if rec is None else rec["seasons"], moves=[] if rec is None else rec.get("moves", []))
    for k in ("season_stats", "career", "train", "train_career"):
        for key in ("xg", "blame"):
            out[k][key] = round(float(out[k][key]), 2)
    return out


def _club_line(x, hist=None):
    """One season's club statistics in the page's words (shares in %, per game where it reads better)."""
    g = max(x.get("games", 0), 1)
    share = lambda a, b: None if (a + b) <= 0 else round(100.0 * a / (a + b), 1)  # noqa: E731
    return dict(games=x.get("games", 0), goals=x.get("goals", 0), conceded=x.get("conceded", 0),
                clean_sheets=x.get("clean_sheets", 0),
                possession=share(x.get("possession", 0), x.get("possession_against", 0)),
                final_third=share(x.get("final_third", 0), x.get("final_third_against", 0)),
                shots=round(x.get("shots", 0) / g, 1), shots_against=round(x.get("shots_against", 0) / g, 1),
                on_target=round(x.get("on_target", 0) / g, 1),
                xg=round(x.get("xg", 0.0) / g, 2), xg_against=round(x.get("xg_against", 0.0) / g, 2),
                pass_pct=None if not x.get("passes") else round(100.0 * x["passes_completed"] / x["passes"], 1),
                crosses=round(x.get("crosses", 0) / g, 1), corners=round(x.get("corners", 0) / g, 1))


def club(L, ci):
    LL, T, TL = _mods()
    from app.ladder import prating as PR
    from app.ladder import pstats as PS
    if not 0 <= ci < len(L["clubs"]):
        raise KeyError("no such club")
    c = L["clubs"][ci]
    place, size = _place(L, ci)
    cs = (L.get("cstats") or {}).get(ci) or dict(season=PS.club_blank(), seasons=[])
    by_season = {x["season"]: x for x in cs["seasons"]}
    seasons = []
    for h in c.get("hist", []):
        if "div" not in h:
            continue
        x = by_season.get(h["season"])
        seasons.append(dict(season=h["season"], league=h["div"], place=h.get("pos"), points=h.get("P"),
                            won=h.get("W"), drawn=h.get("Dr"), lost=h.get("L"), goals=h.get("GF"),
                            conceded=h.get("GA"), next_league=h.get("next_div"),
                            stats=None if x is None else _club_line(x)))
    seasons.sort(key=lambda s: -s["season"])
    tot = PS.club_blank()
    for x in [cs["season"]] + cs["seasons"]:
        for k in tot:
            tot[k] += x.get(k, 0)
    played = [s for s in seasons]
    overall = dict(seasons=len(played) + (1 if c["P"] or c["W"] or c["L"] or c["Dr"] else 0),
                   titles=sum(1 for s in played if s["place"] == 1 and s["league"] == 1),
                   league_wins=sum(1 for s in played if s["place"] == 1),
                   promotions=sum(1 for s in played if s["next_league"] and s["next_league"] < s["league"]),
                   relegations=sum(1 for s in played if s["next_league"] and s["next_league"] > s["league"]),
                   best=None if not played else min((s["league"], s["place"]) for s in played),
                   won=sum(s["won"] or 0 for s in played) + c["W"], drawn=sum(s["drawn"] or 0 for s in played) + c["Dr"],
                   lost=sum(s["lost"] or 0 for s in played) + c["L"],
                   goals=sum(s["goals"] or 0 for s in played) + c["GF"],
                   conceded=sum(s["conceded"] or 0 for s in played) + c["GA"],
                   stats=_club_line(tot) if tot["games"] else None)
    rt = PS.ratings(L)
    squad = []
    P = L.get("pstats") or {}
    for i, pos in enumerate(T.squad(c)):
        pid = int(c["ids"][i])
        rec = P.get((ci, pid))
        s = PS.blank() if rec is None else rec["season"]
        r = rt.get((ci, pid))
        squad.append(dict(name=LL.name_for(L, ci, pid), id=pid, position=pos, apps=s["apps"], goals=s["goals"],
                          assists=s["assists"], rank=None if r is None else round(r[1], 3),
                          words=None if r is None else r[2]))
    squad.sort(key=lambda p: ("GDMF".index(p["position"]), -(p["rank"] or 0)))
    E = PR.elo(L) if PR.RATING2 else {}
    money = (L.get("money") or {}).get(ci)
    return dict(name=c["name"], club_index=ci, user=ci == L.get("user"), season=L["season"] + 1,
                league=_div_of(L).get(ci), leagues=len(L["divs"]), place=place, league_size=size,
                manager="You" if ci == L.get("user") else "AI manager", archetype=c.get("arch"),
                formation=_formation(L, ci), money=None if money is None else round(float(money), 2),
                club_rating=None if ci not in E else round(E[ci]),
                now=dict(points=c["P"], won=c["W"], drawn=c["Dr"], lost=c["L"], goals=c["GF"], conceded=c["GA"],
                         stats=_club_line(cs["season"]) if cs["season"]["games"] else None),
                seasons=seasons, overall=overall, squad=squad)
