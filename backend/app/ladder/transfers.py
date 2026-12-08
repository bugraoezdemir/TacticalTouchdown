"""The transfer window with money (v0.1.0, 2026-12-07, Workplan task 6.11, decision D-40: "we should have money. We
already had a transfer system in one of the earlier versions. We can adapt and use that one."). TL_TRANSFERS=1 (a
default in app/defaults.py). Adapted from app/engine/personal/squads.py (WP10 v3, 2026-11-20).

The user's rules (2026-12-07 night): "ai teams and I both should have at most 5 players to buy or sell. Transfers
should not be swaps. Squads should be larger, like 30 or so ... The transfer limit then comes by itself. You cannot
drop your squad below a specific number, maybe 22 so that training games can be played. You also cannot grow above a
specific limit."

MONEY (millions, no wages). At every season's end each club gets its income and its prize (1st 2, 2nd 1); unspent
money is saved. The ladder: by the league it will play in next (League 1 12, 2 9, 3 7, 4 5). League mode: by its
place (1st 12 down to 18th 5).
VALUE. A player's rating this season ranks him among his position's players in the whole game (pstats.ratings: share
= the part of them below him, 0 .. 1); his value is 2 x his club's league factor (League 1 3.0, 2 2.2, 3 1.6, 4 1.2;
League mode 2.2) x e^(1.2 x (2 share - 1)): a League 1 club's median player 6, its best about 20, League 4's worst
under 1. A player new this season (from the draft) counts as share 0.35.
SALES. The buyer pays the asking price, the player joins its squad, the seller's squad is one smaller. Every club, the
user's too, buys at most MAX_BUYS and sells at most MAX_SELLS a window. A squad stays within tleague.SQUAD_MIN ..
SQUAD_MAX (22 .. 32), with at least OUTFIELD_MIN outfield players (a training game is 11 against 11) and tleague.POS_MIN of each
position (2 keepers, 6 defenders, 6 midfielders, 3 forwards); a player moves at most once a window.
A MOVED PLAYER KEEPS HIS MIND: his whole mind (his old club's part + his own) is carried, as his own part against his
new club's part (as the draft's child is, tladder TL_DRAFT_CHILD); his learning's memory starts again at the new club.
Measured on play_h2 (season 5, 200 random moves): 97.6 % of his personal genes play exactly as before; 2.4 % are cut
where his own part would have to go beyond its bound of +-1 against the new club (mean change 0.004, 99th percentile
0.14). The team genes (33, the club part only) are the new club's: a player plays his new club's team play.
THE MARKET (2026-12-08; the user: "we can make ai judge the benefit of the purchase and be prudent about the buy.
Also the selling club should be careful about accepting the offer when the offered player is a valuable one. Clubs
also don't want to be poor so that they can make transfers when they need. So it should be a bit like a real
market."). Every value below is at the club's own league (its factor).
  every club judges a rating share as half the player and half luck (RELIABILITY): 0.5 + 0.5 (share - 0.5)
  a club's starters: its best players by rating, as many of each position as its formation has slots.
  what a player is worth to a buyer (gain): if he would start (better than its weakest starter of his position), how
    much better that makes its eleven: his value - that starter's; else, if it has fewer players of his position than
    its training games use (2 a slot of its formation, 2 keepers), DEPTH_GAIN x his value; else nothing.
  what a seller loses (loss): a starter: his value - his best stand-in's (the best of that position outside its
    eleven; none: his whole value), at least FLOOR_XI x his value, so a valuable player goes only for real money;
    another player BENCH_KEEP x his value while the club needs him for its training games, SURPLUS_KEEP x beyond.
  money: a club wants to keep RESERVE x its season's income in hand (to buy when it must); money below that counts
    (1 + POOR) times, for the buyer paying and for the seller paid (a poor club sells more readily).
  the buyer's top price (bid): (1 - PRUDENCE) x the gain (one season's rating is noisy), less the reserve's weight;
    the seller's lowest price: the loss, less what the money is worth to it beyond its face. A deal is possible when
    the bid reaches the lowest price; the price is halfway between the lowest price (or the second-best bid, if
    higher) and the best bid.
  Round by round (at most MAX_ROUNDS) each AI club bids for the player who leaves it the most (bid - lowest price); a
  player wanted by several goes to the highest bid. Every club, the user's too, buys at most MAX_BUYS and sells at
  most MAX_SELLS; the squad limits hold.
THE USER'S CLUB takes part through the user: AI clubs that want one of its players make offers instead (accept or
decline while the window is open; the user's lowest price is taken as the player's value); the user buys any other
club's player at its lowest price x (1 + ASK_MARGIN) (an AI club does not haggle), and can offer one of his own to the
AI clubs (the club with the highest bid makes an offer).
State: L["money"], L["transfers"] (every move), L["window"] (this season end's window: offers, money before, moves).
"""
import math
import os

TRANSFERS = os.environ.get("TL_TRANSFERS") == "1"
INCOME = {1: 12.0, 2: 9.0, 3: 7.0, 4: 5.0}
INCOME_TOP, INCOME_BOTTOM = 12.0, 5.0          # League mode: by place
PRIZE = (2.0, 1.0)
LEAGUE_FACTOR = {1: 3.0, 2: 2.2, 3: 1.6, 4: 1.2}
LEAGUE_MODE_FACTOR = 2.2
VALUE_SCALE, VALUE_SLOPE = 2.0, 1.2
NEW_SHARE = 0.35
MAX_BUYS, MAX_SELLS, MAX_ROUNDS = 5, 5, 40
PRUDENCE = 0.25            # a buyer bids at most 3/4 of the gain it expects
FLOOR_XI = 0.65            # a starter goes for at least 0.65 of his value (careful with a valuable player)
BENCH_KEEP, SURPLUS_KEEP = 0.5, 0.3
DEPTH_GAIN = 0.3           # a club short of players at a position: a new one is worth 0.3 x his value to it
RESERVE, POOR = 0.5, 1.0   # half a season's income in hand; money below it counts double
ASK_MARGIN = 0.2           # the user pays an AI club's lowest price x 1.2
MIN_DEAL = 0.1             # m: no deal for less
RELIABILITY = 0.5          # a season's rating share is half the player, half luck: the market judges 0.5 + 0.5 (s - 0.5)
USER_OFFERS = 5


def _mods():
    from app.ladder import ladder_live as LL
    return LL._mods()


def division_of(L, ci):
    return next(d for d, div in enumerate(L["divs"]) if ci in div) + 1


def league_factor(L, d):
    _, TL = _mods()
    return LEAGUE_MODE_FACTOR if TL.is_league(L) else LEAGUE_FACTOR[d]


def snapshot(L):
    """At the season's end, before the draft: every player's rating share (the window's values use it)."""
    from app.ladder import pstats as PS
    L["rating_end"] = {k: v[1] for k, v in PS.ratings(L).items()}


def pid_of(L, ci, i):
    return int(L["clubs"][ci]["ids"][i])


def place_of(L, ci, pid):
    k = next((k for k, x in enumerate(L["clubs"][ci]["ids"]) if int(x) == int(pid)), None)
    if k is None:
        raise ValueError("no such player at that club (he may have moved)")
    return k


def share(L, ci, i):
    return float((L.get("rating_end") or {}).get((ci, pid_of(L, ci, i)), NEW_SHARE))


def value(L, ci, i, div=None):
    d = div if div is not None else division_of(L, ci)
    return VALUE_SCALE * league_factor(L, d) * math.exp(VALUE_SLOPE * (2.0 * share(L, ci, i) - 1.0))


_XI = None                         # {club: its league eleven} during one pass of the window (ai_window, view)


def eleven(L, ci):
    T, _ = _mods()
    if _XI is not None and ci in _XI:
        return _XI[ci]
    xi = set(int(i) for i in T.league_xi(L["clubs"][ci]))
    if _XI is not None:
        _XI[ci] = xi
    return xi


def cached(f):
    """Run f with the elevens cached (a sale drops the two clubs' entries)."""
    def run(*a, **k):
        global _XI
        _XI = {}
        try:
            return f(*a, **k)
        finally:
            _XI = None
    run.__doc__, run.__name__ = f.__doc__, f.__name__
    return run


def judged(sh):
    """What the market makes of a rating share (RELIABILITY)."""
    return 0.5 + RELIABILITY * (sh - 0.5)


def value_at(L, sh, d):
    return VALUE_SCALE * league_factor(L, d) * math.exp(VALUE_SLOPE * (2.0 * sh - 1.0))


def slots(L, ci):
    """{position: the club's formation's slots}."""
    T, _ = _mods()
    out = {p: 0 for p in T.POSITIONS}
    for r in T.roles(T.club_tac(L["clubs"][ci])):
        out[r] += 1
    return out


def club_view(L, ci):
    """The club's position as the market sees it: its league; its starters = its best players by rating, as many of
    each position as its formation has slots (the same yardstick it prices other clubs' players by; its league eleven
    is picked by form); the weakest starter and the best stand-in per position; its counts and needs (2 a slot, 2
    keepers: what its training games use). Cached with the elevens."""
    T, _ = _mods()
    key = ("view", ci)
    if _XI is not None and key in _XI:
        return _XI[key]
    sq = T.squad(L["clubs"][ci])
    sh = [share(L, ci, i) for i in range(len(sq))]
    sl = slots(L, ci)
    xi, weak, stand = set(), {}, {}
    for p in T.POSITIONS:
        ranked = sorted((i for i in range(len(sq)) if sq[i] == p), key=lambda i: (-sh[i], i))
        top, rest = ranked[:sl[p]], ranked[sl[p]:]
        xi.update(top)
        if top:
            weak[p] = sh[top[-1]]
        if rest:
            stand[p] = sh[rest[0]]
    v = dict(d=division_of(L, ci), sq=sq, xi=xi, sh=sh, weak=weak, stand=stand,
             need={p: (2 if p == "G" else 2 * sl[p]) for p in T.POSITIONS},
             count={p: sq.count(p) for p in T.POSITIONS})
    if _XI is not None:
        _XI[key] = v
    return v


def gain(L, ci, pos, sh):
    """What a player of position pos and rating share sh is worth to club ci (money at its league)."""
    v = club_view(L, ci)
    vp = value_at(L, judged(sh), v["d"])
    if pos in v["weak"] and sh > v["weak"][pos]:
        return vp - value_at(L, judged(v["weak"][pos]), v["d"])
    if v["count"][pos] < v["need"][pos]:
        return DEPTH_GAIN * vp
    return 0.0


def loss(L, cj, k):
    """What club cj loses with its player k (money at its league)."""
    v = club_view(L, cj)
    pos, vp = v["sq"][k], value_at(L, judged(v["sh"][k]), v["d"])
    if k in v["xi"]:
        stand = v["stand"].get(pos)
        return max(vp - (0.0 if stand is None else value_at(L, judged(stand), v["d"])), FLOOR_XI * vp)
    return (BENCH_KEEP if v["count"][pos] <= v["need"][pos] else SURPLUS_KEEP) * vp


def reserve(L, ci):
    w = L.get("window") or {}
    inc = (w.get("money_income") or {}).get(ci, 0.0) - (w.get("money_before") or {}).get(ci, 0.0)
    return RESERVE * (inc if inc > 0 else INCOME[3])


def bid(L, ci, g):
    """The club's top price for a gain g: (1 - PRUDENCE) x g, money below its reserve counting (1 + POOR) times."""
    target = (1.0 - PRUDENCE) * g
    if target <= 0:
        return 0.0
    money = L["money"][ci]
    spare = money - reserve(L, ci)
    if target <= spare:
        b = target
    elif spare > 0:
        b = spare + (target - spare) / (1.0 + POOR)
    else:
        b = target / (1.0 + POOR)
    return min(b, money)


def lowest(L, cj, l):
    """The lowest price at which club cj lets a player go whose loss is l (money below its reserve counts more)."""
    short = max(0.0, reserve(L, cj) - L["money"][cj])
    if (1.0 + POOR) * short >= l:
        return l / (1.0 + POOR)
    return l - POOR * short


def ask(L, ci, i):
    """An AI club's price for its player i to the user."""
    return max(lowest(L, ci, loss(L, ci, i)), MIN_DEAL) * (1.0 + ASK_MARGIN)


def drop(*clubs):
    if _XI is not None:
        for ci in clubs:
            _XI.pop(ci, None)
            _XI.pop(("view", ci), None)


def can_leave(L, ci, i):
    """Whether the club may let player i go: its squad stays at SQUAD_MIN or more, with its keepers and outfield."""
    T, _ = _mods()
    sq = T.squad(L["clubs"][ci])
    keepers = sum(1 for x in sq if x == "G")
    if len(sq) - 1 < T.SQUAD_MIN or sum(1 for x in sq if x == sq[i]) - 1 < T.POS_MIN[sq[i]]:
        return False
    return sq[i] == "G" or len(sq) - keepers - 1 >= T.OUTFIELD_MIN


def why_not_leave(L, ci, i):
    """Words for the limit that keeps player i at his club."""
    T, _ = _mods()
    sq = T.squad(L["clubs"][ci])
    words = {"G": "keepers", "D": "defenders", "M": "midfielders", "F": "forwards"}
    if len(sq) - 1 < T.SQUAD_MIN:
        return f"the squad would drop below {T.SQUAD_MIN} players"
    if sum(1 for x in sq if x == sq[i]) - 1 < T.POS_MIN[sq[i]]:
        return f"the squad would drop below {T.POS_MIN[sq[i]]} {words[sq[i]]}"
    return f"the squad would drop below {T.OUTFIELD_MIN} outfield players"


def can_join(L, ci):
    T, _ = _mods()
    return len(T.squad(L["clubs"][ci])) < T.SQUAD_MAX


def counts(L):
    """This window's buys and sales per club."""
    w = L.get("window") or {}
    return w.setdefault("buys", {}), w.setdefault("sells", {})


def committed(L, ci, offers=None):
    """The club's buys this window and its open offers for the user's players (each may still become a buy)."""
    w = L.get("window") or {}
    offers = w.get("offers", []) if offers is None else offers
    return (w.get("buys") or {}).get(ci, 0) + sum(1 for o in offers if o["club"] == ci and o.get("answer") is None)


def moved_now(L, ci, pid):
    return [ci, int(pid)] in (L.get("window") or {}).get("moved", [])


def sell(L, seller, i, buyer, price, by):
    """Player i of the seller joins the buyer for `price`: his mind, name, statistics and rating share go with him."""
    from app.ladder import ladder_live as LL
    T, _ = _mods()
    n = T.np()
    S, B = L["clubs"][seller], L["clubs"][buyer]
    old = pid_of(L, seller, i)
    pos = T.squad(S)[i]
    name = LL.name_for(L, seller, old)
    mind = S["cu"] + S["pu"][i]
    sh = share(L, seller, i)
    row = n.clip(mind - B["cu"], -1, 1) * T.pmask([pos])[0]
    new = B["next_id"]
    B["next_id"] += 1
    T.add_player(B, pos, row, new)
    T.remove_player(S, i)
    L["names"][(buyer, new)] = name
    L.setdefault("rating_end", {})[(buyer, new)] = sh
    w = L.get("window")
    in_window = w is not None and (w.get("open") or w.get("trading"))
    season = w["season"] if in_window else L["season"]
    m = dict(season=season, name=name, position=pos, frm=S["name"], to=B["name"], price=round(price, 2), by=by)
    P = L.get("pstats")
    if P is not None:
        rec = P.pop((seller, old), None)
        if rec is not None:
            rec.setdefault("moves", []).append(dict(season=season, frm=S["name"], to=B["name"]))
            P[(buyer, new)] = rec
    L["money"][buyer] -= price
    L["money"][seller] += price
    if in_window:
        w.setdefault("moved", []).append([buyer, new])
        buys, sells = counts(L)
        buys[buyer] = buys.get(buyer, 0) + 1
        sells[seller] = sells.get(seller, 0) + 1
    drop(buyer, seller)
    L.setdefault("transfers", []).append(m)
    return m


def income(L):
    """Each club's income (by its next league, or in League mode by its place) and its prize."""
    _, TL = _mods()
    money = L.setdefault("money", {ci: 0.0 for ci in range(len(L["clubs"]))})
    n = TL.size(L)
    for ci, c in enumerate(L["clubs"]):
        h = c["hist"][-1] if c["hist"] else None
        prize = PRIZE[h["pos"] - 1] if h is not None and h["pos"] <= len(PRIZE) else 0.0
        if TL.is_league(L):
            pos = h["pos"] if h is not None else n
            inc = INCOME_BOTTOM + (INCOME_TOP - INCOME_BOTTOM) * (n - pos) / max(n - 1, 1)
        else:
            inc = INCOME[division_of(L, ci)]
        money[ci] = money.get(ci, 0.0) + inc + prize


@cached
def ai_window(L):
    """The AI clubs' rounds; bids for the user's players become offers."""
    T, _ = _mods()
    user = L.get("user")
    C = L["clubs"]
    nc = len(C)
    buys, sells = counts(L)
    moves, offers = [], []
    offered = set()                                     # (buyer, user's player id)
    for _ in range(MAX_ROUNDS):
        # every player who may move this round: (club, place, position, share, the seller's lowest price)
        lots = []
        for cj in range(nc):
            if sells.get(cj, 0) >= MAX_SELLS:
                continue
            v = club_view(L, cj)
            for k, pos in enumerate(v["sq"]):
                pid = pid_of(L, cj, k)
                if moved_now(L, cj, pid) or not can_leave(L, cj, k):
                    continue
                if cj == user:
                    low = value_at(L, judged(v["sh"][k]), v["d"])   # the user's lowest price: his value
                else:
                    low = lowest(L, cj, loss(L, cj, k))
                lots.append((cj, k, pid, pos, v["sh"][k], max(low, MIN_DEAL)))
        bids = {}
        for ci in range(nc):
            if ci == user or committed(L, ci, offers) >= MAX_BUYS or not can_join(L, ci):
                continue
            best = None
            for cj, k, pid, pos, sh, low in lots:
                if cj == ci:
                    continue
                if cj == user and ((ci, pid) in offered or len(offers) >= USER_OFFERS):
                    continue
                g = gain(L, ci, pos, sh)
                if g <= 0:
                    continue
                b = bid(L, ci, g)
                if b >= low and (best is None or b - low > best[0]):
                    best = (b - low, cj, pid, b, low)
            if best is not None:
                _, cj, pid, b, low = best
                bids.setdefault((cj, pid), []).append((b, ci, low))
        if not bids:
            break
        for (cj, pid), bl in sorted(bids.items()):
            bl.sort(key=lambda x: (-x[0], x[1]))
            b1, ci, low = bl[0]
            price = 0.5 * (max(low, bl[1][0] if len(bl) > 1 else low) + b1)
            if cj == user:
                offers.append(dict(club=ci, club_name=C[ci]["name"], id=int(pid), position=None,
                                   money=round(price, 2)))
                offered.add((ci, int(pid)))             # the club waits for the user's answer (committed)
                continue
            k = next((k for k, x in enumerate(C[cj]["ids"]) if int(x) == pid), None)
            if (k is None or moved_now(L, cj, pid) or L["money"][ci] < price or sells.get(cj, 0) >= MAX_SELLS
                    or not can_leave(L, cj, k) or not can_join(L, ci) or committed(L, ci, offers) >= MAX_BUYS):
                continue
            moves.append(sell(L, cj, k, ci, price, "AI"))
    return moves, offers


def open_window(L):
    """At the season's end, after the draft: income, the AI clubs' window, the user's offers; the window stays open
    for the user (ladder_live) until the next season starts."""
    before = dict(L.get("money") or {})
    income(L)
    L["window"] = w = dict(season=L["season"], open=L.get("user") is not None, offers=[], buys={}, sells={}, moved=[],
                           money_before={ci: round(before.get(ci, 0.0), 2) for ci in L["money"]},
                           money_income={ci: round(v, 2) for ci, v in L["money"].items()})
    w["trading"] = True                                 # the AI clubs' rounds (a headless window is never open)
    try:
        moves, w["offers"] = ai_window(L)
    finally:
        w.pop("trading", None)
    return moves


# -- the user's side (ladder_live, while the window is open) ----------------------------------------------------------

def _check_open(L):
    w = L.get("window")
    if not w or not w.get("open"):
        raise ValueError("the transfer window is closed")
    return w


def _user_limits(L, selling):
    T, _ = _mods()
    user = L["user"]
    buys, sells = counts(L)
    if selling and sells.get(user, 0) >= MAX_SELLS:
        raise ValueError(f"you have sold {MAX_SELLS} players in this window, the most a club may")
    if not selling and buys.get(user, 0) >= MAX_BUYS:
        raise ValueError(f"you have bought {MAX_BUYS} players in this window, the most a club may")
    if not selling and not can_join(L, user):
        raise ValueError(f"your squad is full ({T.SQUAD_MAX} players)")


def answer_offer(L, n, accept):
    T, _ = _mods()
    w = _check_open(L)
    offers = w["offers"]
    if not (0 <= n < len(offers)) or offers[n].get("answer") is not None:
        raise ValueError("no such open offer")
    o = offers[n]
    if not accept:
        o["answer"] = "declined"
        return None
    user = L["user"]
    _user_limits(L, selling=True)
    k = place_of(L, user, o["id"])
    if not can_leave(L, user, k):
        raise ValueError(why_not_leave(L, user, k))
    if L["money"][o["club"]] < o["money"] or not can_join(L, o["club"]):
        o["answer"] = "withdrawn (the club can no longer buy him)"
        return None
    m = sell(L, user, k, o["club"], o["money"], "you (sold)")
    o["answer"] = "accepted"
    return m


def user_buy(L, club, pid):
    """The user buys player pid of club at its asking price."""
    w = _check_open(L)
    user = L["user"]
    if club == user:
        raise ValueError("that is your own club")
    _user_limits(L, selling=False)
    k = place_of(L, club, pid)
    if moved_now(L, club, pid):
        raise ValueError("a player moves at most once a window")
    buys, sells = counts(L)
    if sells.get(club, 0) >= MAX_SELLS:
        raise ValueError(f"{L['clubs'][club]['name']} has sold {MAX_SELLS} players in this window already")
    if not can_leave(L, club, k):
        raise ValueError(f"{L['clubs'][club]['name']} cannot let him go (its squad would be too small)")
    a = ask(L, club, k)
    if a > L["money"][user]:
        raise ValueError(f"not enough money: {a:.2f} m needed, {L['money'][user]:.2f} m there")
    del w
    return sell(L, club, k, user, a, "you (bought)")


@cached
def user_offer(L, pid):
    """The user offers one of his players to the AI clubs: the club with the highest bid for him makes an offer,
    halfway between its bid and his value if it bids more than his value, else its bid."""
    w = _check_open(L)
    user = L["user"]
    _user_limits(L, selling=True)
    k = place_of(L, user, pid)
    if moved_now(L, user, pid):
        raise ValueError("a player moves at most once a window")
    if not can_leave(L, user, k):
        raise ValueError(why_not_leave(L, user, k))
    if any(o["id"] == int(pid) and o.get("answer") is None for o in w["offers"]):
        raise ValueError("there is an open offer for him already")
    v = club_view(L, user)
    pos, sh = v["sq"][k], v["sh"][k]
    worth = value_at(L, judged(sh), v["d"])
    best = None
    for ci in range(len(L["clubs"])):
        if ci == user or committed(L, ci) >= MAX_BUYS or not can_join(L, ci):
            continue
        b = bid(L, ci, gain(L, ci, pos, sh))
        if b >= MIN_DEAL and (best is None or b > best[0]):
            best = (b, ci)
    if best is None:
        raise ValueError("no club can use him or pay for him now")
    b, ci = best
    price = 0.5 * (b + worth) if b > worth else b
    w["offers"].append(dict(club=ci, club_name=L["clubs"][ci]["name"], id=int(pid), position=pos,
                            money=round(price, 2), asked=True))
    return w["offers"][-1]


def close_window(L):
    w = L.get("window")
    if w:
        w["open"] = False
        for o in w["offers"]:
            if o.get("answer") is None:
                o["answer"] = "expired"


@cached
def view(L):
    """The transfers page: money and squads, this window's moves, the offers, the market (every other club's player
    with his asking price), the user's squad."""
    from app.ladder import ladder_live as LL
    T, TL = _mods()
    C = L["clubs"]
    user = L.get("user")
    w = L.get("window") or {}
    season = w.get("season")
    money = L.get("money") or {}
    buys, sells = (w.get("buys") or {}), (w.get("sells") or {})
    clubs = []
    for ci, c in enumerate(C):
        clubs.append(dict(club=c["name"], club_index=ci, league=division_of(L, ci), user=ci == user,
                          money=round(money.get(ci, 0.0), 2), squad=len(T.squad(c)),
                          reserve=round(reserve(L, ci), 2) if w else None,
                          bought=buys.get(ci, 0), sold=sells.get(ci, 0),
                          money_before=(w.get("money_before") or {}).get(ci),
                          income=None if not w else round((w.get("money_income") or {}).get(ci, 0.0)
                                                          - (w.get("money_before") or {}).get(ci, 0.0), 2)))
    moves = [m for m in L.get("transfers", []) if m["season"] == season] if season is not None else []
    offers = []
    for n, o in enumerate(w.get("offers", [])):
        name, pos = None, o.get("position")
        if o.get("answer") is None and user is not None:
            try:
                k = place_of(L, user, o["id"])
                name, pos = LL.name_for(L, user, o["id"]), T.squad(C[user])[k]
            except ValueError:
                pass
        offers.append(dict(index=n, club=o["club_name"], name=name, id=o["id"], position=pos, money=o["money"],
                           asked=bool(o.get("asked")), answer=o.get("answer")))
    mine, market = [], []
    if user is not None and w.get("open"):
        sq = T.squad(C[user])
        for i, pos in enumerate(sq):
            pid = pid_of(L, user, i)
            mine.append(dict(id=pid, name=LL.name_for(L, user, pid), position=pos, share=round(share(L, user, i), 3),
                             value=round(value(L, user, i), 2),
                             eleven=i in eleven(L, user), moved=moved_now(L, user, pid),
                             can_leave=can_leave(L, user, i)))
        for ci, c in enumerate(C):
            if ci == user:
                continue
            sqc = T.squad(c)
            for k, pos in enumerate(sqc):
                pid = pid_of(L, ci, k)
                if moved_now(L, ci, pid) or not can_leave(L, ci, k):
                    continue
                market.append(dict(club=c["name"], club_index=ci, league=division_of(L, ci), id=pid,
                                   name=LL.name_for(L, ci, pid), position=pos, share=round(share(L, ci, k), 3),
                                   price=round(ask(L, ci, k), 2), eleven=k in eleven(L, ci),
                                   club_sold_out=sells.get(ci, 0) >= MAX_SELLS))
    return dict(enabled=TRANSFERS, league_mode=TL.is_league(L), open=bool(w.get("open")), season=None if season is None else season + 1,
                bought=buys.get(user, 0), sold=sells.get(user, 0), max_buys=MAX_BUYS, max_sells=MAX_SELLS,
                squad_min=T.SQUAD_MIN, squad_max=T.SQUAD_MAX, clubs=clubs, moves=moves, offers=offers,
                mine=mine, market=market)
