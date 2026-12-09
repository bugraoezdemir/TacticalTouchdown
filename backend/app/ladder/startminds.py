"""Start minds for a new game (v0.1.0, 2026-12-08, Workplan task 6.8; the user: "How about using the minds already
trained in my game? They are performing well already.").

A new game no longer starts from random minds: it starts from the minds of a game that has been played, between two
seasons. Decided with the user (2026-12-08):
  - the source is the user's game play_h2 (24 clubs, Ladder) at the end of a season; refreshed before a release;
  - Ladder: every club starts in the league it reached there, Freiburg included, with the minds it has there and the
    user's last tactics (the minds were trained under them);
  - League: the 18 clubs of Leagues 1 to 3 there (Freiburg among them).
What a club keeps: its club part and every player's personal part, the learning's own state (the Adam moments and step
counts, the league running averages, the strategy's scales), its AI manager (archetype, tactics, strategy weights,
candidate formation) and its squad (ids and positions). The game keeps the learning's scales (sd_train, the credit
baselines, the value table, the strategy means). Everything that belongs to the season or the past is reset: points,
records, history, judgements, best-state snapshots, form, statistics, money, transfers, names.

  python -m app.ladder.startminds make SAVE_FOLDER      writes app/ladder/start/ladder.pkl and league.pkl

TL_START_MINDS=1 (a default in app/defaults.py; 0 or FB_DEFAULTS=0: random minds as before) makes ladder_live.create
use the file of the game's mode when it exists.
"""
import os
import pickle
import sys

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "start")
LEAGUE_DIVS = 3            # League mode: the clubs of the source's Leagues 1 to 3 (3 x 6 = 18)

# club keys that belong to the season or the past; dropped (the game rebuilds them as a fresh game does)
CLUB_DROP = ("formz", "judge_old", "pform", "profile_log", "s0", "snaps", "strat_log")
# game keys that belong to a played game; dropped
GAME_DROP = ("census", "created", "folder", "judge_detail", "ladder_version", "money", "names", "notes_new", "pending",
             "pstats", "rating_end", "tournament", "transfers", "window", "adopted_from",
             "cstats", "elo")   # the clubs' statistics and ratings (tasks 6.16, 6.17): a new game starts its own


def on():
    return os.environ.get("TL_START_MINDS") == "1"


def path(mode):
    return os.path.join(HERE, f"{mode}.pkl")


def _fresh_club(c, n):
    for k in CLUB_DROP:
        c.pop(k, None)
    S = len(c["ids"])
    c.update(P=0, W=0, Dr=0, L=0, GF=0, GA=0, exam=[], hist=[], judge=[], drafted=0,
             fsum=n.zeros(S), fn=n.zeros(S), csum=n.zeros(S), cn=n.zeros(S))
    if c.get("rev") is not None:
        c["rev"] = None
    c["cu0"], c["pu0"] = c["cu"].copy(), c["pu"].copy()     # the new game's start, for its own drift measures
    return c


def make(folder, out=HERE):
    """The two start files from a saved game (its state.pkl) between seasons."""
    from app.ladder import ladder_live as LL
    T, TL = LL._mods()
    n = T.np()
    src = os.path.join(folder, "state.pkl")
    with open(src, "rb") as f:
        S = pickle.load(f)
    if S.get("mode", "ladder") != "ladder" or S["md"] != 0 or S["started"] == S["season"]:
        raise ValueError("startminds: the source must be a Ladder game between seasons")
    LL.widen(S)
    ui = S["user"]
    user_tac = LL._tactics_dict(S["tournament"].team(ui + 1).tactics)
    base = {k: v for k, v in S.items() if k not in GAME_DROP}
    base.update(season=0, md=0, g=0, started=-1, fixtures=[], log=[], moves=[], switches=T.switches())
    os.makedirs(out, exist_ok=True)
    made = {}
    for mode in ("ladder", "league"):
        G = pickle.loads(pickle.dumps(base))                   # a deep copy per mode
        if mode == "ladder":
            keep = list(range(len(G["clubs"])))
            G["divs"] = [list(d) for d in S["divs"]]
        else:
            keep = [ci for d in S["divs"][:LEAGUE_DIVS] for ci in d]
            if ui not in keep:
                raise ValueError("startminds: the user's club is not in Leagues 1 to 3 of the source")
            new = {ci: k for k, ci in enumerate(keep)}
            G["divs"] = [list(range(len(keep)))]
            G["user"] = new[ui]
        G["clubs"] = [_fresh_club(G["clubs"][ci], n) for ci in keep]
        G["mode"] = mode
        G["start_minds"] = dict(source=os.path.abspath(src), season=S["season"], user_tactics=user_tac,
                                clubs=[S["clubs"][ci]["name"] for ci in keep])
        with open(path(mode) if out == HERE else os.path.join(out, f"{mode}.pkl"), "wb") as f:
            pickle.dump(G, f, protocol=4)
        made[mode] = (len(keep), os.path.getsize(path(mode) if out == HERE else os.path.join(out, f"{mode}.pkl")))
    return made


def load(mode):
    """The start state of a new game of this mode, or None (switch off, or no file). The browser build ships the file
    gzipped (<mode>.pkl.gz, frontend/scripts/engine_assets.py)."""
    if not on():
        return None
    if os.path.exists(path(mode)):
        with open(path(mode), "rb") as f:
            G = pickle.load(f)
    elif os.path.exists(path(mode) + ".gz"):
        import gzip
        with gzip.open(path(mode) + ".gz", "rb") as f:
            G = pickle.load(f)
    else:
        return None
    from app.ladder import ladder_live as LL
    T, TL = LL._mods()
    G["switches"] = T.switches()
    return G


if __name__ == "__main__":
    import app  # noqa: F401  (the defaults)
    if len(sys.argv) != 3 or sys.argv[1] != "make":
        sys.exit(__doc__)
    for mode, (k, size) in make(sys.argv[2]).items():
        print(f"{mode}: {k} clubs, {size / 1e6:.1f} MB -> {path(mode)}")
