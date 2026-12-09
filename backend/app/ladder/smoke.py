"""A quick end-to-end check of the game for CI (2026-12-08; the user: "maybe we can already go ahead and test this on
github now?"): on any machine with the Rust engine installed, in a temporary folder,

1. a new game (the mode from TL_MODE: ladder or league),
2. one real matchday played on the Rust engine: every league game and one training game a club (SMOKE_TRAIN),
3. a season end with made-up results (no games): the draft and the transfer window, opened and closed,
4. the next season's first matchday planned,

with the squad and transfer limits checked after each step. Exits 1 on any problem.

usage (cwd = backend):  python -m app.ladder.smoke            (TL_MODE=league for the League mode)
"""
import os
import sys
import tempfile

# Run as "python -m app.ladder.smoke", the package app (and with it the v0.1.0 defaults) is imported before this file,
# so the number of training games is set on the module below (SMOKE_TRAIN), not through TL_TRAIN.
os.environ.setdefault("FB_LADDER_WORKERS", "2")

import app  # noqa: E402,F401  (the v0.1.0 defaults)


def problems(L, T):
    bad = []
    for c in L["clubs"]:
        sq = T.squad(c)
        n = len(sq)
        for k in T.PER_PLAYER:
            if c.get(k) is not None and len(c[k]) != n:
                bad.append(f"{c['name']}: {k} has {len(c[k])} entries for {n} players")
        if len(c["ids"]) != n or len(set(c["ids"])) != n:
            bad.append(f"{c['name']}: player ids")
        if (not (T.SQUAD_MIN <= n <= T.SQUAD_MAX) or n - sq.count("G") < T.OUTFIELD_MIN
                or any(sq.count(p) < m for p, m in T.POS_MIN.items())):
            bad.append(f"{c['name']}: squad limits ({n} players)")
    w = L.get("window") or {}
    for d in (w.get("buys") or {}, w.get("sells") or {}):
        for ci, v in d.items():
            if v > 5:
                bad.append(f"club {ci}: {v} deals in one window")
    return bad


def main():
    import multiprocessing as mp
    import pickle
    from concurrent.futures import ProcessPoolExecutor

    import numpy as np

    from app.ladder import ladder_live as LL
    import fb_engine
    T, TL = LL._mods()
    T.TRAIN_GAMES = int(os.environ.get("SMOKE_TRAIN", "1"))     # one training game a club: a quick matchday
    print(f"engine {fb_engine.__file__}, mode {TL.MODE}", flush=True)
    failed = []

    def step(name, L):
        bad = problems(L, T)
        print(f"{name}: {'ok' if not bad else 'PROBLEMS'}", flush=True)
        for b in bad:
            print("   ", b)
        failed.extend(bad)

    with tempfile.TemporaryDirectory() as folder:
        L = LL.load_or_create(folder)
        print(f"new game: {len(L['clubs'])} clubs, {TL.mds(L)} matchdays, user {L['clubs'][L['user']]['name']}")
        step("new game", L)

        with ProcessPoolExecutor(max_workers=int(os.environ["FB_LADDER_WORKERS"]),
                                 mp_context=mp.get_context("spawn")) as pool:
            plan = TL.matchday_plan(L)
            res = T.play_all(pool, plan["jobs"])
        errors = [r["error"] for r in res if r.get("error")]
        TL.matchday_done(L, plan, res)
        goals = sum(c["GF"] for c in L["clubs"])
        print(f"matchday 1: {len(res)} games, {goals} league goals, {len(errors)} errors")
        failed.extend(f"game error: {e}" for e in errors[:5])
        step("after matchday 1", L)

        rng = np.random.default_rng(5)                  # a season's results, made up
        for c in L["clubs"]:
            n = len(T.squad(c))
            c["fsum"] = c["fsum"] + rng.normal(0, 1, n) * 8
            c["fn"] = c["fn"] + 8
            c["csum"] = c["csum"] + rng.normal(0, 1, n) * 8
            c["cn"] = c["cn"] + 8
            w, d = int(rng.integers(0, 6)), int(rng.integers(0, 3))
            c.update(W=w, Dr=d, L=TL.mds(L) - w - d, P=3 * w + d)
        L["md"] = TL.mds(L)
        LL.next_season(L)
        moves = [m for m in L.get("transfers", []) if m["season"] == L["window"]["season"]]
        print(f"season end: window open {L['window']['open']}, {len(moves)} transfers")
        step("transfer window", L)
        LL.next_season(L)
        print(f"window closed: {not L['window']['open']}, season {L['tournament'].season}")
        step("next season", L)
        plan = TL.matchday_plan(L)
        print(f"next matchday planned: {len(plan['jobs'])} games")
        pickle.loads(pickle.dumps(L))                   # the game still saves

    if failed:
        print(f"SMOKE FAILED: {len(failed)} problems")
        sys.exit(1)
    print("smoke ok")


if __name__ == "__main__":
    main()
